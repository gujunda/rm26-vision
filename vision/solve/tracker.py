"""S3 装甲板跟踪器：世界系匀速卡尔曼滤波 + 100/200 ms 预测 + 判丢标记 + 遮挡重捕。

设计口径（与 brief/02 §E-2 一致）：
* 状态 ``x = [px, py, pz, vx, vy, vz]``（世界系 / map，单位 m、m/s），匀速（CV）模型。
  单块装甲板在自转车上会绕车体中心做圆周运动，本模块用「分段匀速 + 过程噪声」近似，
  100 ms 内的弦高误差远小于 8 cm 门槛（见 S3-报告.md §3 的定量说明）。
* ``predict(dt_ms)`` 只返回预测，不改滤波器状态（验收要 100 ms，200 ms 备查）。
* 丢失判据：连续 ``max_miss`` 帧没有有效观测（或观测残差超门限）→ ``lost=True``，
  对外输出 ``distance = -1.0``（**输出标记**，判丢时禁止再输出虚假预测）。
* 遮挡重捕：丢失后重新出现的观测，用马氏距离 + 位置先验 + 尺寸先验决定
  「同一目标重捕」（保留速度先验、状态 = ``reacquired``）还是「新目标」（``new_target``）。

用法::

    trk = ArmorTracker()
    trk.update(pos_world, stamp_s)          # 每帧观测
    out = trk.output(stamp_s)               # -> TrackOutput(distance, predicted{100: ..})
    err = np.linalg.norm(out.predicted[100] - true_pos_100ms_later)

    python3 vision/solve/tracker.py          # 自检（合成匀速目标 + 遮挡重捕）
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

# 判丢时对外输出的 distance 标记（角度量同样置 -1.0，禁止虚假预测）
LOST_DISTANCE = -1.0

# 4 角点观测 → 位置噪声的保守默认（静止片段实测 ~1–2 cm，见 S3-报告.md §2）
DEFAULT_R_POS = 0.02          # m, 单轴标准差
DEFAULT_Q_ACCEL = 0.5         # m²/s³, 连续白噪声加速度谱密度（M07/M09 标定见报告 §2）
DEFAULT_GATE_CHI2 = 16.27     # χ²(3, 0.999)
DEFAULT_REACQ_CHI2 = 30.0     # 重捕门限（丢失后 P 已放大，故意更宽）
DEFAULT_MAX_MISS = 1          # 连续几帧无观测判丢（1 帧 = 不输出虚假预测）
DEFAULT_PRED_MS = (100, 200)


@dataclasses.dataclass
class TrackOutput:
    """一帧的对外输出（可直接映射成 ArmorObs 的 dist/yaw/pitch 或 /target 话题）。"""
    distance: float                     # m；判丢时 = LOST_DISTANCE(-1.0)
    position: np.ndarray                # 世界系当前位置估计
    velocity: np.ndarray                # 世界系速度估计 m/s
    predicted: dict                     # {dt_ms: 世界系预测位置}
    lost: bool
    state: str                          # track | lost | reacquired | new_target | out_of_gate
    miss_count: int
    stamp: float                        # 秒


def _F(dt):
    f = np.eye(6)
    f[0, 3] = f[1, 4] = f[2, 5] = dt
    return f


def _Q(dt, q):
    """连续白噪声加速度模型：Q = q·[[dt³/3·I, dt²/2·I], [dt²/2·I, dt·I]]。"""
    d3, d2 = dt ** 3 / 3.0, dt ** 2 / 2.0
    qm = np.zeros((6, 6))
    qm[:3, :3] = np.eye(3) * d3
    qm[:3, 3:] = np.eye(3) * d2
    qm[3:, :3] = np.eye(3) * d2
    qm[3:, 3:] = np.eye(3) * dt
    return q * qm


class ArmorTracker:
    """单目标跟踪器。所有位置都在世界系（map），观测由 PnP tvec 经 cam_T_map 变换得到。"""

    def __init__(self, q_accel=DEFAULT_Q_ACCEL, r_pos=DEFAULT_R_POS,
                 gate_chi2=DEFAULT_GATE_CHI2, reacq_chi2=DEFAULT_REACQ_CHI2,
                 max_miss=DEFAULT_MAX_MISS, pred_ms=DEFAULT_PRED_MS,
                 size_tol=0.5, max_gap_s=1.0):
        self.q = float(q_accel)
        self.r = float(r_pos)
        self.gate_chi2 = float(gate_chi2)
        self.reacq_chi2 = float(reacq_chi2)
        self.max_miss = int(max_miss)
        self.pred_ms = tuple(pred_ms)
        self.size_tol = float(size_tol)     # 尺寸先验容差（相对），'small'/'large' 不混
        self.max_gap_s = float(max_gap_s)   # 超过这个间隔认为速度先验失效

        self.x = np.zeros(6)
        self.P = np.eye(6) * 1e3
        self.stamp = None
        self.size = None
        self.miss = 0
        self.state = 'new_target'
        self.n_updates = 0
        self.n_miss = 0
        self.last_gate_d2 = 0.0

    # ------------------------------------------------------------------ 观测
    def update(self, pos, stamp, size=None):
        """喂一帧观测。pos=None 表示本帧没观测到（调用方明确告知丢失）。

        返回 state 字符串：
          init / track / reacquired / new_target / out_of_gate / miss
        """
        pos_arr = None if pos is None else np.asarray(pos, float).reshape(3)

        # 尚未初始化
        if self.stamp is None:
            if pos_arr is None:
                return 'miss'
            self._init(pos_arr, stamp, size)
            return 'init'

        dt = max(float(stamp) - self.stamp, 1e-3)
        self._advance(dt)

        if pos_arr is None:
            return self._miss(stamp)

        # 尺寸先验（'small'/'large' 互相不能重捕）
        if size is not None and self.size is not None and size != self.size:
            self.state = 'new_target'
            return 'new_target'

        y = pos_arr - self.x[:3]
        S = self.P[:3, :3] + np.eye(3) * self.r ** 2
        d2 = float(y @ np.linalg.solve(S, y))
        self.last_gate_d2 = d2

        was_lost = self.lost
        gate = self.reacq_chi2 if was_lost else self.gate_chi2
        if d2 > gate:
            # 观测落在门限外：本帧按丢失处理（不让野值污染状态）
            self.state = 'out_of_gate'
            self._miss(stamp)
            if was_lost:
                # 已经丢了还落在门外 → 认为是新目标
                self.state = 'new_target'
                return 'new_target'
            return 'out_of_gate'

        # 标准 KF 更新
        H = np.zeros((3, 6))
        H[:3, :3] = np.eye(3)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.stamp = float(stamp)
        self._last_seen = float(stamp)
        self.miss = 0
        self.n_updates += 1
        if size is not None:
            self.size = size

        if was_lost:
            gap = float(stamp) - self._last_seen
            if gap > self.max_gap_s:
                # 间隔太久，速度先验不可信：位置重置、速度清零
                self.x[3:] = 0.0
                self.P[3:, 3:] = np.eye(3) * (2.0 ** 2)
            self.state = 'reacquired'
            self.last_reacq_gap = gap
            return 'reacquired'
        self.state = 'track'
        return 'track'

    def _init(self, pos, stamp, size):
        self.x = np.zeros(6)
        self.x[:3] = pos
        self.P = np.eye(6) * 1e3
        self.P[3:, 3:] = np.eye(3) * (5.0 ** 2)   # 初始速度不确定度 5 m/s
        self.stamp = float(stamp)
        self._last_seen = float(stamp)
        self.size = size
        self.miss = 0
        self.state = 'init'
        self.n_updates = 1

    def _advance(self, dt):
        self.x = _F(dt) @ self.x
        self.P = _F(dt) @ self.P @ _F(dt).T + _Q(dt, self.q)
        self.stamp = self.stamp + dt if self.stamp is not None else None

    def _miss(self, stamp):
        self.miss += 1
        self.n_miss += 1
        # 没有任何观测时用系统时钟推进状态（时间戳仍然前进）
        self.stamp = float(stamp)
        if self.lost:
            self.state = 'lost'
            return 'lost'
        self.state = 'track'      # 单帧漏检仍按预测输出
        return 'miss'

    @property
    def lost(self):
        return self.miss >= self.max_miss or self.stamp is None

    @property
    def _last_seen(self):
        return getattr(self, '_last_seen_v', self.stamp)

    @_last_seen.setter
    def _last_seen(self, v):
        self._last_seen_v = v

    # ------------------------------------------------------------------ 预测
    def predict(self, dt_ms):
        """返回 dt_ms 之后的世界系位置预测（不改状态）。"""
        dt = float(dt_ms) / 1000.0
        return self.x[:3] + self.x[3:] * dt

    def speed(self):
        return float(np.linalg.norm(self.x[3:]))

    def output(self, stamp=None, cam_pos=None):
        """对外输出：判丢时 distance=-1.0 且 predicted 全为 None（禁止虚假预测）。

        cam_pos 给相机在世界系的位置时，distance = |目标 − 相机|（与 ArmorObs.dist 同口径）；
        不给则退化成 |目标|（世界系原点即相机时可接受）。
        """
        st = self.stamp if stamp is None else float(stamp)
        lost = self.lost
        ref = np.zeros(3) if cam_pos is None else np.asarray(cam_pos, float).reshape(3)
        if lost:
            return TrackOutput(distance=LOST_DISTANCE,
                               position=self.x[:3].copy(), velocity=self.x[3:].copy(),
                               predicted={ms: None for ms in self.pred_ms},
                               lost=True, state='lost', miss_count=self.miss, stamp=st)
        return TrackOutput(distance=float(np.linalg.norm(self.x[:3] - ref)),
                           position=self.x[:3].copy(), velocity=self.x[3:].copy(),
                           predicted={ms: self.predict(ms) for ms in self.pred_ms},
                           lost=False, state=self.state, miss_count=self.miss, stamp=st)


# --------------------------------------------------------------------- 标定
def calibrate_q_r(stamps, positions, static_speed=0.05):
    """从一段真值/观测轨迹估 R 与 Q（S3-报告.md §2 的方法，代码化）。

    参数
    ----
    stamps : (N,) 秒
    positions : (N, 3) 世界系位置（真值或 PnP 观测）

    做法
    ----
    * **R**：先用中心差分算速度，取速度 < ``static_speed`` 的连续片段（视为静止），
      扣掉片段均值后取残差标准差（对野值用 MAD 稳健估计）。
    * **Q**：对全轨迹做滑窗匀速拟合（窗口 5 帧），残差 = 观测 − CV 预测；
      由 CV 模型残差方差与 dt 的关系反解 ``q``：var_res ≈ q·dt³/3（位置分量），
      取三轴中位。
    返回 dict(r_pos, q_accel, n_static, n_moving)
    """
    stamps = np.asarray(stamps, float)
    pos = np.asarray(positions, float)
    n = len(stamps)
    if n < 8:
        return {'r_pos': DEFAULT_R_POS, 'q_accel': DEFAULT_Q_ACCEL,
                'n_static': 0, 'n_moving': 0}
    dt = np.diff(stamps)
    dt_med = float(np.median(dt))
    vel = np.gradient(pos, stamps, axis=0)
    speed = np.linalg.norm(vel, axis=1)

    # ---- R：静止片段
    static_mask = speed < static_speed
    r_est = DEFAULT_R_POS
    n_static = int(static_mask.sum())
    if n_static >= 5:
        seg = pos[static_mask]
        res = seg - np.median(seg, axis=0)
        mad = np.median(np.abs(res), axis=0) * 1.4826
        r_est = float(max(np.median(mad), 1e-3))

    # ---- Q：滑窗匀速拟合残差
    q_est, resid = DEFAULT_Q_ACCEL, []
    win = 5
    for i in range(win, n):
        tt = stamps[i - win:i] - stamps[i - win]
        pp = pos[i - win:i]
        A = np.stack([np.ones_like(tt), tt], axis=1)
        pred = np.zeros(3)
        for k in range(3):
            coef, *_ = np.linalg.lstsq(A, pp[:, k], rcond=None)
            pred[k] = coef[0] + coef[1] * (stamps[i] - stamps[i - win])
        resid.append(pos[i] - pred)
    if resid:
        resid = np.asarray(resid)
        var_pos = float(np.median(np.var(resid, axis=0)))
        q_est = float(max(var_pos / max(dt_med ** 3 / 3.0, 1e-9), 1e-3))
    return {'r_pos': float(r_est), 'q_accel': q_est,
            'n_static': n_static, 'n_moving': int((~static_mask).sum())}


# --------------------------------------------------------------------- 自检
def selftest(seed=0):
    """合成匀速目标（2 m/s，1 cm 噪声，21 Hz）+ 0.5 s 遮挡，验预测/判丢/重捕。"""
    rng = np.random.default_rng(seed)
    fps, dur = 21.0, 6.0
    n = int(fps * dur)
    ts = np.arange(n) / fps
    true = np.stack([2.0 * ts, np.full_like(ts, 1.0), np.full_like(ts, 4.0)], axis=1)
    obs = true + rng.normal(0, 0.01, true.shape)
    occl = (ts > 3.0) & (ts < 3.5)           # 0.5 s 遮挡

    trk = ArmorTracker(r_pos=0.01, q_accel=0.1)
    errs, lost_at, reacq_at = [], None, None
    for i, t in enumerate(ts):
        st = trk.update(None if occl[i] else obs[i], t, size='small')
        out = trk.output(t)
        if out.lost:
            if lost_at is None and i > 0:
                lost_at = t - ts[i - 1]          # 距上一有效观测
            assert out.distance == LOST_DISTANCE
            assert all(v is None for v in out.predicted.values())
            continue
        if st == 'reacquired' and reacq_at is None:
            reacq_at = t - 3.5
        j = int(round((t + 0.1) * fps))
        if j < n and i >= 8:              # 跳过初始 8 帧速度收敛期
            errs.append(float(np.linalg.norm(out.predicted[100] - true[j])))
    errs = np.array(errs)
    p90 = float(np.percentile(errs, 90))
    ok = (float(np.median(errs)) < 0.03 and p90 < 0.08
          and lost_at is not None and reacq_at is not None)
    ok = bool(ok)
    print(f'[selftest] n={n} 预测100ms误差(稳态) 中位={np.median(errs) * 1000:.1f}mm '
          f'P90={p90 * 1000:.1f}mm 最大={errs.max() * 1000:.1f}mm | '
          f'判丢延迟={lost_at * 1000 if lost_at else -1:.1f}ms '
          f'重捕延迟={reacq_at * 1000 if reacq_at else -1:.1f}ms -> {"OK" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    raise SystemExit(0 if selftest() else 1)
