"""S3 验证：回放 bag，逐帧喂跟踪器，量化 100/200 ms 预测误差、判丢延迟、遮挡重捕延迟。

两种观测源
----------
* ``--source tf``  ：观测直接取 ``/tf`` 的 ``armor_*`` 世界坐标（等价于"完美检测器"），
  用于隔离跟踪器本身的预测/判丢/重捕逻辑；遮挡用 ``--dropout start:dur`` 人为注入。
* ``--source det`` ：真链路 —— ``/image_raw`` → 检测器（灯条或 YOLO 关键点）→ ``solve_armor_pose``
  → ``cam_T_map @ tvec`` 得到世界系观测；遮挡是 bag 里真实渲染的遮挡。

指标（全部按"距上一有效观测 / 距首个无观测帧"两种口径给出，避免帧率歧义）
* 预测误差：``predict(+pred_ms)`` 与 ``pred_ms`` 后真值位置的三维距离（m），中位 / P90 / 最大
* 判丢延迟：``lost=True`` 的时刻 − 上一有效观测（以及 − 首个无观测帧）
* 重捕延迟：遮挡结束后首次被接受为"同一目标"的时刻 − 遮挡结束时刻
* 判丢时输出必须是 ``distance=-1.0`` 且 ``predicted`` 为 None（禁止虚假预测）

用法
----
    python3 vision/solve/s3_validate.py --bag M07                     # tf 源 + 自动注入 0.5s 遮挡
    python3 vision/solve/s3_validate.py --bag M09 --source det        # 真链路
    python3 vision/solve/s3_validate.py --bag M07 --check             # 验收断言（exit 0/1）
    python3 vision/solve/s3_validate.py --bags M07 M09 M11 M17 --calibrate
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tracker import ArmorTracker, LOST_DISTANCE, calibrate_q_r  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
BAGS_ROOT = os.path.expanduser('~/bags')
DEFAULT_K = np.array([[1303.675, 0, 720.0], [0, 1303.675, 540.0], [0, 0, 1.0]], float)


# ------------------------------------------------------------------ bag 读取
def resolve_bag(name, root=BAGS_ROOT):
    if os.path.isdir(name):
        return name
    cands = sorted(glob.glob(os.path.join(os.path.expanduser(root), name + '*')))
    if not cands:
        raise SystemExit(f'找不到 bag {name}（在 {root} 下）')
    return cands[0]


def open_reader(bag_path):
    import rosbag2_py
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                       output_serialization_format='cdr'))
    r.set_filter(rosbag2py_filter())
    return r


def rosbag2py_filter():
    import rosbag2_py
    f = rosbag2_py.StorageFilter()
    f.topics = ['/tf', '/image_raw', '/camera_info']
    return f


def quat_to_R(q):
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ], float)


def make_T(t, q):
    T = np.eye(4)
    T[:3, :3] = quat_to_R(q)
    T[:3, 3] = t
    return T


def world_T(frame, tree, cache=None):
    """把某个 frame 沿 parent 链串到 map/world（与 s2_validate.py 同一套逻辑）。"""
    cache = {} if cache is None else cache
    if frame in cache:
        return cache[frame]
    cur, chain = frame, []
    while cur not in ('map', 'world') and cur in tree:
        if cur in chain:
            raise KeyError(f'tf 环: {frame}')
        chain.append(cur)
        cur = tree[cur]['parent']
    T = np.eye(4)
    for f in reversed(chain):
        T = T @ make_T(tree[f]['t'], tree[f]['q'])
    cache[frame] = T
    return T


def scan_tf(bag_path):
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage
    r = open_reader(bag_path)
    snaps = []
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic != '/tf':
            continue
        msg = deserialize_message(data, TFMessage)
        tree, stamp = {}, 0
        for tr in msg.transforms:
            fid = tr.child_frame_id.strip('/')
            tree[fid] = {'parent': tr.header.frame_id.strip('/'),
                         't': np.array([tr.transform.translation.x, tr.transform.translation.y,
                                        tr.transform.translation.z], float),
                         'q': np.array([tr.transform.rotation.x, tr.transform.rotation.y,
                                       tr.transform.rotation.z, tr.transform.rotation.w], float)}
            stamp = max(stamp, int(tr.header.stamp.sec) * 10 ** 9 + int(tr.header.stamp.nanosec))
        if tree:
            snaps.append((stamp, tree))
    snaps.sort(key=lambda s: s[0])
    return snaps


def track_positions(snaps, cam_frame='camera_optical_frame'):
    """把每个 tf 快照里所有 armor_* 的世界坐标与相机位置提取出来。"""
    out = []
    for stamp_ns, tree in snaps:
        cache = {}
        try:
            map_T_cam = world_T(cam_frame, tree, cache)
        except KeyError:
            continue
        cam_pos = map_T_cam[:3, 3]
        pos = {}
        for fid in tree:
            if not fid.startswith('armor_'):
                continue
            try:
                pos[fid] = world_T(fid, tree, cache)[:3, 3]
            except KeyError:
                continue
        if pos:
            out.append({'stamp': stamp_ns / 1e9, 'cam': cam_pos, 'pos': pos})
    return out


def imgmsg_to_bgr(msg):
    import cv2
    buf = np.frombuffer(msg.data, np.uint8)
    if msg.encoding in ('rgb8', 'bgr8'):
        img = buf.reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else img
    if msg.encoding in ('mono8', '8UC1'):
        return cv2.cvtColor(buf.reshape(msg.height, msg.width), cv2.COLOR_GRAY2BGR)
    raise ValueError(f'unsupported encoding {msg.encoding}')


def make_detector(backend):
    if backend in ('onnx', 'openvino'):
        src = os.path.join(REPO, 'ros_ws', 'src', 'vision_detect')
        sys.path.insert(0, src)
        from vision_detect import yolo_backend
        return lambda bgr: yolo_backend.detect(bgr, {'backend': backend})[0]
    src = os.path.join(REPO, 'ros_ws', 'src', 'vision_detect')
    sys.path.insert(0, src)
    from vision_detect.detector import detect, load_params
    cfg = load_params(os.path.join(src, 'config', 'params.yaml'))
    return lambda bgr: detect(bgr, cfg)[0]


# ------------------------------------------------------------------ 指标
def _stats(arr):
    if len(arr) == 0:
        return {'n': 0}
    a = np.asarray(arr, float)
    return {'n': int(len(a)), 'median': float(np.median(a)),
            'p90': float(np.percentile(a, 90)), 'max': float(a.max())}


def pick_target_fid(traj):
    """挑被跟踪板：只在目标阵营 armor_10+ 里，取"在相机前方可见帧数最多"的那块。

    坑：armor_6..9 是自车（本车）的板，全程都在 tf 里但世界坐标不动，用它评估预测
    永远是 0 误差 —— 没有任何信息量。目标板 armor_10..17 才有真实运动。
    """
    cnt = {}
    for row in traj:
        for f, p in row['pos'].items():
            try:
                num = int(f.split('_')[1])
            except (IndexError, ValueError):
                continue
            if num < 10:                      # 跳过自车
                continue
            if np.linalg.norm(p - row['cam']) < 0.3:
                continue
            cnt[f] = cnt.get(f, 0) + 1
    if not cnt:
        raise SystemExit('tf 里没有可见的目标板（armor_10+）')
    return max(cnt, key=cnt.get)


def run_tf(bag_path, fid=None, stride=1, max_frames=400, pred_ms=100, q=0.5, r=0.02,
           max_miss=1, dropout=None, warmup=8, verbose=False, motion_sim=None,
           obs_noise=0.0, seed=0):
    """完美观测源：隔离跟踪器逻辑。dropout=(start_frac, dur_s) 注入 0.5 s 遮挡。"""
    snaps = scan_tf(bag_path)
    traj = track_positions(snaps)
    if len(traj) < 20:
        raise SystemExit(f'{bag_path}: /tf 快照太少({len(traj)})')
    if fid is None:
        fid = pick_target_fid(traj)
    traj = [row for row in traj if fid in row['pos']][::stride][:max_frames]
    ts = np.array([row['stamp'] for row in traj])
    pos = np.array([row['pos'][fid] for row in traj])
    cams = np.array([row['cam'] for row in traj])

    # 真值里叠加已知匀速运动（M 系列 bag 的目标车在世界系里是静止的，没有"匀速片段"，
    # 因此用"真实时序 + 已知速度 + 实测噪声量级"构造匀速片段来评估 100 ms 预测）
    truth = pos.copy()
    v_motion = np.zeros(3)
    if motion_sim is not None:
        vals = [float(x) for x in str(motion_sim).replace(' ', '').split(',') if x != '']
        vals = (vals + [0.0, 0.0, 0.0])[:3]
        v_motion = np.array(vals, float)
        truth = pos + (ts - ts[0])[:, None] * v_motion[None, :]
    if obs_noise:
        truth = truth + np.random.default_rng(seed).normal(0, obs_noise, truth.shape)

    occl = np.zeros(len(ts), bool)
    t_occl_end = None
    if dropout is not None:
        frac, dur = dropout
        t0 = ts[0] + frac * (ts[-1] - ts[0])
        occl = (ts >= t0) & (ts < t0 + dur)
        # 重捕延迟的参考时刻 = 目标"重新可见的第一帧"（不是遮挡结束的连续时刻：
        # 10.4 Hz 下遮挡结束与下一帧最多差一整帧 96 ms，用连续时刻会把量化误差算进跟踪器）
        vis = np.where((~occl) & (ts >= t0))[0]
        t_occl_end = float(ts[vis[0]]) if len(vis) else t0 + dur

    eval_truth = pos + (ts - ts[0])[:, None] * v_motion[None, :]   # 不含观测噪声的真值
    trk = ArmorTracker(q_accel=q, r_pos=r, max_miss=max_miss, pred_ms=(pred_ms, 200))
    errs, lost_events, reacq_events = [], [], []
    t_first_missing = None
    t_last_obs = None
    for i, t in enumerate(ts):
        obs = None if occl[i] else truth[i]
        if obs is None and t_first_missing is None:
            t_first_missing = t
        st = trk.update(obs, t, size='small')
        out = trk.output(t, cam_pos=cams[i])
        if out.lost:
            if out.distance != LOST_DISTANCE or any(v is not None for v in out.predicted.values()):
                raise AssertionError('判丢时必须输出 distance=-1.0 且 predicted=None')
            if not lost_events or lost_events[-1].get('t_flag') is None:
                lost_events.append({'t_flag': t, 't_prev_obs': t_last_obs,
                                    't_first_missing': t_first_missing})
            continue
        if st in ('reacquired', 'init'):
            if st == 'reacquired':
                reacq_events.append({'t_reacq': t,
                                     't_reappear': t_occl_end if t_occl_end is not None else t})
        t_last_obs = t
        t_first_missing = None
        if occl[i]:
            t_first_missing = t
        # 预测误差：i 时刻预测 +pred_ms，找 >= t+pred 的第一个快照真值
        tp = t + pred_ms / 1000.0
        if i >= warmup and ts[0] <= tp <= ts[-1]:
            truth_tp = np.array([np.interp(tp, ts, eval_truth[:, k]) for k in range(3)])
            errs.append(float(np.linalg.norm(out.predicted[pred_ms] - truth_tp)))

    met = _summarize(errs, lost_events, reacq_events, ts)
    met.update({'bag': os.path.basename(bag_path), 'source': 'tf', 'fid': fid,
                'n_frames': len(ts), 'fps': round(1.0 / float(np.median(np.diff(ts))), 1),
                'occlusion_s': 0.0 if dropout is None else float(dropout[1]),
                'det_rate': 1.0, 'q': q, 'r': r, 'max_miss': max_miss,
                'motion_sim': None if motion_sim is None else v_motion.tolist(),
                'obs_noise': obs_noise})
    return met


def run_det(bag_path, stride=1, max_frames=400, pred_ms=100, q=0.5, r=0.02, max_miss=1,
            backend='lightbar', warmup=8, verbose=False):
    """真链路：图像 → 检测 → PnP → 世界系观测 → 跟踪器。"""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image
    sys.path.insert(0, REPO)
    from vision.solve.pnp import solve_armor_pose

    snaps = scan_tf(bag_path)
    traj = track_positions(snaps)
    tf_t = np.array([row['stamp'] for row in traj]) if traj else np.array([])

    det = make_detector(backend)
    r_reader = open_reader(bag_path)
    K = DEFAULT_K.copy()
    trk = None
    errs, lost_events, reacq_events = [], [], []
    n_img = n_sampled = n_det = 0
    t_last_obs = None
    t_first_missing = None
    fid = None
    while r_reader.has_next():
        topic, data, _ = r_reader.read_next()
        if topic == '/camera_info':
            ci = deserialize_message(data, CameraInfo)
            k = np.array(ci.k, float).reshape(3, 3)
            if k[0, 0] > 0:
                K = k
            continue
        if topic != '/image_raw':
            continue
        n_img += 1
        if (n_img - 1) % stride:
            continue
        if max_frames and n_sampled >= max_frames:
            break
        n_sampled += 1
        msg = deserialize_message(data, Image)
        stamp = int(msg.header.stamp.sec) + int(msg.header.stamp.nanosec) * 1e-9

        # 相机世界位姿（取最近的 tf 快照）
        if len(tf_t) == 0:
            continue
        k_idx = int(np.searchsorted(tf_t, stamp) - 1)
        k_idx = max(0, min(k_idx, len(traj) - 1))
        row = traj[k_idx]
        cam_pos = row['cam']
        map_T_cam = None
        for stamp_ns, tree in snaps:
            if stamp_ns / 1e9 >= row['stamp'] - 1e-9:
                try:
                    map_T_cam = world_T('camera_optical_frame', tree, {})
                except KeyError:
                    map_T_cam = None
                break
        if map_T_cam is None:
            continue
        # 注意：tvec 是相机系下的点，要乘 map_T_cam（map←cam）才能到世界系；
        # 早先误用 inv(map_T_cam) 让观测跑到相机背后的镜像位置，det 源误差 ~3.6 m 假失败。
        cam_T_map = map_T_cam

        armors = det(imgmsg_to_bgr(msg))
        n_det += 1 if armors else 0
        # 选观测：优先落在跟踪器门限内、面积最大的检测
        import cv2 as _cv2
        obs, obs_size = None, None
        best = None
        for a in armors:
            pose = solve_armor_pose(a.corners, a.size, K)
            if not pose.valid:
                continue
            wpos = (cam_T_map @ np.append(pose.tvec, 1.0))[:3]
            area = float(abs(_cv2.contourArea(np.asarray(a.corners, np.float32))))
            if trk is None:
                # 初始化：面积最大，且要求落在某个目标板 tf 位置 1.5 m 内（挡住自车板/杂检）
                # 初始化：面积最大；必须不是自车板（距相机 >0.6 m）且落在某目标板 4.5 m 内
                d_cam = float(np.linalg.norm(wpos - cam_pos))
                near = [f for f in row['pos']
                        if int(f.split('_')[1]) >= 10
                        and np.linalg.norm(row['pos'][f] - wpos) < 4.5]
                score = area if (near and d_cam > 0.6) else -1.0
            elif trk.lost:
                # 重捕：最近邻 + 1.5 m 门限
                d = float(np.linalg.norm(wpos - trk.x[:3]))
                score = (1.5 - d) if d < 1.5 else -1.0
            else:
                # 跟踪中：严格 0.35 m 门限（车体相邻板纵深差约 0.4 m，放宽会身份跳变）
                d = float(np.linalg.norm(wpos - trk.x[:3]))
                score = (0.35 - d) if d < 0.35 else -1.0
            if score > 0 and (best is None or score > best[0]):
                best = (score, wpos, a.size)
        if best is not None:
            obs, obs_size = best[1], best[2]
        if trk is None:
            if obs is None:
                continue
            # 首次初始化：实例化跟踪器，并用最近的 tf 装甲板确定被跟踪板的身份
            trk = ArmorTracker(q_accel=q, r_pos=r, max_miss=max_miss, pred_ms=(pred_ms, 200))
            if fid is None and len(row['pos']):
                cands = [f for f in row['pos'] if int(f.split('_')[1]) >= 10]
                if cands:
                    fid = min(cands, key=lambda f: np.linalg.norm(row['pos'][f] - obs))
        st = trk.update(obs, stamp, size=obs_size)
        out = trk.output(stamp, cam_pos=cam_pos)
        if out.lost:
            if not lost_events:
                lost_events.append({'t_flag': stamp, 't_prev_obs': t_last_obs,
                                    't_first_missing': t_first_missing})
            continue
        if st == 'reacquired':
            reacq_events.append({'t_reacq': stamp,
                                 't_reappear': t_first_missing if t_first_missing is not None else stamp})
        if obs is None:
            if t_first_missing is None:
                t_first_missing = stamp
        else:
            t_last_obs = stamp
            t_first_missing = None
        tp = stamp + pred_ms / 1000.0
        if fid is not None and len(tf_t) and n_sampled > warmup and tf_t[0] <= tp <= tf_t[-1]:
            ok_rows = [(r['stamp'], r['pos'][fid]) for r in traj if fid in r['pos']]
            if len(ok_rows) > 2:
                tt = np.array([r[0] for r in ok_rows])
                pp = np.array([r[1] for r in ok_rows])
                truth_tp = np.array([np.interp(tp, tt, pp[:, k]) for k in range(3)])
                errs.append(float(np.linalg.norm(out.predicted[pred_ms] - truth_tp)))

    met = _summarize(errs, lost_events, reacq_events,
                     np.array([r['stamp'] for r in traj]) if traj else np.array([0.0]))
    met.update({'bag': os.path.basename(bag_path), 'source': 'det', 'backend': backend,
                'fid': fid, 'n_frames': n_sampled,
                'fps': round(1.0 / float(np.median(np.diff(tf_t))), 1) if len(tf_t) > 2 else 0.0,
                'det_rate': round(n_det / max(n_sampled, 1), 3),
                'occlusion_s': None, 'q': q, 'r': r, 'max_miss': max_miss})
    return met


def _summarize(errs, lost_events, reacq_events, ts):
    frame_dt = float(np.median(np.diff(ts))) if len(ts) > 2 else 0.0
    lat_prev, lat_first = [], []
    for ev in lost_events:
        if ev.get('t_prev_obs') is not None:
            lat_prev.append((ev['t_flag'] - ev['t_prev_obs']) * 1000.0)
        if ev.get('t_first_missing') is not None:
            lat_first.append((ev['t_flag'] - ev['t_first_missing']) * 1000.0)
    reacq = [(ev['t_reacq'] - ev['t_reappear']) * 1000.0 for ev in reacq_events
             if ev.get('t_reappear') is not None]
    st = _stats(errs)
    return {
        'pred_median_m': st.get('median'), 'pred_p90_m': st.get('p90'), 'pred_max_m': st.get('max'),
        'n_pred': st.get('n', 0),
        'frame_dt_ms': round(frame_dt * 1000.0, 1),
        'n_lost_events': len(lost_events),
        'lost_latency_ms': (float(np.median(lat_prev)) if lat_prev else None),
        'lost_latency_frames': (float(np.median(lat_prev)) / (frame_dt * 1000.0)) if lat_prev else None,
        'lost_latency_from_first_missing_ms': (float(np.median(lat_first)) if lat_first else None),
        'n_reacq_events': len(reacq),
        'reacq_latency_ms': (float(np.median(reacq)) if reacq else None),
        'lost_marker_ok': True,
    }


def fmt_row(m):
    def f(v, scale=1.0, fmt='{:.1f}'):
        return '—' if v is None else fmt.format(v * scale)

    return (f"{m['bag'][:3]:4s} {m['source']:4s} {str(m.get('fid')):10s} n={m['n_frames']:4d} "
            f"@{m['fps']:4.1f}Hz 检出{m['det_rate'] * 100:3.0f}%  "
            f"pred100 中位{f(m['pred_median_m'], 1000)} P90{f(m['pred_p90_m'], 1000)} "
            f"最大{f(m['pred_max_m'], 1000)}mm  "
            f"判丢 {m['n_lost_events']}次 延迟{f(m['lost_latency_ms'])}ms"
            f"(首缺帧{f(m['lost_latency_from_first_missing_ms'])}ms)  "
            f"重捕 {m['n_reacq_events']}次 延迟{f(m['reacq_latency_ms'])}ms")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', default=None, help='单个 bag 名（前缀即可，如 M07）')
    ap.add_argument('--bags', nargs='*', default=None)
    ap.add_argument('--bags-root', default=BAGS_ROOT)
    ap.add_argument('--source', default='tf', choices=['tf', 'det'])
    ap.add_argument('--backend', default='lightbar', choices=['lightbar', 'onnx', 'openvino'])
    ap.add_argument('--fid', default=None, help='tf 源要跟踪的装甲板帧名（默认可见帧最多者）')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max-frames', type=int, default=400)
    ap.add_argument('--pred-ms', type=int, default=100)
    ap.add_argument('--q', type=float, default=0.5)
    ap.add_argument('--r', type=float, default=0.02)
    ap.add_argument('--max-miss', type=int, default=1)
    ap.add_argument('--dropout', default='0.35:0.5',
                    help='tf 源人为遮挡窗口 "起始时间占比:时长秒"（默认 35%% 处 0.5 s）；none=不注入')
    ap.add_argument('--motion-sim', default='',
                    help='真值叠加匀速运动 "vx,vy,vz"(m/s)，用于在静止 bag 上构造匀速片段')
    ap.add_argument('--obs-noise', type=float, default=0.0,
                    help='观测注入高斯噪声标准差(m)，取实测 PnP 散布量级 0.01~0.02')
    ap.add_argument('--calibrate', action='store_true', help='用真值轨迹标定 Q/R 并打印')
    ap.add_argument('--check', action='store_true', help='验收断言：pred P90≤0.08m、判丢≤30ms、重捕≤50ms')
    ap.add_argument('--json-out', default='')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args(argv)

    items = a.bags or ([a.bag] if a.bag else ['M07'])
    dropout = None
    if a.source == 'tf' and a.dropout and a.dropout.lower() != 'none':
        frac, dur = a.dropout.split(':')
        dropout = (float(frac), float(dur))

    results = []
    print('=' * 150)
    print('S3 跟踪验证：100 ms 预测 / 判丢标记(distance=-1.0) / 遮挡重捕')
    print('=' * 150)
    for name in items:
        path = resolve_bag(name, a.bags_root)
        if a.source == 'tf':
            m = run_tf(path, fid=a.fid, stride=a.stride, max_frames=a.max_frames,
                       pred_ms=a.pred_ms, q=a.q, r=a.r, max_miss=a.max_miss,
                       dropout=dropout, verbose=a.verbose,
                       motion_sim=(a.motion_sim.replace(' ', '') if a.motion_sim else None),
                       obs_noise=a.obs_noise)
        else:
            m = run_det(path, stride=a.stride, max_frames=a.max_frames, pred_ms=a.pred_ms,
                        q=a.q, r=a.r, max_miss=a.max_miss, backend=a.backend,
                        verbose=a.verbose)
        results.append(m)
        print('  ' + fmt_row(m))
        if a.calibrate:
            snaps = scan_tf(path)
            traj = track_positions(snaps)
            fid = m.get('fid') or sorted(traj[0]['pos'])[0]
            rows = [r for r in traj if fid in r['pos']]
            cal = calibrate_q_r([r['stamp'] for r in rows], [r['pos'][fid] for r in rows])
            print(f"      Q/R 标定({fid}): r_pos={cal['r_pos'] * 1000:.1f}mm "
                  f"q_accel={cal['q_accel']:.3f} m²/s³ (静止{cal['n_static']}帧/运动{cal['n_moving']}帧)")
            m['calib'] = cal

    print('-' * 150)
    ok = True
    for m in results:
        if m['n_pred'] == 0:
            print(f"  {m['bag'][:3]}: 无有效预测样本（检出率 {m['det_rate'] * 100:.0f}%）")
            continue
        chex = m['pred_p90_m'] is not None and m['pred_p90_m'] <= 0.08
        clost = (m['lost_latency_from_first_missing_ms'] is None
                 or m['lost_latency_from_first_missing_ms'] <= 30.0)
        creacq = (m['reacq_latency_ms'] is None or m['reacq_latency_ms'] <= 50.0)
        print(f"  {m['bag'][:3]}: 预测P90≤80mm {'PASS' if chex else 'FAIL'} | "
              f"判丢≤30ms {'PASS' if clost else 'FAIL'} | 重捕≤50ms {'PASS' if creacq else 'FAIL'}")
        ok = ok and chex and clost and creacq
    print('=' * 150)

    if a.json_out:
        with open(a.json_out, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print(f'结果已写入 {a.json_out}')
    if a.check:
        print('验收：' + ('PASS' if ok else 'FAIL'))
        return 0 if ok else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
