#!/usr/bin/env python3
"""S2 PnP 解算：装甲板 4 角点像素坐标 + 相机内参 → 3D 位姿（dist / yaw / pitch）。

本模块是 S2 的测距/测角骨架。输入是检测器（YOLO 关键点 / S1 输出契约）给到的 4 个
角点像素坐标（**顺序可任意**，内部会按几何规则重排对齐），输出装甲板相对相机光心
(camera_optical_frame) 的距离与方位角/俯仰角。

关键设计结论（由 S1 真值校验 + 本模块自测验证，见文件尾 self_test）：

1. **必须用 `cv2.SOLVEPNP_IPPE`，不能用 `SOLVEPNP_IPPE_SQUARE`**。
   装甲板是 135×125（或 230×127）的**矩形**，不是正方形。IPPE_SQUARE 按正方形假设
   解算，对矩形会得到完全错误的结果（自测里 IPPE_SQUARE 把 3 m 的板解成 0.05 m）。
   IPPE 才是矩形板的正确选择，与 vision/S1-真值校验.md、vision/tools/pnp_check.py
   的做法一致。

2. **IPPE 会给两个解，但两者 tvec 几乎相同**（歧义只在绕板法线的 roll，不在平移）。
   dist / yaw / pitch 全部由 tvec 导出，因此对选哪个解都不敏感。这里取「重投影误差
   更小且板在相机前方 (tz>0)」的那个解，保证稳定。

3. **角点顺序不变量**：只要角点构成凸四边形并按「绕质心角排序 + 固定起点」重排，
   就能把 identity / 180°旋转 / 镜像 / 逆序 这四类「好顺序」统一成同一种；唯一要
   避免的是 90° 旋转（会把宽/高轴互换）和任意打乱。`canonicalize_corners` 保证这一
   点。YOLO 的 flip_idx=[1,0,3,2]（水平镜像，交换每条宽边两端）天然属于「好顺序」，
   重排后自动对齐，无需特判。

4. **角度约定**（相对 camera_optical_frame，x 右 / y 下 / z 前）：
       dist  = ||tvec||                                    （板中心到光心的距离，米）
       yaw   = atan2(tx, tz)                               （板在右方为正）
       pitch = atan2(-ty, tz)                              （板在上方为正）
   两者都只依赖 tvec 方向，天然无 180° 翻转问题（板法线朝向的歧义影响的是 roll，
   不是 yaw/pitch）。

用法：
    from vision.solve.pnp import solve_armor_pose
    pose = solve_armor_pose(corners_4x2, 'small', K)
    print(pose.dist, pose.yaw, pose.pitch)

自测：
    python3 vision/solve/pnp.py

ROS 对接（vision_detect / detect_node.py 的 on_image 里）：
    输入就是 ArmorObs.corners（4×2 像素，或扁平 float32[8]），size 直接用 a.size；
    内参 K 取自 CAM_K（brief 固定内参）或订阅 /camera_info。在构造 obs 之后加一行：

        pose = solve_armor_pose(a.corners, a.size, K)     # a: ArmorObs dataclass
        obs.dist, obs.yaw, obs.pitch = pose.dist, pose.yaw, pose.pitch

    输出字段需要先在 ros_ws/src/vision_interfaces/msg/ArmorObs.msg 里补
    `float32 dist` / `float32 yaw` / `float32 pitch`（当前 msg 只有 corners/label/
    color/size/score），并在 detector.py 的 ArmorObs dataclass 里加同名字段。
    yaw/pitch 是弧度，下游云台若要角度需自行 deg 换算。
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np

# 装甲板物理尺寸（米），(宽, 高)。宽 = 135/230 mm 是「宽边」，高 = 125/127 mm。
# 与 vision/tools/pnp_check.py 的 SMALL_ARMOR_M / BIG_ARMOR_M 一致。
SMALL_ARMOR_WH = (0.135, 0.125)
LARGE_ARMOR_WH = (0.230, 0.127)

# 相机内参（1440×1080，无畸变），来自 brief 的 S2 已知参数。
CAM_K = np.array(
    [[1303.675, 0.0, 720.0],
     [0.0, 1303.675, 540.0],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


@dataclasses.dataclass
class ArmorPose:
    """单块装甲板的 PnP 解算结果。

    dist  (米)   板中心到相机光心的距离
    yaw   (弧度) 方位角 atan2(tx,tz)，板在相机右方为正
    pitch (弧度) 俯仰角 atan2(-ty,tz)，板在相机上方为正
    tvec  (3,)   相机系下板中心平移（x 右 / y 下 / z 前）
    rvec  (3,)   选定的解（Rodrigues 旋转向量，仅供后续需要朝向时用）
    reproj_err    选定解的平均重投影误差（像素）
    valid         False 表示解算失败（角点退化等）
    """
    dist: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    tvec: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(3))
    rvec: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(3))
    reproj_err: float = float('inf')
    valid: bool = False


def armor_size(size):
    """把尺寸参数归一成 (w, h)。size 可为 'small'/'large'/'s'/'l' 或 (w,h) 元组。"""
    if isinstance(size, (tuple, list)):
        w, h = float(size[0]), float(size[1])
        if w <= 0 or h <= 0:
            raise ValueError(f'invalid armor size {size!r}')
        return w, h
    key = str(size).strip().lower()
    if key in ('small', 's'):
        return SMALL_ARMOR_WH
    if key in ('large', 'big', 'l', 'b'):
        return LARGE_ARMOR_WH
    raise ValueError(f'unknown armor size {size!r}')


def armor_model_points(w, h):
    """装甲板 4 角点 3D 坐标（板面 z=0），顺序固定为 [左上, 右上, 右下, 左下]。

    模型坐标系约定：x = 宽边方向（向右），y = 高边方向（**向下**，与图像 y 轴同向，
    便于和 canonicalize_corners 的角排序一致），z = 右手系补全（指向远离相机 / 板背）。
    宽边（135/230 mm）沿 x 轴，高边（125/127 mm）沿 y 轴。
    """
    w2, h2 = w / 2.0, h / 2.0
    return np.array([
        [-w2, -h2, 0.0],   # 左上 (top-left)
        [+w2, -h2, 0.0],   # 右上 (top-right)
        [+w2, +h2, 0.0],   # 右下 (bottom-right)
        [-w2, +h2, 0.0],   # 左下 (bottom-left)
    ], dtype=np.float64)


def canonicalize_corners(pts):
    """把任意顺序的 4 个角点重排成固定顺序 [左上, 右上, 右下, 左下]。

    算法：绕质心按 atan2(y-cy, x-cx) 升序排（凸四边形的循环序），该顺序在
    x 右 / y 下 的坐标系里恰好就是 [tl, tr, br, bl]，与 armor_model_points 一一对应。
    这样 identity / 180°旋转 / 镜像 / 逆序 都能落到同一顺序，90° 旋转和打乱则不会
    （90° 旋转只在板发生接近 90° 的 roll 时才可能，S2 近正面工况不会出现）。

    pts: (4, 2) 像素坐标，任意顺序。返回 (4, 2) float64，重排后的顺序。
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(f'corners must be (4,2), got {pts.shape}')
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(ang)
    return pts[order]


def _project(model_pts, rvec, tvec, K):
    proj, _ = cv2.projectPoints(model_pts, rvec, tvec, K, None)
    return proj.reshape(-1, 2)


def solve_armor_pose(corners, size, K=None):
    """由 4 角点像素 + 尺寸 + 内参解算位姿。

    corners: (4,2) 或 (8,) 像素坐标，顺序任意。
    size:    'small' | 'large' | 's' | 'l'，或 (w, h) 米。
    K:       3×3 内参矩阵；缺省用 CAM_K（brief 的 1440×1080 无畸变内参）。

    返回 ArmorPose。
    """
    if K is None:
        K = CAM_K
    K = np.asarray(K, dtype=np.float64)

    pts = np.asarray(corners, dtype=np.float64)
    if pts.size == 8 and pts.ndim == 1:
        pts = pts.reshape(4, 2)
    if pts.shape != (4, 2):
        raise ValueError(f'corners must be (4,2) or (8,), got {pts.shape}')

    w, h = armor_size(size)
    model = armor_model_points(w, h)
    img_pts = canonicalize_corners(pts)

    # 退化检查：面积过小的四边形无法解算
    area = cv2.contourArea(img_pts.astype(np.float32))
    if not np.isfinite(area) or area < 1.0:
        return ArmorPose()

    # SOLVEPNP_IPPE 针对平面矩形返回两个解（歧义在绕板法线的 roll）。两个解的 tvec
    # 几乎相同，故 dist/yaw/pitch 不受影响；这里选「重投影误差小且 tz>0」的那个。
    # 返回四元组 (retval, rvecs, tvecs, reprojectionError)。
    retval, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
        model, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE,
    )
    reproj = np.asarray(reproj, dtype=np.float64).ravel()

    best = None
    for i, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
        rvec = np.asarray(rvec, dtype=np.float64).ravel()
        tvec = np.asarray(tvec, dtype=np.float64).ravel()
        if i >= retval or tvec[2] <= 0.0:
            continue
        err = float(reproj[i]) if i < len(reproj) else float('inf')
        if best is None or err < best[0]:
            best = (err, rvec, tvec)

    if best is None:
        return ArmorPose()

    err, rvec, tvec = best
    dist = float(np.linalg.norm(tvec))
    yaw = float(np.arctan2(tvec[0], tvec[2]))
    pitch = float(np.arctan2(-tvec[1], tvec[2]))
    return ArmorPose(dist=dist, yaw=yaw, pitch=pitch,
                     tvec=tvec, rvec=rvec, reproj_err=err, valid=True)


def from_armor_obs(corners, size, K=None, dist=None, angle=None):
    """对接 ROS ArmorObs 的便捷入口：corners 支持 (4,2)/(8,)/嵌套 list。

    dist / angle 参数仅为接口占位，实际值由本模块解算覆盖。返回 ArmorPose。
    """
    return solve_armor_pose(corners, size, K)


# --------------------------------------------------------------------------- #
# 自测
# --------------------------------------------------------------------------- #

def _rodrigues(axis, deg):
    a = np.asarray(axis, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12) * np.deg2rad(deg)
    return cv2.Rodrigues(a)[0]


def _project_model(model, R, t, K):
    X = (R @ model.T).T + t
    u = (K @ X.T).T
    u = u[:, :2] / u[:, 2:3]
    return u


def self_test(seed=0, n_pose=2000, noise_px=(0.0, 0.5, 1.0, 2.0)):
    """自测：已知 3D 角点投影到 2D（可加噪声）再反解，统计 dist/yaw/pitch 误差。"""
    rng = np.random.default_rng(seed)
    K = CAM_K
    print('=' * 72)
    print('S2 PnP 自测：投影 → 反解，校验 dist / yaw / pitch 误差')
    print(f'  K(fx,cx,cy)=({K[0,0]},{K[0,2]},{K[1,2]})  无畸变')
    print('=' * 72)

    # --- 0. 约定方向手验 ----------------------------------------------------
    print('\n[0] 约定方向手验（无噪声、无朝向，板正面朝向相机 R=I）：')
    cases = [
        ('正前方 3m',  np.array([0.0, 0.0, 3.0])),
        ('右方 20°',   np.array([np.sin(np.deg2rad(20)) * 3, 0.0, np.cos(np.deg2rad(20)) * 3])),
        ('上方 20°',   np.array([0.0, -np.sin(np.deg2rad(20)) * 3, np.cos(np.deg2rad(20)) * 3])),
        ('左下方 15°/10°', np.array([-np.sin(np.deg2rad(15)) * 3,
                                     +np.sin(np.deg2rad(10)) * 3,
                                     np.cos(np.deg2rad(15)) * np.cos(np.deg2rad(10)) * 3])),
    ]
    for name, t in cases:
        p = solve_armor_pose(
            _project_model(armor_model_points(*SMALL_ARMOR_WH), np.eye(3), t, K),
            'small', K)
        print(f'  {name:16s} dist={p.dist:6.3f}m  yaw={np.rad2deg(p.yaw):+7.2f}°  '
              f'pitch={np.rad2deg(p.pitch):+7.2f}°')

    # --- 1. IPPE vs IPPE_SQUARE 对比 ----------------------------------------
    print('\n[1] IPPE(矩形) vs IPPE_SQUARE(正方形假设) 对比：')
    t = np.array([0.3, -0.1, 3.0])
    model = armor_model_points(*SMALL_ARMOR_WH)
    img = _project_model(model, np.eye(3), t, K)
    ok_sq, _, tvec_sq = cv2.solvePnP(model, img, K, None,
                                     flags=cv2.SOLVEPNP_IPPE_SQUARE)
    print(f'  GT dist={np.linalg.norm(t):.4f}m  '
          f'IPPE_SQUARE -> dist={np.linalg.norm(tvec_sq):.4f}m '
          f'({"ok" if ok_sq else "FAIL"})  <-- 正方形假设对矩形是错的')
    p = solve_armor_pose(img, 'small', K)
    print(f'  solve_armor_pose(IPPE) -> dist={p.dist:.4f}m  '
          f'rel err={abs(p.dist-np.linalg.norm(t))/np.linalg.norm(t)*100:.3f}%')

    # --- 2. 蒙特卡洛：噪声下的 dist/yaw/pitch 误差 ---------------------------
    sizes = {'small': SMALL_ARMOR_WH, 'large': LARGE_ARMOR_WH}
    print('\n[2] 蒙特卡洛（随机 dist∈[1,8]m, yaw/pitch∈[-25°,25°], roll∈[-12°,12°]）：')
    for size_name, (w, h) in sizes.items():
        model = armor_model_points(w, h)
        for sigma in noise_px:
            errs = {'dist': [], 'yaw': [], 'pitch': []}
            for _ in range(n_pose):
                dist = float(rng.uniform(1.0, 8.0))
                yaw = float(rng.uniform(-25, 25))
                pitch = float(rng.uniform(-25, 25))
                # 板中心方向：tx/tz=tan(yaw)，-ty/tz=tan(pitch)，与角度约定精确一致
                d = np.array([np.tan(np.deg2rad(yaw)),
                              -np.tan(np.deg2rad(pitch)), 1.0])
                tvec = dist * d / np.linalg.norm(d)
                # 板朝向：接近正对相机 + 小随机 roll
                R = _rodrigues([0, 0, 1], rng.uniform(-12, 12))
                img = _project_model(model, R, tvec, K)
                img = img + rng.normal(0.0, sigma, size=img.shape)
                p = solve_armor_pose(img, size_name, K)
                if not p.valid:
                    continue
                errs['dist'].append(abs(p.dist - dist) / dist * 100)
                errs['yaw'].append(abs(np.rad2deg(p.yaw) - yaw))
                errs['pitch'].append(abs(np.rad2deg(p.pitch) - pitch))
            d = np.array(errs['dist']); ya = np.array(errs['yaw']); pi = np.array(errs['pitch'])
            print(f'  [{size_name:5s}] noise={sigma:3.1f}px  n={len(d):4d}  '
                  f'dist 中位 {np.median(d):5.2f}% / P90 {np.percentile(d,90):5.2f}% / '
                  f'最大 {d.max():5.2f}%   '
                  f'yaw 中位 {np.median(ya):.3f}° / 最大 {ya.max():.3f}°   '
                  f'pitch 中位 {np.median(pi):.3f}° / 最大 {pi.max():.3f}°')

    # --- 3. 角点顺序鲁棒性 ---------------------------------------------------
    print('\n[3] 角点顺序鲁棒性（同一真值，输入顺序被打乱，结果应一致）：')
    t = np.array([-0.5, 0.2, 2.8])
    model = armor_model_points(*SMALL_ARMOR_WH)
    img_gt = _project_model(model, np.eye(3), t, K)
    perms = {
        'identity': [0, 1, 2, 3],
        'cyclic+1 (90°旋转)': [1, 2, 3, 0],
        'cyclic+2 (180°)': [2, 3, 0, 1],
        'flip [1,0,3,2]': [1, 0, 3, 2],
        'reverse': [3, 2, 1, 0],
        'shuffle': [2, 0, 3, 1],
    }
    gt_dist = np.linalg.norm(t)
    for name, perm in perms.items():
        p = solve_armor_pose(img_gt[perm], 'small', K)
        ok = p.valid and abs(p.dist - gt_dist) / gt_dist < 0.01
        print(f'  {name:20s} dist={p.dist:6.3f}m  '
              f'{"OK" if ok else "WRONG(90°旋转/打乱)"}')

    # --- 4. 运动连续无 180° 翻转 --------------------------------------------
    print('\n[4] 运动连续（yaw 从 -20° 扫到 +20°，应单调、无 ±180° 跳变）：')
    yaws_in, yaws_out = [], []
    for yaw in np.linspace(-20, 20, 41):
        d = np.array([np.tan(np.deg2rad(yaw)), -np.tan(np.deg2rad(5)), 1.0])
        tvec = 3.0 * d / np.linalg.norm(d)
        img = _project_model(model, np.eye(3), tvec, K)
        p = solve_armor_pose(img, 'small', K)
        yaws_in.append(yaw); yaws_out.append(np.rad2deg(p.yaw))
    jumps = np.abs(np.diff(yaws_out))
    max_jump = float(jumps.max())
    err = np.abs(np.array(yaws_out) - np.array(yaws_in)).max()
    print(f'  yaw 输出范围 [{yaws_out[0]:+.2f}°, {yaws_out[-1]:+.2f}°]  '
          f'最大帧间跳变 {max_jump:.3f}°  (应 < 90°，即无翻转)   '
          f'最大真值误差 {err:.3f}°')
    print('=' * 72)


if __name__ == '__main__':
    self_test()
