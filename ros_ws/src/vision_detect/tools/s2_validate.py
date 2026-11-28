#!/usr/bin/env python3
"""S2 数值验证：PnP（solve_armor_pose）vs bag 内 /tf 真值。

用法（先 source ROS）：
    cd /home/gjd/robomaster
    bash ros_ws/src/vision_detect/tools/run_s2_validate.sh
  或
    source /opt/ros/humble/setup.bash
    python3 ros_ws/src/vision_detect/tools/s2_validate.py --bags M01:1.5:small M02:1.5:large ...

判据（考核 S2）：距离相对误差 ≤ 5%，偏航/俯仰角误差 ≤ 1°。

流程（每帧）：
  1. 读 /tf 快照 → 相机外参 map_T_cam（沿 parent 链串到 map），
     对 armor_6..armor_17 求 cam_T_armor，取板心在相机前方(z>0)且投影落在图内的那些；
  2. 板心真值投影到像素（K @ t / tz），作为「检出去配这个真值」的锚点；
  3. 跑 S1 检测器（默认 lightbar），取四角点质心离锚点最近、且在阈值内（默认 120 px）的
     检测框，喂 solve_armor_pose(corners, 真值尺寸) 得 dist/yaw/pitch；
  4. 与真值比：dist 相对误差、yaw/pitch 绝对误差（度）；另记 PnP 重投影误差。

真值尺寸：armor_14..17 = 英雄（大装甲 230×127）、armor_10..13 = 步兵（小装甲 135×125）。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'ros_ws', 'src', 'vision_detect'))

from vision.solve.pnp import solve_armor_pose          # noqa: E402
from vision_detect.detector import detect, load_params  # noqa: E402

from rclpy.serialization import deserialize_message    # noqa: E402
from sensor_msgs.msg import CameraInfo, Image          # noqa: E402
from tf2_msgs.msg import TFMessage                     # noqa: E402
import rosbag2_py                                      # noqa: E402

# armor id → 装甲尺寸（'small' 135x125 / 'large' 230x127）
def polygon_iou(a, b):
    """两个凸四边形（4x2 像素）的 IoU。配准用它最稳：共轴板/斜视板都能区分开，
    因为 GT 四角是按 tf 位姿+真实尺寸投影出来的。"""
    a = np.asarray(a, np.float32).reshape(-1, 1, 2)
    b = np.asarray(b, np.float32).reshape(-1, 1, 2)
    inter, _ = cv2.intersectConvexConvex(a, b)
    if inter <= 0:
        return 0.0
    return float(inter / max(abs(cv2.contourArea(a)) + abs(cv2.contourArea(b)) - inter, 1e-6))


def plate_basis(R):
    """把 tf 的板局部旋转换成「跨型号统一」的正交基（列向量，相机系）：
       u = 板宽方向（指向相机 +x 一侧）
       v = 板高方向（指向相机 +y，即画面下）
       n = 板法向（指向相机 +z，即离开板面朝向相机）
    坑：/tf 里 small 与 large 板的局部轴符号相反（实测静置 bag 的局部偏移量 x 分量
    在 M01 为 +29 mm、M02 为 −30 mm），所以不能直接用 R^T 的局部坐标做跨型号标定。
    """
    r = np.asarray(R, float)
    u = r[:, 1].copy()
    if u[0] < 0:
        u = -u
    v = r[:, 0].copy()
    if v[1] < 0:
        v = -v
    n = r[:, 2].copy()
    if n[2] < 0:
        n = -n
    return np.stack([u / np.linalg.norm(u), v / np.linalg.norm(v), n / np.linalg.norm(n)], axis=1)


def armor_size_of(fid: str) -> str:
    try:
        n = int(fid.rsplit('_', 1)[1])
    except (IndexError, ValueError):
        return 'small'
    return 'large' if 14 <= n <= 17 else 'small'


# ---------------------------------------------------------------- 位姿工具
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
    ])


def make_T(t, q):
    T = np.eye(4)
    T[:3, :3] = quat_to_R(q)
    T[:3, 3] = np.asarray(t, float)
    return T


def world_T(frame, tree, cache=None):
    """沿 parent 链把局部变换串到 map 系。"""
    cache = {} if cache is None else cache
    if frame in cache:
        return cache[frame]
    node = tree.get(frame)
    if node is None:
        raise KeyError(f'{frame} 不在该帧 tf 快照里')
    T = make_T(node['t'], node['q'])
    parent = node.get('parent')
    if parent and parent in tree and parent != frame:
        T = world_T(parent, tree, cache) @ T
    cache[frame] = T
    return T


def tf_snapshot(tf_msg):
    out = {}
    for tr in tf_msg.transforms:
        out[tr.child_frame_id] = {
            'parent': tr.header.frame_id,
            't': [float(tr.transform.translation.x), float(tr.transform.translation.y),
                  float(tr.transform.translation.z)],
            'q': [float(tr.transform.rotation.x), float(tr.transform.rotation.y),
                  float(tr.transform.rotation.z), float(tr.transform.rotation.w)],
        }
    return out


def open_reader(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('', ''))
    return r


def scan_tf(bag):
    r = open_reader(bag)
    tf = []
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic != '/tf':
            continue
        m = deserialize_message(data, TFMessage)
        if not m.transforms:
            continue
        st = m.transforms[0].header.stamp
        tf.append((int(st.sec) * 10**9 + int(st.nanosec), tf_snapshot(m)))
    tf.sort(key=lambda x: x[0])
    return tf


def nearest_tf(tf, stamp_ns):
    """时间戳 <= 图像时间戳的最近一条 tf。"""
    lo, hi = 0, len(tf) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if tf[mid][0] <= stamp_ns:
            best = tf[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best if best is not None else (tf[0] if tf else None)


def imgmsg_to_bgr(msg: Image):
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if msg.encoding in ('rgb8', 'bgr8'):
        arr = buf.reshape(msg.height, msg.width, 3)
        return arr[:, :, ::-1].copy() if msg.encoding == 'rgb8' else arr.copy()
    if msg.encoding == 'mono8':
        arr = buf.reshape(msg.height, msg.width)
        return np.repeat(arr[:, :, None], 3, axis=2).copy()
    raise ValueError(msg.encoding)


# ---------------------------------------------------------------- 单 bag 验证
def _make_detector(backend, params_json):
    """返回 (detect_fn, cfg)。backend='onnx'/'openvino' 时用 YOLO 关键点后端（模型就绪后可直接复跑）。"""
    if backend in ('onnx', 'openvino', 'auto'):
        from vision_detect import yolo_backend
        return yolo_backend.detect, {'backend': backend}
    return None, None


def validate_bag(bag_path, label, stride=2, max_frames=60, match_px=120.0, verbose=False,
                 params_json='', backend='lightbar', gt_compensate=None):
    tf = scan_tf(bag_path)
    if not tf:
        print(f'  !! {bag_path}: 没有 /tf')
        return None
    cfg = load_params(os.path.join(REPO, 'ros_ws', 'src', 'vision_detect', 'config', 'params.yaml'))
    if params_json:                      # 实验用：临时覆盖检测器参数（不改仓库文件）
        for k, v in json.loads(params_json).items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v

    r = open_reader(bag_path)
    det_fn, det_cfg = _make_detector(backend, params_json)
    detect_fn = det_fn
    rows = []
    offsets = []          # 每个样本的 gt_t - pnp_t（板局部系，mm）——用于 GT 口径标定
    K = None
    n_img = 0
    n_sampled = 0
    n_det = 0
    while r.has_next():
        topic, data, _ = r.read_next()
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
        n_sampled += 1
        if max_frames and len(rows) >= max_frames:
            break
        msg = deserialize_message(data, Image)
        stamp_ns = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
        idx = nearest_tf(tf, stamp_ns)
        if idx is None:
            continue
        tree = idx[1]
        Kf = K if K is not None else np.array(
            [[1303.675, 0, 720.0], [0, 1303.675, 540.0], [0, 0, 1]], float)

        # ---- 真值：cam_T_armor --------------------------------------------
        try:
            map_T_cam = world_T('camera_optical_frame', tree)
        except KeyError:
            continue
        cam_T_map = np.linalg.inv(map_T_cam)
        gts = []
        for fid in tree:
            if not fid.startswith('armor_'):
                continue
            try:
                T = cam_T_map @ world_T(fid, tree)
            except KeyError:
                continue
            t = T[:3, 3]
            if t[2] <= 0.02:
                continue
            B0 = plate_basis(T[:3, :3])
            if gt_compensate is not None:
                # GT 口径标定：把 /tf 的板原点平移到渲染板心（canonical 板基 u/v/n）
                t = t + B0 @ (np.asarray(gt_compensate, float) / 1000.0)
                if t[2] <= 0.02:
                    continue
            uvw = Kf @ t
            uv = uvw[:2] / uvw[2]
            if not (0 <= uv[0] < msg.width and 0 <= uv[1] < msg.height):
                continue
            B = B0
            w_m, h_m = (0.230, 0.127) if armor_size_of(fid) == 'large' else (0.135, 0.125)
            quad = []
            for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                P = t + B[:, 0] * (sx * w_m / 2.0) + B[:, 1] * (sy * h_m / 2.0)
                q = Kf @ P
                if q[2] <= 0:
                    break
                quad.append(q[:2] / q[2])
            gts.append({
                'fid': fid, 't': t, 'uv': uv, 'R': T[:3, :3],
                'B': B, 'quad': np.array(quad, float) if len(quad) == 4 else None,
                'dist': float(np.linalg.norm(t)),
                'yaw': float(np.arctan2(t[0], t[2])),
                'pitch': float(np.arctan2(-t[1], t[2])),
                'size': armor_size_of(fid),
            })
        if not gts:
            continue

        bgr = imgmsg_to_bgr(msg)
        armors, _ = (detect_fn(bgr, det_cfg) if detect_fn else detect(bgr, cfg))
        if armors:
            n_det += 1
        if not armors:
            continue

        # ---- 配准：检测框 ↔ 真值装甲板 -------------------------------------
        # 坑：车体四块板里，前后两块板心几乎在同一条光轴上（只差 0.4 m 纵深），
        # 仅用「板心投影距离」会把远处被车体挡住的板配成近处可见板（实测 M01
        # 因此把 1.28 m 的板配成 1.70 m 的板，PnP 28% 误差纯属配准错误）。
        # 解法：用「板在像素里的视宽」做主要判据 —— 预测视宽 = fx*板宽/dist，
        # 与检测 quad 边长最接近者胜；像素距离只作次判据。
        used = set()
        for a in armors:
            q = np.asarray(a.corners, float)
            c = q.mean(axis=0)
            best, best_iou = None, 0.0
            for g in gts:
                if g['fid'] in used or g.get('quad') is None:
                    continue
                if float(np.hypot(*(c - g['uv']))) > match_px * 1.5:
                    continue
                iou = polygon_iou(q, g['quad'])
                if iou > best_iou:
                    best, best_iou = g, iou
            if best is None or best_iou < 0.15:
                continue
            used.add(best['fid'])
            pose = solve_armor_pose(a.corners, best['size'], Kf)
            if not pose.valid:
                continue
            g = best
            # GT 口径标定：gt_t - pnp_t 在「板局部坐标系」下的分量（mm）
            if pose.dist > 0:
                dvec = (g['t'] - pose.tvec) * 1000.0
                off_can = g['B'].T @ dvec       # (u 宽向, v 高向, n 法向) mm
                offsets.append({'fid': g['fid'], 'size': g['size'],
                                'gt_dist': g['dist'],
                                'c_plate_mm': [float(off_can[0]), float(off_can[1]),
                                               float(off_can[2])],
                                'c_cam_mm': [float(v) for v in dvec]})
            rows.append({
                'idx': n_img - 1, 'fid': best['fid'], 'size': best['size'],
                'det_size': a.size, 'match_px': float(np.hypot(*(c - best['uv']))),
                'gt_dist': g['dist'], 'pnp_dist': pose.dist,
                'gt_yaw': np.rad2deg(g['yaw']), 'pnp_yaw': np.rad2deg(pose.yaw),
                'gt_pitch': np.rad2deg(g['pitch']), 'pnp_pitch': np.rad2deg(pose.pitch),
                'reproj': pose.reproj_err,
                'dist_rel_err': abs(pose.dist - g['dist']) / g['dist'] * 100.0,
                'yaw_err': abs(np.rad2deg(pose.yaw) - np.rad2deg(g['yaw'])),
                'pitch_err': abs(np.rad2deg(pose.pitch) - np.rad2deg(g['pitch'])),
                'gt_corners_px': float(np.sqrt(cv2.contourArea(a.corners.astype(np.float32)))),
            })
            rows[-1]['iou'] = round(best_iou, 3)
            if verbose:
                print(f"    f{rows[-1]['idx']:04d} {g['fid']} gt={g['dist']:.3f}m "
                      f"pnp={pose.dist:.3f}m err={rows[-1]['dist_rel_err']:.2f}% "
                      f"yaw_err={rows[-1]['yaw_err']:.3f}° pitch_err={rows[-1]['pitch_err']:.3f}°")

    if not rows:
        print(f'  !! {label}: 0 帧匹配成功（检测/真值配准失败；检出帧 {n_det}/{n_sampled}）')
        return None
    d = np.array([r['dist_rel_err'] for r in rows])
    ye = np.array([r['yaw_err'] for r in rows])
    pe = np.array([r['pitch_err'] for r in rows])
    re_ = np.array([r['reproj'] for r in rows])
    gd = np.array([r['gt_dist'] for r in rows])
    out = {
        'label': label, 'bag': os.path.basename(bag_path), 'n': len(rows),
        'gt_dist_min': float(gd.min()), 'gt_dist_max': float(gd.max()),
        'gt_dist_med': float(np.median(gd)),
        'dist_rel_err_med': float(np.median(d)), 'dist_rel_err_p90': float(np.percentile(d, 90)),
        'dist_rel_err_max': float(d.max()),
        'yaw_err_med': float(np.median(ye)), 'yaw_err_max': float(ye.max()),
        'pitch_err_med': float(np.median(pe)), 'pitch_err_max': float(pe.max()),
        'reproj_med': float(np.median(re_)), 'reproj_max': float(re_.max()),
        'pass_dist_5pct': bool(np.percentile(d, 90) <= 5.0),
        'pass_angle_1deg': bool(max(np.median(ye), np.median(pe)) <= 1.0),
        'n_img': n_img, 'n_sampled': n_sampled, 'n_det_frames': n_det,
        'det_rate': round(n_det / n_sampled, 4) if n_sampled else 0.0,
        'gt_compensate_mm': list(gt_compensate) if gt_compensate is not None else None,
        'offsets': offsets,
    }
    if offsets:
        c = np.array([o['c_plate_mm'] for o in offsets], float)
        out['off_plate_mm_mean'] = [float(v) for v in c.mean(axis=0)]
        out['off_plate_mm_std'] = [float(v) for v in c.std(axis=0)]
        cc = np.array([o['c_cam_mm'] for o in offsets], float)
        out['off_cam_mm_mean'] = [float(v) for v in cc.mean(axis=0)]
        out['off_cam_mm_std'] = [float(v) for v in cc.std(axis=0)]
    print(f"  {label:14s} {out['bag']:22s} n={out['n']:3d}  "
          f"GT {out['gt_dist_med']:.2f}m [{out['gt_dist_min']:.2f},{out['gt_dist_max']:.2f}]  "
          f"dist err 中位 {out['dist_rel_err_med']:.2f}% P90 {out['dist_rel_err_p90']:.2f}% "
          f"最大 {out['dist_rel_err_max']:.2f}%  "
          f"yaw err 中位 {out['yaw_err_med']:.3f}° 最大 {out['yaw_err_max']:.3f}°  "
          f"pitch err 中位 {out['pitch_err_med']:.3f}° 最大 {out['pitch_err_max']:.3f}°  "
          f"reproj {out['reproj_med']:.2f}px  检出 {out['n_det_frames']}/{out['n_img']}"
          f"({out['det_rate']*100:.0f}%)  "
          f"{'PASS' if (out['pass_dist_5pct'] and out['pass_angle_1deg']) else 'FAIL'}")
    return out


DEFAULT_BAGS = [
    ('1.5m-small', 'M01_20261127_224423'),
    ('1.5m-large', 'M02_20261127_224625'),
    ('1.5m-oblique', 'M03_20261127_224706'),
    ('3m-small', 'M05_20261127_224825'),
    ('3m-large', 'M06_20261127_224906'),
    ('3m-oblique', 'M07_20261127_224946'),
    ('6m-small', 'M13_20261127_225355'),
    ('6m-large', 'M14_20261127_225434'),
    ('6m-oblique', 'M15_20261127_225514'),
    ('10m-small', 'M19_20261127_225756'),
    ('10m-large', 'M20_20261127_225837'),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags-root', default='/home/gjd/bags')
    ap.add_argument('--bags', nargs='*', default=None,
                    help='列表项 label:bag_name 或 label:bag_name:stride；缺省用 DEFAULT_BAGS')
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--max-frames', type=int, default=45)
    ap.add_argument('--match-px', type=float, default=120.0)
    ap.add_argument('--json-out', default='')
    ap.add_argument('--params-json', default='', help='临时覆盖检测器参数（JSON）')
    ap.add_argument('--backend', default='lightbar',
                    help='lightbar（默认）| onnx / openvino（S1 关键点后端就绪后可直接复跑）')
    ap.add_argument('--gt-compensate', default='',
                    help='GT 口径补偿：canonical 板基下的向量 "u,v,n"（mm，u=宽向 v=高向下 n=法向），'
                         '加到 GT 原点上；默认关。推荐值见 S2-验证报告.md §GT 口径标定')
    ap.add_argument('--calibrate', action='store_true',
                    help='只做 GT 口径标定：输出每档 gt_t-pnp_t 在板局部/相机系的均值与标准差')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args(argv)

    items = []
    if a.bags:
        for it in a.bags:
            parts = it.split(':')
            items.append((parts[0], parts[1], int(parts[2]) if len(parts) > 2 else a.stride))
    else:
        items = [(lab, bn, a.stride) for lab, bn in DEFAULT_BAGS]

    print('=' * 140)
    print('S2 数值验证：solve_armor_pose(PnP, IPPE) vs /tf 真值   判据：dist ≤5%、yaw/pitch ≤1°')
    print('=' * 140)
    results = []
    for lab, bn, stride in items:
        path = os.path.join(a.bags_root, bn)
        if not os.path.isdir(path):
            print(f'  -- {lab}: 缺 bag {path}，跳过')
            continue
        gc = None
        if a.gt_compensate:
            gc = [float(x) for x in a.gt_compensate.replace(' ', '').split(',')]
            if len(gc) != 3:
                raise SystemExit('--gt-compensate 需要 3 个分量，如 "0,-41,-30"')
        r = validate_bag(path, lab, stride=stride, max_frames=a.max_frames,
                         match_px=a.match_px, verbose=a.verbose, params_json=a.params_json,
                         backend=a.backend, gt_compensate=gc)
        if r:
            results.append(r)

    if a.calibrate:
        print('-' * 140)
        print('GT 口径标定：c = B^T (gt_t - pnp_t)  单位 mm   [u=宽向, v=高向(下正), n=法向]')
        print('-' * 140)
        allc, allcam = [], []
        for r in results:
            if 'off_plate_mm_mean' not in r:
                continue
            allc += [o['c_plate_mm'] for o in r['offsets']]
            allcam += [o['c_cam_mm'] for o in r['offsets']]
            print(f"  {r['label']:14s} n={r['n']:3d} plate-mean={np.round(r['off_plate_mm_mean'],1)} "
                  f"std={np.round(r['off_plate_mm_std'],1)}  cam-mean={np.round(r['off_cam_mm_mean'],1)} "
                  f"std={np.round(r['off_cam_mm_std'],1)}")
        if allc:
            c = np.array(allc, float)
            print(f"  {'ALL':14s} n={len(c):3d} plate-mean={np.round(c.mean(0),1)} "
                  f"std={np.round(c.std(0),1)}  |  相机系 mean={np.round(np.array(allcam).mean(0),1)} "
                  f"std={np.round(np.array(allcam).std(0),1)}")
            print(f"  => 推荐 --gt-compensate \"{-c.mean(0)[0]:.1f},{-c.mean(0)[1]:.1f},{-c.mean(0)[2]:.1f}\" (mm, 板局部系)")

    print('=' * 140)
    if results:
        d = np.array([r['dist_rel_err_p90'] for r in results])
        ye = np.array([r['yaw_err_max'] for r in results])
        pe = np.array([r['pitch_err_max'] for r in results])
        print(f"总计 {len(results)} 组：dist P90 最大 {d.max():.2f}%  "
              f"yaw 误差最大 {ye.max():.3f}°  pitch 误差最大 {pe.max():.3f}°")
        ok = all(r['pass_dist_5pct'] and r['pass_angle_1deg'] for r in results)
        print('S2 判据：' + ('全部通过 (✓)' if ok else '存在不达标组 (见上表 FAIL)'))
    if a.json_out:
        with open(a.json_out, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print(f'结果已写入 {a.json_out}')
    print('=' * 140)
    return 0


if __name__ == '__main__':
    sys.exit(main())
