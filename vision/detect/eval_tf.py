#!/usr/bin/env python3
"""用 /tf 真值评估检测器（I1 的代理指标）

做法：把 /tf 里 map→armor_* 的中心点用 map→camera_optical_frame 投到像素，
和检测框中心做最近邻匹配（阈值 30 px），算 precision / recall。
只评估"真值中心在画面内且深度为正"的装甲板。

用法:
  python3 vision/detect/eval_tf.py ~/bags/A_static_20261017_041320 [--step 5]
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vision.detect.detector import detect, load_params  # noqa: E402

# 相机内参（仿真固定值，也用 /camera_info 校验）
K_DEFAULT = dict(fx=1303.675283386667, fy=1303.675283386667, cx=720.0, cy=540.0)


def quat_to_mat(t, q):
    x, y, z, w = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def load(bag, step):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag.rstrip('/'), storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('', ''))
    imgs, tfs, cinfo = [], [], None
    i = 0
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic == '/image_raw':
            if i % step == 0:
                m = deserialize_message(data, Image)
                arr = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1].copy()
                imgs.append((t_ns, arr, m.header.frame_id))
            i += 1
        elif topic == '/tf':
            m = deserialize_message(data, TFMessage)
            edges = {}
            for tr in m.transforms:
                p, c = tr.header.frame_id, tr.child_frame_id
                t = tr.transform.translation
                q = tr.transform.rotation
                edges[c] = (p, np.array([t.x, t.y, t.z]), np.array([q.x, q.y, q.z, q.w]))
            tfs.append((t_ns, edges))
        elif topic == '/camera_info' and cinfo is None:
            cinfo = deserialize_message(data, CameraInfo)
    return imgs, tfs, cinfo


def tf_lookup(edges, target, depth=0):
    """返回 map→target 的 4x4（找不到返回 None）"""
    if target == 'map':
        return np.eye(4)
    if target not in edges or depth > 12:
        return None
    parent, t, q = edges[target]
    parent_M = tf_lookup(edges, parent, depth + 1)
    if parent_M is None:
        return None
    return parent_M @ quat_to_mat(t, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--step', type=int, default=5)
    ap.add_argument('--match_px', type=float, default=30.0)
    args = ap.parse_args()

    imgs, tfs, cinfo = load(args.bag, args.step)
    if cinfo is not None and len(cinfo.k) >= 9:
        k = list(cinfo.k)
        K = dict(fx=k[0], fy=k[4], cx=k[2], cy=k[5])
    else:
        K = K_DEFAULT
    print(f'bag={os.path.basename(args.bag.rstrip("/"))} 帧={len(imgs)} tf={len(tfs)} '
          f'K=({K["fx"]:.2f},{K["cx"]:.0f},{K["cy"]:.0f})')

    cfg = load_params()
    tp = fp = fn = 0
    n_gt = n_det = 0
    for t_img, img, _ in imgs:
        # 最近邻时间同步（50 ms 内）
        if not tfs:
            break
        t_tf, edges = min(tfs, key=lambda e: abs(e[0] - t_img))
        if abs(t_tf - t_img) > 50_000_000:
            continue
        cam = tf_lookup(edges, 'camera_optical_frame')
        if cam is None:
            continue
        cam_inv = np.linalg.inv(cam)

        gts = []
        for child in edges:
            if not child.startswith('armor_'):
                continue
            M = tf_lookup(edges, child)
            if M is None:
                continue
            p = cam_inv @ np.append(M[:3, 3], 1.0)
            if p[2] <= 0.1:
                continue
            u = K['fx'] * p[0] / p[2] + K['cx']
            v = K['fy'] * p[1] / p[2] + K['cy']
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                gts.append((u, v))
        n_gt += len(gts)

        armors, _ = detect(img, cfg)
        dets = [a.corners.mean(axis=0) for a in armors]
        n_det += len(dets)

        used = set()
        for g in gts:
            best, bd = None, 1e9
            for j, d in enumerate(dets):
                if j in used:
                    continue
                dist = math.hypot(d[0] - g[0], d[1] - g[1])
                if dist < bd:
                    best, bd = j, dist
            if best is not None and bd <= args.match_px:
                tp += 1
                used.add(best)
            else:
                fn += 1
        fp += len(dets) - len(used)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f'真值可见中心 {n_gt}，检出 {n_det}，TP={tp} FP={fp} FN={fn}')
    print(f'precision={prec:.3f}  recall={rec:.3f}  F1={f1:.3f}')


if __name__ == '__main__':
    main()
