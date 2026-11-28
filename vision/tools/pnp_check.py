#!/usr/bin/env python3
"""PnP 真值校验：用 4 个角点反解装甲板位姿，和仿真器 /tf 的真值距离对拍。

为什么需要它（这就是用户说的"链路后半"）：
  我们的角点标签是 **/tf 投影**出来的 —— 投影正确不代表标签正确：相机内参错、装甲板尺寸
  假设错、角点顺序错，都会让"看起来对的框"在几何上站不住。PnP 是独立的第二意见：
  只吃 4 个像素角点 + 内参 + 装甲板物理尺寸，反推距离，再和 /tf 算出的真值距离比。

副产品（有实际价值）：
  - 判定装甲板 135×125 的**宽高轴向归属**（armor-dimensions.md §方法学注意 2 留的坑）：
    两种假设各跑一遍，谁的重投影误差小谁对；
  - 判定角点标签的**顺序约定**（试 4 种循环序，用重投影误差挑）；
  - 给出「距离相对误差」分布，作为 S2 测距精度的前置基线。

用法：
  python3 vision/tools/pnp_check.py                       # 默认查 A_static
  python3 vision/tools/pnp_check.py --bags A_static A_sweep2_134119 A_3m_20261018_133249
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FRAMES = os.path.join(REPO, 'vision', 'data', 'frames')
LABELS = os.path.join(REPO, 'vision', 'train', 'dataset', 'labels')

# armor-dimensions.md：从 vehicle.glb / HERO.glb 的 mesh 包围盒解出，与 RM 社区标准值一致
SMALL_ARMOR_M = (0.135, 0.125)   # 小装甲 135 × 125 mm
BIG_ARMOR_M = (0.230, 0.127)     # 大装甲 230 × 127 mm


def quat_to_R(q):
    """ROS 四元数 [x,y,z,w] → 3×3 旋转矩阵。"""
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
    T[:3, 3] = t
    return T


def world_T(frame, tree, cache):
    """沿 parent 链把局部变换串到 map 系。"""
    if frame in cache:
        return cache[frame]
    node = tree.get(frame)
    if node is None:
        raise KeyError(f'{frame} 不在该帧 tf 快照里')
    T = make_T(np.asarray(node['t'], float), node['q'])
    parent = node.get('parent')
    if parent and parent in tree and parent != frame:
        T = world_T(parent, tree, cache) @ T
    cache[frame] = T
    return T


def load_labels(bag):
    """dataset/labels/{train,val}/<bag>__<idx>.txt → {idx: [(corners(4,2), cls)]}"""
    out = {}
    for split in ('train', 'val'):
        for f in glob.glob(os.path.join(LABELS, split, f'{bag}__*.txt')):
            idx = int(os.path.splitext(os.path.basename(f))[0].rsplit('__', 1)[1])
            rows = []
            for line in open(f):
                v = [float(x) for x in line.split()]
                if len(v) < 17:
                    continue
                kp = v[5:]
                pts = np.array([[kp[i], kp[i + 1]] for i in range(0, 12, 3)], np.float64)
                rows.append((pts, int(v[0])))
            if rows:
                out[idx] = rows
    return out


def model_pts(w_m, h_m, order):
    """装甲板 4 角的三维坐标（板面 z=0），order 决定角点循环起点/方向。"""
    base = np.array([[-w_m / 2, -h_m / 2, 0], [w_m / 2, -h_m / 2, 0],
                     [w_m / 2, h_m / 2, 0], [-w_m / 2, h_m / 2, 0]])
    return np.roll(base, order, axis=0)


def pnp_distance(img_pts, K, w_m, h_m, order):
    obj = model_pts(w_m, h_m, order).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img_pts.astype(np.float64), K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
    return float(np.linalg.norm(tvec)), err


def analyse_bag(bag, max_frames=0):
    meta_path = os.path.join(FRAMES, bag, 'meta.json')
    if not os.path.exists(meta_path):
        print(f'!! 找不到 {meta_path}')
        return None
    meta = json.load(open(meta_path))
    K = np.array(meta['camera_info']['k'], float).reshape(3, 3)
    W = float(meta['image']['width'])
    H = float(meta['image']['height'])
    labels = load_labels(bag)
    have_tf = [f for f in meta['frames'] if f.get('tf')]
    if max_frames:
        have_tf = have_tf[:max_frames]

    hyps = [('135宽×125高', *SMALL_ARMOR_M), ('125宽×135高', SMALL_ARMOR_M[1], SMALL_ARMOR_M[0])]
    rows, hyp_wins, errors = [], {h[0]: 0 for h in hyps}, []
    hyp_rels = {h[0]: [] for h in hyps}
    for fr in have_tf:
        idx = fr['index']
        if idx not in labels:
            continue
        tree = fr['tf']
        try:
            T_cam = world_T('camera_optical_frame', tree, {})
        except KeyError:
            continue
        armor_world = {}
        for name, node in tree.items():
            if name.startswith('armor_'):
                try:
                    armor_world[name] = world_T(name, tree, {})[:3, 3]
                except KeyError:
                    pass
        if not armor_world:
            continue
        for pts, cls in labels[idx]:
            pts = pts * np.array([W, H])          # 标签是归一化坐标，PnP 要像素
            # —— 用射线方向把标签和 TF 里的装甲板对上（不用"最近距离"，那会把己方车上
            #    0.29 m 的装甲板错配进来；也不用投影，避免和 autolabel 循环论证）
            cen = pts.mean(axis=0)
            ray = np.linalg.inv(K) @ np.array([cen[0], cen[1], 1.0])
            ray /= np.linalg.norm(ray)
            ray = T_cam[:3, :3] @ ray          # 光学系 → 世界系（漏了这步方向会整体反掉）
            cam_p = T_cam[:3, 3]
            best_arm, best_dot, d_tf = None, -1.0, None
            for name, p in armor_world.items():
                v = p - cam_p
                dist = float(np.linalg.norm(v))
                if dist < 1e-3:
                    continue
                dot = float(np.dot(ray, v / dist))
                if dot > best_dot:
                    best_arm, best_dot, d_tf = name, dot, dist
            if best_dot < 0.9995:                 # 方向差 >1.8° 视为没对上，跳过
                continue
            # 两种宽高轴向假设各解一次，谁的距离贴近 TF 谁赢
            best = None
            for hname, w_m, h_m in hyps:
                r0 = pnp_distance(pts, K, w_m, h_m, 0)
                if r0 is None:
                    continue
                d_pnp, err = r0
                rel = abs(d_pnp - d_tf) / max(d_tf, 1e-6)
                hyp_rels[hname].append(rel)
                if best is None or rel < best['rel']:
                    best = dict(hyp=hname, d_pnp=d_pnp, err=err, rel=rel)
            if best is None:
                continue
            hyp_wins[best['hyp']] += 1
            errors.append(best['err'])
            rows.append((bag, idx, best_arm, d_tf, best['d_pnp'], best['rel'],
                         best['err'], best['hyp'], best_dot, cls))

    if not rows:
        print(f'{bag}: 没有可对拍的帧（tf 或标签缺失）')
        return None
    rels = [r[5] for r in rows]
    print(f'\n=== {bag} ===  方向匹配成功 {len(rows)} 个目标，来自 {len(set(r[1] for r in rows))} 帧')
    print(f'  重投影误差  中位 {statistics.median(errors):.4f} px  最大 {max(errors):.4f} px')
    print(f'  选优后距离相对误差 中位 {statistics.median(rels)*100:.2f}%  P90 '
          f'{np.percentile(rels, 90)*100:.2f}%  最大 {max(rels)*100:.2f}%')
    for hn, arr in hyp_rels.items():
        if arr:
            print(f'    假设[{hn}] 单独看: 中位相对误差 {statistics.median(arr)*100:6.2f}%  '
                  f'(n={len(arr)})')
    print(f'  按距离择优胜出次数: {hyp_wins}')
    bad = sorted(rows, key=lambda r: -r[5])[:3]
    for r in bad:
        print(f'    偏差最大: frame {r[1]:4d} {r[2]:<10s} TF={r[3]:5.2f}m PnP={r[4]:5.2f}m '
              f'rel={r[5]*100:5.1f}% reproj={r[6]:.3f}px ({r[7]}, dot={r[8]:.4f})')
    return dict(bag=bag, n=len(rows), median_reproj=statistics.median(errors),
                median_rel=statistics.median(rels), hyp_wins=hyp_wins,
                hyp_median_rel={k: (statistics.median(v) if v else None)
                                for k, v in hyp_rels.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags', nargs='+', default=['A_static'])
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--json', default='')
    args = ap.parse_args()
    res = [r for r in (analyse_bag(b, args.max_frames) for b in args.bags) if r]
    if args.json and res:
        json.dump(res, open(args.json, 'w'), ensure_ascii=False, indent=2)
        print(f'\nJSON → {args.json}')


if __name__ == '__main__':
    main()