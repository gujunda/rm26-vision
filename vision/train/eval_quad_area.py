#!/usr/bin/env python3
"""量化「关键点内缩」：预测四角点四边形面积 / 真值板面积。

背景（S2 6m 不过的定量根因）：ep3 关键点 quad 面积只有真板的 0.84/0.54/0.52/0.27，
而 PnP 重投影只 0.15–0.50px（几何自洽）⇒ 距离误差 ≈ 线性于 quad 面积比。
所以 S1 收敛时要盯这个比值是否随 epoch 向 1.0 靠拢。

口径：
  - 匹配：同类别、bbox IoU ≥ 0.5 一对一贪心（与 bench_compare 一致）；
  - 面积：shoelace（4 点按 GT 顺序连成四边形），比 = pred_area / gt_area；
  - 只统计 gt_area ≥ --min-gt-area 的实例（过小的近哑像素板没有统计意义）；
  - 按 GT 面积分箱（小面积≈远距）报中位比值，远距档是 S2 6m 的敏感区。

用法：
  python3 vision/train/eval_quad_area.py --weights runs/armor_pose/weights/best.pt --imgsz 512
  python3 vision/train/eval_quad_area.py --weights ... --json vision/train/reports/quad_ratio_ep20.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
VAL_IMGS = os.path.join(HERE, 'dataset', 'images', 'val')
VAL_LABS = os.path.join(HERE, 'dataset', 'labels', 'val')
CLASS_NAMES = ['B1', 'B2', 'B3', 'B4', 'B5', 'B7', 'R1', 'R2', 'R3', 'R4', 'R5', 'R7']


def poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def bbox(pts: np.ndarray):
    return [float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max())]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(label_path: str, w: int, h: int):
    out = []
    if not os.path.exists(label_path):
        return out
    for line in open(label_path):
        v = line.split()
        if len(v) < 17:
            continue
        cls = int(float(v[0]))
        kp = [float(x) for x in v[5:17]]
        pts = np.array([[kp[3 * i] * w, kp[3 * i + 1] * h] for i in range(4)], np.float32)
        out.append((cls, pts))
    return out


def pct(a, q):
    return round(float(np.percentile(a, q)), 3) if len(a) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.6)
    ap.add_argument('--min-gt-area', type=float, default=200.0)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    model = YOLO(args.weights)
    files = sorted(glob.glob(os.path.join(VAL_IMGS, '*.png')))
    if not files:
        raise SystemExit(f'val 为空: {VAL_IMGS}')

    recs = []          # (cls, gt_area, ratio)
    unmatched_gt = 0
    total_gt = 0
    for f in files:
        from PIL import Image
        w, h = Image.open(f).size
        gts = load_gt(os.path.join(VAL_LABS, os.path.splitext(os.path.basename(f))[0] + '.txt'), w, h)
        r = model.predict(f, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False)[0]
        preds = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            kpts = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
            for j in range(len(xyxy)):
                if kpts is None:
                    continue
                pts = kpts[j]
                if pts.shape != (4, 2):
                    continue
                preds.append((int(clss[j]), np.asarray(pts, np.float32), xyxy[j]))
        used = set()
        for cls, gpts in gts:
            total_gt += 1
            gb = bbox(gpts)
            best, bd = -1, 0.0
            for j, (pcls, ppts, pbox) in enumerate(preds):
                if j in used or pcls != cls:
                    continue
                v = iou(gb, list(pbox))
                if v > bd:
                    bd, best = v, j
            if bd < 0.5 or best < 0:
                unmatched_gt += 1
                continue
            used.add(best)
            ga = poly_area(gpts)
            pa = poly_area(preds[best][1])
            if ga >= args.min_gt_area and ga > 0:
                recs.append((cls, ga, pa / ga))

    res = {
        'weights': args.weights, 'imgsz': args.imgsz, 'conf': args.conf,
        'val_frames': len(files), 'gt_instances': total_gt, 'matched': len(recs),
        'unmatched_gt': unmatched_gt,
        'by_class': {}, 'area_bins': {},
    }
    for cls in sorted({c for c, _, _ in recs}):
        a = np.array([r for c, _, r in recs if c == cls])
        nm = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls)
        res['by_class'][nm] = {
            'n': int(len(a)), 'mean': round(float(a.mean()), 3),
            'median': round(float(np.median(a)), 3),
            'p10': pct(a, 10), 'p90': pct(a, 90),
        }
    # 按 GT 面积四分箱（小面积 ≈ 远距）：S2 6m 敏感区在最小箱
    areas = np.array([ga for _, ga, _ in recs])
    if len(areas):
        qs = np.percentile(areas, [25, 50, 75])
        edges = [0.0] + list(qs) + [float('inf')]
        labels = [f'<{int(qs[0])}px', f'{int(qs[0])}-{int(qs[1])}px',
                  f'{int(qs[1])}-{int(qs[2])}px', f'>{int(qs[2])}px']
        for k in range(4):
            a = np.array([r for _, ga, r in recs if edges[k] <= ga < edges[k + 1]])
            res['area_bins'][labels[k]] = {'n': int(len(a)),
                                           'median': round(float(np.median(a)), 3) if len(a) else None}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, 'w') as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
        print(f'JSON → {args.out}')


if __name__ == '__main__':
    main()
