#!/usr/bin/env python3
"""Confidence-sweep P/R for a single armor class on the val split.

Why: "B1 P/R >= 0.90" is only well defined at a fixed operating confidence.
A detector that reaches R=0.90 at a low conf (but P=0.5) is a different claim from
one that keeps P>=0.90 at that recall. This script runs ONE prediction pass at a low
conf floor, then evaluates every candidate threshold, so the report can state both
(i) the threshold where P first reaches the gate and the recall there, and
(ii) best-F1 threshold.

Matching: greedy bbox IoU >= --iou against visible GT of the same class id.
Usage:
  python3 vision/train/eval_sweep.py --weights <pt> --imgsz 512 --cls 0
"""
import argparse
import glob
import json
import os

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(HERE, 'dataset')


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(img_path):
    lab = os.path.join(DS, 'labels', 'val', os.path.basename(img_path).replace('.png', '.txt'))
    out = []
    if not os.path.exists(lab):
        return out
    for line in open(lab):
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, w, h = int(p[0]), *map(float, p[1:5])
        out.append((c, cx, cy, w, h))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--cls', type=int, default=0, help='class id to score (0=B1, 2=B3)')
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--floor', type=float, default=0.01)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    imgs = sorted(glob.glob(os.path.join(DS, 'images', 'val', '*.png')))
    model = YOLO(args.weights)
    per_img = []          # list of (gt_list_xyxy, preds[(conf, xyxy)])
    n_gt = 0
    for p in imgs:
        gts = []
        for c, cx, cy, w, h in load_gt(p):
            if c == args.cls:
                gts.append([(cx - w / 2), (cy - h / 2), (cx + w / 2), (cy + h / 2)])
        n_gt += len(gts)
        r = model.predict(p, imgsz=args.imgsz, conf=args.floor, verbose=False)[0]
        # ultralytics returns xyxy in original-image pixels; GT above is in original-normalized units
        H, W = r.orig_shape
        gts_px = [[g[0] * W, g[1] * H, g[2] * W, g[3] * H] for g in gts]
        preds = []
        if r.boxes is not None and len(r.boxes):
            for b, c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if int(c) == args.cls:
                    preds.append((cf, b))
        per_img.append((gts_px, preds))

    rows = []
    for thr in [x / 100 for x in range(5, 100, 5)]:
        tp = fp = 0
        for gts, preds in per_img:
            cand = sorted([p for p in preds if p[0] >= thr], key=lambda t: -t[0])
            used = [False] * len(gts)
            for cf, b in cand:
                best, bi = 0.0, -1
                for i, g in enumerate(gts):
                    if used[i]:
                        continue
                    v = iou(b, g)
                    if v > best:
                        best, bi = v, i
                if best >= args.iou:
                    used[bi] = True; tp += 1
                else:
                    fp += 1
        P = tp / (tp + fp) if tp + fp else 0.0
        # 注意：fn==0 时旧写法会把 R 置 0（完美召回的类反而显示 R=0.000），这里直接按 n_gt 归一
        R = tp / n_gt if n_gt else 0.0
        rows.append({'conf': thr, 'P': P, 'R': R, 'F1': (2 * P * R / (P + R)) if P + R else 0.0,
                     'tp': tp, 'fp': fp, 'fn': max(0, n_gt - tp)})

    best_f1 = max(rows, key=lambda r: r['F1'])
    rec_at_p90 = next((r for r in rows if r['P'] >= 0.90), None)
    pre_at_r90 = next((r for r in reversed(rows) if r['R'] >= 0.90), None)
    rep = {'weights': args.weights, 'imgsz': args.imgsz, 'cls': args.cls, 'n_gt': n_gt,
           'sweep': rows, 'best_f1': best_f1, 'conf_for_P>=0.90': rec_at_p90,
           'conf_for_R>=0.90': pre_at_r90}
    print('\n=== conf sweep cls=%d imgsz=%d gt=%d ===' % (args.cls, args.imgsz, n_gt))
    print('%5s %6s %6s %6s' % ('conf', 'P', 'R', 'F1'))
    for r in rows:
        if r['conf'] in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            print('%5.2f %6.3f %6.3f %6.3f' % (r['conf'], r['P'], r['R'], r['F1']))
    print('best F1: conf=%.2f P=%.3f R=%.3f F1=%.3f' % (best_f1['conf'], best_f1['P'], best_f1['R'], best_f1['F1']))
    print('conf where P>=0.90:', json.dumps(rec_at_p90) if rec_at_p90 else 'never')
    print('conf where R>=0.90:', json.dumps(pre_at_r90) if pre_at_r90 else 'never')
    if args.out:
        json.dump(rep, open(args.out, 'w'), indent=2)
        print('report ->', args.out)


if __name__ == '__main__':
    main()
