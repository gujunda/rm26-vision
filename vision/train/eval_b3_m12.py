#!/usr/bin/env python3
"""B3 (small armor) precision/recall on M12 frames.

Why this exists: the dataset val split is 100% B1 (blue HERO large armor) because
holdout bags TEST_GT and M20 only contain that robot. The S1 gate also demands
B3 >= 0.85 P/R, which the val split cannot measure at all. M12_20261127_225313 is
an M-bag whose visible labels include 58 small (B3) boards, so it is used as an
out-of-split B3 probe.

Matching rule: per-frame greedy match by bbox IoU >= --iou; a detection counts as
TP only when it matches an unmatched visible small-armor ground truth and its
predicted class id belongs to the B3 set (default id 2 = B3 in data.yaml).

Usage:
  python3 vision/train/eval_b3_m12.py --weights <best.pt> --imgsz 512
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = '/home/gjd/robomaster'
M12 = os.path.join(ROOT, 'vision/data/frames/M12_20261127_225313')
MIN_SIDE = 14.0     # same visibility floor t1 used when building the dataset


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--b3-ids', default='2', help='comma separated class ids counted as B3')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    b3 = [int(x) for x in args.b3_ids.split(',')]

    lab = json.load(open(os.path.join(M12, 'labels.json')))
    model = YOLO(args.weights)

    tp = fp = fn = 0
    per_frame = []
    for fr in lab['frames']:
        gts = [l['bbox'] for l in fr['labels']
               if l.get('cls') == 'small' and not l.get('ignore')
               and min(l['bbox'][2] - l['bbox'][0], l['bbox'][3] - l['bbox'][1]) >= MIN_SIDE]
        if not gts:
            continue
        img_path = os.path.join(M12, fr['file'])
        r = model.predict(img_path, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        preds = []
        for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            if int(c) in b3:
                preds.append(b)
        used = [False] * len(gts)
        ftp = ffp = 0
        for p in preds:
            best, bi = 0.0, -1
            for i, g in enumerate(gts):
                if used[i]:
                    continue
                v = iou(p, g)
                if v > best:
                    best, bi = v, i
            if best >= args.iou:
                used[bi] = True
                ftp += 1
            else:
                ffp += 1
        ffn = sum(1 for u in used if not u)
        tp += ftp; fp += ffp; fn += ffn
        per_frame.append({'file': fr['file'], 'gt': len(gts), 'tp': ftp, 'fp': ffp, 'fn': ffn})

    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    rep = {'weights': args.weights, 'imgsz': args.imgsz, 'conf': args.conf, 'iou': args.iou,
           'frames_eval': len(per_frame), 'gt': tp + fn, 'tp': tp, 'fp': fp, 'fn': fn,
           'P': P, 'R': R, 'gate_B3_0.85': bool(P >= 0.85 and R >= 0.85)}
    print('\n=== B3 (small armor) probe on M12 frames ===')
    print('frames=%d gt=%d tp=%d fp=%d fn=%d' % (len(per_frame), tp + fn, tp, fp, fn))
    print('B3 P=%.3f R=%.3f  gate(P,R>=0.85)=%s' % (P, R, rep['gate_B3_0.85']))
    if args.out:
        rep['per_frame'] = per_frame
        with open(args.out, 'w') as f:
            json.dump(rep, f, indent=2)
        print('report ->', args.out)


if __name__ == '__main__':
    main()
