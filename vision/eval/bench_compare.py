#!/usr/bin/env python3
"""统一精度/延迟评测：在同一批验证帧上对比 路线A(灯条法) 与 路线B 的各种后端。

口径（固定下来，避免每次手敲 heredoc 出现口径漂移）：
  - 匹配：预测框（关键点外接框 / 灯条配对框）与 GT 框 IoU ≥ 0.5，一对一贪心；
  - GT：data.yaml 式 YOLO-pose 标签，4 个关键点换算成外接框；
  - 延迟：端到端（含预处理/后处理），含 3 帧 warmup，报中位与 P95。

用法：
  python3 vision/eval/bench_compare.py                                   # 默认 A + B 全后端
  python3 vision/eval/bench_compare.py --specs A B-ov-int8
  python3 vision/eval/bench_compare.py --weights-dir runs/armor_pose_60img/weights
  python3 vision/eval/bench_compare.py --json /tmp/bench.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # .../vision/eval
REPO = os.path.dirname(os.path.dirname(HERE))              # 仓库根 /home/gjd/robomaster
ROOT = REPO                                                # 兼容旧变量名
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'ros_ws', 'src', 'vision_detect'))

DEFAULT_W = os.path.join(REPO, 'vision', 'train', 'runs', 'armor_pose', 'weights')


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(label_path, w, h):
    """YOLO-pose 标签 → 4 关键点外接框列表。"""
    out = []
    if not os.path.exists(label_path):
        return out
    with open(label_path) as fh:
        for line in fh:
            v = [float(x) for x in line.split()]
            if len(v) < 17:
                continue
            kp = v[5:]
            xs = [kp[i] * w for i in range(0, 12, 3)]
            ys = [kp[i] * h for i in range(1, 12, 3)]
            out.append([min(xs), min(ys), max(xs), max(ys)])
    return out


def armor_boxes(armors):
    return [[float(a.corners[:, 0].min()), float(a.corners[:, 1].min()),
             float(a.corners[:, 0].max()), float(a.corners[:, 1].max())] for a in armors]


def build_spec(name, wdir):
    """spec 名 → (显示名, 调用函数)。"""
    if name == 'A':
        from vision_detect.detector import detect as detect_a, load_params
        params = load_params()
        return ('A 灯条法', lambda im: detect_a(im, params)[0])
    if name.startswith('B-'):
        from vision.detect import yolo_detector as yd
        tail = name[2:]
        cfg = {
            'onnx': ('best.onnx', 'onnx', 'B ONNX(FP32)'),
            'ov-fp32': ('armor_pose.xml', 'openvino', 'B OpenVINO FP32'),
            'ov-int8': ('armor_pose_int8.xml', 'openvino', 'B OpenVINO INT8'),
        }
        if tail not in cfg:
            sys.exit(f'未知 spec: {name}（可选 {list(cfg)}）')
        fname, backend, label = cfg[tail]
        path = os.path.join(wdir, fname)
        if not os.path.exists(path):
            return None
        return (label, lambda im: yd.detect(im, model_path=path, backend=backend)[0])
    sys.exit(f'未知 spec: {name}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--specs', nargs='+', default=['A', 'B-onnx', 'B-ov-fp32', 'B-ov-int8'])
    ap.add_argument('--val-dir', default=os.path.join(HERE, '..', 'train', 'dataset', 'images', 'val'))
    ap.add_argument('--label-dir', default=os.path.join(HERE, '..', 'train', 'dataset', 'labels', 'val'))
    ap.add_argument('--weights-dir', default=DEFAULT_W)
    ap.add_argument('--limit', type=int, default=0, help='只用前 N 帧（0=全部）')
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--json', default='')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.val_dir, '*.png')))
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit(f'验证集为空: {args.val_dir}')

    results = []
    for spec in args.specs:
        built = build_spec(spec, args.weights_dir)
        if built is None:
            print(f'!! 跳过 {spec}: 模型文件不存在于 {args.weights_dir}')
            continue
        label, fn = built
        for f in files[:max(1, args.warmup)]:
            fn(cv2.imread(f))
        times, tp, fp, fnn = [], 0, 0, 0
        for f in files:
            img = cv2.imread(f)
            h, w = img.shape[:2]
            t0 = time.perf_counter()
            armors = fn(img)
            times.append((time.perf_counter() - t0) * 1000.0)
            gts = load_gt(os.path.join(args.label_dir,
                                       os.path.splitext(os.path.basename(f))[0] + '.txt'), w, h)
            dets, used = armor_boxes(armors), set()
            for g in gts:
                best, bd = -1, 0.0
                for j, d in enumerate(dets):
                    if j in used:
                        continue
                    v = iou(g, d)
                    if v > bd:
                        bd, best = v, j
                if bd >= 0.5:
                    tp += 1
                    used.add(best)
                else:
                    fnn += 1
            fp += len(dets) - len(used)
        n = len(files)
        results.append({
            'spec': spec, 'label': label, 'frames': n,
            'median_ms': round(statistics.median(times), 2),
            'p95_ms': round(float(np.percentile(times, 95)), 2),
            'tp': tp, 'fp': fp, 'fn': fnn,
            'precision': round(tp / max(tp + fp, 1), 3),
            'recall': round(tp / max(tp + fnn, 1), 3),
        })

    print(f"\n验证集：{os.path.abspath(args.val_dir)}  共 {len(files)} 帧  (IoU≥0.5)\n")
    hdr = f"{'方案':<20}{'中位ms':>8}{'P95ms':>8}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}"
    print(hdr)
    print('-' * len(hdr))
    for r in results:
        print(f"{r['label']:<20}{r['median_ms']:>8.2f}{r['p95_ms']:>8.2f}"
              f"{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}{r['precision']:>8.3f}{r['recall']:>8.3f}")
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
        print(f'\nJSON → {args.json}')


if __name__ == '__main__':
    main()