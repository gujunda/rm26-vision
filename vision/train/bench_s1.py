#!/usr/bin/env python3
"""S1 12 类（512px）模型端到端延迟/精度 bench —— 与 production detect 同口径。

背景：production 的 yolo_detector._letterbox 硬编码 640（旧单类模型尺寸），本脚本
用模块级 monkeypatch 把它换成目标 imgsz，其余流程（OpenVINO u8-NHWC 图内预处理、
conf/vis 过滤、双重 NMS、颜色分类、坐标反解）完全复用 vision/detect/yolo_detector.detect，
所以延迟数字与部署链路 7.60ms/P95 8.53ms 基线同一口径。

用法：
  python3 vision/train/bench_s1.py --backend openvino --model vision/train/runs/armor_pose/weights/armor_pose_int8.xml --imgsz 512
  python3 vision/train/bench_s1.py --backend openvino --model .../armor_pose.xml --imgsz 512
  python3 vision/train/bench_s1.py --backend onnx --model .../best.onnx --imgsz 512 --json out.json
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

HERE = os.path.dirname(os.path.abspath(__file__))            # .../vision/train
REPO = os.path.dirname(os.path.dirname(HERE))                # 仓库根
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'vision', 'eval'))

from bench_compare import iou, load_gt  # noqa: E402  复用统一口径（IoU≥0.5 一对一贪心）
from vision.detect import yolo_detector as yd  # noqa: E402


def make_letterbox(size):
    def _lb(img, new=None):
        if new is None:
            new = size
        h, w = img.shape[:2]
        r = min(new / h, new / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((new, new, 3), 114, np.uint8)
        dx, dy = (new - nw) // 2, (new - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas, r, dx, dy
    return _lb


def bench(model_path: str, backend: str, imgsz: int, files, label_dir: str, warmup: int = 3):
    yd._letterbox = make_letterbox(imgsz)      # 模块级，全局生效
    times, tp, fp, fnn = [], 0, 0, 0
    for f in files[:warmup]:
        yd.detect(cv2.imread(f), model_path=model_path, backend=backend)
    for f in files:
        img = cv2.imread(f)
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        armors, _ = yd.detect(img, model_path=model_path, backend=backend)
        times.append((time.perf_counter() - t0) * 1000.0)
        gts = load_gt(os.path.join(label_dir,
                                   os.path.splitext(os.path.basename(f))[0] + '.txt'), w, h)
        dets = [[float(a.corners[:, 0].min()), float(a.corners[:, 1].min()),
                 float(a.corners[:, 0].max()), float(a.corners[:, 1].max())] for a in armors]
        used = set()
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
    arr = np.asarray(times)
    return {
        'model': model_path, 'backend': backend, 'imgsz': imgsz, 'frames': len(files),
        'median_ms': round(float(np.median(arr)), 2),
        'mean_ms': round(float(arr.mean()), 2),
        'p95_ms': round(float(np.percentile(arr, 95)), 2),
        'min_ms': round(float(arr.min()), 2), 'max_ms': round(float(arr.max()), 2),
        'tp': tp, 'fp': fp, 'fn': fnn,
        'precision': round(tp / max(tp + fp, 1), 3),
        'recall': round(tp / max(tp + fnn, 1), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--backend', default='openvino', choices=['openvino', 'onnx'])
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--val-dir', default=os.path.join(REPO, 'vision', 'train', 'dataset', 'images', 'val'))
    ap.add_argument('--label-dir', default=os.path.join(REPO, 'vision', 'train', 'dataset', 'labels', 'val'))
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--json', default='')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.val_dir, '*.png')))
    if not files:
        sys.exit(f'验证集为空: {args.val_dir}')
    r = bench(args.model, args.backend, args.imgsz, files, args.label_dir, args.warmup)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(r, fh, ensure_ascii=False, indent=2)
        print(f'JSON → {args.json}')


if __name__ == '__main__':
    main()
