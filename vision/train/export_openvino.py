#!/usr/bin/env python3
"""路线 B 模型导出：best.pt → ONNX → OpenVINO IR(FP32) → NNCF INT8。

一条命令复现整条链路（历史教训：ultralytics 导出会偷偷把 numpy 升到 2.x，
把 cv_bridge 打炸 —— 本脚本前后都会检查并在必要时自动降回 1.26.4）。

用法：
  python3 vision/train/export_openvino.py                       # 全流程
  python3 vision/train/export_openvino.py --skip-onnx           # 只做 IR
  python3 vision/train/export_openvino.py --calib-count 300     # 改标定图数量
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W_DIR = os.path.join(HERE, 'runs', 'armor_pose', 'weights')
GOOD_NUMPY = '1.26.4'


def numpy_guard(stage: str):
    """ultralytics 的 ONNX 导出会顺带升级 numpy；发现变了就立刻降回来。"""
    cur = np.__version__
    if cur == GOOD_NUMPY:
        print(f'[numpy] {stage}: {cur} OK')
        return
    print(f'[numpy] {stage}: {cur} != {GOOD_NUMPY} → 正在降回（cv_bridge 依赖 1.x）')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--quiet',
                    f'numpy=={GOOD_NUMPY}'], check=True)
    r = subprocess.run([sys.executable, '-c',
                        'import numpy, cv_bridge; print(numpy.__version__, "cv_bridge OK")'],
                       capture_output=True, text=True)
    print(f'[numpy] 修复后: {r.stdout.strip() or r.stderr.strip()}')


def letterbox(img, new=640):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new, new, 3), 114, np.uint8)
    dx, dy = (new - nw) // 2, (new - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=os.path.join(W_DIR, 'best.pt'))
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--calib-count', type=int, default=200)
    ap.add_argument('--calib-glob', default=os.path.join(HERE, 'dataset', 'images', 'train', '*.png'))
    ap.add_argument('--skip-onnx', action='store_true')
    ap.add_argument('--skip-int8', action='store_true')
    ap.add_argument('--out-prefix', default='armor_pose')
    args = ap.parse_args()

    numpy_guard('起点')
    os.makedirs(W_DIR, exist_ok=True)
    onnx_path = os.path.join(W_DIR, 'best.onnx')
    fp32_xml = os.path.join(W_DIR, f'{args.out_prefix}.xml')
    int8_xml = os.path.join(W_DIR, f'{args.out_prefix}_int8.xml')

    # ---------- 1) ONNX ----------
    if not args.skip_onnx:
        from ultralytics import YOLO
        print(f'[1/3] 导出 ONNX: {args.weights} → {onnx_path}')
        YOLO(args.weights).export(format='onnx', imgsz=args.imgsz, dynamic=False)
        if not os.path.exists(onnx_path):
            sys.exit(f'ONNX 导出失败，未生成 {onnx_path}')
        numpy_guard('ONNX 导出后')

    # ---------- 2) IR FP32 ----------
    import openvino as ov
    print(f'[2/3] ONNX → OpenVINO IR(FP32): {fp32_xml}')
    model = ov.convert_model(onnx_path)
    ov.save_model(model, fp32_xml)
    print(f'      input={model.input(0).partial_shape} output={model.output(0).partial_shape}')

    # ---------- 3) NNCF INT8 ----------
    if not args.skip_int8:
        import nncf
        files = sorted(glob.glob(args.calib_glob))[:args.calib_count]
        if not files:
            sys.exit(f'标定图为空: {args.calib_glob}')
        inp_name = model.input(0).get_any_name()

        def calib():
            for f in files:
                img = cv2.imread(f)
                if img is None:
                    continue
                lb = letterbox(img, args.imgsz)
                x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
                yield {inp_name: x}

        print(f'[3/3] NNCF INT8 量化（{len(files)} 张标定图）→ {int8_xml}')
        q = nncf.quantize(model, nncf.Dataset(calib()), subset_size=len(files))
        ov.save_model(q, int8_xml)
        print(f'      {os.path.getsize(int8_xml)/1e6:.1f} MB')

    for p in (onnx_path, fp32_xml, int8_xml):
        if os.path.exists(p):
            print(f'  ✓ {p}  {os.path.getsize(p)/1e6:.2f} MB')
    print('\n下一步：python3 vision/eval/bench_compare.py --specs A B-onnx B-ov-fp32 B-ov-int8')


if __name__ == '__main__':
    main()