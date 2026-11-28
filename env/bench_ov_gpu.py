#!/usr/bin/env python3
"""OpenVINO 纯推理基准：同一批真实帧，CPU vs GPU，median/P95（不含预处理/解码/画图）。
用法: python3 env/bench_ov_gpu.py [model.xml] [iters] [frames_dir]
"""
import glob, statistics, sys, time
import cv2, numpy as np, openvino as ov

model = sys.argv[1] if len(sys.argv) > 1 else "vision/train/runs/armor_pose/weights/armor_pose.xml"
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 50
fdir = sys.argv[3] if len(sys.argv) > 3 else "vision/data/frames/A_static"
frames = sorted(glob.glob(fdir + "/*.png"))[:4]
c = ov.Core()
imgs = [cv2.imread(f) for f in frames]
print("model:", model, "| frames:", len(imgs), "| iters:", iters)
for dev in ("CPU", "GPU"):
    if dev not in c.available_devices:
        print(f"{dev}: N/A (available={c.available_devices})"); continue
    m = c.compile_model(model, dev)
    shape = m.input(0).shape
    h, w = shape[-2:]
    x = cv2.resize(imgs[0], (w, h))[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    for _ in range(5): m(x)  # warmup
    ts = []
    for i in range(iters):
        x = cv2.resize(imgs[i % len(imgs)], (w, h))[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        t = time.perf_counter(); m(x); ts.append((time.perf_counter() - t) * 1000)
    print(f"{dev}: median={statistics.median(ts):.2f} ms  p95={np.percentile(ts,95):.2f} ms  "
          f"mean={statistics.mean(ts):.2f} ms  n={len(ts)}")
