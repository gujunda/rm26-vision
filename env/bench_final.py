#!/usr/bin/env python3
"""正式纯推理基准：单进程单后端单模型（避免 GPU 多次编译的偶发 LLVM 冲突）。
用法: python3 env/bench_final.py --device CPU|GPU --model <xml> --iters 50 --out env/results
结果写 <out>/<ts>_<device>_<tag>.json，含 median/p95/min/max、条件（loadavg/nproc/时间/模型）。
"""
import argparse, glob, json, os, statistics, time
import cv2, numpy as np, openvino as ov

ap = argparse.ArgumentParser()
ap.add_argument('--device', required=True, choices=['CPU', 'GPU'])
ap.add_argument('--model', required=True)
ap.add_argument('--iters', type=int, default=50)
ap.add_argument('--frames', default='vision/data/frames/A_static')
ap.add_argument('--out', default='env/results')
a = ap.parse_args()

frames = sorted(glob.glob(a.frames + '/*.png'))[:8]
c = ov.Core()
props = {'INFERENCE_PRECISION_HINT': 'f16', 'PERFORMANCE_HINT': 'LATENCY'} if a.device == 'GPU' else {}
m = c.compile_model(a.model, a.device, props)
shape = m.input(0).shape
h, w = shape[-2:]
xs = [cv2.resize(cv2.imread(f), (w, h))[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
      for f in frames]
for _ in range(5): m(xs[0])
ts = []
for i in range(a.iters):
    t = time.perf_counter(); m(xs[i % len(xs)]); ts.append((time.perf_counter() - t) * 1000)
tag = os.path.basename(a.model).replace('armor_pose', '').strip('_.') or 'fp32'
rec = {'device': a.device, 'model': os.path.abspath(a.model), 'tag': tag, 'iters': a.iters,
       'median_ms': round(statistics.median(ts), 3), 'p95_ms': round(float(np.percentile(ts, 95)), 3),
       'min_ms': round(min(ts), 3), 'max_ms': round(max(ts), 3),
       'loadavg': [round(x, 2) for x in os.getloadavg()], 'nproc': os.cpu_count(),
       'numpy': np.__version__, 'openvino': ov.__version__,
       'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, f"{time.strftime('%Y%m%d_%H%M%S')}_{a.device}_{tag}.json")
json.dump(rec, open(path, 'w'), indent=2, ensure_ascii=False)
print(json.dumps(rec, ensure_ascii=False))
