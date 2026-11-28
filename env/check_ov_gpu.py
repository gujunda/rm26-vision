#!/usr/bin/env python3
"""CPU vs GPU 正确性对比：20 张 val 帧，同输入，比较检出数/框/4 角点偏差（模型 640 坐标）。"""
import glob, time, numpy as np, cv2, openvino as ov

M = 'vision/train/runs/armor_pose/weights/armor_pose.xml'
files = sorted(glob.glob('vision/train/dataset/images/val/*'))[:20]
c = ov.Core()
mc, mg = c.compile_model(M, 'CPU'), c.compile_model(M, 'GPU')

def pre(f):
    img = cv2.resize(cv2.imread(f), (640, 640))
    return img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

def decode(raw, conf_th=0.25, iou_th=0.5):
    p = raw[0]
    boxes = p[:4].T.copy(); conf = p[4].copy(); kp = p[5:].T.reshape(-1, 4, 3)
    m = conf > conf_th
    boxes, conf, kp = boxes[m], conf[m], kp[m]
    xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                     boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
    keep = []
    order = np.argsort(-conf)
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        a = xyxy[i]; rest = xyxy[order[1:]]
        xx1 = np.maximum(a[0], rest[:, 0]); yy1 = np.maximum(a[1], rest[:, 1])
        xx2 = np.minimum(a[2], rest[:, 2]); yy2 = np.minimum(a[3], rest[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = (a[2] - a[0]) * (a[3] - a[1]) + (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1]) - inter
        iou = inter / np.maximum(area, 1e-9)
        order = order[1:][iou < iou_th]
    keep = np.array(keep, int)
    return xyxy[keep], conf[keep], kp[keep]

def match(a, b):
    """按框中心最近匹配，返回配对索引。"""
    if len(a) == 0 or len(b) == 0: return []
    ca = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], 1)
    cb = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2)
    out = []
    for i in np.argsort(d.min(1)):
        j = int(d[i].argmin())
        if d[i, j] < 60 and j not in [o[1] for o in out]: out.append((int(i), j))
    return out

max_dev, rows = 0.0, []
for f in files:
    x = pre(f)
    oc = mc(x)[0]; og = mg(x)[0]
    bc, _, kc = decode(oc); bg, _, kg = decode(og)
    pairs = match(bc, bg)
    dev = max([np.abs(kc[i, :, :2] - kg[j, :, :2]).max() for i, j in pairs], default=0.0)
    raw = np.abs(oc - og).max()
    max_dev = max(max_dev, dev)
    rows.append((f.split('/')[-1], len(bc), len(bg), len(pairs), round(float(dev), 3), round(float(raw), 4)))
print(f"{'frame':38s} {'CPU':>4} {'GPU':>4} {'match':>5} {'max_corner_px':>13} {'raw_diff':>9}")
for r in rows: print(f"{r[0]:38s} {r[1]:4d} {r[2]:4d} {r[3]:5d} {r[4]:13.3f} {r[5]:9.4f}")
print(f"\nOVERALL max corner deviation = {max_dev:.3f} px (threshold 2.0)  → {'PASS' if max_dev <= 2 else 'FAIL'}")

# 并发负载下的相对倍率（仅参考）
for name, m in (('CPU', mc), ('GPU', mg)):
    x = pre(files[0])
    for _ in range(5): m(x)
    ts = []
    for _ in range(20):
        t = time.perf_counter(); m(x); ts.append((time.perf_counter() - t) * 1000)
    print(f"{name} 20 iters: median={np.median(ts):.2f} ms p95={np.percentile(ts,95):.2f} ms")
