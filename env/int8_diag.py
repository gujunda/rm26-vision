#!/usr/bin/env python3
"""INT8 精度损失定位（只读 vision/，不改）：
60 帧 val 集、同口径 IoU≥0.5，对比 OpenVINO FP32 vs INT8：
  1) 同一目标 4 角点最大偏差（px，中位/P95）—— 判断是否整体内缩/偏移
  2) raw score 分布（中位/P10、Δ）—— 判断是否被压到 conf=0.25 附近
  3) FP 归因：重复框 / near-miss / spurious；并做「角点框二次 NMS」看能否救回精度
输出 env/results/int8_diag.json + 终端摘要。
"""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, 'vision/eval')
sys.path.insert(0, 'ros_ws/src/vision_detect')
from vision.eval.bench_compare import iou, load_gt, armor_boxes  # noqa
from vision.detect import yolo_detector as yd  # noqa

W = 'vision/train/runs/armor_pose/weights'
VAL = 'vision/train/dataset/images/val'
LBL = 'vision/train/dataset/labels/val'
files = sorted(glob.glob(os.path.join(VAL, '*.png')))
THR = 0.5

def match(src, dst, thr=THR):
    pairs, used = [], set()
    cand = sorted(((iou(s, d), i, j) for i, s in enumerate(src)
                   for j, d in enumerate(dst)), key=lambda t: -t[0])
    for v, i, j in cand:
        if v < thr or j in used or any(i == p[0] for p in pairs):
            continue
        pairs.append((i, j, v)); used.add(j)
    return pairs

def cdev(a, b):
    best = 1e9
    for k in range(4):
        c = np.roll(b, k, axis=0)
        best = min(best, float(np.linalg.norm(a - c, axis=1).max()))
    return best

def st(x):
    x = np.asarray(x, float)
    return {'n': int(len(x)), 'median': round(float(np.median(x)), 3) if len(x) else None,
            'p10': round(float(np.percentile(x, 10)), 3) if len(x) else None,
            'p95': round(float(np.percentile(x, 95)), 3) if len(x) else None,
            'min': round(float(x.min()), 3) if len(x) else None,
            'max': round(float(x.max()), 3) if len(x) else None}

frames = []
for f in files:
    im = cv2.imread(f); h, w = im.shape[:2]
    a32 = yd.detect(im, model_path=os.path.join(W, 'armor_pose.xml'), backend='openvino')[0]
    a8 = yd.detect(im, model_path=os.path.join(W, 'armor_pose_int8.xml'), backend='openvino')[0]
    b32, b8 = armor_boxes(a32), armor_boxes(a8)
    gts = load_gt(os.path.join(LBL, os.path.splitext(os.path.basename(f))[0] + '.txt'), w, h)
    frames.append({'file': os.path.basename(f), 'gts': gts, 'b32': b32, 'b8': b8,
                   'a32': a32, 'a8': a8, 'm32': match(b32, gts), 'm8': match(b8, gts)})

# ---- 1) 两模型互相匹配 + 角点偏差（全部配对 & 同一 GT 的真目标） ----
pairs, true_pairs = [], []
for fr in frames:
    mm = match(fr['b32'], fr['b8'])
    gt32 = {i: j for i, j, _ in fr['m32']}   # fp32 det idx -> gt idx
    gt8 = {j: k for j, k, _ in fr['m8']}     # int8 det idx -> gt idx
    for i, j, v in mm:
        rec = {'file': fr['file'], 'iou': round(v, 3),
               'corner_max_dev_px': round(cdev(fr['a32'][i].corners, fr['a8'][j].corners), 3),
               'score32': round(float(fr['a32'][i].score), 4),
               'score8': round(float(fr['a8'][j].score), 4)}
        pairs.append(rec)
        if i in gt32 and j in gt8 and gt32[i] == gt8[j]:
            true_pairs.append(rec)

# ---- 2) FP 归因（INT8）：与 INT8 自己 TP 的角点框 IoU≥0.5 记为重复 ----
fp8 = {'dup': 0, 'near': 0, 'spur': 0, 'scores': [], 'scores_dup': []}
for fr in frames:
    tp8 = {i for i, _, _ in fr['m8']}
    for k, bx in enumerate(fr['b8']):
        if k in tp8:
            continue
        s = float(fr['a8'][k].score); fp8['scores'].append(s)
        best_tp = max([iou(bx, fr['b8'][j]) for j in tp8], default=0.0)
        best_gt = max([iou(bx, g) for g in fr['gts']], default=0.0)
        if best_tp >= 0.5:
            fp8['dup'] += 1; fp8['scores_dup'].append(s)
        elif best_gt >= 0.25:
            fp8['near'] += 1
        else:
            fp8['spur'] += 1

# ---- 3) 角点框二次 NMS 后 INT8 的 TP/FP/FN（能否救回精度） ----
def nms_corner(boxes, scores, thr=0.5):
    order = np.argsort(scores)[::-1]; keep = []
    for i in order:
        ok = all(iou(boxes[i], boxes[j]) < thr for j in keep)
        if ok: keep.append(i)
    return keep

ded_tp = ded_fp = ded_fn = 0
for fr in frames:
    keep = nms_corner(fr['b8'], [float(a.score) for a in fr['a8']])
    b8d = [fr['b8'][k] for k in keep]
    md = match(b8d, fr['gts'])
    ded_tp += len(md); ded_fp += len(b8d) - len(md); ded_fn += len(fr['gts']) - len(md)

tp32 = sum(len(fr['m32']) for fr in frames); fp32 = sum(len(fr['b32']) - len(fr['m32']) for fr in frames)
tp8 = sum(len(fr['m8']) for fr in frames); fp8n = sum(len(fr['b8']) - len(fr['m8']) for fr in frames)
gtn = sum(len(fr['gts']) for fr in frames)

out = {
    'frames': len(frames), 'gt_total': gtn,
    'baseline': {'fp32': {'tp': tp32, 'fp': fp32, 'fn': gtn - tp32,
                          'p': round(tp32 / max(tp32 + fp32, 1), 3),
                          'r': round(tp32 / gtn, 3)},
                 'int8': {'tp': tp8, 'fp': fp8n, 'fn': gtn - tp8,
                          'p': round(tp8 / max(tp8 + fp8n, 1), 3),
                          'r': round(tp8 / gtn, 3)}},
    'matched_pairs': len(pairs), 'true_pairs': len(true_pairs),
    'corner_dev_px_all_pairs': st([r['corner_max_dev_px'] for r in pairs]),
    'corner_dev_px_true_pairs': st([r['corner_max_dev_px'] for r in true_pairs]),
    'score32_true': st([r['score32'] for r in true_pairs]),
    'score8_true': st([r['score8'] for r in true_pairs]),
    'score_delta_true': st([r['score32'] - r['score8'] for r in true_pairs]),
    'int8_fp_attribution': {'total': fp8n, 'duplicate_corner_iou_ge_0.5': fp8['dup'],
                            'near_miss_gt_iou_0.25_0.5': fp8['near'],
                            'spurious_lt_0.25': fp8['spur'],
                            'score_fp': st(fp8['scores']), 'score_dups': st(fp8['scores_dup'])},
    'int8_after_corner_nms_0.5': {'tp': ded_tp, 'fp': ded_fp, 'fn': ded_fn,
                                  'p': round(ded_tp / max(ded_tp + ded_fp, 1), 3),
                                  'r': round(ded_tp / gtn, 3)},
    'per_frame_counts': {'fp32': [len(fr['b32']) for fr in frames], 'int8': [len(fr['b8']) for fr in frames]},
    'pairs_detail': pairs,
}
os.makedirs('env/results', exist_ok=True)
json.dump(out, open('env/results/int8_diag.json', 'w'), ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in out.items() if k != 'pairs_detail'}, ensure_ascii=False, indent=1))
