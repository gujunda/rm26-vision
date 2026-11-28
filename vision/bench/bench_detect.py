#!/usr/bin/env python3
"""检测基准：给任意检测器打分（精度 + 耗时），结果写 JSON + 控制台表格。

检测器接口（--detector 模块:函数）：
    def detect(img_bgr: np.ndarray, cfg: dict) -> list[dict]
        # 每个元素: {"bbox": [x1,y1,x2,y2], "cls": "small"|"large"|..., "color": "red"|"blue", "conf": float}
        # bbox 一律用像素 xyxy；cls/color/conf 可缺省。

用法：
  bash vision/bench/bench_detect.sh --detector vision.detect.detector:detect \
      --labels vision/data/frames/A_static/labels.json
  # 用 GT 当检测器自检（验证匹配/指标代码，不代表检测器性能）：
  bash vision/bench/bench_detect.sh --detector vision.bench.oracle_detector:detect \
      --labels vision/data/frames/A_static/labels.json

口径（重要）：
  * 解码（cv2.imread）和检测（detect 调用）分开计时；中位数/P95 都按单帧统计。
  * "帧率"给 detect-only 和端到端（解码+检测）两个数字 —— 别只报检测耗时。
  * 匹配用 IoU>0.5 的贪心匹配；默认类别无关（class-agnostic），另给类别感知 P/R/F1。
  * ignore=True 的 GT（出画/背面/遮挡）不参与评分。
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np


def load_detector(spec):
    if ":" not in spec:
        sys.exit(f"!! --detector 需要 module:function，收到 {spec}")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        sys.exit(f"!! {spec} 不可调用")
    return fn


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def match(gt, det, thr):
    """贪心 IoU 匹配。gt/det 都是 list of dict（含 bbox）。返回 (tp, matched_pairs)。"""
    pairs = []
    for i, g in enumerate(gt):
        for j, d in enumerate(det):
            v = iou(g["bbox"], d["bbox"])
            if v >= thr:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_g, used_d = set(), set()
    tp = []
    for v, i, j in pairs:
        if i in used_g or j in used_d:
            continue
        used_g.add(i)
        used_d.add(j)
        tp.append((i, j, v))
    return tp


def norm_dets(raw, W, H):
    """统一检测输出：支持 dict(bbox) 或带 .corners 的对象；也支持 (list, debug) 元组。"""
    if isinstance(raw, tuple) and raw:
        raw = raw[0]
    out = []
    for d in raw or []:
        if isinstance(d, dict):
            b = d.get("bbox")
            corners = d.get("corners")
            cls = d.get("cls") or d.get("class") or d.get("label") or "unknown"
            color = d.get("color", "unknown")
            conf = float(d.get("conf", d.get("score", 1.0)))
        else:
            corners = getattr(d, "corners", None)
            b = getattr(d, "bbox", None)
            cls = getattr(d, "label", None) or getattr(d, "cls", None) or "unknown"
            color = getattr(d, "color", "unknown")
            conf = float(getattr(d, "score", 1.0) or 1.0)
        if corners is not None and b is None:
            try:
                import numpy as _np
                c = _np.asarray(corners, dtype=float).reshape(-1, 2)
                b = [float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())]
            except Exception:
                continue
        try:
            b = [float(x) for x in b]
        except Exception:
            continue
        if len(b) != 4:
            continue
        b[0], b[2] = min(b[0], b[2]), max(b[0], b[2])
        b[1], b[3] = min(b[1], b[3]), max(b[1], b[3])
        out.append({"bbox": b, "cls": cls, "color": color, "conf": conf})
    return out


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=None, help="autolabel_tf.py 输出的 labels.json")
    ap.add_argument("--frames", default=None, help="帧目录（默认取 labels.meta 同级目录）")
    ap.add_argument("--detector", default=None, help="module:function")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out-dir", default=None, help="结果目录（默认 vision/bench/results）")
    ap.add_argument("--tag", default="", help="结果文件名后缀/标签")
    ap.add_argument("--no-gt", action="store_true", help="只测耗时（GT 为空也可跑）")
    ap.add_argument("--selftest", action="store_true", help="用合成框验证匹配/指标代码，不读图")
    args = ap.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(
        args.out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")))
    os.makedirs(out_dir, exist_ok=True)

    if args.selftest:
        # 3 个固定用例，断言指标代码本身正确
        cases = [
            ("perfect", [{"bbox": [10, 10, 60, 60]}], [{"bbox": [10, 10, 60, 60]}], (1.0, 1.0)),
            ("shifted-out", [{"bbox": [10, 10, 60, 60]}], [{"bbox": [200, 200, 250, 250]}], (0.0, 0.0)),
            ("half", [{"bbox": [10, 10, 60, 60]}, {"bbox": [100, 100, 160, 160]}],
             [{"bbox": [12, 12, 58, 58]}], (1.0, 0.5)),
        ]
        ok = True
        for name, gt, det, (ep, er) in cases:
            tp = match(gt, det, args.iou)
            p = len(tp) / max(len(det), 1)
            r = len(tp) / max(len(gt), 1)
            good = abs(p - ep) < 1e-9 and abs(r - er) < 1e-9
            ok = ok and good
            print(f"[selftest] {name:12s} precision={p:.3f} recall={r:.3f} "
                  f"(expect {ep:.1f}/{er:.1f}) {'PASS' if good else 'FAIL'}")
        print("[selftest] PASS" if ok else "[selftest] FAIL")
        return

    if not args.labels or not args.detector:
        sys.exit("!! 需要 --labels 和 --detector（或用 --selftest）")
    labels_path = os.path.abspath(os.path.expanduser(args.labels))
    lab = json.load(open(labels_path))
    frames_dir = os.path.abspath(os.path.expanduser(
        args.frames or os.path.dirname(labels_path)))
    W = lab["image"]["width"]
    H = lab["image"]["height"]
    frames = lab["frames"]
    if args.limit:
        frames = frames[: args.limit]
    detect = load_detector(args.detector)

    import cv2
    dec_ms, det_ms, e2e_ms = [], [], []
    tp_total = fp_total = fn_total = 0
    cls_tp = cls_fp = cls_fn = 0
    n_frames = n_gt = n_det = 0
    per_frame = []
    t_all0 = time.perf_counter()
    for fi, fr in enumerate(frames):
        path = os.path.join(frames_dir, fr["file"])
        t0 = time.perf_counter()
        img = cv2.imread(path)
        t1 = time.perf_counter()
        if img is None:
            print(f"!! 读图失败: {path}")
            continue
        gt = [] if args.no_gt else [l for l in fr.get("labels", []) if not l["ignore"]]
        cfg = {"frame_index": fr["index"], "meta": {"bag": lab.get("bag"), "camera": fr.get("camera")},
               "gt": gt, "width": W, "height": H}
        det_raw = detect(img, cfg)
        t2 = time.perf_counter()
        det = norm_dets(det_raw, W, H)
        d_ms = (t1 - t0) * 1000.0
        x_ms = (t2 - t1) * 1000.0
        if fi >= args.warmup:
            dec_ms.append(d_ms)
            det_ms.append(x_ms)
            e2e_ms.append(d_ms + x_ms)
        tp = match(gt, det, args.iou)
        tp_total += len(tp)
        fp_total += len(det) - len(tp)
        fn_total += len(gt) - len(tp)
        # 类别感知（只在双方都有 cls 时统计）
        gt_cls = [g.get("cls", "unknown") for g in gt]
        for i, j, _ in tp:
            if gt_cls[i] != det[j]["cls"]:
                cls_fp += 1
                cls_fn += 1
        n_frames += 1
        n_gt += len(gt)
        n_det += len(det)
        per_frame.append({"file": fr["file"], "gt": len(gt), "det": len(det), "tp": len(tp)})

    precision = tp_total / max(tp_total + fp_total, 1)
    recall = tp_total / max(tp_total + fn_total, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    result = {
        "schema": "rm-vision-bench/1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "detector": args.detector,
        "labels": labels_path,
        "iou_thr": args.iou,
        "frames": n_frames,
        "gt_total": n_gt,
        "det_total": n_det,
        "metrics": {
            "tp": tp_total, "fp": fp_total, "fn": fn_total,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "class_mismatch": cls_fp,
        },
        "timing_ms": {
            "decode": {"mean": round(float(np.mean(dec_ms)), 2), "median": round(pct(dec_ms, 50), 2),
                        "p95": round(pct(dec_ms, 95), 2)},
            "detect": {"mean": round(float(np.mean(det_ms)), 2), "median": round(pct(det_ms, 50), 2),
                        "p95": round(pct(det_ms, 95), 2)},
            "end2end": {"mean": round(float(np.mean(e2e_ms)), 2), "median": round(pct(e2e_ms, 50), 2),
                         "p95": round(pct(e2e_ms, 95), 2)},
        },
        "fps": {
            "detect_only": round(1000.0 / max(pct(det_ms, 50), 1e-6), 1),
            "end2end": round(1000.0 / max(pct(e2e_ms, 50), 1e-6), 1),
        },
        "wall_s": round(time.perf_counter() - t_all0, 2),
        "per_frame": per_frame,
    }
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    out = os.path.join(out_dir, f"{stamp}{tag}.json")
    with open(out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    print("============================================================")
    print(f" detector: {args.detector}")
    print(f" frames={n_frames}  GT={n_gt}  DET={n_det}  IoU>={args.iou}")
    print(f" TP={tp_total} FP={fp_total} FN={fn_total}  "
          f"precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}")
    print(f" decode   median={pct(dec_ms,50):.2f}ms  p95={pct(dec_ms,95):.2f}ms")
    print(f" detect   median={pct(det_ms,50):.2f}ms  p95={pct(det_ms,95):.2f}ms  "
          f"-> detect-only {1000.0/max(pct(det_ms,50),1e-6):.1f} FPS")
    print(f" end2end  median={pct(e2e_ms,50):.2f}ms  p95={pct(e2e_ms,95):.2f}ms  "
          f"-> {1000.0/max(pct(e2e_ms,50),1e-6):.1f} FPS")
    print(f" results: {out}")
    print("============================================================")


if __name__ == "__main__":
    main()
