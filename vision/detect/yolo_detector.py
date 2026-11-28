"""路线 B：YOLOv8-pose 四点关键点检测（ONNX Runtime / OpenVINO 双后端）

输出与路线 A 完全相同的契约：list[ArmorObs(corners(4,2), label, color, score)]。

后端选择（优先级从高到低）：
  1. detect(..., backend='onnx' | 'openvino')
  2. 环境变量 ARMOR_BACKEND
  3. auto：有 OpenVINO IR 就用 openvino，否则 onnx

模型默认路径：
  OpenVINO INT8 : vision/train/runs/armor_pose/weights/armor_pose_int8.xml
  OpenVINO FP32 : .../armor_pose.xml
  ONNX          : .../best.onnx

实测（i7-13700HX，640×640，纯推理中位）：
  onnxruntime FP32 ≈ 39.7 ms ｜ OpenVINO FP32 ≈ 14.6 ms ｜ **OpenVINO INT8 ≈ 6.1 ms**
（Intel 核显没走上：apt 源里没有 intel-opencl-icd / level-zero 包，OpenVINO 只枚举到 CPU。）
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'ros_ws', 'src', 'vision_detect'))
from vision_detect.detector import ArmorObs   # noqa: E402

# 多类别表（与 vision/train/prepare_dataset.py:40 的 CLASS_NAMES 一致）
CLASS_NAMES = ['B1', 'B2', 'B3', 'B4', 'B5', 'B7', 'R1', 'R2', 'R3', 'R4', 'R5', 'R7']

HERE = _HERE
ROOT = _ROOT
W_DIR = os.path.join(ROOT, 'vision', 'train', 'runs', 'armor_pose', 'weights')
DEFAULT_OV = os.path.join(W_DIR, 'armor_pose_int8.xml')
DEFAULT_OV_FP32 = os.path.join(W_DIR, 'armor_pose.xml')
DEFAULT_ONNX = os.path.join(W_DIR, 'best.onnx')

_CACHE = {}


def _pick_backend(backend: Optional[str]) -> str:
    b = backend or os.environ.get('ARMOR_BACKEND') or 'auto'
    if b == 'auto':
        return 'openvino' if os.path.exists(DEFAULT_OV) else 'onnx'
    return b


def _load(backend: str, path: str):
    key = (backend, path)
    if key in _CACHE:
        return _CACHE[key]
    if not os.path.exists(path):
        raise FileNotFoundError(f'模型不存在: {path}')
    if backend == 'openvino':
        import openvino as ov
        m = ov.Core().read_model(path)
        if os.environ.get('ARMOR_OV_U8', '1') != '0':
            # 把 BGR→RGB、/255、HWC→CHW 挪进计算图：手工预处理 2.35 ms → 图内 0.7 ms
            # （和 JLU 26 赛季的部署方式一致：u8 NHWC 输入 + PrePostProcessor）
            ppp = ov.preprocess.PrePostProcessor(m)
            i = ppp.input()
            i.tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout('NHWC')) \
                .set_color_format(ov.preprocess.ColorFormat.BGR)
            i.model().set_layout(ov.Layout('NCHW'))
            i.preprocess().convert_element_type(ov.Type.f32) \
                .convert_color(ov.preprocess.ColorFormat.RGB).scale(255.0)
            m = ppp.build()
        cm = ov.Core().compile_model(m, 'CPU', {'PERFORMANCE_HINT': 'LATENCY'})
        item = ('openvino', cm, cm.output(0))
    else:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        item = ('onnx', sess, sess.get_inputs()[0].name)
    _CACHE[key] = item
    return item


def _letterbox(img, new=640):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new, new, 3), 114, np.uint8)
    dx, dy = (new - nw) // 2, (new - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas, r, dx, dy


def _nms(boxes, scores, iou_thr=0.45):
    idx = cv2.dnn.NMSBoxes([list(map(float, b)) for b in boxes],
                           [float(s) for s in scores], 0.25, iou_thr)
    return list(np.array(idx).reshape(-1)) if len(idx) else []


def _color_of(img, corners) -> str:
    # 只在装甲板外接矩形（含边距）里做 HSV：整帧 1440×1080 转 HSV 要 3-5 ms，
    # 这块是端到端延迟的主要来源之一，裁剪后开销降到 0.1 ms 量级。
    x1, y1 = np.floor(corners.min(0)).astype(int) - 4
    x2, y2 = np.ceil(corners.max(0)).astype(int) + 5
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, img.shape[1]), min(y2, img.shape[0])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return 'unknown'
    roi = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    local = corners.copy()
    local[:, 0] -= x1
    local[:, 1] -= y1
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask, [local.astype(np.int32)], 255)
    sel = (mask > 0) & (hsv[..., 1] > 110) & (hsv[..., 2] > 90)
    if sel.sum() < 10:
        return 'unknown'
    h = hsv[..., 0][sel]
    red = ((h <= 25) | (h >= 160)).sum()
    blue = ((h >= 95) & (h <= 130)).sum()
    if red > blue * 1.2:
        return 'red'
    if blue > red * 1.2:
        return 'blue'
    return 'unknown'


def detect(img: np.ndarray, cfg: Optional[dict] = None,
           model_path: Optional[str] = None, backend: Optional[str] = None):
    """返回 (armors, debug)。签名与路线 A 的 detect 一致，bench 可以直接对换。"""
    cfg = cfg or {}
    be = _pick_backend(backend if backend is not None else cfg.get('backend'))
    if model_path is None:
        model_path = cfg.get('model_path') or (DEFAULT_OV if be == 'openvino' else DEFAULT_ONNX)
    kind, sess, inp = _load(be, model_path)

    h0, w0 = img.shape[:2]
    lb, r, dx, dy = _letterbox(img)
    if kind == 'onnx':
        x = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = sess.run(None, {inp: x})[0]        # (1, 17, 8400)
    else:
        # u8 NHWC BGR 直接喂进去，颜色/缩放都在图内完成
        out = sess(np.ascontiguousarray(lb[None]))[inp]   # OpenVINO: inp 是 output port
    pred = out[0].T                              # (8400, 4 + nc + 12)
    ncol = pred.shape[1]
    nc = ncol - 4 - 12                           # 单类=1；多类=类数（如 3）
    names = cfg.get('classes') or (['armor'] if nc == 1 else CLASS_NAMES[:nc])

    # 向量化筛选：8400 行 Python 循环约 5-8 ms，改 numpy 掩码后 <0.5 ms
    cls_scores = pred[:, 4:4 + nc]
    cls_idx = cls_scores.argmax(axis=1)
    conf = cls_scores.max(axis=1)
    mask = conf >= 0.25
    pred, conf, cls_idx = pred[mask], conf[mask], cls_idx[mask]
    kp_all = pred[:, 4 + nc:4 + nc + 12].reshape(-1, 4, 3)
    vis_ok = (kp_all[:, :, 2] >= 0.2).all(axis=1)
    pred, kp_all, cls_idx, conf = pred[vis_ok], kp_all[vis_ok], cls_idx[vis_ok], conf[vis_ok]
    if len(pred) == 0:
        return [], {'backend': be, 'model': model_path, 'boxes': [], 'scores': []}

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
    scores = conf
    kpts = kp_all[:, :, :2]

    keep = _nms(boxes, scores)
    # 角点框二次 NMS：INT8 下 bbox 回归与关键点回归会轻微不一致，同一块装甲可能出现两个框
    # （bbox IoU 0.41 逃过 0.45 的 NMS，但角点框 IoU 0.74）—— 实测 FP 56→33、P 0.742→0.830，
    # TP 不变、FP32 无影响（依据 env/int8-diag.md）。
    if len(keep) > 1:
        kb, ks = [], []
        for i in keep:
            p = kpts[i]
            (x1, y1), (x2, y2) = p.min(0), p.max(0)
            kb.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
            ks.append(float(scores[i]))
        idx2 = _nms(kb, ks, 0.5)
        if idx2:
            keep = [keep[j] for j in idx2]

    armors: List[ArmorObs] = []
    for i in keep:
        pts = kpts[i].copy()
        pts[:, 0] = (pts[:, 0] - dx) / r
        pts[:, 1] = (pts[:, 1] - dy) / r
        pts[:, 0] = np.clip(pts[:, 0], 0, w0 - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h0 - 1)
        nm = names[int(cls_idx[i])] if int(cls_idx[i]) < len(names) else 'armor'
        armors.append(ArmorObs(corners=pts.astype(np.float32), label=nm,
                               color=_color_of(img, pts), score=float(scores[i]),
                               size='large' if nm == 'B1' else 'small'))
    armors.sort(key=lambda a: -cv2.contourArea(a.corners.astype(np.float32)))
    return armors, {'backend': be, 'model': model_path, 'boxes': boxes, 'scores': scores}