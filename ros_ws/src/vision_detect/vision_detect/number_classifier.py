"""装甲板号码分类（路线 A 的轻量方案，无训练数据）

做法：把装甲板四角点透视校正成 120×110 → 取板内区域亮度的 Otsu 二值图 →
缩成 32×32 归一化 → 与「把数字渲染在同样尺寸板上」的模板做归一化互相关。

为什么不用"先抠数字轮廓再匹配"：仿真里号码几乎占满整板、贴边，抠轮廓会和板边粘连；
把整块板当模板反而稳定（实测同一目标 42 帧全部一致判为 '3'）。

局限（写进 README）：
- 模板用 OpenCV 字体渲染，和仿真字体不完全一致，相关系数偏低（实测正确类 ~0.16，
  次优 ~0.12），所以用「相对优势」判据而不是绝对阈值；
- 多位数（如 13）目前不支持，会给出 'armor'；
- 置信度不足时返回 'armor'（宁缺毋滥）。路线 B（YOLO）会直接输出类别，届时替换本模块。
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

PLATE_W, PLATE_H = 120, 110
INNER = (8, 102, 12, 108)   # y0,y1,x0,x1 板内区域（避开板边与灯条）
GLYPH = (32, 32)
FONTS = [cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX,
         cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX]

_TEMPLATES = None


def _norm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    a = a - a.mean()
    n = np.linalg.norm(a)
    return a / (n if n > 1e-6 else 1.0)


def _bin_center(cen: np.ndarray) -> np.ndarray:
    _, b = cv2.threshold(cen, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.resize(b, GLYPH, interpolation=cv2.INTER_AREA)


def _build_templates():
    global _TEMPLATES
    if _TEMPLATES is not None:
        return _TEMPLATES
    y0, y1, x0, x1 = INNER
    tpl = {}
    for d in '0123456789':
        variants = []
        for f in FONTS:
            for scale, thick in ((3.0, 7), (3.2, 8), (3.4, 8)):
                canvas = np.zeros((PLATE_H, PLATE_W), np.uint8)
                cv2.putText(canvas, d, (x0 + 2, y1 - 4), f, scale, 255, thick, cv2.LINE_AA)
                variants.append(_norm(_bin_center(canvas[y0:y1, x0:x1])))
        tpl[d] = variants
    _TEMPLATES = tpl
    return tpl


def warp_plate(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    dst = np.array([[0, 0], [PLATE_W - 1, 0], [PLATE_W - 1, PLATE_H - 1], [0, PLATE_H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    return cv2.warpPerspective(img, M, (PLATE_W, PLATE_H))


def classify_number(img: np.ndarray, corners: np.ndarray,
                    min_score: float = 0.08, min_margin: float = 0.015) -> Tuple[str, float]:
    """返回 (label, score)。识别不出时返回 ('armor', 0.0)。"""
    tpl = _build_templates()
    y0, y1, x0, x1 = INNER
    plate = warp_plate(img, corners)
    v = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)[..., 2]
    glyph = _norm(_bin_center(v[y0:y1, x0:x1]))

    scores = []
    for d, variants in tpl.items():
        best = max(float((glyph * t).sum()) for t in variants)
        scores.append((best, d))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    if best[0] < min_score or (best[0] - second[0]) < min_margin:
        return 'armor', 0.0
    return best[1], best[0]
