"""路线 B 后端：把 vision/detect/yolo_detector.py（YOLOv8n-pose + OpenVINO INT8）
接进 ROS 节点，输出与路线 A 相同的契约：list[ArmorObs(corners(4,2), label, color, score)]。

yolo_detector.py 位于 <repo>/vision/detect/（不是 Python 包），这里把它所在的目录加进
sys.path 再按模块导入。detect()/draw_debug() 的签名与 vision_detect.detector 对齐，
detect_node 只按 backend 开关二选一，其余逻辑不变。
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
# _HERE = <repo>/ros_ws/src/vision_detect/vision_detect
# 往上 4 级回到 <repo>，再进 vision/detect
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir, os.pardir, os.pardir))
_DETECT_DIR = os.path.join(_ROOT, 'vision', 'detect')
if _DETECT_DIR not in sys.path:
    sys.path.insert(0, _DETECT_DIR)

import yolo_detector as _yd   # noqa: E402

CLASS_NAMES = list(_yd.CLASS_NAMES)


def detect(bgr: np.ndarray, cfg: Optional[dict] = None):
    """返回 (armors, debug)。签名与 vision_detect.detector.detect 一致。

    cfg 可含：
      backend    : 'openvino' | 'onnx' | 'auto'（默认 auto）
      model_path : 覆盖模型路径（默认用 yolo_detector 内置的 INT8 IR / ONNX）
      classes    : 覆盖类别名（默认按模型输出通道数自动取：单类 -> ['armor']，
                   多类 -> CLASS_NAMES[:nc]）
    """
    cfg = dict(cfg or {})
    return _yd.detect(bgr, cfg=cfg)


def draw_debug(bgr: np.ndarray, armors, debug, show_mask: bool = False) -> np.ndarray:
    """路线 B 的可视化：只画 4 角点框 + 标签/颜色/置信度（无灯条/掩码）。"""
    vis = bgr.copy()
    for a in armors:
        q = np.asarray(a.corners, dtype=np.int32)
        col = (255, 0, 0) if a.color == 'blue' else (0, 0, 255)
        cv2.polylines(vis, [q.reshape(-1, 1, 2)], True, col, 2)
        cv2.putText(vis, f'{a.size} {a.color[:1].upper()} {a.score:.2f} {a.label}',
                    (int(q[0][0]), int(q[0][1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return vis
