"""S1 识别：传统灯条几何法（主路线 A）

输入 BGR 图（1440x1080 或任意），输出装甲板列表：
  Armor(corners[4,2] 左上→右上→右下→左下, label, color, score)

设计参考：chenjunnn/rm_auto_aim armor_detector（灰度/颜色二值化 → 灯条 minAreaRect 筛选
→ 灯条配对 → 小/大装甲判定），针对本仿真器的暗场 + 自发光灯条做了两处适配：
  1) 用 HSV 色相门限而不是灰度阈值（本仿真只有两组发光色：橙红 10–20°、蓝 100–110°）；
  2) 先降采样做候选搜索，再在原图 ROI 里精修（对应 I2 的 8 ms 预算）。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------- 数据结构
@dataclass
class LightBar:
    cx: float
    cy: float
    length: float          # 长边
    width: float           # 短边
    tilt: float            # 长边与竖直方向夹角（度）
    top: Tuple[float, float]
    bottom: Tuple[float, float]
    color: str             # 'red' | 'blue'
    box: np.ndarray = field(default=None)


@dataclass
class ArmorObs:
    """S1 输出契约（与考核文档一致）：

        ArmorObs(
            corners: np.ndarray,   # (4,2)，顺序固定：左上→右上→右下→左下
            label:   str,          # 'Sentry'|'1'|'2'|'3'|'4'|'5'|'Outpost'|'Base'
            color:   str,          # 'red'|'blue'
            score:   float,        # 置信度 0-1
        )

    `size`（'small'|'large'）是额外信息，不进契约但下游 S2 选尺寸要用。
    """
    corners: np.ndarray
    label: str
    color: str
    score: float
    size: str = 'small'
    center_dist: float = 0.0
    angle: float = 0.0
    # S2 PnP 解算结果（dist 米 / yaw,pitch 弧度），由 detect_node 用
    # vision/solve/pnp.py 的 solve_armor_pose 填充；未解算时保持默认 0。
    dist: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0

    def to_dict(self):
        return {
            'corners': self.corners.tolist(),
            'label': self.label,
            'color': self.color,
            'score': round(float(self.score), 4),
            'size': self.size,
            'dist': round(float(self.dist), 4),
            'yaw': round(float(self.yaw), 5),
            'pitch': round(float(self.pitch), 5),
        }


# 兼容旧名字
Armor = ArmorObs


# ---------------------------------------------------------------- 配置
DEFAULT = {
    'downscale': 1.0,
    'hsv': {
        'red':  {'h': (0, 25),  's': 120, 'v': 110},
        'blue': {'h': (95, 130), 's': 120, 'v': 100},
    },
    'light': {
        'min_len': 3.0,      # 半分辨率下的最小灯条长边（本仿真 3-4 m 处灯条仅 5-10 px）
        'max_len': 400.0,
        'min_ratio': 0.10,   # 短边/长边
        'max_ratio': 0.80,
        'max_tilt': 45.0,
    },
    'pair': {
        'min_len_ratio': 0.45,   # 两根灯条长度比
        'min_center_dist': 0.80, # 中心距 / 平均灯条长（俯视机位会把装甲压扁到 3-5 倍）
        'max_center_dist': 6.00,
        'max_angle': 30.0,       # 两灯条中点连线与水平夹角
        'large_threshold': 4.00, # 中心距比 > 此值判大装甲（本机位下小装甲约 3.2-4.2）
        # 灯条在画面里只覆盖装甲板高度的一部分：本仿真实测 GT 板高 / 灯条高 ≈ 2.03，
        # 宽度方向完全一致（1.02）。输出给下游的是**整块板**的四角点（考核契约），
        # 所以沿灯条长轴两端各外扩 (ratio-1)/2。
        'plate_height_ratio': 2.03,
        # 板宽合理性区间（px）：小于 10 px 不可能是有效目标，大于 500 px 基本是贴脸/己方车体
        'min_plate_width': 10.0,
        'max_plate_width': 500.0,
        # 板宽/板高比的合理区间：小板 135/125≈1.08、大板 230/127≈1.81；
        # 跨板配对（左灯条来自 A 板、右灯条来自 B 板）会得到 2.5+ 的宽高比，用它挡掉。
        'min_aspect': 0.55,
        'max_aspect': 2.30,
        # 两灯条上/下端点的高度差（相对灯条长度），跨板配对通常错位明显
        'max_tip_mismatch': 0.45,
        'min_plate_height': 12.0,
    },
}


def load_params(path: Optional[str] = None) -> dict:
    """从 YAML 读参数（I9：参数必须外置）。无 pyyaml 时退回内置 DEFAULT。"""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.yaml')
    try:
        import yaml
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _merge(cfg: Optional[dict]) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------- 灯条提取
def _color_mask(hsv: np.ndarray, color: str, p: dict) -> np.ndarray:
    lo = np.array([p['h'][0], p['s'], p['v']], np.uint8)
    hi = np.array([p['h'][1], 255, 255], np.uint8)
    return cv2.inRange(hsv, lo, hi)


def find_lights(bgr: np.ndarray, cfg: dict, color: str) -> Tuple[List[LightBar], np.ndarray, float]:
    """返回灯条列表、二值图、缩放系数（坐标已换算回原图）"""
    scale = cfg['downscale']
    if scale != 1.0:
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = _color_mask(hsv, color, cfg['hsv'][color])
    # 2x2 开运算去掉单像素噪点（灯条本身至少 2-3 px 宽）
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lp = cfg['light']
    bars: List[LightBar] = []
    for c in cnts:
        if cv2.contourArea(c) < 2:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        L, W = max(w, h), min(w, h)
        if L < lp['min_len'] or L > lp['max_len']:
            continue
        ratio = W / max(L, 1e-6)
        if not (lp['min_ratio'] < ratio < lp['max_ratio']):
            continue
        # 长边与竖直方向夹角：minAreaRect 的 ang ∈ [-90,0)
        tilt = abs(ang) if abs(ang) <= 45 else 90 - abs(ang)
        if tilt > lp['max_tilt']:
            continue

        box = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.float32)
        # 找长轴的两个端点（两点距离最大的一对）
        d2 = ((box[:, None, :] - box[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(np.argmax(d2), d2.shape)
        p1, p2 = box[i], box[j]
        top, bottom = (p1, p2) if p1[1] <= p2[1] else (p2, p1)
        inv = 1.0 / scale
        bars.append(LightBar(
            cx=float(cx * inv), cy=float(cy * inv),
            length=float(L * inv), width=float(W * inv), tilt=float(tilt),
            top=(float(top[0] * inv), float(top[1] * inv)),
            bottom=(float(bottom[0] * inv), float(bottom[1] * inv)),
            color=color, box=box * inv,
        ))
    return bars, mask, scale


# ---------------------------------------------------------------- 配对
def _seg_intersects_quad(p, q, quad) -> bool:
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        if _seg_cross(p, q, a, b):
            return True
    return False


def _seg_cross(p, q, a, b) -> bool:
    def orient(pa, pb, pc):
        v = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)
    o1, o2 = orient(p, q, a), orient(p, q, b)
    o3, o4 = orient(a, b, p), orient(a, b, q)
    return o1 != o2 and o3 != o4


def _inside(pt, quad) -> bool:
    return cv2.pointPolygonTest(quad.astype(np.int32), (float(pt[0]), float(pt[1])), False) >= 0


def match_lights(bars: List[LightBar], cfg: dict) -> List[ArmorObs]:
    pp = cfg['pair']
    out: List[ArmorObs] = []
    n = len(bars)
    for a in range(n):
        for b in range(a + 1, n):
            l1, l2 = bars[a], bars[b]
            if l1.color != l2.color:
                continue
            l1, l2 = (l1, l2) if l1.cx <= l2.cx else (l2, l1)

            len_ratio = min(l1.length, l2.length) / max(l1.length, l2.length)
            if len_ratio < pp['min_len_ratio']:
                continue

            dx, dy = l2.cx - l1.cx, l2.cy - l1.cy
            if dx <= 0:
                continue
            angle = abs(math.degrees(math.atan2(dy, dx)))
            if angle > pp['max_angle']:
                continue

            avg_len = (l1.length + l2.length) / 2.0
            dist = math.hypot(dx, dy) / max(avg_len, 1e-6)
            if not (pp['min_center_dist'] <= dist <= pp['max_center_dist']):
                continue

            def _expand(lb):
                ext = (pp.get('plate_height_ratio', 1.0) - 1.0) / 2.0
                t = np.array(lb.top, np.float32)
                b = np.array(lb.bottom, np.float32)
                d = b - t
                return t - d * ext, b + d * ext

            l1t, l1b = _expand(l1)
            l2t, l2b = _expand(l2)
            quad = np.array([l1t, l2t, l2b, l1b], np.float32)
            # 有第三根灯条落在四边形里 → 多半是跨了两台车，丢掉
            if any(_inside(x.box[0], quad) for x in bars if x is not l1 and x is not l2):
                pass  # box[0] 只是角点，改用中心判断
            if any(_inside((x.cx, x.cy), quad) for x in bars if x is not l1 and x is not l2):
                continue

            w_px = abs(l2.cx - l1.cx)
            if not (pp['min_plate_width'] <= w_px <= pp['max_plate_width']):
                continue
            # 跨板配对抑制：板宽/板高比 + 两灯条端点高度差
            h_px = (l1.length + l2.length) / 2.0 * pp.get('plate_height_ratio', 1.0)
            if h_px < pp.get('min_plate_height', 12.0):
                continue
            if h_px > 1e-6:
                aspect = w_px / h_px
                if not (pp['min_aspect'] <= aspect <= pp['max_aspect']):
                    continue
            mismatch = (abs(l1.top[1] - l2.top[1]) + abs(l1.bottom[1] - l2.bottom[1])) / 2.0
            if l1.length > 1e-6 and mismatch / l1.length > pp['max_tip_mismatch']:
                continue

            size = 'large' if dist > pp['large_threshold'] else 'small'
            score = float(np.clip(len_ratio * (1 - angle / 90.0), 0.05, 1.0))
            out.append(ArmorObs(corners=quad, label='armor', color=l1.color,
                             score=score, size=size,
                             center_dist=float(dist), angle=float(angle)))
    return out


# ---------------------------------------------------------------- 对外入口
def detect(bgr: np.ndarray, cfg: Optional[dict] = None):
    """返回 (armors, debug) ；debug 里有 mask/lights，便于可视化调试图。"""
    if cfg is None:
        cfg = load_params()
    cfg = _merge(cfg)
    bars, masks = [], {}
    for color in ('blue', 'red'):
        b, m, _ = find_lights(bgr, cfg, color)
        bars.extend(b)
        masks[color] = m
    armors = match_lights(bars, cfg)
    if cfg.get('number_classification', True):
        try:
            from .number_classifier import classify_number
            for a in armors:
                lab, sc = classify_number(bgr, a.corners)
                a.label = lab
                if sc > 0:
                    a.score = float(min(1.0, max(a.score, sc)))
        except Exception:      # 分类器不可用时不影响检测
            pass
    # 面积大的排前面，便于下游取主目标
    armors.sort(key=lambda x: -abs(cv2.contourArea(x.corners.astype(np.float32))))
    return armors, {'lights': bars, 'masks': masks, 'cfg': cfg}


def draw_debug(bgr: np.ndarray, armors, debug, show_mask=False) -> np.ndarray:
    vis = bgr.copy()
    for lb in debug['lights']:
        c = (255, 120, 0) if lb.color == 'blue' else (0, 120, 255)
        cv2.line(vis, (int(lb.top[0]), int(lb.top[1])),
                 (int(lb.bottom[0]), int(lb.bottom[1])), c, 2)
    for a in armors:
        q = a.corners.astype(np.int32)
        col = (255, 0, 0) if a.color == 'blue' else (0, 0, 255)
        cv2.polylines(vis, [q.reshape(-1, 1, 2)], True, col, 2)
        cv2.putText(vis, f'{a.size} {a.color[0].upper()} {a.score:.2f}',
                    (int(q[0][0]), int(q[0][1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if show_mask:
        m = np.zeros_like(bgr)
        for color, mk in debug['masks'].items():
            if mk.shape[:2] != bgr.shape[:2]:
                mk = cv2.resize(mk, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            m[mk > 0] = (255, 120, 0) if color == 'blue' else (0, 120, 255)
        vis = np.vstack([vis, m])
    return vis
