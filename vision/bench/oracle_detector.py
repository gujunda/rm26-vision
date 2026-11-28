"""自检用检测器：直接把 bench 传进来的 GT 当检测结果返回。

用途：验证 bench 的 IoU 匹配/指标/计时链路本身是否正确（应得 P=R=F1=1.0）。
**不要**把它当成真实检测器性能。

接口与真实检测器一致：
    detect(img_bgr: np.ndarray, cfg: dict) -> list[dict]
    cfg["gt"] = 当前帧的 GT 标注（bench_detect.py 注入）
"""
import os


def detect(img, cfg):
    out = []
    jitter = float(os.environ.get("ORACLE_JITTER", "0"))  # 可选：加随机抖动测误差传播
    for l in cfg.get("gt", []) or []:
        b = list(l["bbox"])
        if jitter > 0:
            import random
            b = [v + random.uniform(-jitter, jitter) for v in b]
        out.append({
            "bbox": b,
            "cls": l.get("cls", "small"),
            "color": l.get("color", "unknown"),
            "conf": 1.0,
        })
    return out
