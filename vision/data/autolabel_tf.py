#!/usr/bin/env python3
"""用 /tf 的 armor_* 真值给导出的帧自动打标（I1 评测基准）。

用法（先导出帧）：
  bash vision/data/autolabel_tf.sh --frames vision/data/frames/A_static

相机来源（--camera-source）：
  tf           直接用 bag 里 map→camera_optical_frame 链（**只对 Robot 视角数据成立**）
  thirdperson  用仿真器第三人称跟随相机的几何重建：
                 camera = chassis_root + R_yaw * follow_offset(0,3,2)
                 rotation = look_at(chassis_root, up=+Y)
               其中 chassis_root ≈ gimbal 世界位置，R_yaw 由「本车 4 块 armor_* 的
               世界姿态 vs vehicle.glb 里的局部姿态」反解（4 重对称用图像颜色覆盖率消歧）。
  auto         先试 tf；若前若干帧可见装甲板数 < --auto-min-visible，则切 thirdperson。

输出 labels.json（COCO 风格简化版）：
  frames[i].labels[j] = {
    bbox:[x1,y1,x2,y2], corners:[[x,y]x4], cls:"small"|"large",
    color:"red"|"blue"|"unknown", dist_m, area_px, facing, ignore, ignore_reason
  }

⚠️ 重要事实（本机实测，2026-10-17 的 5 个 bag）：
  * bag 里 camera_link 的**位置**是真的、**姿态**被写死成 Quat::IDENTITY（plugin.rs:199），
    所以手写第三人称数据上 map→camera_optical_frame 投影会全在相机背后（可见数=0）。
  * 本脚本的 thirdperson 模式是对仿真器源码几何的**重建**，不是放宽阈值；
    它会记录 camera_source / 标定分数，并把这些标签标为 experimental。
  * 若要严格用 TF 真值，请用 Robot 视角重录（那时 tf 链自洽）。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

# Bevy(y-up) -> ROS(z-up) 对齐矩阵（src/ros2/prelude.rs M_ALIGN_MAT3）
M = np.array([[0.0, 0.0, -1.0],
              [-1.0, 0.0, 0.0],
              [0.0, 1.0, 0.0]])

# vehicle.glb 里四块装甲板 CENTER 节点在车体局部坐标系下的位姿（平移 + 旋转）
# 来源：assets/vehicle.glb 节点树，见 /tmp 推导；不要手改，除非换模型。
LOCAL_PLATES = {
    "1": (np.array([-0.0002, -0.0754, -0.2197]),
          np.array([[-1.0, 0.0, 0.0], [0.0, -0.259, 0.966], [0.0, 0.966, 0.259]])),
    "2": (np.array([-0.0002, -0.0754, 0.2038]),
          np.array([[1.0, 0.0, 0.0], [0.0, -0.259, -0.966], [0.0, -0.966, -0.259]])),
    "3": (np.array([0.2110, -0.0614, -0.0079]),
          np.array([[0.0, -0.966, -0.259], [0.0, -0.259, 0.966], [-1.0, 0.0, 0.0]])),
    "_": (np.array([-0.2113, -0.0614, -0.0079]),
          np.array([[0.0, 0.966, 0.259], [0.0, -0.259, 0.966], [1.0, 0.0, 0.0]])),
}

SMALL = (0.135, 0.125)   # 宽, 高（m），recon-lead/armor-dimensions.md
LARGE = (0.230, 0.127)


def q2R(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_from_tf(entry):
    """tf 快照条目 -> (R, t)（child 在 parent 中的位姿）。"""
    return q2R(entry["q"]), np.array(entry["t"], dtype=float)


def compose_chain(tf, parent, child):
    """在单帧 tf 快照里组合 parent→child 的位姿；找不到返回 None。"""
    adj = {}
    for c, e in tf.items():
        adj.setdefault(e["parent"], []).append(c)
    stack = [(parent, np.eye(3), np.zeros(3), [parent])]
    seen = {parent}
    while stack:
        node, R, t, path = stack.pop()
        if node == child:
            return R, t, path
        for c in adj.get(node, []):
            if c in seen:
                continue
            seen.add(c)
            Rc, tc = pose_from_tf(tf[c])
            stack.append((c, R @ Rc, t + R @ tc, path + [c]))
    return None


def look_at_ros(cam, target, up=np.array([0.0, 0.0, 1.0])):
    """返回相机姿态：列 = [right, down, forward]（ROS 光学系，z 前 x 右 y 下）。"""
    fwd = target - cam
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    n = np.linalg.norm(right)
    if n < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / n
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd], axis=1)


def proj(K, R_wc, t_wc, pts_world):
    """world -> pixel。R_wc/t_wc 是相机姿态（camera→world）；返回 (uv, z_cam)。"""
    pc = (pts_world - t_wc) @ R_wc          # p_cam = R^T (p - t)
    z = pc[:, 2]
    uv = (pc @ K.T)[:, :2] / z[:, None]
    return uv, z


def polygon_mask(shape, quad):
    import cv2
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(m, [np.round(quad).astype(np.int32)], 1)
    return m


def classify_color(img_bgr, mask):
    """按四边形内最亮 10% 像素的 RGB 均值判红/蓝；不够亮就 unknown。

    返回 (color, red_frac, blue_frac)。灯条太小/太暗时不硬判——宁缺毋滥。
    """
    import cv2
    if mask.sum() < 20:
        return "unknown", 0.0, 0.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # 板子在 3-10m 时只有几十像素；取「高饱和像素」的均值判色（灯条是唯一高饱和源），
    # 只取最亮像素会被白色号码/反光带偏（本机实测）。
    import cv2 as _cv2
    mask = _cv2.dilate(mask, np.ones((21, 21), np.uint8))
    total = max(int(mask.sum()), 1)
    red_frac = float((((h < 22) | (h > 165)) & (s > 100) & (mask > 0)).sum()) / total
    blue_frac = float(((h > 85) & (h < 140) & (s > 100) & (mask > 0)).sum()) / total
    sm = (s > 100) & (v > 60) & (mask > 0)
    if int(sm.sum()) < 8:
        return "unknown", red_frac, blue_frac
    pix = img_bgr[sm]
    b, g, r = [float(x) for x in pix.mean(axis=0)]
    if r > 120 and r > 2.0 * b:
        return "red", red_frac, blue_frac
    if b > 120 and b > 2.0 * r:
        return "blue", red_frac, blue_frac
    return "unknown", red_frac, blue_frac


def armor_corners(size):
    """装甲板四角（armor 坐标系）。

    本机实测标定：装甲板 tf 帧的 **z = 法向**，**x = 高度方向**，**y = 宽度方向**
    （与 vehicle.glb 的 mesh 朝向一致；用第一版 x=宽/z=高 会得到旋转 90° 的框）。
    """
    w, h = size
    return np.array([
        [+h / 2, -w / 2, 0.0],
        [+h / 2, +w / 2, 0.0],
        [-h / 2, +w / 2, 0.0],
        [-h / 2, -w / 2, 0.0],
    ])


def thirdperson_camera_candidates(tf, follow_offset, cluster_radius):
    """从 tf 反解本车底盘 yaw，返回候选相机姿态列表 [(R_wc,t_wc,yaw_deg,score_info)]。"""
    if "odom" not in tf or tf["odom"]["parent"] != "map":
        return []
    # tf 数据在 ROS 系；vehicle.glb 的局部板位姿在 Bevy 系 -> 统一换到 Bevy 再反解 yaw
    gim = M.T @ np.array(tf["odom"]["t"], dtype=float)
    armors = {}
    for c, e in tf.items():
        if c.startswith("armor_"):
            R, t = pose_from_tf(e)
            armors[c] = (M.T @ R @ M, M.T @ t)
    # 本车 = 距离 gimbal 最近的 4 块（要求第 4 近也在 cluster_radius 内，否则认为本车 tf 缺失）
    if len(armors) < 4:
        return []
    ordered = sorted(armors.items(), key=lambda kv: np.linalg.norm(kv[1][1] - gim))[:4]
    if np.linalg.norm(ordered[3][1][1] - gim) > cluster_radius:
        return []
    near = [(c, R, t) for c, (R, t) in ordered]

    import itertools
    cands = []
    for perm in itertools.permutations(["1", "2", "3", "_"]):
        yaws, roots, inliers = [], [], 0
        for (c, Rw, tw), lk in zip(near, perm):
            tl, Rl = LOCAL_PLATES[lk]
            Rroot = Rw @ Rl.T
            # 只接受 yaw-only 的车体根旋转；允许 1 块异常板（实测有些板带 30° 安装倾角）
            err = abs(Rroot[1, 0]) + abs(Rroot[1, 2]) + abs(Rroot[0, 1]) + abs(Rroot[2, 1])
            if err > 1e-2:
                continue
            inliers += 1
            yaws.append(math.atan2(Rroot[0, 2], Rroot[0, 0]))
            roots.append(tw - Rroot @ tl)
        if inliers < 3:
            continue
        yaws_un = np.unwrap(np.array(yaws))
        if np.ptp(yaws_un) > 1e-2:
            continue
        yaw = float(np.mean(yaws_un))
        root = np.mean(np.array(roots), axis=0)
        cands.append((yaw, root, inliers))
    # 去重（同一 yaw）
    # 同一 yaw 只保留 inlier 最多的那个
    uniq = {}
    for yaw, root, inl in cands:
        key = round(yaw, 6)
        if key not in uniq or inl > uniq[key][2]:
            uniq[key] = (yaw, root, inl)
    out = []
    for yaw, root, inl in uniq.values():
        Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)],
                       [0, 1, 0],
                       [-math.sin(yaw), 0, math.cos(yaw)]])
        cam_bevy = root + Ry @ np.array(follow_offset, dtype=float)
        cam_ros = M @ cam_bevy
        root_ros = M @ root
        R_wc = look_at_ros(cam_ros, root_ros)
        out.append((R_wc, cam_ros, math.degrees(yaw), root_ros))
    return out


def score_camera(R_wc, t_wc, armors, K, img_bgr, min_facing):
    """用装甲板四边形内的彩色像素覆盖率给相机姿态打分（消 4 重对称歧义）。"""
    import cv2
    H, W = img_bgr.shape[:2]
    colored = None
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    colored = ((s > 110) & (v > 80) & (((h < 22) | (h > 165)) | ((h > 85) & (h < 140)))).astype(np.uint8)
    total_frac = 0.0
    n_ok = 0
    for c, (Rw, tw) in armors.items():
        pts = (Rw @ armor_corners(SMALL).T).T + tw
        uv, z = proj(K, R_wc, t_wc, pts)
        if np.any(z < 0.1):
            continue
        if uv[:, 0].max() < 0 or uv[:, 0].min() >= W or uv[:, 1].max() < 0 or uv[:, 1].min() >= H:
            continue
        mask = polygon_mask((H, W), uv)
        if int(mask.sum()) < 150:
            continue
        # 扩 21px：装甲板的灯条通常在板边缘，紧贴四边形统计会漏掉
        md = cv2.dilate(mask, np.ones((21, 21), np.uint8))
        total_frac += float(colored[md > 0].mean())
        n_ok += 1
    return total_frac, n_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default=None, help="导出目录（含 meta.json；默认 vision/data/frames/A_static）")
    ap.add_argument("--out", default=None, help="labels.json 输出路径（默认 <frames>/labels.json）")
    ap.add_argument("--camera-source", choices=["auto", "tf", "thirdperson"], default="auto")
    ap.add_argument("--follow-offset", default="0,3,2", help="第三人称相机在车体坐标下的偏移（Bevy 系，默认 0,3,2）")
    ap.add_argument("--cluster-radius", type=float, default=1.5, help="本车装甲板聚类半径 m")
    ap.add_argument("--min-facing-cos", type=float, default=0.17, help="|法向·视线| 低于此值视为大角度斜视（默认 cos80°）")
    ap.add_argument("--min-area", type=float, default=60.0, help="最小像素面积")
    ap.add_argument("--large-frames", default="", help="大装甲板的 tf 帧名，逗号分隔（默认全部按小装甲）")
    ap.add_argument("--draw", type=int, default=3, help="画多少张 label_check（0=不画）")
    ap.add_argument("--check-dir", default=None, help="label_check 输出目录（默认 vision/data/label_check）")
    ap.add_argument("--auto-min-visible", type=int, default=1, help="auto 模式判定 tf 不可用的可见数阈值")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 帧（0=全部）")
    args = ap.parse_args()

    frames_dir = os.path.abspath(os.path.expanduser(
        args.frames or os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames", "A_static")))
    meta_path = os.path.join(frames_dir, "meta.json")
    if not os.path.isfile(meta_path):
        sys.exit(f"!! 找不到 {meta_path}，先跑 export_frames.sh")
    meta = json.load(open(meta_path))
    out_path = os.path.abspath(os.path.expanduser(args.out or os.path.join(frames_dir, "labels.json")))
    check_dir = os.path.abspath(os.path.expanduser(
        args.check_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_check")))
    os.makedirs(check_dir, exist_ok=True)

    import cv2
    K = np.array(meta["camera_info"]["k"], dtype=float).reshape(3, 3)
    W, H = meta["image"]["width"], meta["image"]["height"]
    large = {s.strip() for s in args.large_frames.split(",") if s.strip()}
    follow = np.array([float(x) for x in args.follow_offset.split(",")], dtype=float)

    frames = meta["frames"][: args.limit] if args.limit else meta["frames"]
    if not frames:
        sys.exit("!! meta.json 里没有帧")

    def estimate_camera(frame, mode):
        """返回 (R_wc, t_wc, source, extra) 或 None。"""
        if mode == "tf":
            ch = compose_chain(frame["tf"], "map", "camera_optical_frame")
            if ch is None:
                return None
            R_mc, t_mc, _ = ch            # map→camera（相机在 map 的位姿）
            return R_mc, t_mc, "tf", {"note": "tf 链（要求 Robot 视角）"}
        cands = thirdperson_camera_candidates(frame["tf"], follow, args.cluster_radius)
        if not cands:
            return None
        img = cv2.imread(os.path.join(frames_dir, frame["file"]))
        if img is None:
            return None
        armors = {c: pose_from_tf(e) for c, e in frame["tf"].items() if c.startswith("armor_")}
        scored = []
        for R_wc, t_wc, yaw, root in cands:
            sc, n_ok = score_camera(R_wc, t_wc, armors, K, img, args.min_facing_cos)
            scored.append((sc, R_wc, t_wc, yaw, root, n_ok))
        scored.sort(key=lambda x: -x[0])
        sc, R_wc, t_wc, yaw, root, n_ok = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        margin = float(sc / second) if second > 1e-9 else float("inf")
        return R_wc, t_wc, "thirdperson", {
            "calib_score": round(float(sc), 4), "calib_margin": round(margin, 2),
            "chassis_yaw_deg": round(float(yaw), 2),
            "n_scored": n_ok, "root_ros": [round(float(v), 3) for v in root],
            "low_confidence": bool(sc < 0.05 or margin < 1.5),
        }

    # auto 先用前几帧试 tf
    source = args.camera_source
    if source == "auto":
        visible = 0
        for fr in frames[:5]:
            cam = estimate_camera(fr, "tf")
            if cam is None:
                continue
            R_wc, t_wc, _, _ = cam
            for c, e in fr["tf"].items():
                if not c.startswith("armor_"):
                    continue
                Rw, tw = pose_from_tf(e)
                uv, z = proj(K, R_wc, t_wc, tw[None, :])
                if z[0] > 0.1 and 0 <= uv[0, 0] < W and 0 <= uv[0, 1] < H:
                    visible += 1
        if visible >= args.auto_min_visible:
            source = "tf"
            print(f"[auto] 前 5 帧 tf 链可见装甲板 {visible} 个 -> 用 tf")
        else:
            source = "thirdperson"
            print(f"[auto] 前 5 帧 tf 链可见装甲板 {visible} 个 -> 改用 thirdperson 重建（experimental）")

    labels_by_frame = []
    stats = {"labels": 0, "visible": 0, "ignored": 0, "by_class": {}, "by_color": {}, "no_camera": 0}
    calibrations = []
    for fr in frames:
        cam = estimate_camera(fr, source)
        rec = {"index": fr["index"], "file": fr["file"], "stamp_ns": fr["stamp_ns"],
               "camera": None, "labels": []}
        if cam is None:
            stats["no_camera"] += 1
            labels_by_frame.append(rec)
            continue
        R_wc, t_wc, cs, extra = cam
        rec["camera"] = {"source": cs, "pos_ros": [round(float(v), 3) for v in t_wc], **extra}
        low_conf = bool(extra.get("low_confidence"))
        if cs == "thirdperson":
            calibrations.append(extra.get("calib_score", 0.0))
        img = cv2.imread(os.path.join(frames_dir, fr["file"]))
        if img is None:
            labels_by_frame.append(rec)
            continue
        anns = []
        armors = {c: pose_from_tf(e) for c, e in fr["tf"].items() if c.startswith("armor_")}
        ordered = sorted(armors.items(), key=lambda kv: np.linalg.norm(kv[1][1] - t_wc))
        projected = []
        for c, (Rw, tw) in ordered:
            cls = "large" if c in large else "small"
            size = LARGE if cls == "large" else SMALL
            pts = (Rw @ armor_corners(size).T).T + tw
            dist = float(np.linalg.norm(tw - t_wc))
            # 法向：armor 系 +z（实测），朝向相机为正
            normal_w = Rw @ np.array([0.0, 0.0, 1.0])
            view = (tw - t_wc) / max(dist, 1e-6)
            facing = float(np.dot(normal_w, view))
            uv, z = proj(K, R_wc, t_wc, pts)
            projected.append((c, uv, z, tw, dist, facing, size, cls))
        for c, uv, z, tw, dist, facing, size, cls in projected:
            if np.any(z < 0.1):
                continue
            x1, y1 = float(uv[:, 0].min()), float(uv[:, 1].min())
            x2, y2 = float(uv[:, 0].max()), float(uv[:, 1].max())
            area = max(0.0, (min(x2, W) - max(x1, 0)) * (min(y2, H) - max(y1, 0)))
            ignore_reason = None
            if low_conf:
                ignore_reason = "camera_low_confidence"
            elif abs(facing) < args.min_facing_cos:
                ignore_reason = "oblique"
            elif area < args.min_area:
                ignore_reason = "too_small"
            elif x1 < 0 or y1 < 0 or x2 >= W or y2 >= H:
                ignore_reason = "partial"
            # 遮挡：更近的装甲板四边形盖住本板中心
            cx, cy = float(uv[:, 0].mean()), float(uv[:, 1].mean())
            for (c2, uv2, z2, tw2, dist2, f2, s2, cls2) in projected:
                if c2 == c or dist2 >= dist:
                    continue
                if np.any(z2 < 0.1):
                    continue
                mask = polygon_mask(img.shape, uv2)
                if 0 <= cy < H and 0 <= cx < W and mask[int(cy), int(cx)]:
                    ignore_reason = "occluded"
                    break
            mask = polygon_mask(img.shape, uv)
            color, rf, bf = classify_color(img, mask)
            lab = {
                "bbox": [round(x1, 1), round(y1, 1), round(max(x2, x1), 1), round(max(y2, y1), 1)],
                "corners": [[round(float(px), 1), round(float(py), 1)] for px, py in uv],
                "cls": cls,
                "tf_frame": c,
                "color": color,
                "color_frac": {"red": round(rf, 4), "blue": round(bf, 4)},
                "dist_m": round(dist, 3),
                "area_px": round(area, 1),
                "facing": round(facing, 3),
                "ignore": ignore_reason is not None,
                "ignore_reason": ignore_reason,
            }
            anns.append(lab)
            if ignore_reason is None:
                stats["visible"] += 1
                stats["by_class"][lab["cls"]] = stats["by_class"].get(lab["cls"], 0) + 1
                stats["by_color"][color] = stats["by_color"].get(color, 0) + 1
            else:
                stats["ignored"] += 1
        stats["labels"] += len(anns)
        rec["labels"] = anns
        rec["n_visible"] = sum(1 for a in anns if not a["ignore"])
        labels_by_frame.append(rec)

    frames_with_labels = sum(1 for r in labels_by_frame if r.get("n_visible", 0) > 0)
    total_visible = stats["visible"]
    summary = {
        "schema": "rm-vision-labels/1",
        "meta": meta_path,
        "bag": meta.get("bag"),
        "image": meta.get("image"),
        "camera_source": source,
        "experimental": source == "thirdperson",
        "notes": [
            "tf 链的 camera_link 姿态在 bag 里被写死成 identity（plugin.rs:199），第三人称数据必须用 thirdperson 重建",
            "thirdperson 相机模型来自仿真器源码：camera = chassis_root + R_yaw*(0,3,2)，look_at(root)",
            "armor 坐标系约定：x=高, y=宽, z=法向；尺寸 small 135x125mm / large 230x127mm",
        ],
        "counts": {
            "frames": len(labels_by_frame),
            "frames_with_labels": frames_with_labels,
            "avg_labels_per_frame": round(total_visible / max(len(labels_by_frame), 1), 3),
            "labels_total": stats["labels"],
            "labels_visible": total_visible,
            "labels_ignored": stats["ignored"],
            "by_class": stats["by_class"],
            "by_color": stats["by_color"],
            "no_camera": stats["no_camera"],
            "calib_score_mean": round(float(np.mean(calibrations)), 4) if calibrations else None,
        },
        "frames": labels_by_frame,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"labels: {out_path}")
    print(f"camera_source={source}  experimental={summary['experimental']}")
    print(f"帧数={len(labels_by_frame)}  有标注帧={frames_with_labels}  "
          f"平均每帧可见目标={summary['counts']['avg_labels_per_frame']}")
    print(f"可见={total_visible}  忽略={stats['ignored']}  "
          f"by_class={stats['by_class']}  by_color={stats['by_color']}  no_camera={stats['no_camera']}")
    if calibrations:
        print(f"thirdperson 标定分数 mean={np.mean(calibrations):.3f} min={np.min(calibrations):.3f} max={np.max(calibrations):.3f}")

    # label_check 作图
    if args.draw > 0:
        idxs = [int(round(i * (len(labels_by_frame) - 1) / max(args.draw - 1, 1)))
                for i in range(args.draw)]
        idxs = sorted(set(min(max(i, 0), len(labels_by_frame) - 1) for i in idxs))
        for k in idxs:
            rec = labels_by_frame[k]
            img = cv2.imread(os.path.join(frames_dir, rec["file"]))
            if img is None:
                continue
            for lab in rec["labels"]:
                col = (0, 255, 0) if not lab["ignore"] else (0, 165, 255)
                pts = np.round(np.array(lab["corners"])).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], True, col, 3)
                x1, y1 = int(lab["bbox"][0]), int(lab["bbox"][1])
                txt = f"{lab['tf_frame']} {lab['cls']} {lab['color']}"
                if lab["ignore"]:
                    txt += f" IGN:{lab['ignore_reason']}"
                cv2.putText(img, txt, (max(x1, 0), max(y1 - 6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            out = os.path.join(check_dir, f"{meta['bag_name']}_frame{k:06d}.png")
            cv2.imwrite(out, img)
            print(f"label_check: {out}")


if __name__ == "__main__":
    main()
