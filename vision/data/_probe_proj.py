#!/usr/bin/env python3
"""临时手动投影：M01 frame[1] armor_10/11 相机链 -> 像素，对比图像灯条。"""
import json, math
import numpy as np

K = np.array([[1303.675, 0, 720], [0, 1303.675, 540], [0, 0, 1]], float)
SMALL = (0.135, 0.125)  # 小装甲板 (h=高=135mm, w=宽=125mm)，armor_corners 的 (height,width)

def q2R(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x*x+y*y+z*z+w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def pose_from_tf(e):
    return q2R(e["q"]), np.array(e["t"], float)

def compose_chain(tf, parent, child):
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

def proj(K, R_wc, t_wc, pts):
    pc = (pts - t_wc) @ R_wc
    z = pc[:, 2]
    return (pc @ K.T)[:, :2] / z[:, None], z

meta = json.load(open("/home/gjd/robomaster/vision/data/frames/M01_20261127_212033/meta.json"))
f = meta["frames"][1]
tf = f["tf"]
R_wc, t_wc, path = compose_chain(tf, "map", "camera_optical_frame")
print("相机链:", "->".join(path))
print("相机位姿 map: t=%s" % np.round(t_wc, 3))

for name in ("armor_10", "armor_11"):
    R, t = pose_from_tf(tf[name])      # armor parent=map，t/R 已是 map 系
    tw = t                             # 装甲板中心 -> map
    h, w = SMALL
    corners_local = np.array([[-h/2, -w/2, 0], [-h/2, w/2, 0],
                              [h/2, w/2, 0], [h/2, -w/2, 0]])
    corners_world = (corners_local @ R.T) + tw
    uv_c, z_c = proj(K, R_wc, t_wc, tw[None, :])
    uv, z = proj(K, R_wc, t_wc, corners_world)
    outside = bool(np.all((uv[:, 0] < 0) | (uv[:, 0] >= 1440) | (uv[:, 1] < 0) | (uv[:, 1] >= 1080)))
    print("%s: 中心 uv=%s z=%.2f | 四角 uv=%s | 全在画面外: %s"
          % (name, np.round(uv_c[0], 1), z_c[0],
             np.round(uv, 1).tolist(), outside))
