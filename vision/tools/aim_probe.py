#!/usr/bin/env python3
"""定机位辅助：实时显示「相机到最近装甲板的距离 / 在画面中的位置 / 检出结果」。

用法：
  source /opt/ros/humble/setup.bash && source ~/rm_ws/install/setup.bash
  python3 vision/tools/aim_probe.py

它每 0.5 s 打印一行，例如：
  [d=3.02m] 装甲板 armor_16 在 (u=735,v=612) 画面内 | 检出 1 块 label=3 color=red
你一边用 F3/WASD 调机位、一边开仿真，看到 d≈3.0 / 6.0 / 10.0 时就可以开录。
"""
import math
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

sys.path.insert(0, '/home/gjd/robomaster/ros_ws/src/vision_detect')
from vision_detect.detector import detect, load_params          # noqa: E402


def _quat_to_mat(t, q):
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def tf_lookup(edges, target, depth=0):
    if target == 'map':
        return np.eye(4)
    if target not in edges or depth > 12:
        return None
    parent, t, q = edges[target]
    pm = tf_lookup(edges, parent, depth + 1)
    return None if pm is None else pm @ _quat_to_mat(t, q)


class Probe(Node):
    def __init__(self):
        super().__init__('aim_probe')
        q = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                       history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, '/image_raw', self.on_img, q)
        self.create_subscription(TFMessage, '/tf', self.on_tf, 10)
        self.create_subscription(CameraInfo, '/camera_info', self.on_ci, 10)
        self.edges = None
        self.K = (1303.675, 1303.675, 720.0, 540.0)
        self.last_print = 0.0

    def on_tf(self, m):
        e = {}
        for tr in m.transforms:
            t, q = tr.transform.translation, tr.transform.rotation
            e[tr.child_frame_id] = (tr.header.frame_id,
                                    np.array([t.x, t.y, t.z]),
                                    np.array([q.x, q.y, q.z, q.w]))
        self.edges = e

    def on_ci(self, m):
        k = list(m.k)
        if len(k) >= 9:
            self.K = (k[0], k[4], k[2], k[5])

    def on_img(self, m):
        import time
        now = time.time()
        if self.edges is None or now - self.last_print < 0.5:
            return
        self.last_print = now
        arr = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1].copy()
        cam = tf_lookup(self.edges, 'camera_optical_frame')
        fx, fy, cx, cy = self.K
        inv = np.linalg.inv(cam)
        # 己方车位置（odom 在 map 下的平移）；1.2 m 内的装甲板视为己方车体，排除
        own_M = tf_lookup(self.edges, 'odom')
        own = own_M[:3, 3] if own_M is not None else None
        cands = []
        for child in self.edges:
            if not child.startswith('armor_'):
                continue
            M = tf_lookup(self.edges, child)
            if M is None:
                continue
            if own is not None and float(np.linalg.norm(M[:3, 3] - own)) < 1.2:
                continue
            p = inv @ np.append(M[:3, 3], 1.0)
            if p[2] <= 0.2:
                continue
            u = fx * p[0] / p[2] + cx
            v = fy * p[1] / p[2] + cy
            inside = 0 <= u < arr.shape[1] and 0 <= v < arr.shape[0]
            cands.append((float(p[2]), child, u, v, inside))
        armors, _ = detect(arr, load_params())
        det = ' '.join(f'{a.label}/{a.color}' for a in armors) or '无'
        if cands:
            inside_c = [c for c in cands if c[4]]
            d, name, u, v, inside = min(inside_c) if inside_c else min(cands)
            tag = '画面内' if inside else '出画（最近的板不在视野里）'
            print(f'[d={d:5.2f}m] {name} 在 (u={u:6.1f}, v={v:6.1f}) {tag} | '
                  f'检出 {len(armors)} 块: {det}', flush=True)
        else:
            print(f'[d=  --  ] 视场内无真值装甲板 | 检出 {len(armors)} 块: {det}', flush=True)


def main():
    rclpy.init()
    node = Probe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
