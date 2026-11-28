#!/usr/bin/env python3
"""实时对拍：把 /tf 推出来的装甲板投影画到 /image_raw 上，判断 TF 相机是否等于渲染相机。

用法（需先起仿真）：
    python3 /tmp/live_check.py            # 输出 /tmp/live_proj.png
    python3 /tmp/live_check.py --idle     # 不做按键，只抓一帧

判定：投影框（绿）如果正好套在画面里的装甲板上，说明 TF 相机可信；
      如果框飘在别处/画面外，说明 plugin.rs 发布的 camera_link 姿态与渲染相机不一致。
"""
import argparse
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

K_DEFAULT = np.array([[1303.675283386667, 0, 720.0],
                      [0, 1303.675283386667, 540.0],
                      [0, 0, 1.0]])
DIMS = {'armor_14': (0.230, 0.127), 'armor_15': (0.230, 0.127),
        'armor_16': (0.230, 0.127), 'armor_17': (0.230, 0.127)}


def q2m(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def chain(tf, node):
    path, cur, seen = [], node, set()
    while cur in tf and cur not in seen:
        seen.add(cur)
        path.append(cur)
        cur = tf[cur]['parent']
    R, t = np.eye(3), np.zeros(3)
    for n in reversed(path):
        d = tf[n]
        t = t + R @ np.array(d['t'], float)
        R = R @ q2m(d['q'])
    return t, R


class Probe(Node):
    def __init__(self):
        super().__init__('live_check')
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.tree = None
        self.img = None
        self.K = K_DEFAULT.copy()
        self.create_subscription(TFMessage, '/tf', self._on_tf, QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE))
        self.create_subscription(Image, '/image_raw', self._on_img, qos)
        self.create_subscription(CameraInfo, '/camera_info', self._on_info, qos)

    def _on_tf(self, msg):
        t = {}
        for tr in msg.transforms:
            t[tr.child_frame_id] = {'parent': tr.header.frame_id,
                                    't': [tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z],
                                    'q': [tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z, tr.transform.rotation.w]}
        if t:
            self.tree = t

    def _on_img(self, msg):
        buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
        self.img = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else buf.copy()

    def _on_info(self, msg):
        if len(msg.k):
            self.K = np.array(msg.k, float).reshape(3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/live_proj.png')
    ap.add_argument('--wait', type=float, default=15.0)
    ap.add_argument('--no-detect', action='store_true')
    args = ap.parse_args()
    rclpy.init()
    n = Probe()
    t0 = time.time()
    while time.time() - t0 < args.wait and (n.tree is None or n.img is None):
        rclpy.spin_once(n, timeout_sec=0.2)
    if n.tree is None or n.img is None:
        print(f'!! 超时：tree={n.tree is not None} image={n.img is not None}')
        return 1
    tf = n.tree
    c, R = chain(tf, 'camera_optical_frame')
    fwd = R[:, 2]
    print(f'相机绝对位置 {np.round(c, 3)}  前向 {np.round(fwd, 3)}  '
          f'俯仰 {np.degrees(np.arcsin(fwd[2])):+.1f}°  画面 {n.img.shape[1]}x{n.img.shape[0]}')
    img = n.img.copy()
    for k in sorted(x for x in tf if x.startswith('armor_')):
        try:
            a, Ra = chain(tf, k)
        except Exception:
            continue
        w, h = DIMS.get(k, (0.135, 0.125))
        loc = np.array([[-h / 2, w / 2, 0], [h / 2, w / 2, 0], [h / 2, -w / 2, 0], [-h / 2, -w / 2, 0]])
        wp = (Ra @ loc.T).T + a
        cam = (R.T @ (wp - c).T).T
        if (cam[:, 2] <= 0.05).any():
            continue
        uv = (n.K @ cam.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        d = float(np.linalg.norm(a - c))
        inside = 0 <= uv[:, 0].mean() <= img.shape[1] and 0 <= uv[:, 1].mean() <= img.shape[0]
        print(f'  {k} d={d:5.2f}m 投影={np.round(uv).astype(int).tolist()} {"画面内" if inside else "出画"}')
        col = (0, 255, 0) if inside else (0, 128, 255)
        cv2.polylines(img, [uv.astype(np.int32)], True, col, 2)
        cv2.putText(img, f'{k} {d:.1f}m', tuple(uv.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    if not args.no_detect:
        sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent / 'detect'))
        try:
            import yolo_detector as Y
            dets, _ = Y.detect(n.img)
            for a in dets:
                cv2.polylines(img, [a.corners.astype(np.int32)], True, (0, 0, 255), 2)
                c = a.corners.mean(0).astype(int)
                cv2.putText(img, f'D {a.score:.2f}', tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            print(f'  检测器：{len(dets)} 块  ' + str([(x.label, x.color, round(x.score, 2)) for x in dets][:5]))
        except Exception as e:
            print('  检测器失败:', e)
    cv2.imwrite(args.out, img)
    print('已保存', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())