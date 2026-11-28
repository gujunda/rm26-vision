#!/usr/bin/env python3
"""定案：TF 发布的相机姿态 vs 渲染相机姿态。

做法：抓一帧 /image_raw + /tf，
  ① 用路线 B 检测器找出画面里的装甲板四角点；
  ② 对每个候选 armor_id（TF 里已知世界位姿 + 已知板尺寸），用 solvePnP(IPPE) 反解相机位姿；
  ③ 重投影误差最小的那个 id 就是正确匹配，其位姿即"真相机位姿"；
  ④ 与 TF 发布的相机位姿对比，输出两者之间的固定旋转/平移偏差。

用法：python3 vision/tools/cam_calib.py [--wait 12] [--selftest]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'detect'))

K_DEFAULT = np.array([[1303.675283386667, 0, 720.0],
                      [0, 1303.675283386667, 540.0],
                      [0, 0, 1.0]])
DIMS = {f'armor_{i}': ((0.230, 0.127) if i in (14, 15, 16, 17) else (0.135, 0.125))
        for i in range(6, 18)}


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
        super().__init__('cam_calib')
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.tree, self.img, self.K = None, None, K_DEFAULT.copy()
        self.create_subscription(TFMessage, '/tf', self._on_tf,
                                 QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT,
                                            durability=DurabilityPolicy.VOLATILE))
        self.create_subscription(Image, '/image_raw', self._on_img, qos)
        self.create_subscription(CameraInfo, '/camera_info', self._on_info, qos)

    def _on_tf(self, msg):
        t = {}
        for tr in msg.transforms:
            t[tr.child_frame_id] = {
                'parent': tr.header.frame_id,
                't': [tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z],
                'q': [tr.transform.rotation.x, tr.transform.rotation.y,
                      tr.transform.rotation.z, tr.transform.rotation.w]}
        if t:
            self.tree = t

    def _on_img(self, msg):
        buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
        self.img = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else buf.copy()

    def _on_info(self, msg):
        if len(msg.k):
            self.K = np.array(msg.k, float).reshape(3, 3)


def plate_object_points(w, h):
    """与 live_check / autolabel 同一套角点定义（装甲板局部 XY 平面）。"""
    return np.array([[-h / 2, w / 2, 0], [h / 2, w / 2, 0],
                     [h / 2, -w / 2, 0], [-h / 2, -w / 2, 0]], np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wait', type=float, default=12.0)
    ap.add_argument('--out', default='/tmp/cam_calib.png')
    args = ap.parse_args()
    rclpy.init()
    n = Probe()
    t0 = time.time()
    while time.time() - t0 < args.wait or n.img is None or n.tree is None:
        if n.img is not None and n.tree is not None:
            break
        rclpy.spin_once(n, timeout_sec=0.2)
        if time.time() - t0 > args.wait * 3:
            break
    if n.img is None or n.tree is None:
        print(f'!! 超时 tree={n.tree is not None} img={n.img is not None}')
        return 1
    tf = n.tree
    c, R = chain(tf, 'camera_optical_frame')
    print(f'TF 相机位置 {np.round(c,3)}  前向 {np.round(R[:,2],3)}  '
          f'俯仰 {np.degrees(np.arcsin(R[:,2][2])):+.2f}°')

    import yolo_detector as Y
    dets, _ = Y.detect(n.img)
    print(f'检测到 {len(dets)} 块: ' + str([(d.label, d.color, round(d.score, 2)) for d in dets]))
    if not dets:
        print('没有检测框，无法标定')
        return 1

    img = n.img.copy()
    results = []
    for di, d in enumerate(dets):
        pts2 = d.corners.astype(np.float64)
        for k in sorted(x for x in tf if x.startswith('armor_')):
            a, Ra = chain(tf, k)
            w, h = DIMS[k]
            obj = plate_object_points(w, h)
            world = (Ra @ obj.T).T + a
            ok, rvec, tvec = cv2.solvePnP(world, pts2, n.K, None,
                                          flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(world, rvec, tvec, n.K, None)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts2, axis=1)))
            R_true = cv2.Rodrigues(rvec)[0]
            results.append((err, di, k, tvec.ravel(), R_true, float(np.linalg.norm(a - c))))
    results.sort(key=lambda x: x[0])
    print('\n最佳匹配（重投影误差 px, 检测框序号, armor_id, 反解相机位置, 与 TF 距离）:')
    for err, di, k, t, R_true, d_tf in results[:6]:
        # 反解位姿是世界->相机，位置即相机在 map 系的位置
        print(f'  err={err:7.3f}px  det{di}->{k}  t={np.round(t,3)}  |t|={np.linalg.norm(t):.3f} '
              f'(TF 距离 {d_tf:.3f})')
    if results:
        err, di, k, t_true, R_true, d_tf = results[0]
        print(f'\n== 最佳匹配 det{di} -> {k} ==')
        # TF 相机旋转 R 是 camera_optical_frame 的世界旋转（光轴 = R[:,2]）
        R_tf_opt = R
        R_true_opt = R_true  # PnP 的 R 也是世界->相机，与 optical 同规约
        dR = R_true_opt.T @ R_tf_opt
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        print(f'TF  光学系前向 = {np.round(R_tf_opt[:,2],3)}')
        print(f'PnP 光学系前向 = {np.round(R_true_opt[:,2],3)}')
        print(f'两者夹角 = {ang:.2f}°')
        print(f'修正旋转 dR = R_pnp^T @ R_tf :\n{np.round(dR,4)}')
        print(f'相机位置: TF {(np.round(c,3))}  PnP {np.round(t_true,3)}  '
              f'偏差 {np.linalg.norm(c - t_true):.3f} m')
        cv2.polylines(img, [dets[di].corners.astype(np.int32)], True, (0, 0, 255), 3)
    cv2.imwrite(args.out, img)
    print('已保存', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())