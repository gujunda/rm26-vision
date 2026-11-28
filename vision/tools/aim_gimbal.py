#!/usr/bin/env python3
"""用方向键（XTEST 注入）+ /tf 反馈，把云台闭环对准指定装甲板；可选对准后自动录 bag。

为什么不用 /rm_gimbal/cmd：那条 PID 通路只在 F5 打开时生效（main.rs:185 run_if
SubscribeAutoAim），而实测 F5 打开后云台姿态会漂/抖（同一命令两次读数差 162°），
且方向键会失效；录制配方明确要求 F5 关（input.rs:165-167）。方向键注入已在
record_aimed.sh 里被 F5 键验证可行（xdotool 全局注入 + 窗口焦点）。

用法：
  python3 vision/tools/aim_gimbal.py --target hero
  python3 vision/tools/aim_gimbal.py --target hero --record D3 --record-seconds 20
"""
import argparse
import math
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from tf2_msgs.msg import TFMessage

sys.path.insert(0, '/home/gjd/robomaster/vision/tools')
from pnp_check import world_T  # noqa: E402

TARGETS = {'hero': ['armor_14', 'armor_15', 'armor_16', 'armor_17'],
           'infantry': ['armor_10', 'armor_11', 'armor_12', 'armor_13'],
           'self': ['armor_6', 'armor_7', 'armor_8', 'armor_9']}


def wrap(d):
    while d > 180.0:
        d -= 360.0
    while d < -180.0:
        d += 360.0
    return d


def az_el(v):
    return (math.degrees(math.atan2(v[1], v[0])),
            math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))))


class Aimer(Node):
    def __init__(self, win):
        super().__init__('aim_gimbal')
        self.win = win
        self.tree = None
        self.create_subscription(TFMessage, '/tf', self._cb, QoSProfile(
            depth=20, reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE))

    def _cb(self, msg):
        t = {}
        for tr in msg.transforms:
            tq, rq = tr.transform.translation, tr.transform.rotation
            t[tr.child_frame_id] = dict(parent=tr.header.frame_id,
                                        t=[tq.x, tq.y, tq.z], q=[rq.x, rq.y, rq.z, rq.w])
        self.tree = t

    def pump(self, secs):
        t0 = time.time()
        while time.time() - t0 < secs:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_tree(self, timeout=20.0):
        t0 = time.time()
        while self.tree is None or len(self.tree) < 5:
            rclpy.spin_once(self, timeout_sec=0.2)
            if time.time() - t0 > timeout:
                raise RuntimeError('20 s 内没收到 /tf')

    def key(self, k, secs):
        subprocess.run(['xdotool', 'keydown', k], check=False)
        time.sleep(secs)
        subprocess.run(['xdotool', 'keyup', k], check=False)
        self.pump(0.45)

    def residual(self, name):
        C = world_T('camera_optical_frame', self.tree, {})
        ax = C[:3, :3] @ np.array([0.0, 0.0, 1.0])
        origin = world_T('odom', self.tree, {})[:3, 3]
        p = world_T(name, self.tree, {})[:3, 3]
        az_c, el_c = az_el(ax)
        az_w, el_w = az_el(p - origin)
        return wrap(az_w - az_c), el_w - el_c

    def run(self, args):
        self.wait_tree()
        cands = [args.target_frame] if args.target_frame else TARGETS[args.target]
        origin = world_T('odom', self.tree, {})[:3, 3]
        pool = []
        for n in cands:
            try:
                p = world_T(n, self.tree, {})[:3, 3]
            except KeyError:
                continue
            pool.append((n, float(np.linalg.norm(p - origin))))
        if not pool:
            raise RuntimeError(f'TF 里没有 {cands}；现有 {[k for k in self.tree if k.startswith("armor_")]}')
        name, dist = min(pool, key=lambda x: x[1])
        print(f'目标 {name}  距云台 {dist:.2f} m  (窗口 {self.win})')

        # —— 标定按键方向与速率 ——
        self.key('Down', 0.5)
        d_el_down = self.residual(name)[1]
        self.key('Up', 0.5)
        self.key('Right', 0.3)
        d_az_right = self.residual(name)[0]
        self.key('Left', 0.3)
        # 速率（度/秒）：用「按 0.5 s 造成的角度变化」估
        el_key = 'Down' if d_el_down > 0.5 else ('Up' if d_el_down < -0.5 else None)
        el_rate = abs(d_el_down) / 0.5 if el_key else 0.0
        az_key = 'Right' if d_az_right < -0.5 else ('Left' if d_az_right > 0.5 else None)
        az_rate = abs(d_az_right) / 0.3 if az_key else 0.0
        print(f'标定: 俯仰键 {el_key} ({el_rate:.1f} °/s)  偏航键 {az_key} ({az_rate:.1f} °/s)')
        if el_key is None or az_key is None:
            print('!! 方向键没让相机转（窗口没焦点？）/ 速率太小')
            return 1

        for it in range(10):
            d_az, d_el = self.residual(name)
            print(f'  第{it + 1}轮 残差 方位 {d_az:+6.2f}°  俯仰 {d_el:+6.2f}°')
            if abs(d_az) < 0.6 and abs(d_el) < 0.6:
                break
            if abs(d_az) > 0.6:
                self.key(az_key, min(abs(d_az) / az_rate, 1.2))
            d_az2, d_el = self.residual(name)
            if abs(d_el) > 0.6:
                self.key(el_key, min(abs(d_el) / el_rate, 1.2))
        d_az, d_el = self.residual(name)
        print(f'最终残差 方位 {d_az:+.2f}°  俯仰 {d_el:+.2f}°')

        if args.record:
            print(f'>>> 开录 {args.record} {args.record_seconds}s')
            subprocess.run(['bash', '/home/gjd/s0-harness/record_bag.sh',
                            args.record, str(args.record_seconds)], check=False)
            print('>>> 录制结束')
        elif args.hold > 0:
            self.pump(args.hold)
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', choices=list(TARGETS), default='hero')
    ap.add_argument('--target-frame', default=None)
    ap.add_argument('--window', default=None, help='仿真窗口 id（默认自动找 daedalus）')
    ap.add_argument('--hold', type=float, default=0.0)
    ap.add_argument('--record', default=None)
    ap.add_argument('--record-seconds', type=float, default=20.0)
    args = ap.parse_args()
    if args.window is None:
        out = subprocess.run(['xdotool', 'search', '--name', 'daedalus'],
                             capture_output=True, text=True).stdout.split()
        args.window = out[0] if out else None
    if args.window:
        subprocess.run(['xdotool', 'windowfocus', '--sync', args.window], check=False)
    rclpy.init()
    n = Aimer(args.window)
    try:
        return n.run(args)
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())