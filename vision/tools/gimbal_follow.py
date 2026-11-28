#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gimbal_follow —— 回放/运行期间让云台持续跟瞄目标装甲板（闭环）。

原理：订阅 `/tf`，实时读「相机光轴」与「目标装甲板」的方向差（方位/俯仰残差），
用 xdotool 方向键（需窗口焦点）按残差比例修正，闭环收敛到 <0.8°。
每轮 `--period` 秒重读一次 /tf，因此能持续跟随自转/平移的目标。

与 `aim_gimbal.py` 的区别：那个是「对准一次就停」，本脚本是「一直跟」。

用法：
  python3 vision/tools/gimbal_follow.py --target infantry          # 跟 B3 (armor_10..13)
  python3 vision/tools/gimbal_follow.py --target hero              # 跟 B1 (armor_14..17)
  python3 vision/tools/gimbal_follow.py --target infantry --window <id>
"""
import argparse
import math
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException

sys.path.insert(0, '/home/gjd/robomaster/vision/tools')
from pnp_check import world_T  # noqa: E402
from aim_gimbal import TARGETS, wrap, az_el, Aimer  # noqa: E402


def nearest_target(n, cands):
    origin = world_T('odom', n.tree, {})[:3, 3]
    best, bestd = None, 1e9
    for nm in cands:
        try:
            p = world_T(nm, n.tree, {})[:3, 3]
        except KeyError:
            continue
        d = float(np.linalg.norm(p - origin))
        if d < bestd:
            best, bestd = nm, d
    return best, bestd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', choices=list(TARGETS), default='infantry')
    ap.add_argument('--target-frame', default=None)
    ap.add_argument('--window', default=None)
    ap.add_argument('--period', type=float, default=0.25, help='重读/修正周期 s')
    ap.add_argument('--tol', type=float, default=0.8, help='残差容差 度')
    ap.add_argument('--max-step', type=float, default=0.5, help='单次按键最长 s')
    ap.add_argument('--quiet', action='store_true')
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
        n.wait_tree()
        cands = [args.target_frame] if args.target_frame else TARGETS[args.target]
        name, dist = nearest_target(n, cands)
        if name is None:
            raise RuntimeError('TF 里没有目标 %s' % cands)

        # —— 标定按键方向与速率（只做一次）——
        n.key('Down', 0.4)
        d_el = n.residual(name)[1]
        n.key('Up', 0.4)
        n.key('Right', 0.25)
        d_az = n.residual(name)[0]
        n.key('Left', 0.25)
        el_key = 'Down' if d_el > 0.3 else ('Up' if d_el < -0.3 else None)
        az_key = 'Right' if d_az < -0.3 else ('Left' if d_az > 0.3 else None)
        el_rate = abs(d_el) / 0.4 if el_key else 0.0
        az_rate = abs(d_az) / 0.25 if az_key else 0.0
        print(f'目标 {name}  距云台 {dist:.2f} m  窗口 {n.win}')
        print(f'标定: 俯仰 {el_key} ({el_rate:.1f} °/s)  偏航 {az_key} ({az_rate:.1f} °/s)')
        if el_key is None or az_key is None:
            print('!! 方向键没让相机转（窗口没焦点？）/ 速率太小')
            return 1

        print('开始跟瞄  Ctrl-C 停止')
        t_last_report = 0.0
        d_az = d_el = 0.0
        while rclpy.ok():
            name, _ = nearest_target(n, cands)
            if name is None:
                n.pump(args.period)
                continue
            d_az, d_el = n.residual(name)
            if abs(d_az) > args.tol and az_rate > 0:
                n.key(az_key, min(abs(d_az) / az_rate, args.max_step))
            if abs(d_el) > args.tol and el_rate > 0:
                n.key(el_key, min(abs(d_el) / el_rate, args.max_step))
            n.pump(args.period)
            if not args.quiet and time.time() - t_last_report > 2.0:
                print(f'  [{time.strftime("%H:%M:%S")}] 目标 {name}  残差 方位{d_az:+6.2f}°  俯仰{d_el:+6.2f}°')
                t_last_report = time.time()
        return 0
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
