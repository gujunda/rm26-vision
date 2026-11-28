#!/usr/bin/env python3
"""按「出生位姿 + 距离」矩阵自动起仿真 → 对准校验 → 录 bag。

关键事实（实测，见 s0/02-定机位与补录.md 与 TF 实测）：
  * 发布坐标 (x, y, z) = (-Bevy z, -Bevy x, Bevy y)：z 是高度，x/y 是地面坐标。
  * 出生环境变量收的是 **Bevy (x, y, z)**：x=地面横轴、y=高度、z=地面纵轴。
  * 相机在 gimbal yaw=0 / pitch=0 时沿地图 **+x** 水平看，装甲板中心比相机低 ~0.08 m
    ⇒ 把目标摆在 ego 的正 +x 方向、pitch=0 即正对板心，不需要方向键也不需要 /rm_gimbal/cmd。
  * armor_6-9=ego(R3 红小, DAEDALUS_PLAYER_*)，10-13=蓝步兵(DAEDALUS_SLAPPER_*)，
    14-17=蓝英雄(HERO, DAEDALUS_HERO_*)。

用法：
  python3 vision/tools/record_matrix.py --only D3 D6            # 只录两条
  python3 vision/tools/record_matrix.py --list                  # 看全部场景
  python3 vision/tools/record_matrix.py --seconds 20            # 录全部（约 1 min/条）
"""
import argparse
import math
import os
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

REPO = '/home/gjd/robomaster'
LOG = os.path.expanduser('~/work/daedalus.log')
TEAM = {'hero': (14, 17), 'slapper': (10, 13), 'ego': (6, 9)}


def bev(x_map, y_map, height=1.0):
    """地图坐标 → 出生环境变量要的 Bevy "x,y,z"。"""
    return f'{-y_map},{height},{-x_map}'


def build_env(sc):
    """sc: dict(name, dist, tgt_yaw, occluder, tgt='hero', ego_at=(0,0))"""
    d = sc['dist']
    ex, ey = sc.get('ego_at', (-d / 2.0, 0.0))   # 默认把「ego+目标」摆在场地中心两侧
    env = dict(os.environ)
    env['DAEDALUS_PLAYER_POS'] = bev(ex, ey)          # ego = 红方受控
    env['DAEDALUS_PLAYER_YAW'] = str(sc.get('ego_yaw', 0.0))
    tx, ty = ex + d, ey
    env['DAEDALUS_HERO_POS'] = bev(tx, ty)
    env['DAEDALUS_HERO_YAW'] = str(sc.get('tgt_yaw', 180.0))
    if sc.get('occluder') is not None:
        ox, oy = sc['occluder']
        env['DAEDALUS_SLAPPER_POS'] = bev(ex + ox, ey + oy)   # 遮挡车位置相对 ego
        env['DAEDALUS_SLAPPER_YAW'] = str(sc.get('occ_yaw', 0.0))
    else:                                             # 干扰车挪到远角
        env['DAEDALUS_SLAPPER_POS'] = bev(-11.0, 7.0)
        env['DAEDALUS_SLAPPER_YAW'] = '0'
    env['DAEDALUS_GIMBAL_YAW'] = str(sc.get('gimbal_yaw', 0.0))
    env['DAEDALUS_GIMBAL_PITCH'] = str(sc.get('gimbal_pitch', 0.0))
    return env


SCENARIOS = [
    dict(name='D3', dist=3.0),
    dict(name='D4', dist=4.0),
    dict(name='D5', dist=5.0),
    dict(name='D6', dist=6.0),
    dict(name='D8', dist=8.0),
    dict(name='D10', dist=10.0),
    dict(name='D3_side', dist=3.0, tgt_yaw=90.0),
    dict(name='D6_side', dist=6.0, tgt_yaw=135.0),
    dict(name='D3_occl', dist=3.0, occluder=(1.5, 0.0)),
    dict(name='D6_occl', dist=6.0, occluder=(3.0, 0.0)),
    dict(name='D6_occl_half', dist=6.0, occluder=(3.0, 0.16)),
]


class TfProbe(Node):
    def __init__(self):
        super().__init__('record_matrix_probe')
        self.tree = None
        self.create_subscription(TFMessage, '/tf', self._cb, QoSProfile(
            depth=20, reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE))

    def _cb(self, msg):
        self.tree = {t.child_frame_id: dict(
            t=[t.transform.translation.x, t.transform.translation.y, t.transform.translation.z],
            q=[t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z,
               t.transform.rotation.w]) for t in msg.transforms}

    def wait_tf(self, timeout=20.0):
        t0 = time.time()
        while self.tree is None:
            rclpy.spin_once(self, timeout_sec=0.2)
            if time.time() - t0 > timeout:
                raise RuntimeError('没收到 /tf（仿真没起？）')
        self.spin(0.6)

    def spin(self, secs):
        t0 = time.time()
        while time.time() - t0 < secs:
            rclpy.spin_once(self, timeout_sec=0.05)

    def check(self, tgt):
        lo, hi = TEAM[tgt]
        C = world_T('camera_optical_frame', self.tree, {})
        ax = C[:3, :3] @ np.array([0.0, 0.0, 1.0])
        o = world_T('odom', self.tree, {})[:3, 3]
        az_c = math.degrees(math.atan2(ax[1], ax[0]))
        out = []
        for i in range(lo, hi + 1):
            k = f'armor_{i}'
            if k not in self.tree:
                continue
            p = world_T(k, self.tree, {})[:3, 3]
            d = p - o
            az = math.degrees(math.atan2(d[1], d[0]))
            da = (az - az_c + 180) % 360 - 180
            de = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
            out.append((k, float(np.linalg.norm(d)), da, de))
        return sorted(out, key=lambda r: r[1])


def start_sim(env, wait_ready=40.0, settle=10.0):
    subprocess.run(['pkill', '-x', 'daedalus'], check=False)
    time.sleep(2.0)
    log = open(LOG, 'w')
    subprocess.Popen(['bash', f'{REPO}/setup/run-daedalus.sh'], env=env,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < wait_ready:
        time.sleep(1.0)
        try:
            if 'ROS2 integration enabled' in open(LOG, errors='ignore').read():
                break
        except FileNotFoundError:
            pass
    else:
        raise RuntimeError(f'{wait_ready}s 内没看到 "ROS2 integration enabled"，见 {LOG}')
    time.sleep(settle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='逗号分隔的场景名')
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-export', action='store_true')
    args = ap.parse_args()
    if args.list:
        for s in SCENARIOS:
            occ = f" 遮挡车@{s['occluder']}" if s.get('occluder') else ''
            print(f"  {s['name']:14s} 距离 {s['dist']:>4.1f} m  目标yaw {s.get('tgt_yaw', 180):>5.1f}°{occ}")
        return 0
    todo = SCENARIOS
    if args.only:
        want = set(args.only.split(','))
        todo = [s for s in SCENARIOS if s['name'] in want]
        if not todo:
            print(f'没有匹配的场景；可选：{[s["name"] for s in SCENARIOS]}')
            return 2

    rclpy.init()
    probe = TfProbe()
    results = []
    for i, sc in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {sc['name']}  目标距离 {sc['dist']} m ===")
        env = build_env(sc)
        if args.dry_run:
            print({k: v for k, v in env.items() if k.startswith('DAEDALUS_')})
            continue
        start_sim(env)
        probe.tree = None
        probe.wait_tf(25.0)
        tgt_rows = probe.check('hero')
        print('  对准校验：')
        for k, d, da, de in tgt_rows[:4]:
            print(f'    {k:10s} d={d:5.2f}m  方位残差 {da:+6.2f}°  俯仰残差 {de:+6.2f}°')
        best = min(tgt_rows, key=lambda r: abs(r[2])) if tgt_rows else None
        ok = best is not None and abs(best[2]) < 3.0 and abs(best[1] - sc['dist']) < 0.6
        if not ok:
            print(f'  !! 校验不过（|方位| {best[2]:+.2f}° 或距离 {best[1]:.2f}≠{sc["dist"]}），仍继续录')
        rc = subprocess.run(['bash', '/home/gjd/s0-harness/record_bag.sh',
                             sc['name'], str(int(args.seconds))], check=False).returncode
        results.append((sc['name'], ok, rc))

    if not args.dry_run:
        subprocess.run(['pkill', '-x', 'daedalus'], check=False)
    probe.destroy_node()
    rclpy.shutdown()
    print('\n=== 汇总 ===')
    for name, ok, rc in results:
        print(f'  {name:14s} 对准校验 {"OK" if ok else "WARN"}   录制 rc={rc}')
    print('下一步：bash vision/data/export_frames.sh --bag ~/bags/<name>_<ts> --stride 3')
    return 0


if __name__ == '__main__':
    sys.exit(main())