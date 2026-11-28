#!/usr/bin/env python3
"""一次性探针：验证 (a) 出生高度 y=0.44 是否消除机器人侧翻/下沉，(b) DAEDALUS_GIMBAL_PITCH 是否让相机指向目标。
用法：python3 _probe_spawn.py [SPAWN_Y] [GIMBAL_PITCH]
"""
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
LOG = '/tmp/daedalus_probe.log'

spawn_y = float(sys.argv[1]) if len(sys.argv) > 1 else 0.44
pitch = float(sys.argv[2]) if len(sys.argv) > 2 else -31.0
slap_yaw = float(sys.argv[3]) if len(sys.argv) > 3 else 90.0
slap_x = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
slap_z = float(sys.argv[5]) if len(sys.argv) > 5 else 6.0
player_x = float(sys.argv[6]) if len(sys.argv) > 6 else -1.5


def fvec(v):
    return ','.join(str(float(x)) for x in v)


class Probe(Node):
    def __init__(self):
        super().__init__('spawn_probe')
        self.tree = None
        self.create_subscription(TFMessage, '/tf', self._cb, QoSProfile(
            depth=20, reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE))

    def _cb(self, msg):
        self.tree = {t.child_frame_id: dict(
            parent=t.header.frame_id,
            t=[t.transform.translation.x, t.transform.translation.y, t.transform.translation.z],
            q=[t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z,
               t.transform.rotation.w]) for t in msg.transforms}

    def spin(self, secs):
        t0 = time.time()
        while time.time() - t0 < secs:
            rclpy.spin_once(self, timeout_sec=0.05)


def main():
    env = dict(os.environ)
    env['DAEDALUS_PLAYER_POS'] = fvec((player_x, spawn_y, slap_z))
    env['DAEDALUS_PLAYER_YAW'] = '-90.0'
    env['DAEDALUS_SLAPPER_POS'] = fvec((slap_x, spawn_y, slap_z))
    env['DAEDALUS_SLAPPER_YAW'] = str(slap_yaw)
    env['DAEDALUS_HERO_POS'] = fvec((13.0, spawn_y, -7.0))
    env['DAEDALUS_HERO_YAW'] = '0.0'
    env['DAEDALUS_GIMBAL_PITCH'] = str(pitch)

    subprocess.run(['pkill', '-x', 'daedalus'], check=False)
    time.sleep(2.0)
    with open(LOG, 'w') as log:
        subprocess.Popen(['bash', f'{REPO}/setup/run-daedalus.sh'], env=env,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 40.0:
        time.sleep(1.0)
        try:
            if 'ROS2 integration enabled' in open(LOG, errors='ignore').read():
                break
        except FileNotFoundError:
            pass
    time.sleep(12.0)  # settle

    rclpy.init()
    p = Probe()
    p.spin(2.0)
    if p.tree is None:
        print('!! 没收到 /tf')
        return 2

    # 相机光轴（map 帧：map=(x,y,z)=(-Bevy_z,-Bevy_x,Bevy_y)，故高度=Bevy_y=map_z）
    C = world_T('camera_optical_frame', p.tree, {})
    ax = C[:3, :3] @ np.array([0.0, 0.0, 1.0])
    cam = C[:3, 3]
    az_c = math.degrees(math.atan2(ax[1], ax[0]))
    el_c = math.degrees(math.atan2(ax[2], math.hypot(ax[0], ax[1])))
    print(f'相机光轴: 方位 {az_c:+.2f}°  俯仰 {el_c:+.2f}°  (期望俯仰≈{pitch + 25.0:+.1f}°)')
    print(f'相机 Bevy 位置: ({-cam[1]:.3f}, {cam[2]:.3f}, {-cam[0]:.3f})  高度={cam[2]:.3f}')

    # 全部装甲板 Bevy 高度（检查各机器人是否侧翻/下沉）；Bevy_y = map_z = pos[2]
    groups = {'玩家 R3 (armor_6-9,  yaw=-90)': range(6, 10),
              'slapper B3 (armor_10-13, yaw=90)': range(10, 14),
              'hero B1   (armor_14-17, yaw=0)': range(14, 18)}
    for label, rng in groups.items():
        print(f'{label}:')
        ys = []
        for i in rng:
            k = f'armor_{i}'
            if k not in p.tree:
                print(f'  {k}: 缺失')
                continue
            pos = world_T(k, p.tree, {})[:3, 3]
            ys.append(pos[2])
            print(f'  {k}: Bevy_y={pos[2]:.3f}  (Bevy_x={-pos[1]:.3f})')
        if ys:
            print(f'  -> 高度范围 {min(ys):.3f}~{max(ys):.3f} (差 {max(ys)-min(ys):.3f}m)')

    subprocess.run(['pkill', '-x', 'daedalus'], check=False)
    p.destroy_node()
    rclpy.shutdown()
    return 0


def _wrapd(d):
    return (d + 180.0) % 360.0 - 180.0


if __name__ == '__main__':
    sys.exit(main())
