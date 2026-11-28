#!/usr/bin/env python3
"""按 brief/07 §1.3 的 M01-M20 矩阵自动起仿真 → TF 对准校验 → 录 bag。

坐标约定（brief/07 §1.1，已对源码核实）：
  * 出生环境变量直接收 **Bevy (x, y, z)**：x 横向、y 朝上、z 纵深。
  * forward = 本地 -Z；yaw=-90° 面向 +X，yaw=+90° 面向 -X。
  * 全部跑在 z=+6 基准线：目标蓝方停 (0,1,6) yaw=90（面向玩家），
    玩家在 (-d,1,6) yaw=-90（面向目标），距离档 = 玩家 x 的绝对值。
  * 非目标车停靠离开视锥：步兵(-13,1,7)、HERO(13,1,-7)。
  * 遮挡 = 方案 A 同轴挡板（挡板车放玩家与目标连线中点，静止）。
  * 自转 = 录制期间按一次 U（toggle 遥控底盘自转，KEY_SPIN_CCW）。

自转的关键源码事实（src/systems/controller.rs:227-228 + input.rs:249 + scene.rs:239/251）：
  * U 是 **toggle_remote_chassis_spin**（单击切换，非按住），转的是「ActiveSlapper」。
  * ActiveSlapper **初始挂在 HERO 上**；Tab 键 switch_slapper_control 在 hero↔slapper 循环切换。
  * ⇒ 「自转 B1(HERO)」直接按 U；「自转 B3(步兵)」必须先 Tab 切到步兵，再按 U。

与旧 record_matrix.py 的区别：本脚本直接写 Bevy 坐标（不做 map→Bevy 转换），
矩阵来自 brief/07（2026-10-21），覆盖 1.5/3/6/10 m × 正视/斜视50°/自转/遮挡。

用法：
  python3 vision/tools/record_m_matrix.py --list
  python3 vision/tools/record_m_matrix.py --dry-run --only M01,M09,M11
  python3 vision/tools/record_m_matrix.py --only M01,M02
  python3 vision/tools/record_m_matrix.py              # 录全部 20 条（约 40-60 min）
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
RECORD_BAG = '/home/gjd/s0-harness/record_bag.sh'
WIN_PATTERN = 'daedalus|Daedalus|RoboMaster|bevy'
DISP = os.environ.get('DISPLAY', ':1')
# 目标类型 → armor_{id} 范围（id 是全局原子自增序号，见 brief/06）
TEAM = {'B1': (14, 17), 'B3': (10, 13)}


def fvec(v):
    """float 三元组 → 'x,y,z'（无空格）。"""
    return ','.join(str(float(x)) for x in v)


def S(name, d, target, tgt_yaw=90.0, occ=None, spin=False, sec=3.0):
    """构造一条场景。

    target  目标装甲 'B3'(蓝步兵/slapper) 或 'B1'(蓝英雄/HERO)。
    tgt_yaw 目标朝向：90=正视 / 140=斜视 50°。
    occ     (veh, x)：挡板车类型 + Bevy x 位置（玩家与目标连线中点），None=无遮挡。
    spin    True 则录制期间自转目标（B1 直接 U；B3 先 Tab 再 U）。
    sec     录制秒数（brief/07 §1.3）。
    """
    sc = dict(name=name, d=d, target=target, tgt_yaw=tgt_yaw, occ=occ,
              spin=spin, sec=sec,
              player_pos=(-d, 1.0, 6.0), player_yaw=-90.0,
              hero_pos=(13.0, 1.0, -7.0), hero_yaw=0.0,
              slapper_pos=(-13.0, 1.0, 7.0), slapper_yaw=0.0)
    if target == 'B3':
        sc['slapper_pos'] = (0.0, 1.0, 6.0)
        sc['slapper_yaw'] = tgt_yaw
    else:  # B1
        sc['hero_pos'] = (0.0, 1.0, 6.0)
        sc['hero_yaw'] = tgt_yaw
    if occ is not None:
        veh, x = occ
        if veh == 'B1':
            sc['hero_pos'] = (x, 1.0, 6.0)
            sc['hero_yaw'] = 90.0
        else:
            sc['slapper_pos'] = (x, 1.0, 6.0)
            sc['slapper_yaw'] = 90.0
    return sc


SCENARIOS = [
    # 1.5 m
    S('M01', 1.5, 'B3'),
    S('M02', 1.5, 'B1'),
    S('M03', 1.5, 'B3', tgt_yaw=140.0),
    S('M04', 1.5, 'B1', tgt_yaw=140.0),
    # 3 m
    S('M05', 3.0, 'B3'),
    S('M06', 3.0, 'B1'),
    S('M07', 3.0, 'B3', tgt_yaw=140.0),
    S('M08', 3.0, 'B1', tgt_yaw=140.0),
    S('M09', 3.0, 'B3', spin=True, sec=5.0),
    S('M10', 3.0, 'B1', spin=True, sec=5.0),
    S('M11', 3.0, 'B3', occ=('B1', -1.5), sec=5.0),
    S('M12', 3.0, 'B1', occ=('B3', -1.5), sec=5.0),
    # 6 m
    S('M13', 6.0, 'B3'),
    S('M14', 6.0, 'B1'),
    S('M15', 6.0, 'B3', tgt_yaw=140.0),
    S('M16', 6.0, 'B1', tgt_yaw=140.0),
    S('M17', 6.0, 'B1', spin=True, sec=5.0),
    S('M18', 6.0, 'B3', occ=('B1', -3.0), sec=5.0),
    # 10 m
    S('M19', 10.0, 'B3', sec=5.0),
    S('M20', 10.0, 'B1', sec=5.0),
]


def build_env(sc, pitch=None):
    env = dict(os.environ)
    env['DAEDALUS_PLAYER_POS'] = fvec(sc['player_pos'])
    env['DAEDALUS_PLAYER_YAW'] = str(sc['player_yaw'])
    env['DAEDALUS_HERO_POS'] = fvec(sc['hero_pos'])
    env['DAEDALUS_HERO_YAW'] = str(sc['hero_yaw'])
    env['DAEDALUS_SLAPPER_POS'] = fvec(sc['slapper_pos'])
    env['DAEDALUS_SLAPPER_YAW'] = str(sc['slapper_yaw'])
    if pitch is not None:
        env['DAEDALUS_GIMBAL_PITCH'] = f'{pitch:.2f}'
    return env


class TfProbe(Node):
    """订阅 /tf，把相机光轴与目标装甲的方位/俯仰残差算出来（帧无关，直接复用）。"""
    def __init__(self):
        super().__init__('record_m_matrix_probe')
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

    def wait_tf(self, timeout=25.0):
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

    def check(self, target):
        lo, hi = TEAM[target]
        C = world_T('camera_optical_frame', self.tree, {})
        cam = C[:3, 3]
        ax = C[:3, :3] @ np.array([0.0, 0.0, 1.0])
        az_c = math.degrees(math.atan2(ax[1], ax[0]))
        el_c = math.degrees(math.atan2(ax[2], math.hypot(ax[0], ax[1])))
        out = []
        for i in range(lo, hi + 1):
            k = f'armor_{i}'
            if k not in self.tree:
                continue
            p = world_T(k, self.tree, {})[:3, 3]
            d = p - cam
            az = math.degrees(math.atan2(d[1], d[0]))
            da = _wrapd(az - az_c)
            el = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
            de = el - el_c
            out.append((k, float(np.linalg.norm(d)), da, de))
        return sorted(out, key=lambda r: r[1])

    def aim(self, target, max_iter=14, tol=0.7):
        """方向键闭环，把相机光轴对准目标（B3/B1）。返回 (ok, az_err, el_err)。"""
        lo, hi = TEAM[target]
        cands = []
        for i in range(lo, hi + 1):
            k = f'armor_{i}'
            if k not in self.tree:
                continue
            p = world_T(k, self.tree, {})[:3, 3]
            cam = world_T('camera_optical_frame', self.tree, {})[:3, 3]
            cands.append((k, float(np.linalg.norm(p - cam))))
        if not cands:
            print('    !! 对准失败：TF 里没有目标装甲帧')
            return False, 999.0, 999.0
        name, _ = min(cands, key=lambda x: x[1])
        print(f'    对准目标 {name}')

        def residual():
            C = world_T('camera_optical_frame', self.tree, {})
            ax = C[:3, :3] @ np.array([0.0, 0.0, 1.0])
            cam = C[:3, 3]
            p = world_T(name, self.tree, {})[:3, 3]
            d = p - cam
            az_c = math.degrees(math.atan2(ax[1], ax[0]))
            el_c = math.degrees(math.atan2(ax[2], math.hypot(ax[0], ax[1])))
            az_w = math.degrees(math.atan2(d[1], d[0]))
            el_w = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
            return _wrapd(az_w - az_c), (el_w - el_c)

        # —— 标定：测每个键对残差的斜率（度/秒）——
        az0, el0 = residual()
        hold_key('Down', 0.4)
        self.spin(0.5)
        _, el1 = residual()
        hold_key('Up', 0.4)
        self.spin(0.5)
        hold_key('Right', 0.3)
        self.spin(0.5)
        az1, _ = residual()
        hold_key('Left', 0.3)
        self.spin(0.5)

        el_slope = (el1 - el0) / 0.4   # 按住 Down 时 el_err 的变化率
        az_slope = _wrapd(az1 - az0) / 0.3   # 按住 Right 时 az_err 的变化率
        print(f'    标定: Down→el_err {el_slope:+.1f}°/s  Right→az_err {az_slope:+.1f}°/s')
        if abs(el_slope) < 1.0 or abs(az_slope) < 1.0:
            print('    !! 方向键没让相机转（窗口没焦点？），放弃对准')
            return False, az0, el0

        el_dec = 'Down' if el_slope < 0 else 'Up'   # 使 el_err 减小的键
        el_inc = 'Up' if el_slope < 0 else 'Down'
        az_dec = 'Right' if az_slope < 0 else 'Left'
        az_inc = 'Left' if az_slope < 0 else 'Right'

        for it in range(max_iter):
            az, el = residual()
            if abs(az) < tol and abs(el) < tol:
                break
            if abs(az) > tol:
                hold_key(az_dec if az > 0 else az_inc, min(abs(az) / abs(az_slope), 1.5))
                self.spin(0.4)
            az, el = residual()
            if abs(el) > tol:
                hold_key(el_dec if el > 0 else el_inc, min(abs(el) / abs(el_slope), 1.5))
                self.spin(0.4)

        az, el = residual()
        print(f'    对准后残差: 方位 {az:+.2f}° 俯仰 {el:+.2f}°')
        return (abs(az) < 2.0 and abs(el) < 2.0), az, el


def measure_pitch(sc, probe):
    """在 pitch=0 的实例上测量目标装甲与相机位置，算出对准目标所需的 pitch。

    已验证公式：相机光轴仰角 = 25° + DAEDALUS_GIMBAL_PITCH（探针实测
    pitch=-31 → 仰角 -6.00°）。目标装甲高度取中位数（抗斜视/侧翻离群）。
    """
    lo, hi = TEAM[sc['target']]
    C = world_T('camera_optical_frame', probe.tree, {})
    cam = C[:3, 3]
    pts = []
    for i in range(lo, hi + 1):
        k = f'armor_{i}'
        if k in probe.tree:
            pts.append(world_T(k, probe.tree, {})[:3, 3])
    if not pts:
        return None
    arr = np.array(pts)
    y = float(np.median(arr[:, 2]))
    cx, cy = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
    horiz = math.hypot(cx - cam[0], cy - cam[1])
    elev = math.degrees(math.atan2(y - cam[2], horiz))
    return dict(pitch=elev - 25.0, elev=elev, cam_z=float(cam[2]),
                armor_y=y, dist=horiz, n=len(pts))


def start_sim(env, wait_ready=40.0, settle=10.0):
    subprocess.run(['pkill', '-x', 'daedalus'], check=False)
    time.sleep(2.0)
    with open(LOG, 'w') as log:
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


def _xenv():
    env = dict(os.environ)
    env['DISPLAY'] = env.get('DISPLAY', DISP)
    env.setdefault('XAUTHORITY', os.path.expanduser('~/.Xauthority'))
    return env


def find_window(timeout=12.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = subprocess.run(['xdotool', 'search', '--onlyvisible', '--name', WIN_PATTERN],
                           capture_output=True, text=True, env=_xenv())
        ids = [x for x in r.stdout.split() if x.strip()]
        if ids:
            return ids[0]
        time.sleep(0.5)
    return None


def tap_key(key, note=''):
    """单击一个键（触发 just_pressed，用于 toggle 型控制）。"""
    win = find_window()
    if not win:
        print(f'    !! 找不到仿真窗口，跳过按键 {key}{note}')
        return False
    subprocess.run(['xdotool', 'windowactivate', '--sync', str(win)], check=False, env=_xenv())
    time.sleep(0.2)
    subprocess.run(['xdotool', 'key', key], check=False, env=_xenv())
    print(f'    已按键 {key}{note}')
    return True


def hold_key(key, secs, note=''):
    """按住一个键 secs 秒（keydown→sleep→keyup），用于云台方向键连续控制。"""
    win = find_window()
    if not win:
        print(f'    !! 找不到仿真窗口，跳过按住 {key}{note}')
        return False
    subprocess.run(['xdotool', 'windowactivate', '--sync', str(win)], check=False, env=_xenv())
    time.sleep(0.15)
    subprocess.run(['xdotool', 'keydown', key], check=False, env=_xenv())
    time.sleep(secs)
    subprocess.run(['xdotool', 'keyup', key], check=False, env=_xenv())
    return True


def _wrapd(d):
    return (d + 180.0) % 360.0 - 180.0


def record(sc, seconds):
    if sc['spin']:
        proc = subprocess.Popen(['bash', RECORD_BAG, sc['name'], str(int(seconds))],
                                stdout=sys.stdout, stderr=sys.stderr)
        time.sleep(3.0)   # 等 record_bag.sh 完成话题发现、ros2 bag record 开录
        if sc['target'] == 'B3':
            # ActiveSlapper 初始在 HERO 上，要先 Tab 切到步兵，U 才会转目标 B3
            tap_key('Tab', '（切换 ActiveSlapper hero→slapper）')
            time.sleep(0.5)
        tap_key('u', '（toggle 遥控底盘自转）')
        proc.wait()
        return proc.returncode
    return subprocess.run(['bash', RECORD_BAG, sc['name'], str(int(seconds))],
                          check=False).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='逗号分隔的场景名，如 M01,M11')
    ap.add_argument('--seconds', type=float, default=None, help='覆盖每场景录制秒数')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-check', action='store_true')
    ap.add_argument('--skip-aim', action='store_true', help='跳过云台对准（只做校验）')
    args = ap.parse_args()

    if args.list:
        for s in SCENARIOS:
            flags = []
            if s['spin']:
                flags.append('自转U' + ('' if s['target'] == 'B1' else '(Tab+U)'))
            if s['occ']:
                flags.append(f"遮挡{s['occ'][0]}@{s['occ'][1]}")
            extra = ('  ' + '/'.join(flags)) if flags else ''
            print(f"  {s['name']:5s} {s['d']:>4.1f}m  目标{s['target']} yaw={s['tgt_yaw']:>4.0f}°  "
                  f"{s['sec']:>2.0f}s{extra}")
        return 0

    todo = SCENARIOS
    if args.only:
        want = {x.strip() for x in args.only.split(',')}
        todo = [s for s in SCENARIOS if s['name'] in want]
        if not todo:
            print(f'没有匹配的场景；可选：{[s["name"] for s in SCENARIOS]}')
            return 2

    if args.dry_run:
        for sc in todo:
            sec = args.seconds if args.seconds else sc['sec']
            flags = (' 自转U' if sc['spin'] else '') + (f" 遮挡{sc['occ']}" if sc['occ'] else '')
            print(f"\n=== {sc['name']}  {sc['d']}m 目标{sc['target']} "
                  f"yaw={sc['tgt_yaw']}° {sec}s{flags} ===")
            env = build_env(sc)
            print('  ' + ' '.join(f'{k}={v}' for k, v in env.items() if k.startswith('DAEDALUS_')))
        return 0

    rclpy.init()
    probe = TfProbe()
    results = []
    for i, sc in enumerate(todo, 1):
        sec = args.seconds if args.seconds else sc['sec']
        flags = (' 自转U' if sc['spin'] else '') + (f" 遮挡{sc['occ']}" if sc['occ'] else '')
        print(f"\n=== [{i}/{len(todo)}] {sc['name']}  {sc['d']}m 目标{sc['target']} "
              f"yaw={sc['tgt_yaw']}° {sec}s{flags} ===")

        # ① 测量：pitch=0 的实例读出目标装甲的真实高度，算出对准所需 pitch
        pitch = 0.0
        if not args.skip_aim:
            try:
                start_sim(build_env(sc, -30.0))  # 先给个俯视角度，窗口里能看到地面/目标而不是天空
                probe.tree = None
                probe.wait_tf(25.0)
                info = measure_pitch(sc, probe)
            except RuntimeError as e:
                print(f'    !! 测量失败：{e}')
                results.append((sc['name'], 'SIM_FAIL', -1))
                continue
            if info is None:
                print('    !! 测量失败：TF 里没有目标装甲帧')
                results.append((sc['name'], 'NO_TARGET', -1))
                continue
            pitch = info['pitch']
            print(f"    测量: 相机高 {info['cam_z']:.3f}m 目标装甲高 {info['armor_y']:.3f}m "
                  f"距离 {info['dist']:.2f}m → 需要仰角 {info['elev']:+.1f}° ⇒ pitch={pitch:+.1f}°")

        # ② 录制：用算出的 pitch 重启，校验后开录
        try:
            start_sim(build_env(sc, pitch))
        except RuntimeError as e:
            print(f'    !! {e}')
            results.append((sc['name'], 'SIM_FAIL', -1))
            continue
        ok = None
        if not args.skip_check:
            probe.tree = None
            try:
                probe.wait_tf(25.0)
                rows = probe.check(sc['target'])
                print('  对准校验：')
                for k, d, da, de in rows[:4]:
                    print(f'    {k:10s} d={d:5.2f}m  方位残差 {da:+6.2f}°  俯仰残差 {de:+6.2f}°')
                best = min(rows, key=lambda r: abs(r[2]) + abs(r[3])) if rows else None
                ok = (best is not None and abs(best[2]) < 4.0 and abs(best[3]) < 4.0
                      and abs(best[1] - sc['d']) < 0.6)
                if best is None:
                    print('    !! 校验不过：TF 里没有目标装甲帧')
                elif not ok:
                    print(f'    !! 校验不过：|方位| {abs(best[2]):.2f}° 或 |俯仰| {abs(best[3]):.2f}°'
                          f' 或距离 {best[1]:.2f}≠{sc["d"]}m')
            except RuntimeError as e:
                print(f'    !! {e}')
        rc = record(sc, sec)
        chk = 'skip' if args.skip_check else ('OK' if ok else 'WARN')
        results.append((sc['name'], chk, rc))

    subprocess.run(['pkill', '-x', 'daedalus'], check=False)
    probe.destroy_node()
    rclpy.shutdown()
    print('\n=== 汇总 ===')
    for name, chk, rc in results:
        print(f'  {name:5s} 校验={chk:8s} 录制rc={rc}')
    print('下一步：bash vision/data/export_frames.sh --bag ~/bags/<名>_<ts> --stride 2')
    print('         bash vision/data/autolabel_tf.sh --large-frames armor_14,armor_15,armor_16,armor_17')
    return 0


if __name__ == '__main__':
    sys.exit(main())
