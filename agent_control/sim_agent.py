#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sim_agent.py —— Daedalus（Rust/Bevy RoboMaster 仿真器）的「agent 操控」控制层。

一句话：让 agent（或脚本）直接**驱动仿真里的机器人底盘 + 瞄准相机镜头**，
绕开「窗口焦点丢失 / 按键静默失效」这类纯键盘注入的坑。

--------------------------------------------------------------------------------
源码级确认的控制契约（不再是猜测）
--------------------------------------------------------------------------------
1. 云台/镜头 = ROS2 话题，**不是键盘**。
   - 话题：`/rm_gimbal/cmd`，类型 `rm_interfaces/msg/GimbalCmd`（QoS=sensor_data）。
   - 字段（单位是「度」，不是弧度）：
       float64 pitch      # 自竖直轴起算 -> 水平 = 90，低头 > 90，抬头 < 90
       float64 yaw        # 度
       float64 yaw_diff   # 仿真器不读，填 0
       float64 pitch_diff # 仿真器不读，填 0
       float64 distance   # == -1.0 表示「目标丢失」-> 整条消息被丢弃，云台不动！
       bool    fire_advice# true 则按射速限制开火
   - 来源：src/ros2/topic.rs:160、src/ros2/plugin.rs:309-353、src/systems/gimbal_pid.rs:13-25。
   - 前置：F5（autoaim 开关）必须为 ON，方向键才让位给外部 /rm_gimbal/cmd。
   - 注意：仓库 README 里的 `/armor_solver/cmd_gimbal` 是过时错值（见 rm_autoaim 注释）。

2. 底盘移动 = **只能键盘**（xdotool XTEST 全局按键）。
   - 己方车（红方，带相机）：Robot 视角下 WASD 平移，Q 底盘自转，方向键云台，Space 开火。
   - 蓝方 HERO（唯一可遥控假人，scene.rs ActiveSlapper）：I/K 前/后，J/L 左/右，
     U/O 自转，F/V/C/B 云台，ShiftRight 加速。
   - ⚠️ Bevy/SDL 会忽略 XSendEvent，所以必须用 `xdotool key/keydown/keyup`
     （XTEST，先 windowactivate 拿焦点），**不能用 `xdotool key --window`**。

3. 位姿/距离反馈 = **只用 /tf**（`/camera_pose`、`/odom_pose` 话题当前是坏的，
   恒为 (0,0,0)；`/tf` 里有 map/odom/gimbal_link/camera_link/camera_optical_frame/
   armor_* 等真实变换，aim_probe.py 已证明可用）。
   - camera 内参 K 来自 /camera_info（默认 1303.675, 1303.675, 720, 540）。
   - 图 1440x1080，cx=720, cy=540。

--------------------------------------------------------------------------------
用法
--------------------------------------------------------------------------------
先 source 两个环境：
    source /opt/ros/humble/setup.bash
    source ~/rm_ws/install/setup.bash        # 提供 rm_interfaces / rm_autoaim / vision_detect

然后：
    python3 agent_control/sim_agent.py status                 # 看窗口/话题/目标是否在画面
    python3 agent_control/sim_agent.py window                 # 找到并激活仿真窗口
    python3 agent_control/sim_agent.py aim --yaw 0 --pitch 90 --hold 3   # 云台钉在水平 3 秒
    python3 agent_control/sim_agent.py center --tol 20        # 视觉伺服：把最近装甲板居中
    python3 agent_control/sim_agent.py drive --key l --hold 5 # 蓝方左移 5 秒（B 平移场景）
    python3 agent_control/sim_agent.py dist                   # 相机到最近装甲板的距离
    python3 agent_control/sim_agent.py watch                  # 实时打印目标 u,v,d + 检出

也可当库 import：
    from sim_agent import SimController
    ctl = SimController()                 # 默认 dry_run=False
    ctl.activate()                        # 聚焦窗口
    ctl.aim_hold(0.0, 90.0, 2.0)          # 水平 2 秒
    u, v, d, name = ctl.target_uv()       # 最近装甲板在画面里的像素坐标 + 距离
--------------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

# ---- 复用 rm_autoaim 的云台适配层（已源码级验证，见 gimbal_adapter.py 头注释）----
_rm_autoaim_site = os.path.expanduser(
    '~/rm_ws/install/rm_autoaim/lib/python3.10/site-packages')
if os.path.isdir(_rm_autoaim_site):
    sys.path.insert(0, _rm_autoaim_site)
from rm_autoaim.gimbal_adapter import (          # noqa: E402
    GimbalCommandAdapter,
    PITCH_LEVEL_VERTICAL_REFERENCE,
    DISTANCE_LOST,
)

# ---- vision_detect（检测装甲板）----
for _p in (
    os.path.expanduser('~/rm_ws/install/vision_detect/lib/python3.10/site-packages'),
    '/home/gjd/robomaster/ros_ws/src/vision_detect',
):
    if os.path.isdir(_p):
        sys.path.insert(0, _p)
from vision_detect.detector import detect, load_params   # noqa: E402

DISP = os.environ.get('DISPLAY', ':1')
# ⚠️ 窗口匹配：优先按 WM_CLASS（= 二进制名 daedalus），标题匹配只做兜底。
#    标题匹配很容易误中浏览器标签页（例：Firefox 标签「检索Robomaster考核信息」
#    会命中 "RoboMaster"），所以标题模式必须锚定整串、区分大小写。
WIN_CLASS = 'daedalus'
WIN_PATTERN = '^(daedalus|Daedalus|bevy)$'
IMAGE_W, IMAGE_H = 1440, 1080


# ---------------------------------------------------------------------------
# tf 工具（与 aim_probe.py 同一套，已在录制流程里验证过）
# ---------------------------------------------------------------------------
def _quat_to_mat(t, q):
    x, y, z, w = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def tf_lookup(edges, target, depth=0):
    """从 map 出发，递归解析 child -> map 的 4x4 齐次变换。"""
    if target == 'map':
        return np.eye(4)
    if target not in edges or depth > 12:
        return None
    parent, t, q = edges[target]
    pm = tf_lookup(edges, parent, depth + 1)
    return None if pm is None else pm @ _quat_to_mat(t, q)


class SimController(Node):
    """Daedalus 操控封装：云台(ROS2) + 底盘(键盘) + 反馈(/tf + /image_raw)。"""

    def __init__(self, dry_run: bool = False):
        super().__init__('sim_agent')
        self.dry_run = dry_run

        # 云台发布器（复用已测试的适配层；空 profile = 全部默认值）
        self.gimbal = GimbalCommandAdapter(self, {}, dry_run=dry_run)
        self.gimbal.setup()

        q = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                       history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, '/image_raw', self._on_img, q)
        self.create_subscription(CameraInfo, '/camera_info', self._on_ci, 10)
        self.create_subscription(TFMessage, '/tf', self._on_tf, 10)

        self.edges = {}
        self.K = (1303.675, 1303.675, IMAGE_W / 2, IMAGE_H / 2)
        self._img = None
        try:
            self._params = load_params()
        except Exception:
            self._params = None

    # -- 订阅回调 -----------------------------------------------------------
    def _on_tf(self, m: TFMessage):
        e = {}
        for tr in m.transforms:
            t, q = tr.transform.translation, tr.transform.rotation
            e[tr.child_frame_id] = (tr.header.frame_id,
                                    np.array([t.x, t.y, t.z]),
                                    np.array([q.x, q.y, q.z, q.w]))
        self.edges = e

    def _on_ci(self, m: CameraInfo):
        k = list(m.k)
        if len(k) >= 9:
            self.K = (k[0], k[4], k[2], k[5])

    def _on_img(self, m: Image):
        self._img = np.frombuffer(bytes(m.data), np.uint8).reshape(
            m.height, m.width, 3)[:, :, ::-1].copy()

    # -- 窗口 / 键盘 --------------------------------------------------------
    def _xd(self, *args):
        env = dict(os.environ)
        env['DISPLAY'] = DISP
        env.setdefault('XAUTHORITY', os.path.expanduser('~/.Xauthority'))
        return subprocess.run(['xdotool', *args], env=env,
                              capture_output=True, text=True)

    def find_window(self):
        # 优先按 WM_CLASS（= 二进制名）匹配，标题匹配只做兜底（标题容易误中浏览器标签）
        for args in (('search', '--onlyvisible', '--class', WIN_CLASS),
                     ('search', '--onlyvisible', '--name', WIN_PATTERN)):
            r = self._xd(*args)
            for line in r.stdout.splitlines():
                if line.strip():
                    return line.strip()
        return None

    def activate(self) -> bool:
        win = self.find_window()
        if not win:
            return False
        self._xd('windowactivate', '--sync', win)
        self._xd('windowfocus', '--sync', win)
        return True

    def tap(self, *keys, delay: float = 0.2):
        """点按一串键（每次先重新聚焦窗口）。"""
        self.activate()
        for k in keys:
            if k:
                self._xd('key', k)
                time.sleep(delay)

    def hold(self, key: str, seconds: float):
        """按住一个键 seconds 秒后松开（用于底盘匀速平移/自转）。"""
        self.activate()
        self._xd('keydown', key)
        time.sleep(seconds)
        self._xd('keyup', key)

    # -- 云台 ---------------------------------------------------------------
    def publish_gimbal(self, yaw_deg, pitch_deg, distance=None, fire=False):
        self.gimbal.publish(yaw_deg, pitch_deg, distance, fire)

    def aim_hold(self, yaw_deg, pitch_deg, seconds, distance=None, rate_hz=20.0):
        """以 rate_hz 持续发布同一角度，让云台位置环收敛并保持。"""
        end = time.time() + seconds
        period = 1.0 / rate_hz
        while time.time() < end:
            self.publish_gimbal(yaw_deg, pitch_deg, distance)
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(period)
        # 最后再发一次，让位置环停在目标
        self.publish_gimbal(yaw_deg, pitch_deg, distance)

    # -- 反馈 ---------------------------------------------------------------
    def camera_pose(self):
        """camera_optical_frame 在 map 下的 4x4；拿不到返回 None。"""
        return tf_lookup(self.edges, 'camera_optical_frame')

    def armor_candidates(self, own_exclude_radius=1.2):
        """画面内可投射的装甲板列表 [(dist, name, u, v, inside), ...]，
        距离按相机光学系 z（向前）。"""
        cam = self.camera_pose()
        if cam is None:
            return []
        fx, fy, cx, cy = self.K
        inv = np.linalg.inv(cam)
        own_M = tf_lookup(self.edges, 'odom')
        own = own_M[:3, 3] if own_M is not None else None
        cands = []
        for child in self.edges:
            if not child.startswith('armor_'):
                continue
            M = tf_lookup(self.edges, child)
            if M is None:
                continue
            if own is not None and float(np.linalg.norm(M[:3, 3] - own)) < own_exclude_radius:
                continue
            p = inv @ np.append(M[:3, 3], 1.0)
            if p[2] <= 0.2:
                continue
            u = fx * p[0] / p[2] + cx
            v = fy * p[1] / p[2] + cy
            inside = 0 <= u < IMAGE_W and 0 <= v < IMAGE_H
            cands.append((float(p[2]), child, u, v, inside))
        return cands

    def target_uv(self):
        """最近且在画面内的装甲板 -> (u, v, dist, name)；无则 (None,)*4。"""
        cands = self.armor_candidates()
        if not cands:
            return None, None, None, None
        inside = [c for c in cands if c[4]] or cands
        d, name, u, v, _ = min(inside, key=lambda c: c[0])
        return u, v, d, name

    def distance(self):
        u, v, d, name = self.target_uv()
        return d

    def detect_target(self):
        """vision_detect 检出的第一块装甲板，返回其像素中心 (u, v)。"""
        if self._img is None or self._params is None:
            return None
        try:
            armors, _ = detect(self._img, self._params)
        except Exception:
            return None
        if not armors:
            return None
        a = armors[0]
        pts = getattr(a, 'points', None) or getattr(a, 'pts', None)
        if pts is not None and len(pts) >= 4:
            u = float(np.mean([p[0] for p in pts]))
            v = float(np.mean([p[1] for p in pts]))
            return u, v
        return None

    def spin_until(self, cond, timeout):
        """自旋最多 timeout 秒，直到 cond() 为真。"""
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if cond():
                return True
        return False

    # -- 视觉伺服（居中最近装甲板）----------------------------------------
    def servo_center(self, tol_px=20.0, max_sec=15.0,
                     yaw_sign=1.0, pitch_sign=1.0,
                     gain_yaw=0.06, gain_pitch=0.12):
        """把最近装甲板伺服到画面中心。

        符号约定若反了（目标越调越偏），把 yaw_sign / pitch_sign 取反即可；
        可用 `calibrate` 子命令一次测出正确符号。
        """
        yaw, pitch = 0.0, PITCH_LEVEL_VERTICAL_REFERENCE
        end = time.time() + max_sec
        last = None
        while time.time() < end:
            u, v, d, name = self.target_uv()
            if u is None:
                self.publish_gimbal(yaw, pitch, d)
                rclpy.spin_once(self, timeout_sec=0.1)
                continue
            err_u, err_v = u - IMAGE_W / 2, v - IMAGE_H / 2
            if abs(err_u) <= tol_px and abs(err_v) <= tol_px:
                self.get_logger().info(
                    f'servo 完成: {name} 居中 (u={u:.1f},v={v:.1f},d={d:.2f}m)')
                return True, (yaw, pitch, d, name)
            yaw += yaw_sign * gain_yaw * err_u
            pitch += pitch_sign * gain_pitch * err_v
            pitch = max(45.0, min(135.0, pitch))
            self.publish_gimbal(yaw, pitch, d)
            self.get_logger().info(
                f'servo: err=({err_u:+.0f},{err_v:+.0f})px -> '
                f'yaw={yaw:+.1f} pitch={pitch:.1f} d={d:.2f}m')
            last = (yaw, pitch, d, name)
            rclpy.spin_once(self, timeout_sec=0.15)
        return False, last

    # -- 状态 ---------------------------------------------------------------
    def status_report(self):
        win = self.find_window()
        lines = []
        lines.append(f'DISPLAY={DISP}')
        lines.append(f'仿真窗口: {win or "未找到（仿真没在跑？）"}')
        u, v, d, name = self.target_uv()
        if name:
            inside = (0 <= u < IMAGE_W and 0 <= v < IMAGE_H)
            lines.append(f'最近装甲板: {name} 距离={d:.2f}m '
                         f'(u={u:.1f}, v={v:.1f}) {"画面内" if inside else "出画"}')
        else:
            lines.append('画面内无真值装甲板（/tf 或相机位姿不可用？）')
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _ensure_controller(args) -> SimController:
    ctl = SimController(dry_run=getattr(args, 'dry_run', False))
    return ctl


def _cmd_status(args):
    ctl = _ensure_controller(args)
    ctl.spin_until(lambda: bool(ctl.edges), 3.0)
    print(ctl.status_report())
    ctl.destroy_node()
    rclpy.shutdown()


def _cmd_window(args):
    ctl = _ensure_controller(args)
    win = ctl.find_window()
    print('窗口:', win or '未找到')
    if win:
        ctl.activate()
        r = ctl._xd('getwindowname', win)
        print('标题:', r.stdout.strip())
    ctl.destroy_node()
    rclpy.shutdown()


def _cmd_aim(args):
    ctl = _ensure_controller(args)
    if args.hold and args.hold > 0:
        ctl.aim_hold(args.yaw, args.pitch, args.hold, args.distance)
    else:
        ctl.publish_gimbal(args.yaw, args.pitch, args.distance)
    print(f'已发布 yaw={args.yaw} pitch={args.pitch} '
          f'distance={args.distance} (订阅者 {ctl.gimbal.subscription_count()})')
    ctl.destroy_node()
    rclpy.shutdown()


def _cmd_center(args):
    ctl = _ensure_controller(args)
    ok, last = ctl.servo_center(tol_px=args.tol, max_sec=args.timeout,
                                yaw_sign=args.yaw_sign, pitch_sign=args.pitch_sign)
    print('居中成功' if ok else f'超时未居中（末态 {last}）')
    ctl.destroy_node()
    rclpy.shutdown()


def _cmd_drive(args):
    ctl = _ensure_controller(args)
    if args.hold and args.hold > 0:
        ctl.hold(args.key, args.hold)
        print(f'按住 {args.key} {args.hold}s 已松开')
    else:
        ctl.tap(args.key)
        print(f'点按 {args.key}')
    ctl.destroy_node()
    rclpy.shutdown()


def _cmd_dist(args):
    ctl = _ensure_controller(args)
    ctl.spin_until(lambda: bool(ctl.edges), 3.0)
    d = ctl.distance()
    print(f'距离: {d:.2f}m' if d is not None else '无法计算（无目标）')
    ctl.destroy_node()
    rclpy.shutdown()


def _cmd_watch(args):
    ctl = _ensure_controller(args)
    last = 0.0
    try:
        while True:
            if time.time() - last >= 0.5:
                last = time.time()
                u, v, d, name = ctl.target_uv()
                det = ctl.detect_target()
                dstr = f'[d={d:5.2f}m] {name} (u={u:6.1f},v={v:6.1f})' if name else '[d=  --  ] 无目标'
                print(dstr, '| detect:', det or '无', flush=True)
            rclpy.spin_once(ctl, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    ctl.destroy_node()
    rclpy.shutdown()


def _cmd_calibrate(args):
    """测出 servo 的正确符号：+5° yaw 与 +5° pitch 各 nudge 一次，看目标像素怎么动。"""
    ctl = _ensure_controller(args)
    ctl.spin_until(lambda: bool(ctl.edges), 3.0)
    u0, v0, d0, name = ctl.target_uv()
    if u0 is None:
        print('先让目标出现在画面里再 calibrate')
        ctl.destroy_node()
        rclpy.shutdown()
        return

    def _probe(axis, delta):
        ua, va, _, _ = ctl.target_uv()
        yaw, pitch = 0.0, 90.0
        for _ in range(30):
            if axis == 'yaw':
                yaw += delta
            else:
                pitch += delta
            ctl.publish_gimbal(yaw, pitch, d0)
            rclpy.spin_once(ctl, timeout_sec=0.05)
            time.sleep(0.03)
        ctl.spin_until(lambda: ctl.target_uv()[0] is not None, 2.0)
        ub, vb, _, _ = ctl.target_uv()
        return ub - ua, vb - va

    du_yaw, dv_yaw = _probe('yaw', +2.0)
    du_pit, dv_pit = _probe('pitch', +2.0)
    print(f'+yaw:  du={du_yaw:+.1f}px  dv={dv_yaw:+.1f}px')
    print(f'+pitch: du={du_pit:+.1f}px dv={dv_pit:+.1f}px')
    print('servo 建议: 若 du/yaw<0 则 yaw_sign=+1，否则 -1；'
          '若 dv/pitch>0 则 pitch_sign=+1，否则 -1')
    ctl.destroy_node()
    rclpy.shutdown()


def build_parser():
    p = argparse.ArgumentParser(description='Daedalus agent 操控控制层')
    p.add_argument('--dry-run', action='store_true', help='只打印不发布（无需仿真）')
    sub = p.add_subparsers(dest='cmd', required=True)

    sub.add_parser('status').set_defaults(func=_cmd_status)
    sub.add_parser('window').set_defaults(func=_cmd_window)
    sub.add_parser('watch').set_defaults(func=_cmd_watch)
    sub.add_parser('dist').set_defaults(func=_cmd_dist)

    a = sub.add_parser('aim')
    a.add_argument('--yaw', type=float, required=True)
    a.add_argument('--pitch', type=float, default=90.0,
                   help='自竖直轴起算，90=水平')
    a.add_argument('--distance', type=float, default=None,
                   help='默认 6.0；不能是 -1.0')
    a.add_argument('--hold', type=float, default=0.0, help='持续发布秒数')
    a.set_defaults(func=_cmd_aim)

    c = sub.add_parser('center')
    c.add_argument('--tol', type=float, default=20.0, help='像素容差')
    c.add_argument('--timeout', type=float, default=15.0)
    c.add_argument('--yaw-sign', type=float, default=1.0)
    c.add_argument('--pitch-sign', type=float, default=1.0)
    c.set_defaults(func=_cmd_center)

    d = sub.add_parser('drive')
    d.add_argument('--key', required=True, help='如 l / i / w / Up / q')
    d.add_argument('--hold', type=float, default=0.0)
    d.set_defaults(func=_cmd_drive)

    sub.add_parser('calibrate').set_defaults(func=_cmd_calibrate)
    return p


def _ensure_writable_ros_log_dir():
    """~/.ros/log 在本容器里是只读的，rclpy.init 会因此崩。

    这里自动把 ROS_LOG_DIR 重定向到可写目录（优先工作区，退 /tmp），
    用户若已显式设置 ROS_LOG_DIR 则尊重用户选择。
    """
    if os.environ.get('ROS_LOG_DIR'):
        return
    default = os.path.join(os.path.expanduser('~'), '.ros', 'log')
    try:
        os.makedirs(default, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=default):
            pass
        return  # 默认目录可写，无需重定向
    except OSError:
        pass
    for cand in (os.path.join(os.path.dirname(os.path.abspath(__file__)), '.ros_log'),
                 '/tmp/ros_log'):
        try:
            os.makedirs(cand, exist_ok=True)
            os.environ['ROS_LOG_DIR'] = cand
            return
        except OSError:
            continue


def main(argv=None):
    args = build_parser().parse_args(argv)
    _ensure_writable_ros_log_dir()
    rclpy.init()
    args.func(args)


if __name__ == '__main__':
    main()
