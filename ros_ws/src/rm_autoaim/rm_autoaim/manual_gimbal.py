#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""manual_gimbal —— 手动/脚本化云台节点（考核 PDF「S0 任务 3」）。

发布 `/rm_gimbal/cmd`（`rm_interfaces/msg/GimbalCmd`），让蓝方步兵的云台
按指定 yaw/pitch 转动。

## 角度约定（**先读这段，否则云台不会按预期动**）

已从源码确认（证据链见 `rm_autoaim/gimbal_adapter.py` 模块文档）：

* `yaw`：**度**。0° = 车头正前方，正方向见 `yaw_sign`。
* `pitch`：**度，自竖直轴起算** → **水平 = 90°**，抬头 < 90°，低头 > 90°。
* 云台内部俯仰限位 ±45°（`config.toml` 的 `gimbal_pitch_limit=0.785 rad`），
  换算到本约定即 **pitch ∈ [45°, 135°]**。

> 因此本节点所有参数、命令行、日志里的 pitch **都默认是「自竖直轴起算」的度**，
> 水平就是 90。若你习惯「自水平面起算」（水平=0），把 YAML 里
> `pitch_reference` 改成 `horizontal`，节点会自动 +90 转换。

## 三种输入模式

* `scan`（**默认，也是主力**）：纯脚本化扫描，yaw 来回摆、pitch 可选轻微点头。
  **完全不依赖 TTY**，通过 SSH 也能稳定跑；录数据集时靠它让云台动起来。
* `hold`：把云台钉在指定 yaw/pitch（`--yaw/--pitch`）。
* `keyboard`：`w/s` 调 pitch、`a/d` 调 yaw、`空格` 切换发射、`r` 归位到水平、`q` 退出。
  **stdin 不是 TTY（SSH/管道/launch）时自动降级为 `scan` 并告警** ——
  这是刻意设计，因为本项目就是 SSH 操作的。

## 为什么默认 `scan` 而不是 `keyboard`

SSH 里 `ros2 run` 的 stdin 通常不是 TTY，`termios` 会直接抛异常，键盘读不到字符。
把「不依赖 TTY」的扫描模式做成默认，才能保证 `ros2 launch` 一跑云台就动、且可复现。

## 运行方式

    # 脚本化扫描（默认，无需 TTY）
    ros2 run rm_autoaim manual_gimbal

    # 钉住指定角度 10 秒（pitch=90 即水平）
    ros2 run rm_autoaim manual_gimbal --yaw 15 --pitch 85 --duration 10

    # 键盘（必须在真正的图形终端里）
    ros2 run rm_autoaim manual_gimbal --mode keyboard

    # 不发布、只打印将要发出的指令（脱离 rm_interfaces 也能验证逻辑）
    ros2 run rm_autoaim manual_gimbal --dry-run

    # 30 秒后开始持续发「目标丢失」(distance=-1.0)，验证 S3 约定
    ros2 run rm_autoaim manual_gimbal --lost-after 30

    # launch
    ros2 launch rm_autoaim manual_gimbal.launch.py
"""
import argparse
import atexit
import math
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from rm_autoaim.gimbal_adapter import (
    DISTANCE_LOST,
    GIMBAL_CMD_TOPIC,
    GIMBAL_CMD_TYPE,
    PITCH_LEVEL_VERTICAL_REFERENCE,
    GimbalCommandAdapter,
    GimbalInterfaceError,
)
from rm_autoaim.utils import clamp, fmt, force_utf8_stdio
from rm_autoaim.yaml_params import (
    ParamBinder,
    extract_node_params,
    load_yaml_document,
    resolve_installed_params_file,
)

VALID_MODES = ('scan', 'hold', 'keyboard')
VALID_SHAPES = ('triangle', 'sine')
VALID_FIRE_MODES = ('off', 'always', 'pulse')


def _strip_ros_args(argv):
    """摘掉 `--ros-args ...`，只留本节点自己的参数。"""
    try:
        from rclpy.utilities import remove_ros_args
        return list(remove_ros_args(args=list(argv)))
    except Exception:
        out = []
        for a in argv:
            if a == '--ros-args':
                break
            out.append(a)
        return out


def _build_arg_parser():
    p = argparse.ArgumentParser(
        prog='manual_gimbal',
        description='手动/脚本化云台指令节点（S0）。未给出的参数取自 config/params.yaml。'
                    '角度单位一律为「度」，pitch 自竖直轴起算（水平=90）。')
    p.add_argument('--mode', choices=VALID_MODES, default=None,
                   help='输入模式：scan(默认,无需TTY) / hold / keyboard')
    p.add_argument('--yaw', type=float, default=None,
                   help='一次性指定 yaw（度）。给出即隐含 --mode hold')
    p.add_argument('--pitch', type=float, default=None,
                   help='一次性指定 pitch（度，自竖直轴起算，水平=90）。给出即隐含 --mode hold')
    p.add_argument('--fire', action='store_true', help='持续发射')
    p.add_argument('--no-fire', action='store_true', help='不发射（默认）')
    p.add_argument('--fire-mode', choices=VALID_FIRE_MODES, default=None,
                   dest='fire_mode', help='发射模式：off / always / pulse')
    p.add_argument('--scan', action='store_true', help='等价于 --mode scan')
    p.add_argument('--duration', type=float, default=None,
                   help='运行指定秒数后自动退出（0 表示一直跑）')
    p.add_argument('--lost-after', type=float, default=None, dest='lost_after',
                   help='运行该秒数后改为持续发布「目标丢失」(distance=-1.0)，'
                        '用于验证 S3 的丢失约定')
    p.add_argument('--dry-run', action='store_true',
                   help='只打印待发布的指令，不真正 publish')
    p.add_argument('--topic', default=None,
                   help='临时覆盖 profile 的 topic（不改 YAML，便于快速验证）')
    p.add_argument('--message-type', default=None, dest='message_type',
                   help='临时覆盖消息类型（默认 rm_interfaces/msg/GimbalCmd）')
    p.add_argument('--params-file', default=None, help='显式指定参数 YAML')
    return p


class ManualGimbal(Node):
    """云台手动/脚本化指令发布节点。

    内部角度表示：**度**，`pitch` 采用「自竖直轴起算」（水平=90）。
    这样日志、CLI、YAML 三者口径完全一致，不会出现「日志显示 0 但实际水平」的混乱。
    """

    NODE_NAME = 'manual_gimbal'

    def __init__(self, parameter_overrides=None, cli=None):
        super().__init__(self.NODE_NAME, parameter_overrides=parameter_overrides)
        self._cli = cli or {}

        yaml_params = self._resolve_yaml_params()
        self.binder = ParamBinder(self, yaml_params, self.get_logger())
        self._yaml_params = yaml_params
        self._declare_params()

        # ---- 状态 ----------------------------------------------------------
        self._t_start = time.monotonic()
        self._yaw_deg = self.yaw_deg_init
        self._pitch_deg = self.pitch_deg_init
        self._hold_yaw_deg = self._yaw_deg
        self._hold_pitch_deg = self._pitch_deg
        self._fire_toggle = None       # 键盘覆盖；None 表示由 fire_mode 决定
        self._quit_requested = False
        self._publish_count = 0
        self._lost_publish_count = 0
        self._adapter = None
        self._kb_ready = False
        self._kb_fd = None
        self._kb_old_term = None
        self._mode_effective = self.mode

        # ---- 接口适配层 ----------------------------------------------------
        self._setup_adapter()

        # ---- 交互模式 ------------------------------------------------------
        if self._mode_effective == 'keyboard':
            if not self._setup_keyboard():
                self.get_logger().warn(
                    '键盘模式不可用（stdin 不是 TTY，典型于 SSH/管道/launch 环境），'
                    '已自动降级为 scan 模式。若确实要键盘控制，'
                    '请在虚拟机图形终端的真实 TTY 里运行本节点。')
                self._mode_effective = 'scan'

        # ---- 定时发布 ------------------------------------------------------
        self.create_timer(1.0 / self.publish_rate_hz, self._on_publish_timer)

        # ---- 启动自检 ------------------------------------------------------
        self.get_logger().info('=' * 74)
        self.get_logger().info('manual_gimbal 已启动（S0 云台指令）')
        self.get_logger().info('  模式      : %s%s'
                               % (self._mode_effective,
                                  '' if self._mode_effective == self.mode
                                  else '（由 %s 降级）' % self.mode))
        self.get_logger().info('  发布频率  : %s Hz' % fmt(self.publish_rate_hz, 1))
        self.get_logger().info('  接口      : %s' % self._adapter.describe())
        self.get_logger().info(
            '  角度口径  : 度；pitch 自竖直轴起算 → 水平=%d°'
            % int(PITCH_LEVEL_VERTICAL_REFERENCE))
        self.get_logger().info(
            '  当前指向  : yaw=%s° pitch=%s°'
            % (fmt(self._yaw_deg, 2), fmt(self._pitch_deg, 2)))
        if self._mode_effective == 'scan':
            self.get_logger().info(
                '  扫描范围  : yaw[%s°, %s°] %s 周期 %ss'
                % (fmt(self.yaw_min_deg, 1), fmt(self.yaw_max_deg, 1),
                   self.scan_shape, fmt(self.scan_yaw_period_sec, 2)))
            if self.scan_pitch_enable:
                self.get_logger().info(
                    '              pitch[%s°, %s°] 周期 %ss（自竖直轴）'
                    % (fmt(self.scan_pitch_min_deg, 1),
                       fmt(self.scan_pitch_max_deg, 1),
                       fmt(self.scan_pitch_period_sec, 2)))
        self.get_logger().info('  发射      : %s' % self.fire_mode)
        if self.lost_after_sec > 0:
            self.get_logger().info(
                '  丢失演练  : %ss 后改为持续发布 distance=%s'
                % (fmt(self.lost_after_sec, 1), DISTANCE_LOST))
        if self.run_duration_sec > 0:
            self.get_logger().info('  自动退出  : %ss 后' % fmt(self.run_duration_sec, 1))
        if self.log_parameter_source:
            self.get_logger().info('  参数来源  : %s' % self.binder.report())
        self.get_logger().info('=' * 74)

    # -- 参数 ---------------------------------------------------------------

    def _resolve_yaml_params(self):
        default_pf = resolve_installed_params_file()
        self.declare_parameter('params_file', default_pf)
        pf = str(self.get_parameter('params_file').value or '') or default_pf
        doc, err = load_yaml_document(pf)
        if err:
            self.get_logger().warn(
                '参数文件不可用（%s）：%s —— 退回代码内默认值' % (pf, err))
            params = {}
        else:
            params = extract_node_params(doc, self.get_name())
        inner = str(params.get('params_file', '') or '')
        if inner and inner != pf:
            doc2, err2 = load_yaml_document(inner)
            if not err2:
                params = extract_node_params(doc2, self.get_name())
        return params

    def _declare_params(self):
        b = self.binder
        cli = self._cli

        # ---- 模式（命令行优先于 YAML）--------------------------------------
        self.mode = str(cli.get('mode') or b.get('mode', 'scan')).strip().lower()
        if self.mode not in VALID_MODES:
            self.get_logger().warn('mode=%r 非法，回落为 scan' % self.mode)
            self.mode = 'scan'
        if cli.get('scan'):
            self.mode = 'scan'
        if (cli.get('yaw') is not None or cli.get('pitch') is not None) \
                and cli.get('mode') is None:
            self.mode = 'hold'

        self.publish_rate_hz = max(1.0, float(b.get('publish_rate_hz', 50.0)))
        self.dry_run = bool(cli.get('dry_run')) or bool(b.get('dry_run', False))

        # ---- 云台接口（扁平参数）--------------------------------------------
        # 为什么不用嵌套的 `profiles: {...}`：
        #   ROS2 Humble 的 ParameterValue **没有结构体/dict 类型**，
        #   `config/params.yaml` 里写嵌套映射会导致 ros2 launch 注入参数时失败
        #   （或参数被静默丢弃）。因此这里用 `gimbal_` 前缀的**扁平参数**表达同一组配置，
        #   既能被 ros2 launch 直接注入，也能 `--ros-args -p gimbal_topic:=/xxx` 临时覆盖。
        self.topic_override = (
            cli.get('topic') or str(b.get('topic_override', '') or '') or None)
        self.message_type_override = (
            cli.get('message_type')
            or str(b.get('message_type_override', '') or '') or None)

        self.gimbal_topic = str(b.get('gimbal_topic', GIMBAL_CMD_TOPIC))
        self.gimbal_message_type = str(b.get('gimbal_message_type', GIMBAL_CMD_TYPE))
        self.gimbal_pitch_reference = str(
            b.get('gimbal_pitch_reference', 'vertical'))
        self.gimbal_yaw_sign = float(b.get('gimbal_yaw_sign', 1.0))
        self.gimbal_pitch_sign = float(b.get('gimbal_pitch_sign', 1.0))
        self.gimbal_yaw_offset_deg = float(b.get('gimbal_yaw_offset_deg', 0.0))
        self.gimbal_pitch_offset_deg = float(b.get('gimbal_pitch_offset_deg', 0.0))
        # 仿真器不读 yaw_diff/pitch_diff，保留字段填 0
        self.gimbal_yaw_diff = float(b.get('gimbal_yaw_diff', 0.0))
        self.gimbal_pitch_diff = float(b.get('gimbal_pitch_diff', 0.0))
        self.gimbal_default_distance = float(b.get('gimbal_default_distance', 6.0))
        self.gimbal_header_stamp = bool(b.get('gimbal_header_stamp', True))
        self.gimbal_header_frame_id = str(b.get('gimbal_header_frame_id', '') or '')
        # QoS 默认对齐 Daedalus 的 QosProfile::sensor_data()
        self.gimbal_qos_reliability = str(
            b.get('gimbal_qos_reliability', 'best_effort'))
        self.gimbal_qos_durability = str(b.get('gimbal_qos_durability', 'volatile'))
        self.gimbal_qos_history = str(b.get('gimbal_qos_history', 'keep_last'))
        self.gimbal_qos_depth = int(b.get('gimbal_qos_depth', 5))

        # 接口建立失败时的策略：fail = 直接失败；fallback_dry_run = 降级为只打印
        self.interface_error_policy = str(
            b.get('interface_error_policy', 'fail')).strip().lower()

        # ---- 初始 / 保持角度（度，pitch 自竖直轴）---------------------------
        if cli.get('yaw') is not None:
            self.yaw_deg_init = float(cli['yaw'])
        else:
            self.yaw_deg_init = float(b.get('yaw_deg_init', 0.0))
        if cli.get('pitch') is not None:
            self.pitch_deg_init = float(cli['pitch'])
        else:
            self.pitch_deg_init = float(
                b.get('pitch_deg_init', PITCH_LEVEL_VERTICAL_REFERENCE))

        # ---- 软限位（对 CLI 与扫描都生效）----------------------------------
        # 默认值来自 Daedalus config.toml 的 gimbal_pitch_limit=0.785rad=45°
        self.enable_limits = bool(b.get('enable_limits', True))
        self.yaw_limit_deg = float(b.get('yaw_limit_deg', 180.0))
        self.pitch_min_limit_deg = float(b.get('pitch_min_limit_deg', 45.0))
        self.pitch_max_limit_deg = float(b.get('pitch_max_limit_deg', 135.0))

        # ---- 扫描 ------------------------------------------------------------
        self.scan_shape = str(b.get('scan_shape', 'triangle')).strip().lower()
        if self.scan_shape not in VALID_SHAPES:
            self.get_logger().warn('scan_shape=%r 非法，回落为 triangle'
                                   % self.scan_shape)
            self.scan_shape = 'triangle'
        self.yaw_min_deg = float(b.get('yaw_min_deg', -60.0))
        self.yaw_max_deg = float(b.get('yaw_max_deg', 60.0))
        self.scan_yaw_period_sec = max(0.1, float(b.get('scan_yaw_period_sec', 8.0)))
        self.scan_pitch_enable = bool(b.get('scan_pitch_enable', True))
        self.scan_pitch_min_deg = float(b.get('scan_pitch_min_deg', 80.0))
        self.scan_pitch_max_deg = float(b.get('scan_pitch_max_deg', 100.0))
        self.scan_pitch_period_sec = max(0.1, float(b.get('scan_pitch_period_sec', 5.0)))

        # ---- 键盘步进 --------------------------------------------------------
        self.keyboard_yaw_step_deg = float(b.get('keyboard_yaw_step_deg', 1.0))
        self.keyboard_pitch_step_deg = float(b.get('keyboard_pitch_step_deg', 1.0))

        # ---- 发射 ------------------------------------------------------------
        self.fire_mode = str(
            cli.get('fire_mode') or b.get('fire_mode', 'off')).strip().lower()
        if self.fire_mode not in VALID_FIRE_MODES:
            self.get_logger().warn('fire_mode=%r 非法，回落为 off' % self.fire_mode)
            self.fire_mode = 'off'
        if cli.get('fire'):
            self.fire_mode = 'always'
        if cli.get('no_fire'):
            self.fire_mode = 'off'
        self.fire_pulse_hz = max(0.1, float(b.get('fire_pulse_hz', 2.0)))

        # ---- 运行控制 / 日志 -------------------------------------------------
        dur = cli.get('duration')
        self.run_duration_sec = max(
            0.0, float(dur) if dur is not None else float(b.get('run_duration_sec', 0.0)))
        lost = cli.get('lost_after')
        self.lost_after_sec = max(
            0.0, float(lost) if lost is not None else float(b.get('lost_after_sec', 0.0)))
        self.log_every_n = max(1, int(b.get('log_every_n', 50)))
        self.log_commands = bool(b.get('log_commands', True))
        self.log_parameter_source = bool(b.get('log_parameter_source', True))

        # 先做一次限位自检，早点暴露「写反了基准」这类配置错误
        if self.enable_limits and self.pitch_deg_init < self.pitch_min_limit_deg:
            self.get_logger().warn(
                'pitch_deg_init=%s° 低于下限 %s°。注意 pitch 自**竖直轴**起算，'
                '水平=90°；"抬头 10°" 应写 80，而不是 10。'
                % (fmt(self.pitch_deg_init, 2), fmt(self.pitch_min_limit_deg, 1)))

    # -- 适配层 -------------------------------------------------------------

    def _build_gimbal_profile(self):
        """用扁平参数拼出适配层需要的 profile dict。"""
        return {
            'topic': self.topic_override or self.gimbal_topic,
            'message_type': self.message_type_override or self.gimbal_message_type,
            'pitch_reference': self.gimbal_pitch_reference,
            'yaw_sign': self.gimbal_yaw_sign,
            'pitch_sign': self.gimbal_pitch_sign,
            'yaw_offset_deg': self.gimbal_yaw_offset_deg,
            'pitch_offset_deg': self.gimbal_pitch_offset_deg,
            'yaw_diff': self.gimbal_yaw_diff,
            'pitch_diff': self.gimbal_pitch_diff,
            'default_distance': self.gimbal_default_distance,
            'header_stamp': self.gimbal_header_stamp,
            'header_frame_id': self.gimbal_header_frame_id,
            'qos': {
                'reliability': self.gimbal_qos_reliability,
                'durability': self.gimbal_qos_durability,
                'history': self.gimbal_qos_history,
                'depth': self.gimbal_qos_depth,
            },
        }

    def _setup_adapter(self):
        """构造适配层；按 `interface_error_policy` 决定失败时是否降级。

        两类失败都要兜住：
          * **构造期** —— 配置本身非法（`pitch_reference` 写错、
            `default_distance` 误填 -1.0）；
          * **建立期** —— `rm_interfaces` 未编译导致 import 失败。
        """
        profile = self._build_gimbal_profile()
        self.profile_name = 'flat_params'
        err = None
        try:
            self._adapter = GimbalCommandAdapter(
                self, profile, dry_run=self.dry_run, logger=self.get_logger())
            self._adapter.setup()
            return
        except GimbalInterfaceError as exc:
            err = exc
            if self.interface_error_policy == 'fail':
                raise

        self.get_logger().error(
            '=' * 74 + '\n云台接口未能建立：%s\n'
            '已按 interface_error_policy=%s 降级为 dry-run：本节点只打印指令，'
            '不会真正发布。\n' % (err, self.interface_error_policy) + '=' * 74)
        # 用安全默认值重建，保证扫描/角度换算逻辑仍可被验证
        safe = dict(profile)
        safe['pitch_reference'] = 'vertical'
        safe['default_distance'] = 6.0
        self._adapter = GimbalCommandAdapter(
            self, safe, dry_run=True, logger=self.get_logger())
        self._adapter.setup()
        self.dry_run = True

    # -- 键盘 ---------------------------------------------------------------

    def _setup_keyboard(self):
        """进入 cbreak 模式读单字符；stdin 不是 TTY 时返回 False。"""
        if not sys.stdin or not sys.stdin.isatty():
            return False
        try:
            import termios
            import tty
        except ImportError:
            return False
        try:
            self._kb_fd = sys.stdin.fileno()
            self._kb_old_term = termios.tcgetattr(self._kb_fd)
            tty.setcbreak(self._kb_fd)
            self._kb_ready = True
            atexit.register(self._restore_keyboard)
            self.get_logger().info(
                '键盘已就绪：w/s 调 pitch，a/d 调 yaw，空格 切换发射，'
                'r 归位到水平，q 退出')
            return True
        except Exception as exc:
            self.get_logger().warn('进入键盘原始模式失败：%s' % exc)
            return False

    def _restore_keyboard(self):
        if self._kb_ready and self._kb_fd is not None and self._kb_old_term is not None:
            try:
                import termios
                termios.tcsetattr(self._kb_fd, termios.TCSADRAIN, self._kb_old_term)
            except Exception:
                pass
            self._kb_ready = False

    def _poll_keyboard(self):
        """非阻塞地消费所有待处理按键。"""
        if not self._kb_ready:
            return
        try:
            import select
        except ImportError:
            return
        while True:
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0)
            except Exception:
                return
            if not ready:
                return
            try:
                ch = sys.stdin.read(1)
            except Exception:
                return
            if not ch:
                return
            self._handle_key(ch)

    def _handle_key(self, ch):
        """按键处理。

        `w`（抬头）在「自竖直轴起算」的约定下是**减小** pitch，
        `s`（低头）是**增大** pitch —— 这个方向很容易弄反，故注释强调。
        """
        yaw_step = self.keyboard_yaw_step_deg
        pitch_step = self.keyboard_pitch_step_deg
        c = ch.lower()
        if c == 'w':
            self._hold_pitch_deg -= pitch_step      # 抬头 = pitch 变小
        elif c == 's':
            self._hold_pitch_deg += pitch_step      # 低头 = pitch 变大
        elif c == 'a':
            self._hold_yaw_deg += yaw_step
        elif c == 'd':
            self._hold_yaw_deg -= yaw_step
        elif c == 'r':
            self._hold_yaw_deg = 0.0
            self._hold_pitch_deg = PITCH_LEVEL_VERTICAL_REFERENCE
            self.get_logger().info('键盘：已归位（yaw=0° pitch=水平90°）')
        elif ch == ' ':
            current = (self._fire_toggle if self._fire_toggle is not None
                       else self.fire_mode in ('always', 'pulse'))
            self._fire_toggle = not current
            self.get_logger().info('键盘：发射=%s' % self._fire_toggle)
        elif c == 'q':
            self.get_logger().info('键盘：收到 q，准备退出')
            self._quit_requested = True
        else:
            return
        self._apply_limits_to_hold()

    def _apply_limits_to_hold(self):
        if not self.enable_limits:
            return
        self._hold_yaw_deg = clamp(
            self._hold_yaw_deg, -self.yaw_limit_deg, self.yaw_limit_deg)
        self._hold_pitch_deg = clamp(
            self._hold_pitch_deg,
            self.pitch_min_limit_deg, self.pitch_max_limit_deg)

    # -- 角度生成 -----------------------------------------------------------

    @staticmethod
    def _phase(elapsed, period, shape):
        """把时间映射到 [0,1] 的往返相位。"""
        if period <= 0:
            return 0.0
        p = (elapsed % period) / period
        if shape == 'sine':
            return 0.5 * (1.0 - math.cos(2.0 * math.pi * p))
        # triangle：0->1->0
        return 2.0 * p if p < 0.5 else 2.0 * (1.0 - p)

    def _compute_target(self, elapsed):
        """按当前模式算出 (yaw_deg, pitch_deg)，均为度、pitch 自竖直轴。"""
        if self._mode_effective in ('hold', 'keyboard'):
            return self._hold_yaw_deg, self._hold_pitch_deg

        ph = self._phase(elapsed, self.scan_yaw_period_sec, self.scan_shape)
        yaw_deg = self.yaw_min_deg + ph * (self.yaw_max_deg - self.yaw_min_deg)
        if self.scan_pitch_enable:
            php = self._phase(elapsed, self.scan_pitch_period_sec, self.scan_shape)
            pitch_deg = (self.scan_pitch_min_deg
                         + php * (self.scan_pitch_max_deg - self.scan_pitch_min_deg))
        else:
            pitch_deg = self.pitch_deg_init
        return yaw_deg, pitch_deg

    def _fire_value(self, elapsed):
        if self._fire_toggle is not None:
            return bool(self._fire_toggle)
        if self.fire_mode == 'always':
            return True
        if self.fire_mode == 'pulse':
            return (elapsed * self.fire_pulse_hz) % 1.0 < 0.5
        return False

    def _limit(self, yaw_deg, pitch_deg):
        if not self.enable_limits:
            return yaw_deg, pitch_deg
        return (clamp(yaw_deg, -self.yaw_limit_deg, self.yaw_limit_deg),
                clamp(pitch_deg,
                      self.pitch_min_limit_deg, self.pitch_max_limit_deg))

    # -- 定时发布 -----------------------------------------------------------

    def _on_publish_timer(self):
        if self._mode_effective == 'keyboard':
            self._poll_keyboard()

        elapsed = time.monotonic() - self._t_start
        yaw_deg, pitch_deg = self._limit(*self._compute_target(elapsed))
        self._yaw_deg, self._pitch_deg = yaw_deg, pitch_deg

        # ---- 丢失演练：到点后持续发 distance=-1.0 --------------------------
        in_lost_phase = (self.lost_after_sec > 0
                         and elapsed >= self.lost_after_sec)
        try:
            if in_lost_phase:
                self._adapter.publish_lost()
                self._lost_publish_count += 1
                if self._lost_publish_count == 1:
                    self.get_logger().info(
                        '已进入「目标丢失」阶段：持续发布 distance=%s '
                        '（仿真器会因此移除 tracking，云台停止跟随）' % DISTANCE_LOST)
                return

            fire = self._fire_value(elapsed)
            self._adapter.publish(yaw_deg, pitch_deg, fire_advice=fire)
        except GimbalInterfaceError as exc:
            self.get_logger().error('发布失败：%s' % exc)
            raise SystemExit(1)

        self._publish_count += 1
        if self.log_commands and self._publish_count % self.log_every_n == 1:
            subs = self._adapter.subscription_count()
            hint = ''
            if subs == 0:
                hint = ('  <-- 订阅者=0：仿真器没在听 %s，'
                        '请确认 Daedalus 已带 ros2 feature 启动'
                        % self._adapter.topic)
            self.get_logger().info(
                '[%d] yaw=%s° pitch=%s°(自竖直轴,水平=90) fire=%s 订阅者=%s%s'
                % (self._publish_count, fmt(yaw_deg, 2), fmt(pitch_deg, 2),
                   int(bool(fire)), subs if subs >= 0 else 'n/a(dry-run)', hint))

    # -- 生命周期 -----------------------------------------------------------

    def destroy_node(self):
        self._restore_keyboard()
        self.get_logger().info(
            'manual_gimbal 退出：共发布指令 %d 条（其中丢失 %d 条），'
            '最后指向 yaw=%s° pitch=%s°'
            % (self._publish_count, self._lost_publish_count,
               fmt(self._yaw_deg, 2), fmt(self._pitch_deg, 2)))
        super().destroy_node()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main(argv=None):
    force_utf8_stdio()
    argv = list(sys.argv if argv is None else argv)
    args = _build_arg_parser().parse_known_args(_strip_ros_args(argv)[1:])[0]
    cli = vars(args)

    overrides = []
    if args.params_file:
        overrides.append(Parameter('params_file', value=str(args.params_file)))
    if args.dry_run:
        overrides.append(Parameter('dry_run', value=True))

    rclpy.init(args=argv)
    node = None
    rc = 0
    try:
        node = ManualGimbal(parameter_overrides=overrides, cli=cli)
        end_at = (time.monotonic() + node.run_duration_sec) \
            if node.run_duration_sec > 0 else None
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if getattr(node, '_quit_requested', False):
                break
            if end_at is not None and time.monotonic() >= end_at:
                node.get_logger().info(
                    '达到 run_duration_sec=%s，正常退出' % node.run_duration_sec)
                break
    except KeyboardInterrupt:
        pass
    except GimbalInterfaceError as exc:
        print('云台接口错误：%s' % exc, file=sys.stderr)
        rc = 2
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        if rclpy.ok():
            rclpy.shutdown()
    return rc


if __name__ == '__main__':
    sys.exit(main())
