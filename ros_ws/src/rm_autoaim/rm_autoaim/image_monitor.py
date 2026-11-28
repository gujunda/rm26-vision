#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""image_monitor —— S0 最小验证节点（考核 PDF「S0 任务 2」）。

## 职责

订阅 `/image_raw`，**打印分辨率与实测帧率**，用来证明仿真器的图像链路
真的有数据、帧率是否达标。另外可选打印 `/camera_info` 的内参。

## 关键设计说明（答辩/README 复用）

1. **帧率时间源默认用 `header.stamp`，不是本地墙钟。**
   墙钟测的是「回调间隔」，会把 DDS 传输、回调排队、executor 调度抖动
   全算成帧率损失；`header.stamp` 反映的是**发布端时间轴上的真实帧率**。
   两者并列输出 —— 它们的差值正好是端到端积压量，信息量最大。
   由参数 `fps_source` 切换，默认 `header`。

2. **滑动窗口统计**：窗口内帧数、平均/瞬时 FPS、平均间隔、抖动(标准差)、
   最小/最大间隔、**估算丢帧**（以窗口中位间隔为标称周期）、
   重复时间戳、时间戳倒退。

3. **`--once` 模式**：收到一帧（以及可选的 `camera_info`）后打印并退出，
   便于自动化脚本断言。除人类可读输出外，额外打印一行
   `RM_MONITOR_ONCE {json}` 供脚本解析。

4. **QoS 默认 best_effort 而不是 reliable。**
   DDS 规则是「发布端能力 ≥ 订阅端要求」才匹配。仿真图像通常是
   best_effort；订阅端若用默认的 reliable 会**完全不匹配**，表现为
   「话题明明在、就是收不到数据」。best_effort 订阅端能同时匹配两种发布端，
   所以它是最保险的默认值。

5. **所有可调项来自 YAML**（`config/params.yaml`），代码内零硬编码。

## 运行方式

    # 1) 直接用安装好的默认 YAML
    ros2 run rm_autoaim image_monitor

    # 2) 显式指定 YAML（最高优先级）
    ros2 run rm_autoaim image_monitor --ros-args \\
        --params-file install/rm_autoaim/share/rm_autoaim/config/params.yaml

    # 3) 临时覆盖单个参数
    ros2 run rm_autoaim image_monitor --ros-args -p print_period_sec:=0.5

    # 4) 一次性模式（自动化验证）
    ros2 run rm_autoaim image_monitor --once

    # 5) launch
    ros2 launch rm_autoaim monitor.launch.py
"""
import argparse
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image

from rm_autoaim.frame_stats import FrameRateTracker
from rm_autoaim.utils import build_qos, fmt, force_utf8_stdio
from rm_autoaim.yaml_params import (
    ParamBinder,
    extract_node_params,
    load_yaml_document,
    resolve_installed_params_file,
)


# ---------------------------------------------------------------------------
# 命令行参数处理
# ---------------------------------------------------------------------------


def _strip_ros_args(argv):
    """把 `--ros-args ...` 从命令行里摘掉，只留本节点自己的参数。"""
    try:
        from rclpy.utilities import remove_ros_args
        return list(remove_ros_args(args=list(argv)))
    except Exception:
        # 退化实现：遇到 --ros-args 就截断（绝大多数用法下等价）
        out = []
        for a in argv:
            if a == '--ros-args':
                break
            out.append(a)
        return out


def _build_arg_parser():
    p = argparse.ArgumentParser(
        prog='image_monitor',
        description='订阅 /image_raw，打印分辨率与实测帧率（S0 链路验证）。'
                    '未在命令行给出的参数一律取自 config/params.yaml。')
    p.add_argument('--once', action='store_true',
                   help='只打印一帧的信息后退出（便于自动化验证）')
    p.add_argument('--params-file', default=None,
                   help='显式指定参数 YAML；不指定则用已安装的默认 params.yaml')
    p.add_argument('--duration', type=float, default=None,
                   help='运行指定秒数后自动退出；不指定则一直运行')
    return p


def _stamp_to_ns(stamp):
    """builtin_interfaces/Time -> 纳秒整数。"""
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


def _fmt_opt(value, ndigits=3):
    """None 安全的格式化：None -> 'n/a'（样本不足时不应显示成 0）。"""
    return 'n/a' if value is None else fmt(value, ndigits)


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------


class ImageMonitor(Node):
    """图像/相机信息监视节点。"""

    NODE_NAME = 'image_monitor'

    def __init__(self, parameter_overrides=None):
        super().__init__(self.NODE_NAME, parameter_overrides=parameter_overrides)

        # ---- 参数加载 ------------------------------------------------------
        yaml_params = self._resolve_yaml_params()
        self.binder = ParamBinder(self, yaml_params, self.get_logger())
        self._declare_params()

        # ---- 统计与状态 ----------------------------------------------------
        self._tracker = FrameRateTracker(
            window_size=self.window_size, primary=self.fps_source)
        self._t_start = time.monotonic()
        self._last_image = None
        self._last_camera_info = None
        self._content_counter = 0
        self._content_last = None
        self._content_warned = False
        self._bridge = None
        self._summary_count = 0
        self._camera_info_seen = 0
        self._zero_stamp_frames = 0
        self._finished = False
        self._once_start = time.monotonic()

        # ---- 订阅 ----------------------------------------------------------
        self._setup_subscriptions()

        # ---- 定时器 --------------------------------------------------------
        if self.once_mode:
            # once 模式下用定时器兜住「图像只来一帧后再也不来」的等待超时
            self.create_timer(0.1, self._tick_once)
        else:
            self.create_timer(self.print_period_sec, self._on_summary_timer)

        # ---- 启动自检 ------------------------------------------------------
        self.get_logger().info('=' * 74)
        self.get_logger().info('image_monitor 已启动（S0 链路验证）')
        self.get_logger().info('  图像话题    : %s' % self.image_topic)
        self.get_logger().info('  相机信息话题: %s%s'
                               % (self.camera_info_topic,
                                  '' if self.print_camera_info else '（已禁用打印）'))
        self.get_logger().info('  帧率口径    : %s（另一口径会并列输出）' % self.fps_source)
        self.get_logger().info('  汇总周期    : %s s，滑窗 %d 帧'
                               % (fmt(self.print_period_sec, 2), self.window_size))
        self.get_logger().info('  图像 QoS    : %s/%s/%s depth=%d'
                               % (self.qos_image['reliability'],
                                  self.qos_image['durability'],
                                  self.qos_image['history'],
                                  self.qos_image['depth']))
        if self.log_parameter_source:
            self.get_logger().info('  参数来源    : %s' % self.binder.report())
            self.get_logger().info('  参数文件    : %s' % (self.params_file_used or '<无>'))
        if self.once_mode:
            self.get_logger().info('  模式        : --once（打印一帧后退出）')
        self.get_logger().info('=' * 74)

    # -- 参数 ---------------------------------------------------------------

    def _resolve_yaml_params(self):
        """定位并读取参数 YAML，返回属于本节点的参数 dict。

        三级定位：命令行 `--params-file` / YAML 内的 params_file / 已安装默认文件。
        """
        default_pf = resolve_installed_params_file()
        self.declare_parameter('params_file', default_pf)
        pf = str(self.get_parameter('params_file').value or '') or default_pf

        doc, err = load_yaml_document(pf)
        if err:
            self.get_logger().warn(
                '参数文件不可用（%s）：%s —— 将退回代码内默认值，'
                '此时参数并未外置，请检查部署是否包含了 config/params.yaml' % (pf, err))
            params = {}
        else:
            params = extract_node_params(doc, self.get_name())

        # YAML 内部可能又指向另一个 params_file，跟随一次（有界，不会递归）
        inner = str(params.get('params_file', '') or '')
        if inner and inner != pf:
            doc2, err2 = load_yaml_document(inner)
            if not err2:
                self.get_logger().info('参数文件被 YAML 重定向到: %s' % inner)
                params = extract_node_params(doc2, self.get_name())
                pf = inner
            else:
                self.get_logger().warn('YAML 内指定的 params_file 不可用：%s' % err2)

        self.params_file_used = pf if not err else ''
        return params

    def _declare_params(self):
        """声明全部参数；默认值优先取 YAML，其次才是代码兜底。"""
        b = self.binder

        # 话题
        self.image_topic = str(b.get('image_topic', '/image_raw'))
        self.camera_info_topic = str(b.get('camera_info_topic', '/camera_info'))

        # 图像 QoS
        self.qos_image = {
            'reliability': str(b.get('image_qos_reliability', 'best_effort')),
            'durability': str(b.get('image_qos_durability', 'volatile')),
            'history': str(b.get('image_qos_history', 'keep_last')),
            'depth': int(b.get('image_qos_depth', 10)),
        }
        # 相机信息 QoS
        self.qos_camera_info = {
            'reliability': str(b.get('camera_info_qos_reliability', 'best_effort')),
            'durability': str(b.get('camera_info_qos_durability', 'volatile')),
            'history': str(b.get('camera_info_qos_history', 'keep_last')),
            'depth': int(b.get('camera_info_qos_depth', 10)),
        }

        # 统计
        self.fps_source = str(b.get('fps_source', 'header')).strip().lower()
        # 兼容别名：'stamp' 等价于 'header'（都指 Image.header.stamp 口径）
        if self.fps_source == 'stamp':
            self.fps_source = 'header'
        if self.fps_source not in ('header', 'wallclock'):
            self.get_logger().warn("fps_source 只能是 'header' 或 'wallclock'，"
                                   '收到 %r，已回落为 header' % self.fps_source)
            self.fps_source = 'header'
        self.window_size = max(2, int(b.get('window_size', 100)))
        self.print_period_sec = max(0.1, float(b.get('print_period_sec', 2.0)))

        # 输出内容开关
        self.print_encoding = bool(b.get('print_encoding', True))
        self.print_camera_info = bool(b.get('print_camera_info', True))
        self.camera_info_every_n = max(1, int(b.get('camera_info_every_n', 1)))
        self.zero_stamp_fallback = bool(b.get('zero_stamp_fallback', True))
        self.log_parameter_source = bool(b.get('log_parameter_source', True))

        # 内容自检（判断「有话题」还是「真有画面」）
        self.check_image_content = bool(b.get('check_image_content', False))
        self.content_check_every_n = max(1, int(b.get('content_check_every_n', 30)))
        self.content_black_mean_threshold = float(
            b.get('content_black_mean_threshold', 1.0))

        # 模式与退出
        self.once_mode = bool(b.get('once', False))
        self.once_timeout_sec = max(0.5, float(b.get('once_timeout_sec', 15.0)))
        self.camera_info_wait_sec = max(0.0, float(b.get('camera_info_wait_sec', 3.0)))
        self.duration_sec = max(0.0, float(b.get('duration_sec', 0.0)))
        self.warn_fps_below = float(b.get('warn_fps_below', 0.0))
        self.no_data_warn_after_sec = max(0.5, float(
            b.get('no_data_warn_after_sec', 3.0)))

    # -- 订阅 ---------------------------------------------------------------

    def _setup_subscriptions(self):
        img_qos = build_qos(**self.qos_image)
        self.create_subscription(
            Image, self.image_topic, self._on_image, img_qos)

        if self.print_camera_info:
            info_qos = build_qos(**self.qos_camera_info)
            self.create_subscription(
                CameraInfo, self.camera_info_topic, self._on_camera_info, info_qos)

    # -- 回调：图像 ---------------------------------------------------------

    def _on_image(self, msg):
        raw_header_ns = _stamp_to_ns(msg.header.stamp)
        now_ns = self.get_clock().now().nanoseconds
        header_ns = raw_header_ns

        if header_ns == 0:
            # 有些仿真/驱动不加时间戳；此时 header 口径没有意义，退回墙钟
            self._zero_stamp_frames += 1
            if self.zero_stamp_fallback:
                header_ns = now_ns

        # raw_header_ns 单独传给 lag 统计：墙钟回退后 header_ns 已等于 now_ns，
        # 用它算 lag 会恒为 0，反而掩盖真实情况，所以必须传原始时间戳。
        self._tracker.add(header_ns, now_ns, header_raw_ns=raw_header_ns)
        self._last_image = msg

        # 内容自检（可选、低频）
        if self.check_image_content:
            self._content_counter += 1
            if self._content_counter % self.content_check_every_n == 0:
                self._content_last = self._inspect_content(msg)

        if self.once_mode:
            self._tick_once()

    def _inspect_content(self, msg):
        """对图像做一次轻量亮度统计，用于区分「有话题」和「真有画面」。

        只看 8 位编码（bgr8 / rgb8 / mono8 ...）。16 位或浮点编码直接跳过，
        因为按 uint8 解释它们没有意义。
        """
        enc = str(msg.encoding).lower()
        if '8' not in enc:
            return {'skipped': True, 'reason': 'encoding=%s 非 8 位，跳过亮度自检' % enc}
        try:
            import numpy as np
            from cv_bridge import CvBridge
        except ImportError as exc:
            if not self._content_warned:
                self.get_logger().warn(
                    'check_image_content 已开启，但 cv_bridge/numpy 不可用：%s' % exc)
                self._content_warned = True
            return {'skipped': True, 'reason': 'cv_bridge/numpy 不可用'}

        try:
            if self._bridge is None:
                self._bridge = CvBridge()
            arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            if arr.size == 0:
                return {'skipped': True, 'reason': 'data 为空'}
            mean_v = float(arr.mean())
            stats = {
                'skipped': False,
                'mean': mean_v,
                'min': int(arr.min()),
                'max': int(arr.max()),
                'black_ratio': float((arr == 0).mean()),
            }
            if stats['mean'] < self.content_black_mean_threshold:
                self.get_logger().warn(
                    '图像内容几乎全黑（均值=%.3f < 阈值 %.3f）：话题在发布但画面没内容。'
                    '常见原因：3D 加速未生效/WGPU 后端选错，'
                    '可尝试 WGPU_BACKEND=gl 启动仿真器'
                    % (stats['mean'], self.content_black_mean_threshold))
            return stats
        except Exception as exc:
            return {'skipped': True, 'reason': '亮度自检异常: %s' % exc}

    # -- 回调：相机信息 -----------------------------------------------------

    def _on_camera_info(self, msg):
        self._camera_info_seen += 1
        self._last_camera_info = msg
        if self.once_mode:
            self._tick_once()
            return
        # 按 camera_info_every_n 控制刷屏：第 1 次一定打印，之后每 N 次打一次
        if self._camera_info_seen == 1 or (
                self.camera_info_every_n > 1
                and self._camera_info_seen % self.camera_info_every_n == 0):
            self._log_camera_info(msg, prefix='[camera_info]')

    def _log_camera_info(self, msg, prefix='[camera_info]'):
        k = list(msg.k) if len(msg.k) else []
        d = list(msg.d) if len(msg.d) else []
        self.get_logger().info(
            '%s 分辨率(内参声明)=%dx%d  畸变模型=%s  帧=%s'
            % (prefix, msg.width, msg.height, msg.distortion_model or '<空>',
               msg.header.frame_id or '<空>'))
        if len(k) >= 9:
            self.get_logger().info(
                '  K = [fx=%.3f  0  cx=%.3f | 0  fy=%.3f  cy=%.3f | 0 0 1]'
                % (k[0], k[2], k[4], k[5]))
        else:
            self.get_logger().info('  K = %s' % k)
        self.get_logger().info('  D = %s' % (['%.6f' % v for v in d] if d else '[]'))

    def _camera_info_dict(self, msg):
        if msg is None:
            return None
        return {
            'width': int(msg.width),
            'height': int(msg.height),
            'distortion_model': str(msg.distortion_model),
            'frame_id': str(msg.header.frame_id),
            'K': [float(v) for v in msg.k] if len(msg.k) else [],
            'D': [float(v) for v in msg.d] if len(msg.d) else [],
            'R': [float(v) for v in msg.r] if len(msg.r) else [],
            'P': [float(v) for v in msg.p] if len(msg.p) else [],
        }

    # -- 汇总 ---------------------------------------------------------------

    def _resolution_str(self):
        m = self._last_image
        if m is None:
            return '<未收到图像>'
        return '%dx%d' % (m.width, m.height)

    def _encoding_str(self):
        m = self._last_image
        if m is None:
            return '<未知>'
        return '%s (step=%d, is_bigendian=%s)' % (
            m.encoding, m.step, bool(m.is_bigendian))

    def _no_data_hint(self):
        """收不到数据时给出可执行的排查清单（S0 最容易卡在这里）。"""
        q = self.qos_image
        return (
            '没有收到任何图像帧。排查顺序：\n'
            '  1) 话题是否存在：ros2 topic list | grep -E "image|camera"\n'
            '  2) 是否真有发布者：ros2 topic info %s -v\n'
            '  3) QoS 是否匹配：本节点订阅端为 %s/%s/%s，'
            '若发布端是 best_effort 而订阅端 reliable 则完全收不到\n'
            '  4) 发布端是否在用 sim time 而本节点没用：检查 use_sim_time 是否需为 true\n'
            '  5) 确认仿真器已启动且 ROS2 feature 已编译进去'
            % (self.image_topic, q['reliability'], q['durability'], q['history']))

    def _on_summary_timer(self):
        if self._finished:
            return
        self._summary_count += 1
        rep = self._tracker.report()
        p = rep['primary']
        s = rep['secondary']
        elapsed = time.monotonic() - self._t_start

        # 一帧都没有 -> 直接给排查清单，别刷无意义的数字
        if p['count_total'] == 0:
            if elapsed >= self.no_data_warn_after_sec:
                self.get_logger().warn(self._no_data_hint())
            return

        self.get_logger().info(
            '[汇总 #%d] 分辨率=%s%s'
            % (self._summary_count, self._resolution_str(),
               ('  编码=' + self._encoding_str()) if self.print_encoding else ''))

        self.get_logger().info(
            '  口径=%s: 平均FPS=%s 瞬时FPS=%s 平均间隔=%sms 抖动(std)=%sms [min=%s max=%s]'
            % (self.fps_source,
               fmt(p['fps_avg'], 2), fmt(p['fps_inst'], 2),
               fmt(p['interval_mean_ms'], 3), fmt(p['jitter_ms'], 3),
               fmt(p['interval_min_ms'], 2), fmt(p['interval_max_ms'], 2)))

        self.get_logger().info(
            '  口径=%s: 平均FPS=%s 平均间隔=%sms 抖动(std)=%sms'
            % (rep['secondary_name'],
               fmt(s['fps_avg'], 2), fmt(s['interval_mean_ms'], 3),
               fmt(s['jitter_ms'], 3)))

        # header.stamp 相对本地墙钟的滞后 —— 直接作为考核 S0 思考题的实测证据：
        # 「图像和 /tf 的时间戳是同一时刻吗？如果不是会引入什么误差？」
        # 漂移(首末差)显著非零 = 两个时钟频率不一致，长时间录制必然对齐错位。
        lag = rep.get('lag') or {}
        if lag.get('count'):
            self.get_logger().info(
                '  header↔墙钟滞后: 平均=%sms [min=%s max=%s std=%s] '
                '窗口内漂移=%sms（漂移≠0 说明两时钟频率不一致）'
                % (_fmt_opt(lag.get('mean_ms')), _fmt_opt(lag.get('min_ms')),
                   _fmt_opt(lag.get('max_ms')), _fmt_opt(lag.get('std_ms')),
                   _fmt_opt(lag.get('drift_ms'))))
        elif self._zero_stamp_frames > 0:
            self.get_logger().warn(
                '  header↔墙钟滞后: 无法统计 —— 全部 %d 帧的 header.stamp 都是 0，'
                '说明发布端未打时间戳（此时无法与 /tf 做时间对齐）'
                % self._zero_stamp_frames)

        self.get_logger().info(
            '  累计帧=%d 窗口帧=%d 窗口时长=%ss 估算丢帧=%d 超阈间隔=%d 重复戳=%d 时间戳倒退=%d 零时间戳=%d 运行=%ss'
            % (p['count_total'], p['count_window'], fmt(p['span_sec'], 3),
               p['dropped_est'], p['gaps_over_threshold'],
               p['duplicates'], p['regressions'], self._zero_stamp_frames,
               fmt(elapsed, 1)))

        if self.check_image_content and self._content_last is not None:
            c = self._content_last
            if c.get('skipped'):
                self.get_logger().info('  内容自检: 跳过（%s）' % c.get('reason'))
            else:
                self.get_logger().info(
                    '  内容自检: 均值=%s min=%d max=%d 全黑像素占比=%s'
                    % (fmt(c['mean'], 2), c['min'], c['max'],
                       fmt(c['black_ratio'], 3)))

        if self.print_camera_info:
            if self._last_camera_info is None:
                self.get_logger().warn(
                    '  未收到 camera_info（%s）—— 检查话题名与 QoS'
                    % self.camera_info_topic)
            elif self._summary_count % self.camera_info_every_n == 0:
                self._log_camera_info(self._last_camera_info, prefix='  内参')

        if self.warn_fps_below > 0 and p['fps_avg'] is not None \
                and p['fps_avg'] < self.warn_fps_below:
            self.get_logger().warn(
                '  帧率 %.2f 低于阈值 %.2f FPS'
                % (p['fps_avg'], self.warn_fps_below))

    # -- once 模式 ----------------------------------------------------------

    def _tick_once(self):
        """once 模式：集齐「图像 +（可选）camera_info」后输出并结束。"""
        if self._finished:
            return
        if self._last_image is None:
            return
        if self.print_camera_info and self._last_camera_info is None:
            if time.monotonic() - self._once_start < self.camera_info_wait_sec:
                return
            self.get_logger().warn(
                '--once: 等待 camera_info 超时（%.1fs），仅输出图像信息'
                % self.camera_info_wait_sec)
        self._print_once_summary()
        self._finished = True

    def _print_once_summary(self):
        m = self._last_image
        rep = self._tracker.report()
        p = rep['primary']
        info = self._camera_info_dict(self._last_camera_info)
        content = self._content_last

        self.get_logger().info('-' * 74)
        self.get_logger().info('--once 单帧信息')
        self.get_logger().info('  话题      : %s' % self.image_topic)
        self.get_logger().info('  分辨率    : %dx%d' % (m.width, m.height))
        self.get_logger().info('  编码      : %s' % m.encoding)
        self.get_logger().info('  step      : %d  (= 每行字节数，理论值 宽 x 通道数)'
                               % m.step)
        self.get_logger().info('  is_bigendian: %s' % bool(m.is_bigendian))
        self.get_logger().info('  data 长度 : %d 字节' % len(m.data))
        self.get_logger().info('  header.frame_id: %s' % (m.header.frame_id or '<空>'))
        self.get_logger().info('  header.stamp  : %d.%09d (ns=%d)'
                               % (m.header.stamp.sec, m.header.stamp.nanosec,
                                  _stamp_to_ns(m.header.stamp)))
        if self._zero_stamp_frames > 0:
            self.get_logger().warn(
                '  该帧 header.stamp 为 0，已按参数 zero_stamp_fallback 处理')
        if p['count_total'] >= 1:
            self.get_logger().info(
                '  已收帧数  : %d（--once 不评估帧率；要测帧率请去掉 --once）'
                % p['count_total'])
        if content is not None and not content.get('skipped'):
            self.get_logger().info(
                '  内容自检  : 均值=%s min=%d max=%d 全黑像素占比=%s'
                % (fmt(content['mean'], 2), content['min'], content['max'],
                   fmt(content['black_ratio'], 3)))
        if info is not None:
            self.get_logger().info('  camera_info: 分辨率=%dx%d 畸变模型=%s'
                                   % (info['width'], info['height'],
                                      info['distortion_model'] or '<空>'))
            if len(info['K']) >= 9:
                self.get_logger().info(
                    '    K=[fx=%.3f cx=%.3f fy=%.3f cy=%.3f]'
                    % (info['K'][0], info['K'][2], info['K'][4], info['K'][5]))
            self.get_logger().info('    D=%s' % info['D'])
        elif self.print_camera_info:
            self.get_logger().warn('  camera_info: 未收到')
        self.get_logger().info('-' * 74)

        # 机器可读单行输出，供 deploy/CI 脚本解析断言
        payload = {
            'topic': self.image_topic,
            'width': int(m.width),
            'height': int(m.height),
            'encoding': str(m.encoding),
            'step': int(m.step),
            'is_bigendian': bool(m.is_bigendian),
            'data_len': int(len(m.data)),
            'frame_id': str(m.header.frame_id),
            'header_stamp_ns': _stamp_to_ns(m.header.stamp),
            'frames_received': int(p['count_total']),
            'camera_info': info,
            'content': content,
        }
        # 用 print 而不是 ROS logger，保证这一行不带日志前缀、易于正则解析
        print('RM_MONITOR_ONCE ' + json.dumps(payload, ensure_ascii=False))
        sys.stdout.flush()

    # -- 生命周期 -----------------------------------------------------------

    def destroy_node(self):
        rep = self._tracker.report()
        p = rep['primary']
        self.get_logger().info(
            'image_monitor 退出：累计收帧=%d，最后窗口平均FPS=%s，运行时长=%ss'
            % (p['count_total'], fmt(p['fps_avg'], 2),
               fmt(time.monotonic() - self._t_start, 1)))
        super().destroy_node()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main(argv=None):
    force_utf8_stdio()   # 必须在任何中文输出之前
    argv = list(sys.argv if argv is None else argv)

    # 只用自己的非 ROS 参数；ROS 参数原样交给 rclpy
    args = _build_arg_parser().parse_known_args(_strip_ros_args(argv)[1:])[0]

    overrides = []
    if args.once:
        overrides.append(Parameter('once', value=True))
    if args.params_file:
        overrides.append(Parameter('params_file', value=str(args.params_file)))
    if args.duration is not None:
        overrides.append(Parameter('duration_sec', value=float(args.duration)))

    rclpy.init(args=argv)
    node = None
    rc = 0
    try:
        node = ImageMonitor(parameter_overrides=overrides)

        if node.once_mode:
            deadline = time.monotonic() + node.once_timeout_sec
            while rclpy.ok() and not node._finished and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
            if not node._finished:
                node.get_logger().error(
                    '--once 超时（%.1fs）仍未收到 %s 的任何一帧。\n%s'
                    % (node.once_timeout_sec, node.image_topic, node._no_data_hint()))
                rc = 1
        else:
            end_at = (time.monotonic() + node.duration_sec) if node.duration_sec > 0 else None
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.1)
                if end_at is not None and time.monotonic() >= end_at:
                    node.get_logger().info(
                        '达到 duration_sec=%s，正常退出' % node.duration_sec)
                    break
    except KeyboardInterrupt:
        pass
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
