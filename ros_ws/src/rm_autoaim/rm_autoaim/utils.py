# -*- coding: utf-8 -*-
"""通用小工具：终端编码、数值格式化、QoS 构造、角度换算。

放进单独模块的目的是让三个节点共用同一套「不重复踩坑」的实现，
而不是各写一份。
"""
import math
import sys

# ----------------------------------------------------------------------------
# 1. 终端编码
# ----------------------------------------------------------------------------


def force_utf8_stdio():
    """把 stdout / stderr 强制切成 UTF-8。

    必要性（虚拟机上真实会踩）：
        通过 `vmssh.py` 之类的方式执行脚本时，环境常常是 `LANG=C`，
        Python 3.10 会把 sys.stdout.encoding 退化成 'ascii'。
        本包的中文日志一打印就抛 UnicodeEncodeError，节点直接崩。
        这里统一兜住（errors='replace' 保证绝不因编码问题致死）。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            # 不是 TextIOWrapper（例如被重定向成管道对象）时静默跳过
            pass


# ----------------------------------------------------------------------------
# 2. 数值格式化
# ----------------------------------------------------------------------------


def fmt(value, ndigits=3):
    """把数值格式化成固定小数位的字符串；非数值原样返回。

    用途：日志对齐、避免 inf/nan 直接把格式化语句搞崩。
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(f) or math.isinf(f):
        return str(f)
    return '%.*f' % (ndigits, f)


def clamp(value, low, high):
    """把 value 夹到 [low, high]。"""
    return max(low, min(high, value))


# ----------------------------------------------------------------------------
# 3. 角度换算
# ----------------------------------------------------------------------------


def deg2rad(deg):
    return float(deg) * math.pi / 180.0


def rad2deg(rad):
    return float(rad) * 180.0 / math.pi


def normalize_angle_rad(rad):
    """把角度归一化到 (-pi, pi]。

    扫描模式做三角波来回摆时用它，避免 yaw 无限增大。
    """
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad <= -math.pi:
        rad += 2.0 * math.pi
    return rad


# ----------------------------------------------------------------------------
# 4. QoS 构造（ROS2 里最容易「订不到数据」的地方）
# ----------------------------------------------------------------------------

# 延迟 import：本模块被非 ROS 工具（例如纯语法检查）import 时不至于失败
_QOS_POLICIES = None


def _qos_enums():
    global _QOS_POLICIES
    if _QOS_POLICIES is None:
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
        _QOS_POLICIES = (ReliabilityPolicy, DurabilityPolicy, HistoryPolicy)
    return _QOS_POLICIES


def build_qos(reliability='best_effort', durability='volatile',
              history='keep_last', depth=10):
    """由字符串构造 QoSProfile。

    为什么默认 best_effort —— 这是 ROS2 里最省时间的一条经验：
        DDS 的 QoS 兼容规则是「发布端能力 >= 订阅端要求」才匹配。
          * 发布端 BEST_EFFORT + 订阅端 RELIABLE  -> 不匹配，一帧都收不到
          * 发布端 RELIABLE    + 订阅端 BEST_EFFORT -> 匹配
        仿真器的图像发布端通常用 SensorDataQoS（best_effort）。
        订阅端默认 best_effort 可以同时匹配 best_effort 和 reliable 两种发布端，
        因此它是最保险的默认值；反过来（默认 reliable）会直接「话题在、就是没数据」。
    """
    ReliabilityPolicy, DurabilityPolicy, HistoryPolicy = _qos_enums()
    from rclpy.qos import QoSProfile

    rel = {
        'best_effort': ReliabilityPolicy.BEST_EFFORT,
        'reliable': ReliabilityPolicy.RELIABLE,
    }.get(str(reliability).strip().lower())
    if rel is None:
        raise ValueError("qos reliability 只能是 'best_effort' 或 'reliable'，收到: %r" % (reliability,))

    dur = {
        'volatile': DurabilityPolicy.VOLATILE,
        'transient_local': DurabilityPolicy.TRANSIENT_LOCAL,
    }.get(str(durability).strip().lower())
    if dur is None:
        raise ValueError("qos durability 只能是 'volatile' 或 'transient_local'，收到: %r" % (durability,))

    hist = {
        'keep_last': HistoryPolicy.KEEP_LAST,
        'keep_all': HistoryPolicy.KEEP_ALL,
    }.get(str(history).strip().lower())
    if hist is None:
        raise ValueError("qos history 只能是 'keep_last' 或 'keep_all'，收到: %r" % (history,))

    # KEEP_ALL 时不允许同时带 depth，否则 rclpy 会报错
    kwargs = {'reliability': rel, 'durability': dur, 'history': hist}
    if hist == HistoryPolicy.KEEP_LAST:
        kwargs['depth'] = int(depth)
    return QoSProfile(**kwargs)
