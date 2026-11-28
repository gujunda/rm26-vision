# -*- coding: utf-8 -*-
"""云台指令适配层 —— 对接 Daedalus 的 `/rm_gimbal/cmd`（`rm_interfaces/msg/GimbalCmd`）。

本模块的所有约定都是**源码级确认**的，不再有「猜」的成分。

## 证据链（仓库 `Blackjack200/bevy_robomaster_simulator` @ `master`）

| 结论 | 来源 |
|---|---|
| 话题名 `/rm_gimbal/cmd` | `src/ros2/topic.rs:160` |
| 类型 `rm_interfaces/msg/GimbalCmd` | `src/ros2/topic.rs:9,160` |
| QoS = `sensor_data()` | `src/ros2/topic.rs:160` |
| 字段与语义 | `src/ros2/plugin.rs:283-327` |
| **角度单位与 pitch 基准** | `src/systems/gimbal_pid.rs:13-20` |

## ⚠️ 两个最容易搞错、且搞错了不报错的点

### 1. 单位是「度」，不是弧度

`gimbal_pid.rs` 里的转换函数注释写着：

    /// Solver commands arrive in degrees with pitch measured from the vertical axis.
    pub fn from_solver_degrees(yaw_deg: f32, pitch_deg: f32) -> Self {
        Self { yaw: yaw_deg.to_radians(), pitch: (pitch_deg - 90.0).to_radians() }
    }

也就是说 ROS2 消息里发的是**度**，仿真器自己再转弧度。

### 2. `pitch` 是「从竖直轴量起」，水平 = 90°

由上面同一行 `(pitch_deg - 90.0)` 可见：

* `pitch = 90.0` → 云台**水平**（最常用）
* `pitch < 90.0` → 抬头
* `pitch > 90.0` → 低头

云台内部俯仰限位是 `±gimbal_pitch_limit`（`config.toml` 里 0.785 rad = 45°），
换算到本消息的基准就是 **pitch ∈ [45°, 135°]**。

> 这是 RM 生态的标准约定（`pitch` 自竖直轴起算），但和「俯仰角自水平面起算」
> 的直觉相反。**如果按 `pitch=0` 发指令，云台会一路顶到限位**，
> 而且不会有任何报错。本模块用 `pitch_reference` 参数把这个基准显式化。

## 完整字段

    std_msgs/Header header
    float64 pitch          # 度；自竖直轴起算 -> 水平 = 90
    float64 yaw            # 度
    float64 yaw_diff       # 仿真器不读，保留字段（填 0）
    float64 pitch_diff     # 仿真器不读，保留字段（填 0）
    float64 distance       # == -1.0 表示「无解/丢失」
    bool    fire_advice    # true 则按射速限制开火

## 仿真器实际处理逻辑（`plugin.rs: process_subscription`，逐行对照）

    if cmd.distance == -1.0 {          // 无解：移除 tracking，PID 停止驱动
        commands.entity(gimbal).remove::<GimbalAimTracker>();
        return;                        // ← 整条消息被丢弃！后面的 yaw/pitch 完全不生效
    }
    if cmd.fire_advice {               // 受 FireRateLimiter 限制（config.toml cooldown=0.05s）
        发射一发 17mm 弹丸
    }
    target = from_solver_degrees(cmd.yaw, cmd.pitch);
    tracker.retarget(target) 或 新建 tracker

**由此得出两条硬性使用规则：**

1. **`distance` 必须不是 `-1.0`**，否则云台不会动。
   `-1.0` 是「目标丢失」的哨兵值（正是考核 S3 要求对接的那个约定）。
2. `yaw_diff` / `pitch_diff` 仿真器**根本不读**，填 0 即可。

## 依赖 `rm_interfaces` 消息包

`rm_interfaces` **不在 ROS2 官方发行版里**，但它**是 Daedalus 仓库自带的
ament_cmake 包**（仓库根目录 `rm_interfaces/`，含 `msg/GimbalCmd.msg`）。
因此标准做法是把它一起 colcon 编译：

    ln -s ~/work/bevy_robomaster_simulator/rm_interfaces ~/rm_ws/src/rm_interfaces
    cd ~/rm_ws && colcon build --packages-select rm_interfaces
    source ~/rm_ws/install/setup.bash

导入失败时本模块会抛出带上述步骤的 `GimbalInterfaceError`。
"""
import math

# ---------------------------------------------------------------------------
# 源码级确认的常量（改动前请先核对上面的证据链）
# ---------------------------------------------------------------------------

#: 仿真器订阅的话题名
GIMBAL_CMD_TOPIC = '/rm_gimbal/cmd'
#: 消息类型全名
GIMBAL_CMD_TYPE = 'rm_interfaces/msg/GimbalCmd'
#: `distance` 取此值表示「无解 / 目标丢失」——仿真器会因此丢弃整条消息
DISTANCE_LOST = -1.0
#: `pitch` 自竖直轴起算时，水平对应的角度（度）
PITCH_LEVEL_VERTICAL_REFERENCE = 90.0


class GimbalInterfaceError(RuntimeError):
    """云台接口无法建立时抛出，消息里必须包含可执行的修复步骤。"""


def import_gimbal_cmd():
    """导入 `rm_interfaces.msg.GimbalCmd`；失败时给出逐步修复指引。

    单独抽成函数是为了让「导入失败」这件事只在一处解释清楚，
    并且便于在没有 ROS2 的 host 上做静态 import 检查。
    """
    try:
        from rm_interfaces.msg import GimbalCmd
    except ImportError as exc:
        raise GimbalInterfaceError(
            '无法导入 rm_interfaces.msg.GimbalCmd（%s）。\n'
            '  rm_interfaces 是 Daedalus 仓库自带的自定义消息包（不是 ROS2 官方包），\n'
            '  必须先把它编译进工作空间。修复步骤：\n'
            '    1) 确认 Daedalus 已克隆：ls ~/work/bevy_robomaster_simulator/rm_interfaces\n'
            '    2) 链到工作空间：\n'
            '         ln -sfn ~/work/bevy_robomaster_simulator/rm_interfaces ~/rm_ws/src/rm_interfaces\n'
            '    3) 编译：source /opt/ros/humble/setup.bash && \\\n'
            '         cd ~/rm_ws && colcon build --packages-select rm_interfaces\n'
            '    4) 生效：source ~/rm_ws/install/setup.bash\n'
            '  自检：ros2 interface show rm_interfaces/msg/GimbalCmd\n'
            '  临时绕过（只打印不发布）：给 manual_gimbal 加 --dry-run'
            % exc)
    return GimbalCmd


class _PlaceholderTime(object):
    """占位时间戳（仅 dry-run 用）。"""

    __slots__ = ('sec', 'nanosec')

    def __init__(self):
        self.sec = 0
        self.nanosec = 0


class _PlaceholderHeader(object):
    """占位 header（仅 dry-run 用）。"""

    __slots__ = ('stamp', 'frame_id')

    def __init__(self):
        self.stamp = _PlaceholderTime()
        self.frame_id = ''


class _PlaceholderGimbalCmd(object):
    """`rm_interfaces/msg/GimbalCmd` 的占位替身。

    存在的唯一理由：让 `--dry-run` 在**没有 rm_interfaces** 的环境里也能跑，
    从而验证扫描逻辑、频率、角度换算是否正确，而不会被消息包缺失卡住。
    字段与真实消息一一对应（见模块文档的字段表）。
    """

    __slots__ = ('header', 'pitch', 'yaw', 'yaw_diff', 'pitch_diff',
                 'distance', 'fire_advice')

    def __init__(self):
        self.header = _PlaceholderHeader()
        self.pitch = 0.0
        self.yaw = 0.0
        self.yaw_diff = 0.0
        self.pitch_diff = 0.0
        self.distance = 0.0
        self.fire_advice = False


class GimbalCommandAdapter:
    """按 profile 构造并发布 `rm_interfaces/msg/GimbalCmd`。

    内部统一约定（避免单位混乱）：
        传入的 `yaw_deg` / `pitch_deg` 一律是**度**，且 `pitch` 默认已经
        是「自竖直轴起算」的仿真器基准（水平 = 90）。
        若 profile 里写 `pitch_reference: horizontal`，则调用方给的是
        「自水平面起算」的角度，本类会 +90 转换后再发。
    """

    def __init__(self, node, profile, dry_run=False, logger=None):
        self._node = node
        self._log = logger if logger is not None else node.get_logger()
        self._profile = dict(profile or {})
        self.dry_run = bool(dry_run)

        self.topic = str(self._profile.get('topic', GIMBAL_CMD_TOPIC)).strip() \
            or GIMBAL_CMD_TOPIC
        self.message_type = str(
            self._profile.get('message_type', GIMBAL_CMD_TYPE)).strip() or GIMBAL_CMD_TYPE

        # ---- pitch 基准 -----------------------------------------------------
        self.pitch_reference = str(
            self._profile.get('pitch_reference', 'vertical')).strip().lower()
        if self.pitch_reference not in ('vertical', 'horizontal'):
            raise GimbalInterfaceError(
                "pitch_reference 只能是 'vertical'（自竖直轴起算，水平=90，仿真器基准）"
                " 或 'horizontal'（自水平面起算，水平=0），收到: %r"
                % (self.pitch_reference,))

        # ---- 符号 / 偏置（用于对齐真实云台，或修正左右手系差异）-------------
        self.yaw_sign = float(self._profile.get('yaw_sign', 1.0))
        self.pitch_sign = float(self._profile.get('pitch_sign', 1.0))
        self.yaw_offset_deg = float(self._profile.get('yaw_offset_deg', 0.0))
        self.pitch_offset_deg = float(self._profile.get('pitch_offset_deg', 0.0))

        # ---- 仿真器不读、但为消息完整性而填的保留字段 -----------------------
        self.yaw_diff = float(self._profile.get('yaw_diff', 0.0))
        self.pitch_diff = float(self._profile.get('pitch_diff', 0.0))

        # ---- distance --------------------------------------------------------
        self.default_distance = float(self._profile.get('default_distance', 6.0))
        if self.default_distance == DISTANCE_LOST:
            raise GimbalInterfaceError(
                'default_distance 不能是 %r —— 仿真器把该值解读为「目标丢失」，'
                '会直接丢弃整条消息（云台不动）。请改成任意非 -1.0 的值。'
                % DISTANCE_LOST)
        self.lost_sentinel = float(self._profile.get('lost_sentinel', DISTANCE_LOST))

        # ---- header ----------------------------------------------------------
        self.stamp_header = bool(self._profile.get('header_stamp', True))
        self.header_frame_id = str(self._profile.get('header_frame_id', '') or '')

        # ---- QoS（默认对齐 Daedalus 的 QosProfile::sensor_data()）------------
        qos_cfg = self._profile.get('qos') or {}
        self.qos_cfg = {
            # sensor_data() = BEST_EFFORT + VOLATILE + KEEP_LAST(5)
            'reliability': qos_cfg.get('reliability', 'best_effort'),
            'durability': qos_cfg.get('durability', 'volatile'),
            'history': qos_cfg.get('history', 'keep_last'),
            'depth': int(qos_cfg.get('depth', 5)),
        }

        self._msg_class = None
        self._publisher = None

    # -- 初始化 -------------------------------------------------------------
    def setup(self):
        """解析消息类型并创建 publisher。

        `dry_run` 时不创建 publisher，**且允许 `rm_interfaces` 缺失**
        （改用占位对象），这样「只打印不发布」是一条真正可用的退路 ——
        可以在消息包还没编译好时先验证扫描逻辑与角度换算。
        """
        try:
            self._msg_class = import_gimbal_cmd()
        except GimbalInterfaceError:
            if not self.dry_run:
                raise
            self._msg_class = None
            self._log.warn(
                'dry-run：rm_interfaces 不可用，改用占位消息对象（只打印字段值）。'
                '要真正发布请先编译 rm_interfaces，步骤见 gimbal_adapter 模块文档。')

        if self.dry_run:
            self._log.info('[dry-run] 目标 %s（%s），不创建 publisher'
                           % (self.message_type, self.topic))
            return None

        from rm_autoaim.utils import build_qos
        self._publisher = self._node.create_publisher(
            self._msg_class, self.topic, build_qos(**self.qos_cfg))
        return self._publisher

    def _new_msg(self):
        """构造一条空消息：真实类型可用则用它，否则用占位对象（dry-run）。"""
        if self._msg_class is not None:
            return self._msg_class()
        return _PlaceholderGimbalCmd()

    # -- 角度换算 -----------------------------------------------------------
    def to_message_pitch_deg(self, pitch_deg):
        """把调用方给的 pitch 换算成仿真器要求的「自竖直轴起算」的度。"""
        v = float(pitch_deg)
        if self.pitch_reference == 'horizontal':
            # 自水平面起算(水平=0) -> 自竖直轴起算(水平=90)：抬头为正则取负
            v = PITCH_LEVEL_VERTICAL_REFERENCE - v
        # 符号与偏置最后应用（对两种基准都生效，便于整体翻转调试）
        return v * self.pitch_sign + self.pitch_offset_deg

    def to_message_yaw_deg(self, yaw_deg):
        return float(yaw_deg) * self.yaw_sign + self.yaw_offset_deg

    # -- 构造 ---------------------------------------------------------------
    def build(self, yaw_deg, pitch_deg, distance=None, fire_advice=False):
        """构造一条 `GimbalCmd`。

        参数
        ----
        yaw_deg      : 度
        pitch_deg    : 度，基准见 `pitch_reference`
        distance     : 米；None 则用 profile 的 `default_distance`。
                       **绝不允许等于 -1.0**（那是「丢失」哨兵，云台不动）
        fire_advice  : 是否请求开火
        """
        if self._msg_class is None and not self.dry_run:
            self._msg_class = import_gimbal_cmd()

        dist = self.default_distance if distance is None else float(distance)
        if dist == self.lost_sentinel:
            # 与其静默地让云台不动，不如明确报错——这是最容易 debug 到崩溃的坑
            raise GimbalInterfaceError(
                'build() 收到 distance=%r，等于「目标丢失」哨兵值。'
                '仿真器会因此丢弃整条消息（云台不动）。'
                '若确实要表达「丢失」，请直接调用 publish_lost()。'
                % dist)

        msg = self._new_msg()
        msg.yaw = self.to_message_yaw_deg(yaw_deg)
        msg.pitch = self.to_message_pitch_deg(pitch_deg)
        msg.yaw_diff = self.yaw_diff
        msg.pitch_diff = self.pitch_diff
        msg.distance = dist
        msg.fire_advice = bool(fire_advice)

        if self.stamp_header:
            msg.header.stamp = self._node.get_clock().now().to_msg()
            if self.header_frame_id:
                msg.header.frame_id = self.header_frame_id
        return msg

    def build_lost(self):
        """构造一条「目标丢失」消息：`distance = -1.0`。

        对接考核 S3 的约定。注意语义是「整条被丢弃」，所以 yaw/pitch 填什么都不重要。
        """
        if self._msg_class is None and not self.dry_run:
            self._msg_class = import_gimbal_cmd()
        msg = self._new_msg()
        msg.distance = self.lost_sentinel
        msg.fire_advice = False
        msg.yaw = 0.0
        msg.pitch = PITCH_LEVEL_VERTICAL_REFERENCE
        msg.yaw_diff = 0.0
        msg.pitch_diff = 0.0
        if self.stamp_header:
            msg.header.stamp = self._node.get_clock().now().to_msg()
            if self.header_frame_id:
                msg.header.frame_id = self.header_frame_id
        return msg

    # -- 发布 ---------------------------------------------------------------
    def _emit(self, msg, tag):
        if self.dry_run:
            self._log.info(
                '[dry-run] %s <- yaw=%.3f° pitch=%.3f°(自%s,水平=%.0f°) '
                'distance=%.3f fire=%s'
                % (self.topic, msg.yaw, msg.pitch, self.pitch_reference,
                   PITCH_LEVEL_VERTICAL_REFERENCE, msg.distance, msg.fire_advice))
            return msg
        if self._publisher is None:
            raise GimbalInterfaceError('publisher 未创建，请先调用 setup()')
        self._publisher.publish(msg)
        return msg

    def publish(self, yaw_deg, pitch_deg, distance=None, fire_advice=False):
        """构造并发布一条云台指令，返回该消息（便于测试断言）。"""
        return self._emit(
            self.build(yaw_deg, pitch_deg, distance, fire_advice), 'cmd')

    def publish_lost(self):
        """发布一条「目标丢失」（`distance = -1.0`）消息。"""
        return self._emit(self.build_lost(), 'lost')

    # -- 自检 ---------------------------------------------------------------
    def subscription_count(self):
        """当前订阅者数量；dry-run 或未建 publisher 时返回 -1。

        这是判断「话题名对不对」最直接的手段：**0 个订阅者 = 仿真器没在听这个话题**。
        """
        if self._publisher is None:
            return -1
        try:
            return int(self._publisher.get_subscription_count())
        except Exception:
            return -1

    def describe(self):
        """一行式接口描述，启动时打印，用于一眼确认「接到哪了」。"""
        return ('topic=%s | type=%s | qos=%s/%s/depth=%d | pitch基准=%s | '
                'distance默认=%.1f(丢失哨兵=%.1f) | sign(yaw=%g,pitch=%g) | dry_run=%s'
                % (self.topic, self.message_type,
                   self.qos_cfg['reliability'], self.qos_cfg['durability'],
                   self.qos_cfg['depth'], self.pitch_reference,
                   self.default_distance, self.lost_sentinel,
                   self.yaw_sign, self.pitch_sign, self.dry_run))


def load_profile(params, profile_name, profiles_key='profiles', overrides=None):
    """从 YAML 参数里取出云台 profile，可用 `overrides` 临时覆盖话题/类型。

    `overrides` 支撑命令行的 `--topic` / `--message-type`，
    用于在不改 YAML 的前提下快速试错（正常情况应改 YAML）。
    """
    profiles = params.get(profiles_key) or {}
    if not isinstance(profiles, dict):
        raise GimbalInterfaceError('%s 必须是映射(dict)' % profiles_key)
    name = str(profile_name or '').strip()
    if not name:
        raise GimbalInterfaceError(
            '%s 为空；请在 config/params.yaml 里指定要启用哪一套 profile。'
            % profiles_key)
    profile = profiles.get(name)
    if profile is None:
        raise GimbalInterfaceError(
            'profile %r 不存在；可选: %s' % (name, sorted(profiles.keys())))
    profile = dict(profile)
    for key, value in (overrides or {}).items():
        if value not in (None, ''):
            profile[key] = value
    return name, profile


def deg_to_rad(deg):
    return float(deg) * math.pi / 180.0


def rad_to_deg(rad):
    return float(rad) * 180.0 / math.pi
