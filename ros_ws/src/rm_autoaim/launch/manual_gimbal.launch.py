# -*- coding: utf-8 -*-
"""manual_gimbal.launch.py —— 启动 manual_gimbal（S0 任务 3）。

接口契约已**源码级确认**，不再是"待确认项"：

    话题 = /rm_gimbal/cmd
    类型 = rm_interfaces/msg/GimbalCmd
    QoS  = sensor_data()  ->  best_effort / volatile / keep_last / depth=5
    角度 = **度**；pitch **自竖直轴起算** -> 水平 = 90°

（来源：`src/ros2/topic.rs:160`、`src/systems/gimbal_pid.rs:13-20`、r2r `qos.rs`）

⚠ 前置条件：必须先编译并 source `rm_interfaces`
    source /opt/ros/humble/setup.bash
    source ~/rm_ws/install/setup.bash     # 提供 rm_interfaces

示例
----
    # 默认：脚本化扫描，无需 TTY
    ros2 launch rm_autoaim manual_gimbal.launch.py

    # 钉在水平（pitch=90 就是水平）10 秒
    ros2 launch rm_autoaim manual_gimbal.launch.py \\
        mode:=hold pitch_deg_init:=90 run_duration_sec:=10

    # 扫描范围放大以覆盖「大角度斜视」场景
    ros2 launch rm_autoaim manual_gimbal.launch.py yaw_min_deg:=-70 yaw_max_deg:=70

    # 30 秒后演练 S3 的丢失约定（distance = -1.0）
    ros2 launch rm_autoaim manual_gimbal.launch.py lost_after_sec:=30

    # 模拟器没起来时先验证节点本身（只打印，不需要 rm_interfaces）
    ros2 launch rm_autoaim manual_gimbal.launch.py dry_run:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _default_params_file():
    try:
        return os.path.join(
            get_package_share_directory('rm_autoaim'), 'config', 'params.yaml')
    except Exception:
        return os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'params.yaml')


def generate_launch_description():
    default_params = _default_params_file()

    declared = [
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='参数 YAML 路径（默认取已安装的 config/params.yaml）'),
        DeclareLaunchArgument(
            'mode', default_value='scan',
            description='输入模式：scan（默认，不需 TTY）/ hold / keyboard'),

        # --- 接口（已确认，一般不需要改）------------------------------------
        DeclareLaunchArgument(
            'gimbal_topic', default_value='/rm_gimbal/cmd',
            description='云台指令话题（**已源码确认**；README 的 '
                        '/armor_solver/cmd_gimbal 是过时错值）'),
        DeclareLaunchArgument(
            'gimbal_message_type', default_value='rm_interfaces/msg/GimbalCmd',
            description='指令消息类型（需先 source ~/rm_ws/install/setup.bash）'),
        DeclareLaunchArgument(
            'gimbal_pitch_reference', default_value='vertical',
            description='pitch 基准：vertical（自竖直轴，水平=90，仿真器基准）'
                        ' / horizontal（自水平面，水平=0，节点自动 +90）'),
        DeclareLaunchArgument(
            'gimbal_default_distance', default_value='6.0',
            description='distance 字段的名义值（米）。**绝不能是 -1.0**：'
                        '那是“目标丢失”哨兵，会让仿真器丢弃整条消息'),

        # --- 角度与频率 ------------------------------------------------------
        DeclareLaunchArgument(
            'publish_rate_hz', default_value='50.0',
            description='指令发布频率（Hz）。云台是位置环，需持续收到参考值'),
        DeclareLaunchArgument(
            'yaw_deg_init', default_value='0.0',
            description='hold 模式初始/保持 yaw（度）'),
        DeclareLaunchArgument(
            'pitch_deg_init', default_value='90.0',
            description='hold 模式初始/保持 pitch（度，自竖直轴 → 90=水平）'),
        DeclareLaunchArgument(
            'yaw_min_deg', default_value='-60.0',
            description='scan 模式 yaw 下限（度）'),
        DeclareLaunchArgument(
            'yaw_max_deg', default_value='60.0',
            description='scan 模式 yaw 上限（度）'),
        DeclareLaunchArgument(
            'scan_yaw_period_sec', default_value='8.0',
            description='scan 模式 yaw 往返周期（秒）'),
        DeclareLaunchArgument(
            'scan_pitch_min_deg', default_value='80.0',
            description='scan 模式 pitch 下限（度，自竖直轴；90=水平）'),
        DeclareLaunchArgument(
            'scan_pitch_max_deg', default_value='100.0',
            description='scan 模式 pitch 上限（度，自竖直轴；90=水平）'),

        # --- 行为 ------------------------------------------------------------
        DeclareLaunchArgument(
            'fire_mode', default_value='off',
            description='发射模式：off / always / pulse（对应 fire_advice）'),
        DeclareLaunchArgument(
            'lost_after_sec', default_value='0.0',
            description='运行该秒数后改为持续发 distance=-1.0 的“丢失”消息'
                        '（演练考核 S3 约定）；0 = 关闭'),
        DeclareLaunchArgument(
            'dry_run', default_value='false',
            description='true = 只打印指令不发布（不需要 rm_interfaces 也能跑）'),
        DeclareLaunchArgument(
            'run_duration_sec', default_value='0.0',
            description='运行指定秒数后自动退出；0 = 一直运行'),
        DeclareLaunchArgument(
            'log_level', default_value='info',
            description='日志级别：debug / info / warn / error'),
    ]

    node = Node(
        package='rm_autoaim',
        executable='manual_gimbal',
        name='manual_gimbal',
        output='screen',
        emulate_tty=True,
        arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
        parameters=[
            LaunchConfiguration('params_file'),
            {
                'mode': ParameterValue(
                    LaunchConfiguration('mode'), value_type=str),
                'gimbal_topic': ParameterValue(
                    LaunchConfiguration('gimbal_topic'), value_type=str),
                'gimbal_message_type': ParameterValue(
                    LaunchConfiguration('gimbal_message_type'), value_type=str),
                'gimbal_pitch_reference': ParameterValue(
                    LaunchConfiguration('gimbal_pitch_reference'), value_type=str),
                'gimbal_default_distance': ParameterValue(
                    LaunchConfiguration('gimbal_default_distance'), value_type=float),
                'publish_rate_hz': ParameterValue(
                    LaunchConfiguration('publish_rate_hz'), value_type=float),
                'yaw_deg_init': ParameterValue(
                    LaunchConfiguration('yaw_deg_init'), value_type=float),
                'pitch_deg_init': ParameterValue(
                    LaunchConfiguration('pitch_deg_init'), value_type=float),
                'yaw_min_deg': ParameterValue(
                    LaunchConfiguration('yaw_min_deg'), value_type=float),
                'yaw_max_deg': ParameterValue(
                    LaunchConfiguration('yaw_max_deg'), value_type=float),
                'scan_yaw_period_sec': ParameterValue(
                    LaunchConfiguration('scan_yaw_period_sec'), value_type=float),
                'scan_pitch_min_deg': ParameterValue(
                    LaunchConfiguration('scan_pitch_min_deg'), value_type=float),
                'scan_pitch_max_deg': ParameterValue(
                    LaunchConfiguration('scan_pitch_max_deg'), value_type=float),
                'fire_mode': ParameterValue(
                    LaunchConfiguration('fire_mode'), value_type=str),
                'lost_after_sec': ParameterValue(
                    LaunchConfiguration('lost_after_sec'), value_type=float),
                'dry_run': ParameterValue(
                    LaunchConfiguration('dry_run'), value_type=bool),
                'run_duration_sec': ParameterValue(
                    LaunchConfiguration('run_duration_sec'), value_type=float),
            },
        ],
    )

    return LaunchDescription(declared + [node])
