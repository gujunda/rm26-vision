# -*- coding: utf-8 -*-
"""s0.launch.py —— 一键启动 S0 的两个节点（图像监视 + 手动云台）。

用途：S0 验收时一条命令把「看得见的数据链路」跑起来。

    ros2 launch rm_autoaim s0.launch.py
    ros2 launch rm_autoaim s0.launch.py start_gimbal:=false         # 只看图像
    ros2 launch rm_autoaim s0.launch.py check_image_content:=true   # 顺带查全黑画面
    ros2 launch rm_autoaim s0.launch.py gimbal_mode:=hold gimbal_pitch_deg:=90

⚠ 前置条件（云台节点需要）：
    source /opt/ros/humble/setup.bash
    source ~/rm_ws/install/setup.bash      # 提供 rm_interfaces
若只想验证图像链路，可以 start_gimbal:=false，此时不需要 rm_interfaces。

说明：本文件**不**包含 ros2 bag 录制 —— 数据采集属于 S0 任务 4，
单独用采集脚本处理，以免把「采集」与「链路自检」混在一个 launch 里。
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    try:
        share = get_package_share_directory('rm_autoaim')
    except Exception:
        share = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

    default_params = os.path.join(share, 'config', 'params.yaml')
    launch_dir = os.path.join(share, 'launch')

    declared = [
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='参数 YAML 路径（两个节点共用）'),
        DeclareLaunchArgument(
            'start_monitor', default_value='true',
            description='是否启动 image_monitor'),
        DeclareLaunchArgument(
            'start_gimbal', default_value='true',
            description='是否启动 manual_gimbal（需要 rm_interfaces 已 source）'),

        # --- 监视节点 --------------------------------------------------------
        DeclareLaunchArgument(
            'once', default_value='false',
            description='监视节点只打印一帧后退出'),
        DeclareLaunchArgument(
            'print_period_sec', default_value='2.0',
            description='监视节点汇总周期（秒）'),
        DeclareLaunchArgument(
            'check_image_content', default_value='false',
            description='监视节点是否做亮度自检（识别全黑画面假成功）'),
        DeclareLaunchArgument(
            'fps_source', default_value='header',
            description='帧率口径：header（推荐，用 header.stamp）或 wallclock'),

        # --- 云台节点 --------------------------------------------------------
        DeclareLaunchArgument(
            'gimbal_mode', default_value='scan',
            description='云台输入模式：scan（默认，不需 TTY）/ hold / keyboard'),
        DeclareLaunchArgument(
            'gimbal_pitch_deg', default_value='90.0',
            description='hold 模式的 pitch（度，自竖直轴 → 90=水平）'),
        DeclareLaunchArgument(
            'gimbal_dry_run', default_value='false',
            description='云台只打印指令不发布（不需要 rm_interfaces）'),
        DeclareLaunchArgument(
            'gimbal_run_duration_sec', default_value='0.0',
            description='云台运行指定秒数后退出；0 = 一直运行'),
        DeclareLaunchArgument(
            'gimbal_lost_after_sec', default_value='0.0',
            description='云台运行该秒数后改为持续发 distance=-1.0（演练 S3 丢失约定）'),
    ]

    monitor = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(launch_dir, 'monitor.launch.py')),
        condition=IfCondition(LaunchConfiguration('start_monitor')),
        launch_arguments={
            'params_file': LaunchConfiguration('params_file'),
            'once': LaunchConfiguration('once'),
            'print_period_sec': LaunchConfiguration('print_period_sec'),
            'check_image_content': LaunchConfiguration('check_image_content'),
            'fps_source': LaunchConfiguration('fps_source'),
        }.items(),
    )

    gimbal = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(launch_dir, 'manual_gimbal.launch.py')),
        condition=IfCondition(LaunchConfiguration('start_gimbal')),
        launch_arguments={
            'params_file': LaunchConfiguration('params_file'),
            'mode': LaunchConfiguration('gimbal_mode'),
            'pitch_deg_init': LaunchConfiguration('gimbal_pitch_deg'),
            'dry_run': LaunchConfiguration('gimbal_dry_run'),
            'run_duration_sec': LaunchConfiguration('gimbal_run_duration_sec'),
            'lost_after_sec': LaunchConfiguration('gimbal_lost_after_sec'),
        }.items(),
    )

    return LaunchDescription(declared + [monitor, gimbal])
