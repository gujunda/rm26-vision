# -*- coding: utf-8 -*-
"""monitor.launch.py —— 启动 image_monitor（S0 任务 2）。

设计说明
--------
本 launch 文件**只通过 ROS 参数**向节点传值（`parameters=[...]`），
不使用 `arguments=[...]` 传命令行参数。原因：launch_ros 的 `arguments`
在历史版本里对「普通参数 / ROS 参数」的语义有过变化，容易踩坑；
而 ROS 参数在所有版本上语义一致，且天然支持类型转换
（`ParameterValue(..., value_type=float)`）。

默认参数文件取「已安装的」`share/rm_autoaim/config/params.yaml`，
因此在任意工作目录下 `ros2 launch rm_autoaim monitor.launch.py` 都能直接用。

示例
----
    ros2 launch rm_autoaim monitor.launch.py
    ros2 launch rm_autoaim monitor.launch.py once:=true
    ros2 launch rm_autoaim monitor.launch.py print_period_sec:=0.5 image_topic:=/image_raw
    ros2 launch rm_autoaim monitor.launch.py params_file:=/home/gjd/my_params.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _default_params_file():
    """已安装的默认参数文件路径；取不到时退回包内相对路径。"""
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
            'image_topic', default_value='/image_raw',
            description='待监视的图像话题名'),
        DeclareLaunchArgument(
            'camera_info_topic', default_value='/camera_info',
            description='相机内参话题名'),
        DeclareLaunchArgument(
            'fps_source', default_value='header',
            description='帧率口径：header（推荐）或 wallclock'),
        DeclareLaunchArgument(
            'print_period_sec', default_value='2.0',
            description='汇总打印周期（秒）'),
        DeclareLaunchArgument(
            'window_size', default_value='100',
            description='帧率滑动窗口帧数'),
        DeclareLaunchArgument(
            'print_camera_info', default_value='true',
            description='是否打印 /camera_info 内参'),
        DeclareLaunchArgument(
            'check_image_content', default_value='false',
            description='是否做图像亮度自检（识别“全黑画面”假成功）'),
        DeclareLaunchArgument(
            'warn_fps_below', default_value='0.0',
            description='帧率低于该值时告警；0 = 关闭'),
        DeclareLaunchArgument(
            'duration_sec', default_value='0.0',
            description='运行指定秒数后自动退出；0 = 一直运行'),
        DeclareLaunchArgument(
            'once', default_value='false',
            description='true = 打印一帧信息后退出（自动化验证）'),
        DeclareLaunchArgument(
            'log_level', default_value='info',
            description='日志级别：debug / info / warn / error'),
    ]

    node = Node(
        package='rm_autoaim',
        executable='image_monitor',
        name='image_monitor',
        output='screen',
        emulate_tty=True,
        arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
        parameters=[
            LaunchConfiguration('params_file'),
            {
                'image_topic': ParameterValue(
                    LaunchConfiguration('image_topic'), value_type=str),
                'camera_info_topic': ParameterValue(
                    LaunchConfiguration('camera_info_topic'), value_type=str),
                'fps_source': ParameterValue(
                    LaunchConfiguration('fps_source'), value_type=str),
                'print_period_sec': ParameterValue(
                    LaunchConfiguration('print_period_sec'), value_type=float),
                'window_size': ParameterValue(
                    LaunchConfiguration('window_size'), value_type=int),
                'print_camera_info': ParameterValue(
                    LaunchConfiguration('print_camera_info'), value_type=bool),
                'check_image_content': ParameterValue(
                    LaunchConfiguration('check_image_content'), value_type=bool),
                'warn_fps_below': ParameterValue(
                    LaunchConfiguration('warn_fps_below'), value_type=float),
                'duration_sec': ParameterValue(
                    LaunchConfiguration('duration_sec'), value_type=float),
                'once': ParameterValue(
                    LaunchConfiguration('once'), value_type=bool),
            },
        ],
    )

    return LaunchDescription(declared + [node])
