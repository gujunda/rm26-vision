# -*- coding: utf-8 -*-
"""rm_autoaim 的 ament_python 安装脚本。

关键点：config/ 与 launch/ 必须一并安装到 share/rm_autoaim/ 下。
这样 `ros2 run` / `ros2 launch` 在任意工作目录都能找到默认 YAML 与 launch 文件，
不依赖源码目录（考核要求「colcon build 可编译、ros2 launch 可运行」）。
"""
import os
from glob import glob

from setuptools import setup

package_name = 'rm_autoaim'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        # ament 资源索引标记（ament_python 包必需）
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        # package.xml 本身要装进 share
        ('share/' + package_name, ['package.xml']),
        # 参数文件与 launch 文件
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gjd',
    maintainer_email='gjd@local',
    description='RoboMaster 自瞄（Daedalus 仿真）—— S0 图像监视与手动云台',
    license='AGPL-3.0-only',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 节点可执行名 = 模块内 main() 函数
            'image_monitor = rm_autoaim.image_monitor:main',
            'manual_gimbal = rm_autoaim.manual_gimbal:main',
        ],
    },
)
