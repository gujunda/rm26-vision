#!/usr/bin/env bash
# S2 数值验证包装：source ROS 后跑 s2_validate.py（rosbag2_py 需要 ROS 环境）。
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source /opt/ros/humble/setup.bash
python3 "$REPO/ros_ws/src/vision_detect/tools/s2_validate.py" "$@"
