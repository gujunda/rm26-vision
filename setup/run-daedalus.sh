#!/bin/bash
# 启动 Daedalus（本机已装好的配置：ROS2 Humble + Intel 硬件 Vulkan + 1440x1080）
# 用法: bash setup/run-daedalus.sh            # 前台
#       bash setup/run-daedalus.sh >log 2>&1 &  # 后台
set -e
DAEDALUS_DIR="${DAEDALUS_DIR:-$HOME/daedalus}"
RM_WS="${RM_WS:-$HOME/rm_ws}"

cd "$DAEDALUS_DIR"
[ -e target/release/assets ] || ln -s "$PWD/assets" target/release/assets

[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
source /opt/ros/humble/setup.bash
[ -f "$RM_WS/install/setup.bash" ] && source "$RM_WS/install/setup.bash"
# 坑点 6：ament_python 包（rm_autoaim）不会自动进 AMENT_PREFIX_PATH
export AMENT_PREFIX_PATH="$RM_WS/install/rm_autoaim:${AMENT_PREFIX_PATH:-}"

# 坑点 3：dynamic_linking 时找不到 libbevy_dylib
export LD_LIBRARY_PATH="$PWD/target/release/deps:$(rustc --print target-libdir):${LD_LIBRARY_PATH:-}"
export DISPLAY="${DISPLAY:-:1}"

exec ./target/release/daedalus "$@"
