#!/usr/bin/env bash
# =============================================================================
# verify-env.sh —— 纯只读环境自检（不 sudo、不改任何文件、不装包）
#
# 用法：
#   bash setup/verify-env.sh
#   bash setup/verify-env.sh --no-net     # 跳过网络探测（离线时快一点）
#
# 输出：PASS/FAIL 表格 + 每条 FAIL 的具体修复命令；有 FAIL 时退出码 1。
# 判定口径：
#   * Vulkan：deviceName 含 llvmpipe = FAIL（软件渲染）；含 Intel/NVIDIA/AMD = PASS
#   * ROS2：/opt/ros/humble + ros2 CLI + rosbag2/tf2_tools/foxglove 包
#   * 不用 set -u（ROS2 setup.bash 会引用未定义变量，文档坑点 4）
# =============================================================================

set -e

NO_NET=0
for arg in "$@"; do
  case "$arg" in
    --no-net) NO_NET=1 ;;
    -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "未知参数: $arg" >&2; exit 2 ;;
  esac
done

PASS_N=0; FAIL_N=0; WARN_N=0
declare -a FAIL_LINES=()
declare -a WARN_LINES=()

row() {
  # $1=编号 $2=检查项(ASCII) $3=结果 $4=实测 $5=修复提示
  local no="$1" name="$2" res="$3" detail="$4" fix="$5"
  case "$res" in
    PASS) PASS_N=$((PASS_N + 1)) ;;
    FAIL) FAIL_N=$((FAIL_N + 1)); FAIL_LINES+=("$no|$name|$detail|$fix") ;;
    WARN) WARN_N=$((WARN_N + 1)); WARN_LINES+=("$no|$name|$detail|$fix") ;;
  esac
  printf '%-3s %-24s %-6s %s\n' "$no" "$name" "$res" "$detail"
}

section() { echo; echo "── $* ─────────────────────────────────────────────"; }

HOST=$(hostname 2>/dev/null || echo unknown)
echo "============================================================"
echo " RoboMaster / Daedalus 环境自检（只读）"
echo " 主机: $HOST    时间: $(date '+%F %T %Z')"
echo " 脚本: $(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
echo "============================================================"
printf '%-3s %-24s %-6s %s\n' "No" "CHECK" "RESULT" "DETAIL"
echo "------------------------------------------------------------"

# =============================================================================
section "系统 / 工具链"
# =============================================================================
# 01 OS
if [ -r /etc/os-release ]; then
  . /etc/os-release
  if [ "${ID:-}" = "ubuntu" ] && [ "${VERSION_ID:-}" = "22.04" ]; then
    row 01 "OS version" PASS "${PRETTY_NAME:-ubuntu} (kernel $(uname -r), $(uname -m))" ""
  else
    row 01 "OS version" FAIL "${PRETTY_NAME:-unknown}" "ROS2 Humble 只支持 22.04；换 22.04 或改 ROS 发行版（24.04→jazzy）"
  fi
else
  row 01 "OS version" FAIL "读不到 /etc/os-release" "确认系统完整性"
fi

# 02 NVIDIA 驱动
# 注意：`nvidia-smi -L` 在无设备时**退出码仍是 0**，只打印 "No devices were found"，
# 所以必须匹配输出里的 "GPU " 行，不能信退出码（本机踩过）。
NVSMI=""
if command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then
    NVSMI=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n1)
  fi
fi
if [ -n "$NVSMI" ]; then
  row 02 "NVIDIA driver" PASS "$NVSMI" ""
else
  DRV_INSTALLED=$(dpkg-query -W -f='${Package}\n' 'nvidia-driver-*' 2>/dev/null | tr '\n' ' ' || true)
  SMI_MSG=$(nvidia-smi -L 2>&1 | head -n1 || true)
  OPEN_HINT=""
  if journalctl -k -b --no-pager 2>/dev/null | grep -qi 'requires use of the NVIDIA open kernel modules'; then
    OPEN_HINT="；内核日志要求 open 模块"
  fi
  row 02 "NVIDIA driver" FAIL "nvidia-smi: ${SMI_MSG:-不可用}（已装: ${DRV_INSTALLED:-无}${OPEN_HINT}）" \
      "sudo bash setup/01-root-setup.sh（自动选 open 模块）→ sudo reboot → 再跑本脚本"
fi

# 03 Vulkan 设备（llvmpipe=软件渲染 → FAIL；Intel/NVIDIA=硬件 → PASS）
if ! command -v vulkaninfo >/dev/null 2>&1; then
  row 03 "Vulkan device" FAIL "vulkaninfo 未安装" "sudo bash setup/01-root-setup.sh（装 vulkan-tools/mesa-vulkan-drivers）"
else
  VK_DEVS=$(vulkaninfo --summary 2>/dev/null | awk -F'= *' '/deviceName/ {print $2}' | sed 's/ *$//' | paste -sd'|' - || true)
  VK_HW=$(printf '%s' "$VK_DEVS" | tr '|' '\n' | grep -viE 'llvmpipe|softpipe' | paste -sd'|' - || true)
  VK_LLV=$(printf '%s' "$VK_DEVS" | tr '|' '\n' | grep -iE 'llvmpipe|softpipe' | paste -sd'|' - || true)
  if [ -z "$VK_DEVS" ]; then
    row 03 "Vulkan device" FAIL "vulkaninfo 读不到 deviceName" "sudo apt install --reinstall mesa-vulkan-drivers vulkan-tools；检查 /dev/dri"
  elif [ -n "$VK_HW" ]; then
    # 有硬件设备就算 PASS（混合显卡机器常同时列出 llvmpipe 作为兜底 ICD）
    if [ -n "$VK_LLV" ]; then
      row 03 "Vulkan device" PASS "硬件: $VK_HW（另有软渲染 $VK_LLV，不影响）" ""
    else
      row 03 "Vulkan device" PASS "$VK_HW" ""
    fi
  elif [ -n "$VK_LLV" ]; then
    row 03 "Vulkan device" FAIL "只有 llvmpipe 软件渲染: $VK_LLV" "装/修 GPU 驱动（sudo bash setup/01-root-setup.sh → 重启）"
  else
    row 03 "Vulkan device" WARN "$VK_DEVS" "未知设备名；若帧率 <5fps 视为软渲染"
  fi
fi

# 04 OpenGL renderer（辅助证据：GPU 到底有没有用上）
if command -v glxinfo >/dev/null 2>&1; then
  GL_REN=$(glxinfo -B 2>/dev/null | awk -F': ' '/OpenGL renderer string/ {print $2; exit}' || true)
  if [ -n "$GL_REN" ]; then
    if printf '%s' "$GL_REN" | grep -qiE 'llvmpipe|softpipe'; then
      row 04 "OpenGL renderer" WARN "$GL_REN" "软件渲染；Bevy 用 Vulkan，主要是 03 行说了算"
    else
      row 04 "OpenGL renderer" PASS "$GL_REN" ""
    fi
  else
    row 04 "OpenGL renderer" WARN "glxinfo 无输出（无 X 会话？）" "在图形终端跑；或忽略（Bevy 用 Vulkan）"
  fi
else
  row 04 "OpenGL renderer" WARN "glxinfo 未安装" "sudo apt install mesa-utils（非必须，Bevy 用 Vulkan）"
fi

# 05 clang + libclang（bindgen/r2r 硬依赖）
CLANG_V=$(clang --version 2>/dev/null | head -n1 || true)
LIBCLANG=$(find /usr/lib/llvm-* /usr/lib/x86_64-linux-gnu -maxdepth 2 -name 'libclang.so*' 2>/dev/null | head -n1 || true)
if [ -n "$CLANG_V" ] && [ -n "$LIBCLANG" ]; then
  row 05 "clang + libclang" PASS "$CLANG_V; $LIBCLANG" ""
elif [ -n "$CLANG_V" ]; then
  row 05 "clang + libclang" FAIL "clang 有，但找不到 libclang.so" "sudo apt install libclang-dev"
else
  row 05 "clang + libclang" FAIL "clang 未安装" "sudo bash setup/01-root-setup.sh（clang/libclang-dev）"
fi

# 06 CMake / 编译链
if command -v cmake >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1; then
  row 06 "CMake + g++" PASS "$(cmake --version | head -n1); $(g++ --version | head -n1)" ""
else
  row 06 "CMake + g++" FAIL "cmake=$(command -v cmake || echo 无) g++=$(command -v g++ || echo 无)" "sudo bash setup/01-root-setup.sh"
fi

# 07 磁盘
FREE_G=$(df -Pk / | awk 'NR==2 {printf "%d", $4/1024/1024}')
if [ "$FREE_G" -ge 15 ]; then
  row 07 "Disk free (root)" PASS "${FREE_G}G 可用" ""
else
  row 07 "Disk free (root)" FAIL "只剩 ${FREE_G}G" "清 apt 缓存/旧内核；rosbag 录到 ~/bags，别用 /tmp"
fi

# =============================================================================
section "ROS2 / colcon / rosdep"
# =============================================================================
# 08 /opt/ros + ros2 CLI + 包数量
ROS_OK=0
if [ ! -f /opt/ros/humble/setup.bash ]; then
  row 08 "ROS2 Humble" FAIL "/opt/ros/humble/setup.bash 不存在" "sudo bash setup/01-root-setup.sh（走清华源装 ros-humble-desktop）"
else
  ROS_PKGS=$( ( set +e; . /opt/ros/humble/setup.bash >/dev/null 2>&1; ros2 pkg list 2>/dev/null | wc -l ) || true )
  if [ "${ROS_PKGS:-0}" -gt 100 ]; then
    ROS_OK=1
    row 08 "ROS2 Humble" PASS "ROS_DISTRO=humble, ros2 pkg list=$ROS_PKGS 个包" ""
  else
    row 08 "ROS2 Humble" FAIL "/opt/ros/humble 存在但 ros2 包数=$ROS_PKGS" "source /opt/ros/humble/setup.bash 看报错；必要时重装 ros-humble-desktop"
  fi
fi

# 09 rosbag2 / tf2_tools / foxglove（S0 硬验收链路）
if [ "$ROS_OK" -eq 1 ]; then
  ROS_PKG_LIST=$( ( set +e; . /opt/ros/humble/setup.bash >/dev/null 2>&1; ros2 pkg list 2>/dev/null ) || true )
  WANT="rosbag2 rosbag2_storage_default_plugins tf2_tools foxglove_bridge"
  HAVE=""; MISS=""
  for w in $WANT; do
    if printf '%s\n' "$ROS_PKG_LIST" | grep -qx "$w"; then HAVE="$HAVE $w"; else MISS="$MISS $w"; fi
  done
  if [ -z "$MISS" ]; then
    row 09 "rosbag2/tf2/foxglove" PASS "$(echo $HAVE)" ""
  else
    row 09 "rosbag2/tf2/foxglove" FAIL "缺:$MISS" "sudo apt install ros-humble-ros2bag ros-humble-rosbag2-storage-default-plugins ros-humble-tf2-tools ros-humble-foxglove-bridge"
  fi
else
  row 09 "rosbag2/tf2/foxglove" FAIL "ROS2 未就绪，无法检查" "先修 08 行"
fi

# 10 colcon
if command -v colcon >/dev/null 2>&1; then
  row 10 "colcon" PASS "$(colcon version-check 2>/dev/null | head -n1 || echo present)" ""
else
  row 10 "colcon" FAIL "colcon 未安装" "sudo apt install python3-colcon-common-extensions"
fi

# 11 rosdep
if command -v rosdep >/dev/null 2>&1; then
  ROSDEP_LIST=/etc/ros/rosdep/sources.list.d/20-default.list
  if [ ! -e "$ROSDEP_LIST" ]; then
    row 11 "rosdep" FAIL "rosdep 未初始化" "sudo rosdep init && rosdep update --rosdistro humble（用普通用户跑 update）"
  elif grep -q 'raw.githubusercontent.com' "$ROSDEP_LIST" 2>/dev/null; then
    # 本机实测 raw.githubusercontent.com 超时；rosdep update 会直接失败
    row 11 "rosdep" WARN "已初始化，但源指向 raw.githubusercontent.com（本机不可达）" "sudo bash setup/01-root-setup.sh（会把源换成清华镜像并 update）"
  else
    row 11 "rosdep" PASS "已初始化，源为国内镜像" ""
  fi
else
  row 11 "rosdep" FAIL "rosdep 未安装" "sudo apt install python3-rosdep2"
fi

# =============================================================================
section "Rust / OpenCV / Python"
# =============================================================================
# 12 cargo / rustc
CARGO_V=""; RUSTC_V=""
if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env" 2>/dev/null || true; fi
command -v cargo >/dev/null 2>&1 && CARGO_V=$(cargo --version 2>/dev/null || true)
command -v rustc >/dev/null 2>&1 && RUSTC_V=$(rustc --version 2>/dev/null || true)
if [ -n "$CARGO_V" ] && [ -n "$RUSTC_V" ]; then
  row 12 "cargo + rustc" PASS "$CARGO_V; $RUSTC_V" ""
elif [ -x "$HOME/.cargo/bin/cargo" ]; then
  row 12 "cargo + rustc" FAIL "已装但不在 PATH（~/.cargo/bin/cargo 存在）" ". \"\$HOME/.cargo/env\"（或重开终端；02 脚本会写 bashrc 行）"
else
  row 12 "cargo + rustc" FAIL "未安装" "bash setup/02-user-setup.sh（rustup，失败自动切 USTC）"
fi

# 13 cargo 镜像配置
if [ -f "$HOME/.cargo/config.toml" ] && grep -q 'mirrors.ustc.edu.cn/crates.io-index' "$HOME/.cargo/config.toml" 2>/dev/null; then
  if grep -q 'git-fetch-with-cli' "$HOME/.cargo/config.toml" 2>/dev/null; then
    row 13 "cargo mirror config" PASS "USTC sparse + git-fetch-with-cli" ""
  else
    row 13 "cargo mirror config" WARN "USTC sparse 有，缺 git-fetch-with-cli" "重跑 bash setup/02-user-setup.sh"
  fi
else
  row 13 "cargo mirror config" FAIL "~/.cargo/config.toml 缺失或不是 USTC 源" "bash setup/02-user-setup.sh"
fi

# 14 OpenCV（C++ / pkg-config）
if pkg-config --exists opencv4 2>/dev/null; then
  row 14 "OpenCV (C++)" PASS "pkg-config opencv4 $(pkg-config --modversion opencv4 2>/dev/null)" ""
else
  row 14 "OpenCV (C++)" FAIL "pkg-config 找不到 opencv4" "sudo apt install libopencv-dev"
fi

# 15 Python: cv2 + numpy（考核要求 Python 打通全链路）
PY_OUT=$(python3 -c 'import cv2, numpy; print("cv2", cv2.__version__, "| numpy", numpy.__version__)' 2>&1 || true)
if printf '%s' "$PY_OUT" | grep -q '^cv2'; then
  row 15 "Python cv2+numpy" PASS "$PY_OUT" ""
else
  row 15 "Python cv2+numpy" FAIL "$(printf '%s' "$PY_OUT" | tail -n1)" "sudo apt install python3-opencv python3-numpy，或 bash setup/02-user-setup.sh --only-pip"
fi

# 15b CvBridge 可用性（numpy ABI 的活体检查：pip 装 numpy>=2 会在这里炸）
if [ "$ROS_OK" -eq 1 ]; then
  CVB_OUT=$( ( set +e; . /opt/ros/humble/setup.bash >/dev/null 2>&1; \
    python3 -c 'import numpy, cv2; from cv_bridge import CvBridge; CvBridge().cv2_to_imgmsg(numpy.zeros((2,2,3), numpy.uint8), "bgr8"); print("CvBridge OK")' 2>&1 ) | tail -n1)
  if printf '%s' "$CVB_OUT" | grep -q 'CvBridge OK'; then
    row 15b "cv_bridge (numpy ABI)" PASS "$CVB_OUT" ""
  else
    row 15b "cv_bridge (numpy ABI)" FAIL "$CVB_OUT" "pip 的 numpy 必须是 <2：python3 -m pip install --user 'numpy<2'（ros-humble-cv-bridge 按 numpy 1.x 编译）"
  fi
else
  row 15b "cv_bridge (numpy ABI)" WARN "ROS2 未就绪，无法检查" "先修 08 行"
fi

# 16 scipy/matplotlib（S2/S3 离线分析用，缺了不阻塞 S0）
PY2_OUT=$(python3 -c 'import scipy, matplotlib; print("scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)' 2>&1 || true)
if printf '%s' "$PY2_OUT" | grep -q '^scipy'; then
  row 16 "Python scipy/mpl" PASS "$PY2_OUT" ""
else
  row 16 "Python scipy/mpl" WARN "未装齐（S0 不阻塞，S1-S3 需要）" "bash setup/02-user-setup.sh --only-pip"
fi

# =============================================================================
section "网络 / 挂载 / 工作位"
# =============================================================================
# 17 连通性
if [ "$NO_NET" -eq 1 ]; then
  row 17 "Network (3 endpoints)" WARN "按 --no-net 跳过" ""
else
  NET_DETAIL=""; NET_TUNA_BAD=0; NET_PROXY_BAD=0; NET_GH_BAD=0
  for u in "https://github.com/Blackjack200/bevy_robomaster_simulator:github" "https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu/dists/jammy/Release:tuna-ros2" "https://gh-proxy.com:gh-proxy"; do
    url="${u%:*}"; name="${u##*:}"
    code=$(curl -o /dev/null -sS -m 12 -w '%{http_code}' "$url" 2>/dev/null || true)
    [ -z "$code" ] && code="000"
    NET_DETAIL="$NET_DETAIL $name=$code"
    case "$code" in
      2*|3*) ;;
      *) case "$name" in
           github)     NET_GH_BAD=1 ;;
           tuna-ros2)  NET_TUNA_BAD=1 ;;
           gh-proxy)   NET_PROXY_BAD=1 ;;
         esac ;;
    esac
  done
  if [ "$NET_TUNA_BAD" -eq 0 ] && [ "$NET_PROXY_BAD" -eq 0 ] && [ "$NET_GH_BAD" -eq 0 ]; then
    row 17 "Network (3 endpoints)" PASS "$NET_DETAIL" ""
  elif [ "$NET_TUNA_BAD" -eq 0 ] && [ "$NET_PROXY_BAD" -eq 0 ]; then
    # GitHub 直连不稳是常态（本机实测时通时断）；gh-proxy + 清华源在就够用
    row 17 "Network (3 endpoints)" WARN "$NET_DETAIL（github 直连不稳，走 gh-proxy 即可）" "克隆/下载走 gh-proxy：git clone https://gh-proxy.com/https://github.com/..."
  else
    row 17 "Network (3 endpoints)" FAIL "$NET_DETAIL" "检查网络/代理；ROS 用清华源，GitHub 用 gh-proxy"
  fi
fi

# 18 D 盘挂载（工程来源，只读正常）
D_MOUNT=""
for m in $(findmnt -rno TARGET -t ntfs3,ntfs,fuseblk 2>/dev/null); do
  if [ -d "$m/ds/rm_autoaim" ]; then D_MOUNT="$m"; break; fi
done
if [ -n "$D_MOUNT" ]; then
  D_OPTS=$(findmnt -rno OPTIONS -T "$D_MOUNT" 2>/dev/null | tr ',' '\n' | grep -E '^(ro|rw)$' | head -n1 || true)
  row 18 "D: drive mount" PASS "$D_MOUNT (${D_OPTS:-unknown}, ds/ 可见)" ""
else
  row 18 "D: drive mount" FAIL "没找到含 ds/rm_autoaim 的 NTFS 挂载" "文件管理器点开 D 盘；或 sudo mount /dev/nvme0n1p4 /mnt/d（先 lsblk -f 确认设备）"
fi

# 19 工作位文件（02 脚本的产物）
WS="$HOME/rm_ws"; HARNESS="$HOME/s0-harness"
STAGE_OK=0; STAGE_MISS=""
for f in "$WS/src/rm_autoaim/package.xml" "$WS/src/rm_interfaces/package.xml" \
         "$HARNESS/record_scenarios.sh" "$WS/staged/migration/daedalus-patches.txt" \
         "$WS/staged/docs/RoboMaster自瞄-成果坑点环境.md"; do
  if [ -e "$f" ]; then STAGE_OK=$((STAGE_OK + 1)); else STAGE_MISS="$STAGE_MISS $(basename "$f")"; fi
done
if [ "$STAGE_OK" -eq 5 ]; then
  row 19 "Workspace staged files" PASS "5/5 就位（$WS, $HARNESS）" ""
elif [ "$STAGE_OK" -ge 3 ]; then
  row 19 "Workspace staged files" WARN "$STAGE_OK/5；缺:$STAGE_MISS" "bash setup/02-user-setup.sh（或 --skip-stage 时确认是否故意）"
else
  row 19 "Workspace staged files" FAIL "$STAGE_OK/5；缺:$STAGE_MISS" "bash setup/02-user-setup.sh"
fi

# 20 daedalus 克隆
DAE="$HOME/work/bevy_robomaster_simulator"
if git -C "$DAE" rev-parse --verify HEAD >/dev/null 2>&1; then
  row 20 "Daedalus clone" PASS "$DAE @ $(git -C "$DAE" rev-parse --short HEAD) ($(du -sh "$DAE" 2>/dev/null | cut -f1))" ""
elif [ -L "$WS/staged/daedalus" ] && git -C "$WS/staged/daedalus" rev-parse --verify HEAD >/dev/null 2>&1; then
  row 20 "Daedalus clone" PASS "$WS/staged/daedalus @ $(git -C "$WS/staged/daedalus" rev-parse --short HEAD)" ""
else
  row 20 "Daedalus clone" WARN "未克隆（$DAE）" "git clone --depth 1 https://gh-proxy.com/https://github.com/Blackjack200/bevy_robomaster_simulator.git $DAE"
fi

# 21 ~/.bashrc 的 ROS source 行
if grep -qF '/opt/ros/humble/setup.bash' "$HOME/.bashrc" 2>/dev/null; then
  row 21 "bashrc ROS source" PASS "~/.bashrc 已包含 /opt/ros/humble/setup.bash" ""
else
  row 21 "bashrc ROS source" FAIL "~/.bashrc 没有 source /opt/ros/humble/setup.bash" "sudo bash setup/01-root-setup.sh（会幂等追加）"
fi

# =============================================================================
# 汇总
# =============================================================================
echo
echo "============================================================"
printf ' 结果: PASS %d  /  FAIL %d  /  WARN %d\n' "$PASS_N" "$FAIL_N" "$WARN_N"
echo "============================================================"
if [ "$FAIL_N" -gt 0 ]; then
  echo
  echo ">>> FAIL 项修复指引（按顺序做）:"
  for line in "${FAIL_LINES[@]}"; do
    IFS='|' read -r no name detail fix <<< "$line"
    echo
    echo "  [$no] $name"
    echo "       现状: $detail"
    echo "       修复: $fix"
  done
fi
if [ "$WARN_N" -gt 0 ]; then
  echo
  echo ">>> WARN 项（不阻塞 S0，但 S1 前建议解决）:"
  for line in "${WARN_LINES[@]}"; do
    IFS='|' read -r no name detail fix <<< "$line"
    printf '  [%s] %s — %s\n       建议: %s\n' "$no" "$name" "$detail" "$fix"
  done
fi
echo
if [ "$FAIL_N" -eq 0 ]; then
  echo ">>> 全部关键项 PASS。下一步："
  echo "    source /opt/ros/humble/setup.bash && source ~/rm_ws/install/setup.bash"
  echo "    cd ~/work/bevy_robomaster_simulator && cargo build --release -j8 --no-default-features --features ros2"
  exit 0
else
  echo ">>> 还有 $FAIL_N 项 FAIL。先按上面修复指引处理，再重跑：bash setup/verify-env.sh"
  exit 1
fi
