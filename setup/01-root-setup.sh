#!/usr/bin/env bash
# =============================================================================
# 01-root-setup.sh —— RoboMaster 自瞄 / Daedalus：需要 root 的部分
#
# 用法（必须在真实终端里，sudo 会提示输入密码）：
#   sudo bash setup/01-root-setup.sh
#   sudo bash setup/01-root-setup.sh --no-driver          # 只装工具链/ROS，不碰驱动
#   sudo bash setup/01-root-setup.sh --skip-ros          # 只装工具链/驱动，不装 ROS2
#   sudo bash setup/01-root-setup.sh --driver-mode=open  # 强制 open 内核模块分支
#   sudo bash setup/01-root-setup.sh --driver-mode=proprietary
#   sudo bash setup/01-root-setup.sh --driver-mode=auto  # 默认：先诊断再决定
#
# 设计约定（每一条都对应真实的坑）：
#   * 绝不用 `set -u`：`source /opt/ros/humble/setup.bash` 会引用未定义变量，
#     在 `set -u` 下会直接把整个脚本干掉（文档坑点 4）。
#   * 每步打印检查点 [n/N]；任何一步失败立即停止，打印失败行与完整日志路径。
#   * 所有 apt 安装前先用 `dpkg -s` 判断，已装则跳过；重复运行安全（幂等）。
#   * 绝不自动重启，也绝不运行 `ubuntu-drivers autoinstall`。
#     （autoinstall 只装推荐分支的**闭源**包；本机实测闭源 580 在 10de:2d19 上
#       RmInitAdapter 失败，内核日志明确要求 open 内核模块。）
#   * 不写 /media 下的任何文件（D 盘是只读挂载的工程来源）。
# =============================================================================

set -e

# ---------- 默认值 ----------
SKIP_DRIVER=0
SKIP_ROS=0
DRIVER_MODE="auto"          # auto | open | proprietary
TOTAL_STEPS=9
STEP=0
REBOOT_REQUIRED=0
START_TS=$(date +%s)

# ---------- 参数 ----------
usage() {
  sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
}
for arg in "$@"; do
  case "$arg" in
    --no-driver)            SKIP_DRIVER=1 ;;
    --skip-ros)             SKIP_ROS=1 ;;
    --driver-mode=*)        DRIVER_MODE="${arg#*=}" ;;
    -h|--help)              usage; exit 0 ;;
    *) echo "未知参数: $arg（用 --help 看用法）" >&2; exit 2 ;;
  esac
done
case "$DRIVER_MODE" in
  auto|open|proprietary) ;;
  *) echo "--driver-mode 只能是 auto|open|proprietary（收到: $DRIVER_MODE）" >&2; exit 2 ;;
esac

# ---------- 必须在 root 下运行 ----------
if [ "$(id -u)" -ne 0 ]; then
  echo "错误：这个脚本需要 root。请用：sudo bash $0" >&2
  exit 1
fi

# ---------- 目标用户（写 ~/.bashrc、跑 rosdep update 用） ----------
TARGET_USER="${SUDO_USER:-}"
if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
  TARGET_USER="$(logname 2>/dev/null || true)"
fi
if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
  TARGET_USER="$(getent passwd 1000 | cut -d: -f1 || true)"
fi
if [ -z "$TARGET_USER" ] || ! id -u "$TARGET_USER" >/dev/null 2>&1; then
  echo "错误：无法确定要配置的普通用户名。请显式指定：" >&2
  echo "  sudo TARGET_USER=你的用户名 bash $0" >&2
  exit 1
fi
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"

# ---------- 日志（同时打到终端和文件） ----------
LOG="${LOG:-/var/log/rm-env-01-root-setup-$(date +%Y%m%d-%H%M%S).log}"
exec > >(tee -a "$LOG") 2>&1

# ---------- 输出函数 ----------
step() { STEP=$((STEP + 1)); echo; echo "────────────────────────────────────────────────────────────"; echo "[$STEP/$TOTAL_STEPS] $*"; }
ok()   { echo "  [ OK ]   $*"; }
info() { echo "  [INFO]   $*"; }
warn() { echo "  [WARN]   $*"; }
die()  { echo; echo "  [FAIL]   $*" >&2; echo "           完整日志: $LOG" >&2; exit 1; }
trap 'die "第 [$STEP/$TOTAL_STEPS] 步中断（行 $LINENO 失败命令: $BASH_COMMAND）"' ERR

# 非交互 apt：避免 needrestart / 变更日志弹窗卡住
export DEBIAN_FRONTEND=noninteractive
export NEEDRESTART_MODE=a
export APT_LISTCHANGES_FRONTEND=none

pkg_installed() { dpkg -s "$1" >/dev/null 2>&1; }
pkg_available() { apt-cache show "$1" >/dev/null 2>&1; }
apt_safe_update() { apt-get -o DPkg::Lock::Timeout=300 update; }

# 只装缺的包；已装的打印跳过（避免重装/降级）
apt_install_missing() {
  local p
  local -a missing=()
  for p in "$@"; do
    if pkg_installed "$p"; then
      info "已安装，跳过: $p"
    else
      missing+=("$p")
    fi
  done
  if [ "${#missing[@]}" -eq 0 ]; then
    ok "本组软件包全部已安装"
    return 0
  fi
  info "待安装 (${#missing[@]} 个): ${missing[*]}"
  apt-get -o DPkg::Lock::Timeout=300 install -y "${missing[@]}"
}

echo "============================================================"
echo " RoboMaster / Daedalus 环境安装 · root 部分"
echo " 目标用户: $TARGET_USER ($TARGET_HOME)"
echo " 日志文件: $LOG"
echo " 驱动模式: $DRIVER_MODE   (跳过驱动: $SKIP_DRIVER, 跳过 ROS: $SKIP_ROS)"
echo "============================================================"

# =============================================================================
step "预检：系统版本 / 架构 / 磁盘 / 网络 / apt 状态"
# =============================================================================
if [ -r /etc/os-release ]; then
  . /etc/os-release
  info "系统: ${PRETTY_NAME:-unknown}  内核: $(uname -r)  架构: $(uname -m)"
  if [ "${ID:-}" != "ubuntu" ] || [ "${VERSION_ID:-}" != "22.04" ]; then
    warn "ROS2 Humble 官方只支持 Ubuntu 22.04；当前是 ${ID:-?} ${VERSION_ID:-?}，后续 ROS 步骤可能失败"
  else
    ok "Ubuntu 22.04 ✓"
  fi
else
  warn "读不到 /etc/os-release，跳过系统版本判断"
fi
if [ "$(uname -m)" != "x86_64" ]; then
  die "当前架构 $(uname -m) 不是 x86_64；ROS2 Humble 的 apt 源是按 amd64 配的"
fi
FREE_G=$(df -Pk / | awk 'NR==2 {printf "%d", $4/1024/1024}')
info "根分区可用空间: ${FREE_G}G"
if [ "$FREE_G" -lt 15 ]; then
  die "根分区只剩 ${FREE_G}G，装 ROS2 desktop 至少需要 15G。先清理（sudo apt clean / 删旧内核）再跑"
fi
if ! curl -fsSI --max-time 15 https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu/dists/jammy/Release >/dev/null; then
  die "连不上清华 ROS2 镜像。检查网络后重试：curl -I https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu/dists/jammy/Release"
fi
ok "清华 ROS2 镜像可达 ✓"

if pgrep -x apt >/dev/null 2>&1 || pgrep -x apt-get >/dev/null 2>&1 || pgrep -x dpkg >/dev/null 2>&1; then
  warn "检测到其它 apt/dpkg 进程在跑（图形更新器常见）。会自动等待锁（最长 300s）；如卡住请先等它结束"
fi

# =============================================================================
step "apt 基础工具：git/curl/编译链/GPU 检测/OpenCV/clang/pip/xdotool"
# =============================================================================
# 说明：
#  * clang + libclang-dev 是 bindgen（r2r 生成 ROS2 绑定）的硬依赖
#  * mesa-utils/vulkan-tools/mesa-vulkan-drivers 用来验证硬件 Vulkan 是否生效
#  * cmake 在部分“精简安装”的 22.04 上缺失，必须显式装
#  * xdotool 是 s0-harness 注入按键（Tab/F5/IJKL）用的
#  * python3-pip 装系统 pip；Python 分析包（numpy/opencv-python…）由 02/用户级 pip --user 装
#  * python3-opencv（apt）和 pip opencv-python 都会提供 cv2，二者并存时 pip 的优先；
#    如果之后 cv_bridge 报 OpenCV 符号错误，卸掉 pip 版即可（README 有写）
BASE_PKGS=(
  git curl wget ca-certificates gnupg2 lsb-release
  build-essential cmake pkg-config
  mesa-utils mesa-vulkan-drivers vulkan-tools libvulkan1
  clang libclang-dev llvm-dev
  libopencv-dev python3-opencv
  python3-pip python3-dev
  software-properties-common ubuntu-drivers-common
  xdotool tmux rsync
)
# universe 是 rosdep/依赖包的来源；22.04 默认开启，但精简镜像可能没有
if ! grep -qE '^[[:space:]]*deb[[:space:]].*[[:space:]]universe([[:space:]]|$)' /etc/apt/sources.list 2>/dev/null; then
  info "启用 universe 仓库 ..."
  if ! command -v add-apt-repository >/dev/null 2>&1; then
    apt-get -o DPkg::Lock::Timeout=300 install -y software-properties-common
  fi
  add-apt-repository -y universe
  apt_safe_update
else
  info "universe 仓库已启用"
fi
apt_safe_update
apt_install_missing "${BASE_PKGS[@]}"
ok "基础工具链就绪"

# =============================================================================
step "ROS2 Humble apt 源（清华 TUNA）"
# =============================================================================
# 说明：
#  * 清华帮助页（https://mirrors.tuna.tsinghua.edu.cn/help/ros2/）用 signed-by=
#    /usr/share/keyrings/ros-archive-keyring.gpg，key 来自 raw.githubusercontent.com。
#    本机实测 raw.githubusercontent.com 超时不可达，所以这里从 TUNA 的 rosdistro
#    镜像取 key；同时因为 ROS 官方签名 key 已过期（EXPKEYSIG F42ED6FBAB17C654，
#    2025-06-01 到期），sources 行用 trusted=yes —— 这也是旧机上验证过的可用解。
#  * 幂等：如果 ros2.list 已经是 TUNA 源就不动；旧文件先备份。
ROS_LIST=/etc/apt/sources.list.d/ros2.list
ROS_KEYRING=/usr/share/keyrings/ros-archive-keyring.gpg
if [ -f "$ROS_LIST" ] && grep -q 'mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu' "$ROS_LIST" 2>/dev/null; then
  ok "ros2.list 已是清华源，跳过"
else
  if [ -f "$ROS_LIST" ]; then
    BACKUP="${ROS_LIST}.bak.$(date +%Y%m%d-%H%M%S)"
    mv "$ROS_LIST" "$BACKUP"
    warn "已把旧 ros2.list 备份为 $BACKUP"
  fi
  echo 'deb [arch=amd64 trusted=yes] https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu jammy main' > "$ROS_LIST"
  ok "已写入 $ROS_LIST"
fi
if [ ! -s "$ROS_KEYRING" ]; then
  if curl -fsSL --max-time 30 https://mirrors.tuna.tsinghua.edu.cn/rosdistro/ros.key 2>/dev/null \
       | gpg --dearmor -o "$ROS_KEYRING" 2>/dev/null; then
    ok "ROS GPG key 已安装（备用；当前源用 trusted=yes）"
  else
    warn "ROS GPG key 下载失败；不影响安装（源里用了 trusted=yes）"
  fi
fi
apt_safe_update
if ! apt-cache policy ros-humble-desktop 2>/dev/null | grep -q 'ros-humble-desktop'; then
  die "清华 ROS2 源里找不到 ros-humble-desktop。手动检查：apt-cache policy ros-humble-desktop"
fi
ok "清华 ROS2 源可用 ✓"

# =============================================================================
step "ROS2 Humble 软件包（desktop + rosbag2 + tf2_tools + rviz/rqt + foxglove）"
# =============================================================================
if [ "$SKIP_ROS" -eq 1 ]; then
  info "按 --skip-ros 跳过"
else
  # 必需：desktop 已含 rviz2/rqt，但仍显式列一遍；dpkg -s 会跳过已装项
  ROS_REQUIRED=(
    ros-humble-desktop
    ros-humble-ros2bag
    ros-humble-rosbag2-storage-default-plugins
    ros-humble-tf2-tools
    ros-humble-rviz2
    ros-humble-rqt
    ros-humble-rqt-common-plugins
    ros-humble-foxglove-bridge
  )
  apt_install_missing "${ROS_REQUIRED[@]}"

  # 可选：mcap 存储插件（能装就装，装不上不影响 S0 默认 sqlite3 录制）
  if apt_install_missing ros-humble-rosbag2-storage-mcap; then
    ok "rosbag2 mcap 存储插件可用"
  else
    warn "ros-humble-rosbag2-storage-mcap 安装失败/不存在；不影响默认 sqlite3 录制"
  fi
  ok "ROS2 软件包安装完成"
fi

# =============================================================================
step "colcon / rosdep（注意 rosdep init 已存在会报错，这里做了容错）"
# =============================================================================
if [ "$SKIP_ROS" -eq 1 ]; then
  info "按 --skip-ros 跳过"
else
  # python3-rosdep2 是 22.04 上 rosdep 的正确包名（Humble 文档同款）
  apt_install_missing python3-colcon-common-extensions python3-rosdep2 python3-vcstool

  # rosdep init 会把源写到 /etc/ros/；已存在时 rosdep 会报 "already exists"，
  # 那是成功状态而不是失败，所以先探测文件再决定是否调用。
  ROSDEP_LIST=/etc/ros/rosdep/sources.list.d/20-default.list
  if [ -e "$ROSDEP_LIST" ]; then
    ok "rosdep 已初始化（$ROSDEP_LIST 存在），跳过 rosdep init"
  else
    info "rosdep init ..."
    rosdep init || die "rosdep init 失败。常见原因：/etc/ros 权限/已存在半成品。手动执行 sudo rosdep init 看原文"
    ok "rosdep init 完成"
  fi

  # 本机实测：rosdep 默认源全部指向 raw.githubusercontent.com（本机 12s 超时
  # 不可达）；rosdep init 生成的 fuerte gbpdistro 行还会二次拉 GitHub 导致超时。
  # 处理：把 20-default.list 里的 URL 换成清华镜像，并去掉 fuerte 行。
  if grep -q 'raw.githubusercontent.com' "$ROSDEP_LIST" 2>/dev/null; then
    BAK="${ROSDEP_LIST}.bak.$(date +%Y%m%d-%H%M%S)"
    cp -a "$ROSDEP_LIST" "$BAK"
    cat > "$ROSDEP_LIST" <<'ROSDEP_EOF'
# os-specific listings first
yaml https://mirrors.tuna.tsinghua.edu.cn/rosdistro/rosdep/osx-homebrew.yaml osx

# generic
yaml https://mirrors.tuna.tsinghua.edu.cn/rosdistro/rosdep/base.yaml
yaml https://mirrors.tuna.tsinghua.edu.cn/rosdistro/rosdep/python.yaml
yaml https://mirrors.tuna.tsinghua.edu.cn/rosdistro/rosdep/ruby.yaml

# 注意：不要恢复 gbpdistro .../releases/fuerte.yaml 这一行 ——
# 它会再去 GitHub 拉数据，本机实测超时，且 Humble 用不到它。
ROSDEP_EOF
    ok "rosdep 源已换成清华镜像（旧文件备份: $BAK）"
  else
    info "rosdep 源已是镜像/非 GitHub，跳过改写"
  fi

  # rosdep update 必须用**普通用户**跑：缓存落在 ~/.ros/rosdep，root 跑了普通用户用不上。
  # 再加 ROSDISTRO_INDEX_URL 指向清华的 index-v4.yaml：rosdep update 除了 sources
  # 列表，还会去查 rosdistro index（默认也是 raw.githubusercontent.com，必超时）。
  info "以用户 $TARGET_USER 执行 rosdep update（清华 rosdistro，约 30-120s）..."
  if sudo -u "$TARGET_USER" -H \
       env ROSDISTRO_INDEX_URL="https://mirrors.tuna.tsinghua.edu.cn/rosdistro/index-v4.yaml" \
       rosdep update --rosdistro humble; then
    ok "rosdep 数据缓存已更新（~/.ros/rosdep/sources.cache）"
  else
    warn "rosdep update 失败（非致命：只影响 rosdep install；apt/源码编译不依赖它）"
    warn "手动重试：sudo -u $TARGET_USER -H ROSDISTRO_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/rosdistro/index-v4.yaml rosdep update --rosdistro humble"
  fi
fi

# =============================================================================
step "NVIDIA 驱动：只读诊断 → 按需换 open 内核模块（不跑 ubuntu-drivers autoinstall）"
# =============================================================================
# 本机实测（2026-10，Ubuntu 22.04.5，内核 6.8.0-138，GPU 10de:2d19）：
#   已装闭源 nvidia-driver-580 + linux-modules-nvidia-580，模块已加载，
#   但 nvidia-smi 报 "No devices were found"，内核日志：
#     NVRM: The NVIDIA GPU 0000:02:00.0 (PCI ID: 10de:2d19)
#     NVRM: installed in this system requires use of the NVIDIA open kernel modules.
#     NVRM: GPU 0000:02:00.0: RmInitAdapter failed! (0x22:0x56:897)
#   → 新卡（Blackwell/RTX 50 系）必须用 -open 内核模块；prime-select 切换无效。
# 所以策略是：
#   1) nvidia-smi 能跑 → 什么都不做
#   2) 日志命中「requires ... open kernel modules」→ 装 <ubuntu-drivers 推荐分支>-open
#   3) 老卡（Pascal 及更早，GTX 10 系及以前）→ 用闭源推荐分支
#   4) 其它情况 → 用推荐分支的 open（Turing 及以后都支持），失败再回退闭源
# 永不自动重启；装完提示重启后验证。
nvidia_works() {
  # 坑：`nvidia-smi -L` 在没有设备时**退出码仍是 0**（只打印 "No devices were found"），
  # 所以不能只看退出码，必须匹配输出里的 "GPU " 行。
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q '^GPU '
}
open_modules_required() {
  journalctl -k -b --no-pager 2>/dev/null | grep -qi 'requires use of the NVIDIA open kernel modules'
}
print_gpu_diag() {
  info "prime-select: $(prime-select query 2>/dev/null || echo '不可用')"
  if [ -r /proc/driver/nvidia/version ]; then
    info "已加载 NVRM: $(head -n1 /proc/driver/nvidia/version 2>/dev/null)"
  else
    info "已加载 NVRM: 读不到 /proc/driver/nvidia/version（模块可能没加载）"
  fi
  info "/dev/dri 设备: $(ls /dev/dri 2>/dev/null | tr '\n' ' ')"
  local runtime
  runtime=$(cat /sys/bus/pci/devices/0000:02:00.0/power/runtime_status 2>/dev/null || echo '未知')
  info "NVIDIA PCI 电源状态(0000:02:00.0): $runtime"
  if open_modules_required; then
    warn "内核日志确认：这张 GPU 需要 NVIDIA open 内核模块（闭源模块会 RmInitAdapter 失败）"
  fi
}

if [ "$SKIP_DRIVER" -eq 1 ]; then
  info "按 --no-driver 跳过驱动步骤"
elif nvidia_works; then
  ok "nvidia-smi 正常：$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n1)"
else
  info "nvidia-smi 不可用，开始只读诊断 ..."
  print_gpu_diag

  # 找 ubuntu-drivers 推荐分支；输出是英文（recommended 关键词），不随 locale 变
  REC_PKG=$(ubuntu-drivers devices 2>/dev/null | awk '/recommended/ {for (i=1;i<=NF;i++) if ($i ~ /^nvidia-driver-[0-9]/) {print $i; exit}}' || true)
  if [ -z "$REC_PKG" ]; then
    REC_PKG=$(ubuntu-drivers devices 2>/dev/null | awk '{for (i=1;i<=NF;i++) if ($i ~ /^nvidia-driver-[0-9]/) {print $i; exit}}' || true)
  fi
  if [ -z "$REC_PKG" ]; then
    # ubuntu-drivers 也失灵时，退回已装包的分支
    REC_PKG=$(dpkg-query -W -f='${Package}\n' 'nvidia-driver-*' 2>/dev/null | grep -E '^nvidia-driver-[0-9]+$' | head -n1)
  fi
  if [ -z "$REC_PKG" ]; then
    die "ubuntu-drivers 找不到推荐驱动。手动确认：ubuntu-drivers devices"
  fi
  BRANCH=$(printf '%s' "$REC_PKG" | sed -E 's/^nvidia-driver-([0-9]+).*/\1/')
  PROP_PKG="nvidia-driver-${BRANCH}"
  OPEN_PKG="nvidia-driver-${BRANCH}-open"
  info "ubuntu-drivers 推荐分支: $REC_PKG（branch=$BRANCH）"

  # 预 Turing 判断（GTX 10 系及更早没有 open 模块支持）
  GPU_DESC=$(lspci -nn 2>/dev/null | grep -iE 'VGA compatible|3D controller' | grep -i nvidia || true)
  PRE_TURING=0
  if echo "$GPU_DESC" | grep -qiE 'GTX[[:space:]]*(4|5|6|7|8|9)[0-9]{2}|GTX[[:space:]]*10[0-9]{2}|GT[[:space:]]*10[0-9]{2}|MX[0-9]{3}|Quadro[[:space:]]*(K|M|P)[0-9]{3}|Tesla[[:space:]]*(K|M|P)[0-9]{2}'; then
    PRE_TURING=1
  fi

  MODE="$DRIVER_MODE"
  if [ "$MODE" = "auto" ]; then
    if open_modules_required; then
      MODE="open";  info "决策: open（内核日志要求）"
    elif [ "$PRE_TURING" -eq 1 ]; then
      MODE="proprietary"; info "决策: proprietary（检测到 Pascal 及更早的卡，open 模块不支持）"
    elif pkg_available "$OPEN_PKG"; then
      MODE="open";  info "决策: open（Turing 及以后推荐 open 模块；$OPEN_PKG 可用）"
    else
      MODE="proprietary"; info "决策: proprietary（$OPEN_PKG 不可用）"
    fi
  fi

  if [ "$MODE" = "proprietary" ]; then
    TARGET_PKG="$PROP_PKG"
    pkg_available "$TARGET_PKG" || die "$TARGET_PKG 在 apt 源里不可用。先 sudo apt update，再 ubuntu-drivers devices 确认"
  else
    TARGET_PKG="$OPEN_PKG"
    if ! pkg_available "$TARGET_PKG"; then
      warn "$TARGET_PKG 不可用，回退闭源 $PROP_PKG"
      MODE="proprietary"; TARGET_PKG="$PROP_PKG"
      pkg_available "$TARGET_PKG" || die "闭源 $PROP_PKG 也不可用；apt 源需要 restricted 组件"
    fi
  fi

  info "将安装: $TARGET_PKG（apt 会自动移除冲突的旧驱动分支）"
  info "模拟将移除的包："
  apt-get -s install "$TARGET_PKG" 2>/dev/null | awk '/^Remv/ {print "         " $2}' | head -n 30 || true
  info "真实安装开始（需要下载 ~300MB，3-10 分钟）..."
  apt-get -o DPkg::Lock::Timeout=300 install -y "$TARGET_PKG"
  info "已安装驱动包："
  dpkg-query -W -f='         ${Package} ${Version}\n' 'nvidia-driver-*' 'nvidia-utils-*' 2>/dev/null | head -n 10 || true

  if nvidia_works; then
    ok "nvidia-smi 已正常：$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n1)"
  else
    REBOOT_REQUIRED=1
    warn "驱动已装但当前会话仍加载旧内核模块，nvidia-smi 仍会失败 —— **必须重启**。"
    warn "重启后若仍失败：① sudo prime-select nvidia && 重启；② 看 journalctl -k -b | grep -i nvrm"
  fi
  if command -v mokutil >/dev/null 2>&1 && mokutil --sb-state 2>/dev/null | grep -qi enabled; then
    warn "Secure Boot 处于开启状态：NVIDIA DKMS 模块未签名会加载失败，需要注册 MOK（安装过程会弹一次密码框）"
  fi
fi

# =============================================================================
step "写 ~/.bashrc（source ROS2 / rm_ws / rosdep 索引；幂等）"
# =============================================================================
RC="$TARGET_HOME/.bashrc"
[ -f "$RC" ] || touch "$RC"
append_once() {
  # 用 grep -F 精确匹配整行，重复运行不会重复追加
  if grep -qxF -- "$1" "$RC" 2>/dev/null; then
    info "已存在，跳过: $1"
  else
    printf '%s\n' "$1" >> "$RC"
    ok "追加: $1"
  fi
}
append_once 'if [ -f /opt/ros/humble/setup.bash ]; then source /opt/ros/humble/setup.bash; fi'
append_once 'export ROSDISTRO_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/rosdistro/index-v4.yaml'
append_once 'if [ -f "$HOME/rm_ws/install/setup.bash" ]; then source "$HOME/rm_ws/install/setup.bash"; fi'
append_once 'if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi'
chown "$TARGET_USER":"$TARGET_USER" "$RC"
ok "$RC 已更新（属主 $TARGET_USER）"

# =============================================================================
step "安装后自检（临时 source，不改系统状态）"
# =============================================================================
if [ "$SKIP_ROS" -eq 0 ] && [ -f /opt/ros/humble/setup.bash ]; then
  PKG_COUNT=$( ( source /opt/ros/humble/setup.bash >/dev/null 2>&1 && ros2 pkg list 2>/dev/null | wc -l ) || echo "0" )
  PKG_COUNT=$(printf '%s\n' "$PKG_COUNT" | tail -n1 | tr -dc '0-9')
  [ -n "$PKG_COUNT" ] || PKG_COUNT=0
  info "ros2 pkg list 可见包数: $PKG_COUNT"
  if [ "${PKG_COUNT:-0}" -gt 100 ]; then
    ok "ros2 CLI 可用 ✓"
  else
    warn "ros2 包数异常（$PKG_COUNT），检查 source /opt/ros/humble/setup.bash 是否报错"
  fi
  for c in colcon rosdep; do
    if command -v "$c" >/dev/null 2>&1; then ok "$c: $(command -v "$c")"; else warn "命令缺失: $c"; fi
  done
else
  warn "跳过 ROS 自检（--skip-ros 或 /opt/ros/humble/setup.bash 不存在）"
fi
for c in clang cmake git; do
  if command -v "$c" >/dev/null 2>&1; then info "$c: $("$c" --version 2>/dev/null | head -n1)"; else warn "命令缺失: $c"; fi
done
if command -v vulkaninfo >/dev/null 2>&1; then
  info "Vulkan 设备: $(vulkaninfo --summary 2>/dev/null | awk -F'= ' '/deviceName/ {print $2; exit}' || echo '读取失败')"
else
  warn "vulkaninfo 缺失（vulkan-tools 没装上？）"
fi

# =============================================================================
step "完成情况汇总"
# =============================================================================
ELAPSED=$(( $(date +%s) - START_TS ))
echo
echo "============================================================"
echo " 01-root-setup 结束，用时 ${ELAPSED}s"
echo " 日志: $LOG"
echo " - 基础工具链 / OpenCV / clang / pip: 已按 dpkg -s 检查并补齐"
echo " - ROS2 Humble + rosbag2 + tf2_tools + rviz/rqt + foxglove: 见上面各步输出"
echo " - rosdep: init（已存在则跳过）+ 以 $TARGET_USER 身份 update"
echo " - ~/.bashrc: 已写入 source 行（幂等）"
if [ "$REBOOT_REQUIRED" -eq 1 ]; then
  echo " - NVIDIA: 需要重启后才生效（当前会话仍用旧内核模块）"
elif [ "$SKIP_DRIVER" -eq 1 ]; then
  echo " - NVIDIA: 已按 --no-driver 跳过（未做任何变更）"
else
  echo " - NVIDIA: nvidia-smi 正常，无需重启"
fi
echo "============================================================"
if [ "$REBOOT_REQUIRED" -eq 1 ]; then
  echo
  echo ">>> 下一步（只有一条）：sudo reboot"
  echo "    重启后跑：bash setup/verify-env.sh   （看 NVIDIA 行是否 PASS）"
else
  echo
  echo ">>> 下一步（只有一条）：bash setup/verify-env.sh"
fi
echo
echo " 提示：ROS2 环境要新开终端才自动生效（或 source /opt/ros/humble/setup.bash）。"
echo " 提示：Python 分析包（numpy/opencv-python/matplotlib/scipy）由 02-user-setup.sh --only-pip 装。"
