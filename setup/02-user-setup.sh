#!/usr/bin/env bash
# =============================================================================
# 02-user-setup.sh —— RoboMaster 自瞄 / Daedalus：**不需要 root** 的部分
#
# 用法（普通用户，当前就能跑）：
#   bash setup/02-user-setup.sh                 # rustup + cargo 镜像 + 拷 D:\ds + 浅克隆 daedalus
#   bash setup/02-user-setup.sh --skip-rust     # 已装 rust 时跳过
#   bash setup/02-user-setup.sh --skip-daedalus # 不克隆 131MB 的仿真仓库
#   bash setup/02-user-setup.sh --only-pip      # 只装 Python 分析包（需先跑过 01 装 python3-pip）
#   bash setup/02-user-setup.sh --no-pip        # 完全不碰 pip
#
# 设计约定：
#   * 不用 `set -u`（ROS2 的 setup.bash 会引用未定义变量，文档坑点 4）。
#   * 幂等：cargo 已装则跳过、cargo 配置先备份再写、克隆已存在则跳过。
#   * 不 sudo、不写 /media（D 盘只读）、不改 D 盘源码。
#   * 不做编译、不打补丁（补丁属于编译阶段）。
# =============================================================================

set -e

SKIP_RUST=0
SKIP_STAGE=0
SKIP_DAEDALUS=0
ONLY_PIP=0
DO_PIP=1
PIP_OPENCV=1
START_TS=$(date +%s)

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }
for arg in "$@"; do
  case "$arg" in
    --skip-rust)      SKIP_RUST=1 ;;
    --skip-stage)     SKIP_STAGE=1 ;;
    --skip-daedalus)  SKIP_DAEDALUS=1 ;;
    --only-pip)       ONLY_PIP=1 ;;
    --no-pip)         DO_PIP=0 ;;
    --no-pip-opencv)  PIP_OPENCV=0 ;;
    -h|--help)        usage; exit 0 ;;
    *) echo "未知参数: $arg（用 --help 看用法）" >&2; exit 2 ;;
  esac
done

STEP=0
step() { STEP=$((STEP + 1)); echo; echo "────────────────────────────────────────────────────────────"; echo "[$STEP] $*"; T0=$SECONDS; }
done_step() { echo "  [DONE]   ${1:-} 用时 $((SECONDS - T0))s"; }
ok()   { echo "  [ OK ]   $*"; }
info() { echo "  [INFO]   $*"; }
warn() { echo "  [WARN]   $*"; }
die()  { echo; echo "  [FAIL]   $*" >&2; echo "           日志目录: $HOME/rm_ws/logs" >&2; exit 1; }
trap 'die "第 [$STEP] 步中断（行 $LINENO 失败命令: $BASH_COMMAND）"' ERR

if [ "$(id -u)" -eq 0 ]; then
  echo "错误：这个脚本要**普通用户**跑（不要 sudo）。退出。" >&2
  exit 1
fi
. /etc/os-release 2>/dev/null || true
if [ "${VERSION_ID:-}" != "22.04" ]; then
  warn "当前系统是 ${PRETTY_NAME:-unknown}；本脚本按 Ubuntu 22.04 写的，后续步骤可能不适用"
fi

HOME_DIR="$HOME"
WS="$HOME_DIR/rm_ws"
STAGED="$WS/staged"
LOGS="$WS/logs"
BAGS="$HOME_DIR/bags"
HARNESS="$HOME_DIR/s0-harness"
DAEDALUS_DIR="$HOME_DIR/work/bevy_robomaster_simulator"
mkdir -p "$WS/src" "$STAGED" "$LOGS" "$BAGS" "$(dirname "$DAEDALUS_DIR")"

echo "============================================================"
echo " RoboMaster / Daedalus 环境准备 · 用户级（无 root）"
echo " 工作空间: $WS"
echo " 克隆目录: $DAEDALUS_DIR"
echo "============================================================"

# =============================================================================
step "Python 分析包（pip --user：numpy / opencv-python / matplotlib / scipy）"
# =============================================================================
# 说明（两套 OpenCV 的区别，别混）：
#   * apt 的 python3-opencv（/usr/lib/python3/dist-packages/cv2）是系统包，
#     ROS2 的 cv_bridge/image_transport 是按它编译的 → ROS 侧用这个。
#   * pip 的 opencv-python 装到 ~/.local，**优先级更高、会遮住系统 cv2**。
#     做 S1 算法/离线分析用它方便；若 cv_bridge 报 OpenCV 符号冲突，用
#     `python3 -m pip uninstall --user opencv-python` 即可恢复（README 有写）。
if [ "$ONLY_PIP" -eq 1 ] || { [ "$DO_PIP" -eq 1 ] && python3 -m pip --version >/dev/null 2>&1; }; then
  if ! python3 -m pip --version >/dev/null 2>&1; then
    warn "python3-pip 还没装（01-root-setup.sh 会装）。先跑 sudo bash setup/01-root-setup.sh，再跑 bash setup/02-user-setup.sh --only-pip"
  else
    PIP_LOG="$LOGS/pip-user-$(date +%Y%m%d-%H%M%S).log"
    info "pip: $(python3 -m pip --version)"
    # 关键约束（本机实测，别改成裸 numpy/opencv-python）：
    #   ros-humble-cv-bridge 是**按 numpy 1.x + OpenCV 4.5 编译**的扩展。
    #   pip 装 numpy 2.x 后 ~/.local 会遮住系统 numpy，CvBridge 直接报
    #   "AttributeError: _ARRAY_API not found" / "KeyError 16"。
    #   opencv-python 5.x 同理有 ABI/API 风险。所以钉死 numpy<2、opencv-python<5。
    if [ "$PIP_OPENCV" -eq 1 ]; then
      PIP_PKGS=("numpy<2" "opencv-python<5" matplotlib scipy)
    else
      PIP_PKGS=("numpy<2" matplotlib scipy)
    fi
    info "安装到 ~/.local：${PIP_PKGS[*]}"
    if ! timeout 900 python3 -m pip install --user --upgrade --index-url https://pypi.tuna.tsinghua.edu.cn/simple "${PIP_PKGS[@]}" >"$PIP_LOG" 2>&1; then
      warn "清华 pypi 失败，回退官方源重试（日志: $PIP_LOG）"
      timeout 900 python3 -m pip install --user --upgrade "${PIP_PKGS[@]}" >>"$PIP_LOG" 2>&1 \
        || die "pip 安装失败，原因见 $PIP_LOG（末行：$(tail -n1 "$PIP_LOG"))"
    fi
    if ! python3 - <<'PY'
import sys
mods = ["numpy", "cv2", "matplotlib", "scipy"]
bad = []
for m in mods:
    try:
        mod = __import__(m)
        print(f"  {m}: {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        bad.append(f"{m}: {e}")
if bad:
    print("  导入失败: " + "; ".join(bad)); sys.exit(1)
PY
    then
      warn "Python 导入自检未通过（不影响装 ROS2，但 S1 前必须修；详见 $PIP_LOG）"
    fi
    done_step "pip --user 完成"
  fi
elif [ "$DO_PIP" -eq 1 ]; then
  info "系统没有 pip（python3-pip 未装），跳过 pip；先跑 01 后再来 --only-pip"
else
  info "按 --no-pip 跳过"
fi

if [ "$ONLY_PIP" -eq 1 ]; then
  echo; echo ">>> --only-pip 模式结束。下一步：bash setup/verify-env.sh"
  exit 0
fi

# =============================================================================
step "Rust 工具链（rustup：默认官方源，超时/失败自动切 USTC 镜像）"
# =============================================================================
# 默认用 --no-modify-path（避免污染 .bashrc 的 PATH 顺序），由本脚本显式写
# 一个受保护的 source 行。安装耗时取决于网络：官方 static.rust-lang.org
# 本机实测 ~0.8-1MB/s；USTC 镜像作为失败回退。
if [ "$SKIP_RUST" -eq 1 ]; then
  info "按 --skip-rust 跳过"
elif command -v cargo >/dev/null 2>&1 && cargo --version >/dev/null 2>&1; then
  ok "cargo 已可用：$(cargo --version) / $(rustc --version 2>/dev/null)"
elif [ -x "$HOME/.cargo/bin/cargo" ]; then
  # rustup 装过但当前 PATH 没有：source env 即可，不重装
  # shellcheck disable=SC1091
  [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
  ok "cargo 已存在（补 PATH）：$(cargo --version 2>/dev/null) / $(rustc --version 2>/dev/null)"
else
  RUSTUP_SH="$LOGS/rustup-init.sh"
  if ! curl -fsSL --max-time 120 --retry 3 --retry-delay 2 https://sh.rustup.rs -o "$RUSTUP_SH"; then
    die "下载 rustup 安装脚本失败（https://sh.rustup.rs）。网络问题，稍后重试"
  fi
  info "已下载 rustup-init 脚本（$(wc -c < "$RUSTUP_SH") 字节）"

  RUST_LOG="$LOGS/rustup-install-$(date +%Y%m%d-%H%M%S).log"
  install_rust_attempt() {
    local label="$1"; shift
    local t0=$SECONDS
    info "尝试[$label] rustup-init（profile=minimal, toolchain=stable, --no-modify-path）..."
    if timeout 1500 env "$@" sh "$RUSTUP_SH" -y --no-modify-path --profile minimal --default-toolchain stable >"$RUST_LOG" 2>&1; then
      ok "rustup 安装成功[ $label ]，用时 $((SECONDS - t0))s"
      return 0
    fi
    warn "rustup 安装失败[ $label ]，用时 $((SECONDS - t0))s"
    return 1
  }
  if install_rust_attempt "官方源" RUSTUP_HOME="$HOME/.rustup" CARGO_HOME="$HOME/.cargo"; then
    :
  elif install_rust_attempt "USTC 镜像" \
        RUSTUP_DIST_SERVER="https://mirrors.ustc.edu.cn/rust-static" \
        RUSTUP_UPDATE_ROOT="https://mirrors.ustc.edu.cn/rust-static/rustup" \
        RUSTUP_HOME="$HOME/.rustup" CARGO_HOME="$HOME/.cargo"; then
    :
  else
    REASON=$(grep -iE 'error|failed|timed out|could not|curl:' "$RUST_LOG" | tail -n 3 | tr '\n' ' ' || true)
    die "rustup 两次都失败。精确原因（来自 $RUST_LOG）：${REASON:-见日志}"
  fi

  # 确保 ~/.cargo/env 存在并从现在起对当前 shell 生效
  if [ ! -f "$HOME/.cargo/env" ]; then
    mkdir -p "$HOME/.cargo"
    cat > "$HOME/.cargo/env" <<'EOF'
# 由 setup/02-user-setup.sh 生成：把 cargo 加入 PATH
case ":${PATH}:" in
  *":${HOME}/.cargo/bin:"*) ;;
  *) export PATH="${HOME}/.cargo/bin:${PATH}" ;;
esac
EOF
    ok "已生成 ~/.cargo/env"
  fi
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
  ok "cargo: $(cargo --version 2>/dev/null || echo 缺失) / $(rustc --version 2>/dev/null || echo 缺失)"
  done_step "Rust 工具链"
fi

# =============================================================================
step "cargo 国内镜像 + git 镜像（~/.cargo/config.toml 与 ~/.gitconfig）"
# =============================================================================
# 说明：cargo 的 GitHub 重定向真正生效的机制是
#   [net] git-fetch-with-cli = true  → cargo 调用系统 git
#   + git 的 url.<base>.insteadOf     → 系统 git 自动改写到 gh-proxy
# 所以两处都写：~/.cargo/config.toml 里带 [url] 段（部分 cargo 版本读取），
# ~/.gitconfig 里写全局 insteadOf（保证生效）。要撤销见 README。
CARGO_CFG="$HOME/.cargo/config.toml"
mkdir -p "$HOME/.cargo"
CARGO_CFG_CONTENT='# 由 setup/02-user-setup.sh 生成（重跑会覆盖，但内容一致时不动）
[source.crates-io]
replace-with = "ustc"

[source.ustc]
registry = "sparse+https://mirrors.ustc.edu.cn/crates.io-index/"

[net]
git-fetch-with-cli = true
retry = 10

# 走 gh-proxy 重写 GitHub URL（配合上面的 git-fetch-with-cli）
[url "https://gh-proxy.com/https://github.com/"]
insteadOf = "https://github.com/"
'
if [ -f "$CARGO_CFG" ] && cmp -s <(printf '%s' "$CARGO_CFG_CONTENT") "$CARGO_CFG"; then
  info "~/.cargo/config.toml 已是目标内容，跳过（无备份、无改动）"
else
  if [ -f "$CARGO_CFG" ]; then
    BAK="$CARGO_CFG.bak.$(date +%Y%m%d-%H%M%S)"
    cp -a "$CARGO_CFG" "$BAK"
    warn "已有 ~/.cargo/config.toml，备份为 $BAK"
  fi
  printf '%s' "$CARGO_CFG_CONTENT" > "$CARGO_CFG"
  ok "已写 $CARGO_CFG"
fi

# 系统 git 全局 insteadOf（cargo 走 git-fetch-with-cli 时真正生效的地方）
GIT_PROXY_PREFIX='https://gh-proxy.com/https://github.com/'
if git config --global --get-all url."$GIT_PROXY_PREFIX".insteadOf 2>/dev/null | grep -qx 'https://github.com/'; then
  info "git 全局 insteadOf 已存在，跳过"
else
  git config --global --add url."$GIT_PROXY_PREFIX".insteadOf "https://github.com/"
  ok "已添加 git 全局 insteadOf: https://github.com/ -> $GIT_PROXY_PREFIX"
fi
info "当前 git 全局 insteadOf: $(git config --global --get-all url."$GIT_PROXY_PREFIX".insteadOf | tr '\n' ' ')"
done_step "镜像配置"

# =============================================================================
step "从 D:\\ds 拷最小文件集到工作位（D 盘只读，不修改）"
# =============================================================================
if [ "$SKIP_STAGE" -eq 1 ]; then
  info "按 --skip-stage 跳过"
else
  DS_ROOT=""
  # 优先按已知 UUID 找，其次扫描所有 ntfs 挂载点下的 ds/rm_autoaim
  for m in $(findmnt -rno TARGET -t ntfs3,ntfs,fuseblk 2>/dev/null); do
    if [ -d "$m/ds/rm_autoaim" ]; then DS_ROOT="$m/ds"; break; fi
  done
  if [ -z "$DS_ROOT" ] && [ -d "/media/$USER/DAB4BAC6B4BAA483/ds/rm_autoaim" ]; then
    DS_ROOT="/media/$USER/DAB4BAC6B4BAA483/ds"
  fi
  if [ -z "$DS_ROOT" ]; then
    die "找不到 D 盘上的 ds 目录。先在「文件」里点开 D 盘挂载（或 sudo mount /dev/nvme0n1p4 /mnt/d），再重跑本脚本（可 --skip-stage 跳过）"
  fi
  info "D 盘工程目录: $DS_ROOT"
  [ -r "$DS_ROOT/rm_autoaim/package.xml" ] || die "D 盘 ds 目录不可读（只读挂载正常应可读）。检查: ls $DS_ROOT"

  # rsync 不用 -a：NTFS 的 777 权限带过来很难看，用 -rlt + 显式 chmod
  RSYNC="rsync -rlt --chmod=D755,F644 --info=stats1"
  info "→ rm_autoaim   ⇒ $WS/src/rm_autoaim   （ROS2 功能包，colcon 用）"
  $RSYNC "$DS_ROOT/rm_autoaim/" "$WS/src/rm_autoaim/"
  info "→ s0-harness   ⇒ $HARNESS            （S0 采集/验收脚本，harness 默认部署位）"
  $RSYNC "$DS_ROOT/s0-harness/" "$HARNESS/"
  chmod +x "$HARNESS"/*.sh 2>/dev/null || true
  info "→ recon        ⇒ $STAGED/recon        （接口契约/装甲板尺寸/调研，只读参考）"
  $RSYNC "$DS_ROOT/recon/" "$STAGED/recon/"
  info "→ migration    ⇒ $STAGED/migration    （3 个补丁的 diff + 迁移清单）"
  $RSYNC "$DS_ROOT/migration/" "$STAGED/migration/"
  mkdir -p "$STAGED/docs"
  for doc in "RoboMaster自瞄-成果坑点环境.md" "S0-验收报告.md" "交接文档-新会话.md" "环境自检报告.md"; do
    if [ -r "$DS_ROOT/$doc" ]; then
      cp -f "$DS_ROOT/$doc" "$STAGED/docs/"
      info "→ docs/$doc"
    fi
  done
  ok "最小文件集已就位（合计 $(du -shc "$WS/src/rm_autoaim" "$HARNESS" "$STAGED/recon" 2>/dev/null | tail -n1 | cut -f1)）"
  info "校验: $(ls "$WS/src/rm_autoaim/package.xml" "$HARNESS/record_scenarios.sh" "$STAGED/migration/daedalus-patches.txt" 2>/dev/null | wc -l)/3 个关键文件存在"
fi

# =============================================================================
step "浅克隆 Daedalus 仿真仓库（gh-proxy，--depth 1）并抽出 rm_interfaces"
# =============================================================================
if [ "$SKIP_DAEDALUS" -eq 1 ]; then
  info "按 --skip-daedalus 跳过（之后可手动：git clone --depth 1 https://gh-proxy.com/https://github.com/Blackjack200/bevy_robomaster_simulator.git $DAEDALUS_DIR）"
elif git -C "$DAEDALUS_DIR" rev-parse --verify HEAD >/dev/null 2>&1; then
  ok "已存在克隆: $DAEDALUS_DIR（HEAD $(git -C "$DAEDALUS_DIR" rev-parse --short HEAD)）"
else
  if [ -e "$DAEDALUS_DIR" ]; then
    BROKEN="$DAEDALUS_DIR.broken.$(date +%Y%m%d-%H%M%S)"
    warn "$DAEDALUS_DIR 存在但不是有效 git 仓库，移到 $BROKEN"
    mv "$DAEDALUS_DIR" "$BROKEN"
  fi
  info "克隆中（131MB / 约 65s @ gh-proxy）: $DAEDALUS_DIR"
  CLONE_T0=$SECONDS
  GIT_TERMINAL_PROMPT=0 timeout 1800 git clone --depth 1 --branch master \
    https://gh-proxy.com/https://github.com/Blackjack200/bevy_robomaster_simulator.git \
    "$DAEDALUS_DIR" || die "克隆失败。手动重试：git clone --depth 1 https://gh-proxy.com/https://github.com/Blackjack200/bevy_robomaster_simulator.git $DAEDALUS_DIR"
  CLONE_SEC=$((SECONDS - CLONE_T0))
  ok "克隆完成：$(du -sh "$DAEDALUS_DIR" | cut -f1)，用时 ${CLONE_SEC}s，HEAD $(git -C "$DAEDALUS_DIR" rev-parse --short HEAD)（补丁锚点应为 4368125）"

  # 便捷软链：文档里写 `cd ~/daedalus`，harness 里 DAEDALUS_DIR 指 ~/work/...
  if [ ! -e "$HOME/daedalus" ] && [ ! -L "$HOME/daedalus" ]; then
    ln -s "$DAEDALUS_DIR" "$HOME/daedalus"
    ok "已建软链 ~/daedalus -> $DAEDALUS_DIR"
  fi
  # 任务要求的位置：staged/daedalus
  if [ ! -e "$STAGED/daedalus" ] && [ ! -L "$STAGED/daedalus" ]; then
    ln -s "$DAEDALUS_DIR" "$STAGED/daedalus"
    ok "已建软链 $STAGED/daedalus -> $DAEDALUS_DIR"
  fi
fi

# rm_interfaces 是 r2r 生成 ROS2 绑定的前提（文档坑点 5），从克隆里抽到 colcon 工作空间
if [ -f "$DAEDALUS_DIR/rm_interfaces/package.xml" ]; then
  info "→ rm_interfaces ⇒ $WS/src/rm_interfaces"
  rsync -rlt --chmod=D755,F644 "$DAEDALUS_DIR/rm_interfaces/" "$WS/src/rm_interfaces/"
  ok "rm_interfaces msg/srv 数量: $(find "$WS/src/rm_interfaces/msg" -name '*.msg' 2>/dev/null | wc -l) msg + $(find "$WS/src/rm_interfaces/srv" -name '*.srv' 2>/dev/null | wc -l) srv"
else
  warn "克隆里没有 rm_interfaces/package.xml，跳过（--skip-daedalus 时会这样）"
fi

# =============================================================================
step "收尾：目录与检查"
# =============================================================================
# 给 ~/.bashrc 加受保护的 cargo env 行（幂等）
RC="$HOME/.bashrc"
touch "$RC"
if ! grep -qxF 'if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi' "$RC" 2>/dev/null; then
  printf '%s\n' 'if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi' >> "$RC"
  ok "已向 ~/.bashrc 追加 cargo env（受保护，缺失不报错）"
else
  info "~/.bashrc 已有 cargo env 行"
fi

echo
echo "== 工作位一览 =="
for d in "$WS/src" "$STAGED" "$HARNESS" "$BAGS" "$DAEDALUS_DIR"; do
  printf '  %-48s %s\n' "$d" "$(du -sh "$d" 2>/dev/null | cut -f1)"
done
echo
echo "== 关键文件 =="
for f in "$WS/src/rm_autoaim/package.xml" "$WS/src/rm_interfaces/package.xml" \
         "$HARNESS/record_scenarios.sh" "$STAGED/migration/daedalus-patches.txt" \
         "$CARGO_CFG" "$HOME/.cargo/env"; do
  if [ -e "$f" ]; then printf '  [ OK ] %s\n' "$f"; else printf '  [MISS] %s\n' "$f"; fi
done
echo
ELAPSED=$(( $(date +%s) - START_TS ))
echo "============================================================"
echo " 02-user-setup 结束，总用时 ${ELAPSED}s"
echo " 已经做完（无需 root，现在就是真的）："
echo "   - cargo/rustc（若之前没有）: $(cargo --version 2>/dev/null || echo 未装)"
echo "   - ~/.cargo/config.toml（USTC sparse + retry=10 + gh-proxy）"
echo "   - D:\\ds 最小文件集 → $WS 与 $HARNESS"
echo "   - daedalus 浅克隆（若执行）→ $DAEDALUS_DIR"
echo "============================================================"
echo
echo ">>> 下一步（只需要你手输这一条，会要 sudo 密码）："
echo "    sudo bash setup/01-root-setup.sh"
echo "    然后按 01 结尾提示重启，再 bash setup/verify-env.sh"
