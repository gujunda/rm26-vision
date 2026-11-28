#!/usr/bin/env bash
# ============================================================
# 按距离/姿态档录一段「Robot 视角 + GT 可校验」的 bag，并当场验收
#
# 用法: record_aimed.sh <名字> <秒数> <距离m> [HERO偏航角] [目标 hero|infantry] [蓝方步兵位置]
#   record_aimed.sh D3 20 3            # 3 m 正视 HERO
#   record_aimed.sh OBL60 20 3 60      # 3 m 处 HERO 转 60°（大角度斜视）
#   record_aimed.sh NEAR 20 0          # 不动出生位（1.4/2.2 m 近距）
#
# 链路：出生位姿参数化(scene.rs:env_spawn) → 焦点+F5(云台 PID 通路) → 闭环瞄准(/tf)
#       → 录制 → export_frames → autolabel(--large-frames) → pnp_check 验收
# ============================================================
set -e
NAME="$1"; SECS="${2:-20}"; DIST="${3:-3}"; HERO_YAW="${4:-0}"
TARGET="${5:-hero}"; SLAPPER_POS="${6:--6,1,-6}"
REPO=/home/gjd/robomaster
LOG=/home/gjd/work/daedalus_${NAME}.log

# --- 出生位姿：HERO 摆到 +x 方向 DIST 米 ---
if [ "$DIST" = "0" ]; then
  export DAEDALUS_HERO_POS="2,1,1"
else
  export DAEDALUS_HERO_POS="${DIST},1,0"
fi
export DAEDALUS_HERO_YAW="$HERO_YAW"
export DAEDALUS_SLAPPER_POS="$SLAPPER_POS"
export DAEDALUS_PLAYER_POS="0,1,0"
export DAEDALUS_PLAYER_YAW="0"

pkill -x daedalus 2>/dev/null || true; sleep 2
rm -f "$LOG"
nohup bash "$REPO/setup/run-daedalus.sh" > "$LOG" 2>&1 &
for i in $(seq 1 60); do
  grep -q "ROS2 integration enabled" "$LOG" 2>/dev/null && break
  sleep 2
done
grep -q "ROS2 integration enabled" "$LOG" || { echo "!! 仿真没起来"; tail -5 "$LOG"; exit 1; }
sleep 12

# --- 焦点：方向键注入需要 X 焦点；F5 必须关（开着方向键不控云台，且姿态会漂）---
WIN=$(xdotool search --name daedalus 2>/dev/null | head -1)
[ -n "$WIN" ] && { xdotool windowfocus --sync "$WIN" 2>/dev/null || true; }
if grep -q "Auto-aim subscription is now ENABLED" "$LOG"; then
  echo "!! F5 是开着的（不该开），先关掉再录"; xdotool key F5; sleep 1
fi
echo "焦点窗口: ${WIN:-未知}  F5: $(grep -c 'Auto-aim subscription is now ENABLED' "$LOG" || echo 0) 次 ENABLED"

source /opt/ros/humble/setup.bash
source "$REPO/ros_ws/install/setup.bash"
cd "$REPO"
python3 vision/tools/aim_gimbal.py --target "$TARGET" \
        --record "$NAME" --record-seconds "$SECS"

BAG=$(ls -d /home/gjd/bags/${NAME}_* | tail -1)
echo "=== 验收 $BAG ==="
python3 vision/data/export_frames.py --bag "$BAG" --stride 4 2>&1 | tail -2
N=$(basename "$BAG")
python3 vision/data/autolabel_tf.py --frames "vision/data/frames/$N" --camera-source tf \
        --large-frames armor_14,armor_15,armor_16,armor_17 --draw 2 2>&1 | tail -3
python3 vision/tools/pnp_check.py --bags "$N" 2>&1 | tail -8