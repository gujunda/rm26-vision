#!/usr/bin/env bash
# 批量 ingest：bag -> 帧(PNG) -> labels.json（Robot 视角 /tf 真值自动标注）
#
# 用法：
#   bash vision/tools/ingest_bags.sh 3 ~/bags/D3_20261021_120928 ~/bags/D6_20261021_121136
#   bash vision/tools/ingest_bags.sh 3 ~/bags/D*          # 支持 shell 通配
#
# 说明：
#   * stride 是「每 N 帧取 1」。近距（3-6 m）用 5，远距（10 m）用 3，遮挡用 2。
#   * 大装甲板必须显式声明 tf 帧，否则会按 135x125 小尺寸反投影，距离/角度都对不上：
#       蓝方英雄 HERO = armor_14..armor_17（230x127 mm）
#   * 只有 Robot（第一人称）机位能直接用 --camera-source tf 出真值：
#       src/ros2/plugin.rs 把 camera_link 朝向写死 Quat::IDENTITY，即「朝向恒等于云台」，
#       所以 Free / 第三人称录下来的 bag 用 tf 会全错（见 brief/05-录制配方.md）。
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

STRIDE="${1:-3}"; shift || true
if [ "$#" -eq 0 ]; then
  echo "用法: bash vision/tools/ingest_bags.sh <stride> <bag 目录...>" >&2
  exit 1
fi
LARGE="armor_14,armor_15,armor_16,armor_17"

for bag in "$@"; do
  [ -d "$bag" ] || { echo "!! 跳过不存在的目录: $bag" >&2; continue; }
  name="$(basename "$bag")"
  out="$PWD/vision/data/frames/$name"
  echo "=== [$name] 导出帧 stride=$STRIDE ==="
  bash vision/data/export_frames.sh --bag "$bag" --stride "$STRIDE" --out "$out"
  echo "=== [$name] 自动标注（tf / 大装甲 $LARGE）==="
  bash vision/data/autolabel_tf.sh --frames "$out" --camera-source tf \
      --large-frames "$LARGE" --draw 2
  python3 - "$out/labels.json" <<'PY'
import json, sys, collections
m = json.load(open(sys.argv[1]))
n = sum(1 for f in m['frames'] for _ in f.get('labels', []))
ok = sum(1 for f in m['frames'] for l in f.get('labels', []) if not l.get('ignore'))
cnt = collections.Counter(l.get('ignore_reason') for f in m['frames'] for l in f.get('labels', []) if l.get('ignore'))
d = [l['dist_m'] for f in m['frames'] for l in f.get('labels', []) if not l.get('ignore')]
print(f'  帧={len(m["frames"])} 标签={n} 可用={ok} 距离中位={sorted(d)[len(d)//2]:.2f}m' if d else f'  帧={len(m["frames"])} 标签={n} 可用={ok}')
print('  忽略原因:', dict(cnt))
PY
done
echo "全部完成。造数据集："
echo "  python3 vision/train/prepare_dataset.py --cls-mode robot --min-size 12 --holdout-bags <留出的 bag> --exclude-bags A_static,A_d1,E_oblique,ROTCHK_third"