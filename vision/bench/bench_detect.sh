#!/usr/bin/env bash
# 包装：把仓库根加入 PYTHONPATH，再跑 bench_detect.py
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  . /opt/ros/humble/setup.bash
fi
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
exec python3 "$ROOT/vision/bench/bench_detect.py" "$@"
