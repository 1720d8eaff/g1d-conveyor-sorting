#!/usr/bin/env bash
# Separate simulation entry; does not connect to or command the real robot.
set -euo pipefail
sorting_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "用法：bash $0 [端口，默认 8776]"
  echo '独立黄绿分拣仿真。可切换投放颜色；视觉确认后批准抓取，抬升后搬运到区域上方直接张手。'
  echo '保留原 8775 抓取入口，本脚本不连接真机。'
  exit 0
fi
if (( $# > 1 )); then echo '仅接受一个端口参数' >&2; exit 2; fi
sorting_port=${1:-8776}
sorting_python=${G1_MOVE_MUJOCO_PYTHON:-"$sorting_root/../Documents/MuJoCo/.venv/bin/python"}
if [[ ! -x "$sorting_python" ]]; then
  echo '请用 G1_MOVE_MUJOCO_PYTHON 指定已安装 MuJoCo 的 Python。' >&2; exit 1
fi
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYTHONPATH="$sorting_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec "$sorting_python" -m g1_move.conveyor_web --root "$sorting_root" --port "$sorting_port" \
  --sorting --config "$sorting_root/config/conveyor_sorting_preset.json"
