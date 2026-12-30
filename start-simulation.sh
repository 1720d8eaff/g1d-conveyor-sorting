#!/usr/bin/env bash
# Loopback-only simulator using the packaged CPU environment and geometry backend.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mode=grasp
port=
while (( $# )); do
  case "$1" in
    --sorting) mode=sorting; shift ;;
    --port)
      if (( $# < 2 )); then
        printf '%s\n' '请在 --port 后提供端口。' >&2
        exit 2
      fi
      port=$2; shift 2 ;;
    -h|--help)
      printf '%s\n' '用法：bash start-simulation.sh [--sorting] [--port 端口]' \
        '抓取仿真默认 8774，黄绿分拣仿真默认 8776。'
      exit 0 ;;
    *) printf '未知选项：%s\n' "$1" >&2; exit 2 ;;
  esac
done
if [[ -z "$port" ]]; then
  if [[ "$mode" == sorting ]]; then port=8776; else port=8774; fi
fi
python="$root/.venv-offline/bin/python"
if [[ ! -x "$python" ]]; then
  printf '%s\n' '请先在仓库目录运行 bash setup.sh。' >&2
  exit 1
fi
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
unset PYTHONHOME
export PYTHONPATH="$root/g1_move/src"
exec "$python" - "$root/g1_move" "$port" "$mode" <<'PY'
import json
import sys
from pathlib import Path

from g1_move.conveyor_web import serve

root = Path(sys.argv[1])
try:
    port = int(sys.argv[2])
    if not 0 <= port <= 65535:
        raise ValueError
except ValueError:
    sys.exit("端口必须为 0～65535 的整数，0 表示由系统分配。")

sorting = sys.argv[3] == "sorting"
preset_name = "conveyor_sorting_preset.json" if sorting else "conveyor_web_preset.json"
config = json.loads((root / "config" / preset_name).read_text(encoding="utf-8"))
config["grasp_backend"] = "geometric"
serve(root, port=port, config=config, sorting=sorting)
PY
