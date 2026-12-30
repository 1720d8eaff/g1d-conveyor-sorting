#!/usr/bin/env bash
# Operator-run isolated diagnostics. No service installation, ARM, or DDS.
set -euo pipefail
umask 077
g1_project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
g1_fixture="$g1_project/runs/upper_gravity_b771861c_terminal.json"
g1_choice=both
while (( $# )); do
  case "$1" in
    --schedule)
      g1_choice=${2:?--schedule requires both, fixed_delay, or periodic}
      shift 2
      ;;
    --fixture)
      g1_fixture=${2:?--fixture requires a saved full terminal JSON}
      shift 2
      ;;
    -h|--help)
      printf '%s\n' 'Usage: bash tools/check_upper_loop_timing.sh [--schedule both|fixed_delay|periodic] [--fixture PATH]'
      exit 0
      ;;
    -*)
      printf 'Unknown option: %s\n' "$1" >&2
      exit 2
      ;;
    *)
      # Preserve the original optional positional fixture argument.
      g1_fixture=$1
      shift
      ;;
  esac
done
case "$g1_choice" in
  both) g1_schedules=(fixed_delay periodic) ;;
  fixed_delay|periodic) g1_schedules=("$g1_choice") ;;
  *) printf 'Unknown schedule: %s\n' "$g1_choice" >&2; exit 2 ;;
esac
g1_runtime="$g1_project/runs/upper_precision_service_bounded_hold_20261020/config/gravity_runtime.board.json"
g1_name="upper_loop_timing_$(date +%Y%m%d_%H%M%S_%N)"
g1_bundle="$g1_project/runs/$g1_name"
g1_stage="/home/unitree/g1_move/diagnostics/$g1_name"
g1_board=unitree@192.168.123.164
g1_socket="$g1_project/.tools/ssh/board.sock"

"$g1_project/.venv/bin/python" "$g1_project/tools/prepare_upper_loop_timing_bundle.py" \
  --output "$g1_bundle" --fixture "$g1_fixture" --runtime-config "$g1_runtime"
mkdir -p "$g1_project/.tools/ssh"
chmod 700 "$g1_project/.tools/ssh"
if ! ssh -S "$g1_socket" -O check "$g1_board" >/dev/null 2>&1; then
  ssh -fN -M -S "$g1_socket" -o ControlPersist=12h -o ConnectTimeout=5 \
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$g1_board"
fi
g1_ssh_command=(ssh -S "$g1_socket" -o BatchMode=yes "$g1_board")
"${g1_ssh_command[@]}" mkdir -p /home/unitree/g1_move/diagnostics
scp -q -r -o ControlPath="$g1_socket" -o BatchMode=yes \
  "$g1_bundle" "$g1_board:/home/unitree/g1_move/diagnostics/"

printf '%s\n' '仅运行隔离计算诊断，每种调度约半分钟；不需要 ARM 或被动记录终端。'
g1_status=0
for g1_schedule in "${g1_schedules[@]}"; do
  printf '检查调度方式：%s\n' "$g1_schedule"
  if ! "${g1_ssh_command[@]}" /usr/bin/python3 \
    "$g1_stage/tools/benchmark_upper_control_loop.py" \
    --fixture "$g1_stage/fixture.json" \
    --runtime-config "$g1_stage/config/gravity_runtime.board.json" \
    --schedule "$g1_schedule" --duration 25 \
    --output "$g1_stage/$g1_schedule.json"; then
    g1_status=1
    printf '%s\n' '该调度检查未通过，保留结果；不自动重试。'
  fi
done
mkdir -p "$g1_bundle/results"
scp -q -o ControlPath="$g1_socket" -o BatchMode=yes \
  "$g1_board:$g1_stage/*.json" "$g1_bundle/results/"
printf '完整结果已取回：%s/results\n' "$g1_bundle"
"$g1_project/.venv/bin/python" - "$g1_bundle/results" "${g1_schedules[@]}" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
for name in sys.argv[2:]:
    path = folder / (name + ".json")
    if not path.is_file():
        print(json.dumps({"schedule": name, "error": "未生成结果文件"}, ensure_ascii=False))
        continue
    result = json.loads(path.read_text())
    terminal = result.get("terminal") or {}
    experiment = terminal.get("precision_experiment") or {}
    steps = (experiment.get("step_timing") or {}).get("samples") or []
    print(json.dumps(dict(schedule=name, passed=result.get("passed"),
        reason=result.get("reason"), begin_to_ready_s=result.get("begin_to_ready_s"),
        monitor_active_interval=result.get("monitor_active_interval"),
        last_step_timing=steps[-1] if steps else None,
        errors=result.get("errors"), threads_alive=result.get("threads_alive")),
        ensure_ascii=False))
PY
exit "$g1_status"
