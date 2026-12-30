#!/usr/bin/env bash
# Operator-run installation with a new or existing reviewed session. Never ARM.
set -euo pipefail
umask 077
if [[ "$#" != 2 || ( "$1" != "--review-reference" && "$1" != "--profile" ) || -z "$2" ]]; then
  echo 'Usage: bash tools/connect_upper_precision.sh --profile PATH | --review-reference "operator review of this session budget"' >&2
  exit 2
fi
g1_project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
g1_bundle="$g1_project/runs/upper_precision_service_A_timing_20261020"
g1_stage=/home/unitree/g1_move/diagnostics/upper_precision_service_A_timing_20261020
g1_board=unitree@192.168.123.164
g1_ssh="$g1_project/.tools/ssh"
g1_socket="$g1_ssh/board.sock"
test -f "$g1_bundle/config/commissioning/left_roll_gravity.candidate.json"
if [[ "$1" == "--profile" ]]; then
  g1_profile=$(realpath -- "$2")
  test -f "$g1_profile"
  g1_profile_name=$(basename -- "$g1_profile")
  PYTHONPATH="$g1_bundle/src" "$g1_project/.venv/bin/python" - "$g1_profile" <<'PY'
import json
import sys
from g1_move.upper_commissioning import load_upper_pilot
profile = load_upper_pilot(sys.argv[1]).describe()
if not profile["repeatable"]:
    raise SystemExit("软件更新复用需要现有的会话配置，不能重置一次性试验。")
print(json.dumps(dict(reused_profile=profile["profile_id"],
                      expires_at=profile["expires_at"],
                      review_or_expiry_changed=False), ensure_ascii=False))
PY
else
  g1_profile_name="left_roll_gravity_$(date +%Y%m%d_%H%M%S_%N).reviewed.json"
  g1_profile="$g1_project/runs/$g1_profile_name"
  "$g1_project/.venv/bin/python" "$g1_bundle/tools/review_upper_pilot.py" \
    --candidate "$g1_bundle/config/commissioning/left_roll_gravity.candidate.json" \
    --output "$g1_profile" --review-reference "$2"
fi
mkdir -p "$g1_ssh"
chmod 700 "$g1_ssh"
if ! ssh -S "$g1_socket" -O check "$g1_board" >/dev/null 2>&1; then
  ssh -fN -M -S "$g1_socket" -o ControlPersist=12h -o ConnectTimeout=5 \
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$g1_board"
fi
g1_ssh_command=(ssh -S "$g1_socket" -o BatchMode=yes "$g1_board")
"${g1_ssh_command[@]}" mkdir -p /home/unitree/g1_move/diagnostics
scp -q -r -o ControlPath="$g1_socket" -o BatchMode=yes "$g1_bundle" \
  "$g1_board:/home/unitree/g1_move/diagnostics/"
g1_incoming="$g1_stage/incoming_$(date +%Y%m%d_%H%M%S_%N)"
"${g1_ssh_command[@]}" mkdir -p "$g1_incoming"
scp -q -o ControlPath="$g1_socket" -o BatchMode=yes "$g1_profile" "$g1_board:$g1_incoming/"
"${g1_ssh_command[@]}" bash "$g1_stage/tools/install_upper_precision_board.sh" \
  "$g1_incoming/$g1_profile_name"
scp -q -o ControlPath="$g1_socket" -o BatchMode=yes \
  "$g1_board:/home/unitree/g1_move/run/teleop.token" "$g1_ssh/board.token"
chmod 600 "$g1_ssh/board.token"
if ! ssh -S "$g1_socket" -O forward -L 127.0.0.1:8877:127.0.0.1:8877 "$g1_board"; then
  printf '%s\n' '正在核对已有本机转发……'
fi
PYTHONPATH="$g1_project/src" "$g1_project/.venv/bin/python" - "$g1_project" "$g1_profile" <<'PY'
import json
from pathlib import Path
import sys
from g1_move.hardware_control import BoardHTTPClient
root = Path(sys.argv[1])
expected = json.loads(Path(sys.argv[2]).read_text())
state = BoardHTTPClient("http://127.0.0.1:8877", root / ".tools/ssh/board.token").request("/state")
if state.get("backend_state") != "DISARMED" or state.get("control_released") is not True:
    raise SystemExit("Unexpected control state; no ARM request was sent")
if state.get("precision_profile", {}).get("strategy_kind") != "upper":
    raise SystemExit("Installed profile was not reported by the service")
for key in ("profile_id", "expires_at"):
    if state["precision_profile"].get(key) != expected[key]:
        raise SystemExit("Installed profile mismatch: " + key)
print(json.dumps({key: state.get(key) for key in
    ("backend_state", "control_released", "feedback_fresh", "precision_profile", "precision_runtime")},
    ensure_ascii=False))
print("启动控制台：./g1-move control --hardware --port 8770")
PY
