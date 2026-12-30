#!/usr/bin/env bash
# Independent board deployment; never sends ARM or motion commands.
set -euo pipefail
umask 077
PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SSH_DIR="$PROJECT_DIR/.tools/ssh"
BOARD=unitree@192.168.123.164
SOCKET="$SSH_DIR/board.sock"
mkdir -p "$SSH_DIR"
chmod 700 "$SSH_DIR"
if ! ssh -S "$SOCKET" -O check "$BOARD" >/dev/null 2>&1; then
    ssh -fN -M -S "$SOCKET" -o ControlPersist=12h -o ConnectTimeout=5 \
        -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$BOARD"
fi
SSH=(ssh -S "$SOCKET" -o BatchMode=yes "$BOARD")
# Check an existing service before changing any deployed source. A holding or
# unresponsive service is never killed, overwritten, or forcibly restarted.
"${SSH[@]}" /usr/bin/python3 - prepare < "$PROJECT_DIR/tools/board_teleop_service.py"
"${SSH[@]}" mkdir -p /home/unitree/g1_move/src/g1_move /home/unitree/g1_move/tools /home/unitree/g1_move/config
scp -q -o ControlPath="$SOCKET" -o BatchMode=yes \
    "$PROJECT_DIR/src/g1_move/__init__.py" "$PROJECT_DIR/src/g1_move/control.py" \
    "$PROJECT_DIR/src/g1_move/teleop_board.py" "$PROJECT_DIR/src/g1_move/teleop_diagnostics.py" \
    "$PROJECT_DIR/src/g1_move/command_writer.py" \
    "$PROJECT_DIR/src/g1_move/joints.py" "$PROJECT_DIR/src/g1_move/execution.py" \
    "$PROJECT_DIR/src/g1_move/board_trajectory.py" \
    "$BOARD:/home/unitree/g1_move/src/g1_move/"
scp -q -o ControlPath="$SOCKET" -o BatchMode=yes \
    "$PROJECT_DIR/tools/board_teleop_service.py" "$BOARD:/home/unitree/g1_move/tools/"
if [[ -f "$PROJECT_DIR/.deps/diagnostics/record_shoulder_trace.py" ]]; then
    scp -q -o ControlPath="$SOCKET" -o BatchMode=yes \
        "$PROJECT_DIR/.deps/diagnostics/record_shoulder_trace.py" "$BOARD:/home/unitree/g1_move/tools/"
fi
scp -q -o ControlPath="$SOCKET" -o BatchMode=yes \
    "$PROJECT_DIR/config/teleop.json" "$BOARD:/home/unitree/g1_move/config/"
"${SSH[@]}" /usr/bin/python3 /home/unitree/g1_move/tools/board_teleop_service.py start
scp -q -o ControlPath="$SOCKET" -o BatchMode=yes \
    "$BOARD:/home/unitree/g1_move/run/teleop.token" "$SSH_DIR/board.token"
chmod 600 "$SSH_DIR/board.token"
if ! ssh -S "$SOCKET" -O forward -L 127.0.0.1:8877:127.0.0.1:8877 "$BOARD"; then
    # Reusing this master's existing forward is fine. The authenticated GET
    # below rejects an occupied port serving a different endpoint.
    printf '%s\n' '正在核对已有本机转发……'
fi
PYTHONPATH="$PROJECT_DIR/src" "$PROJECT_DIR/.venv/bin/python" - "$PROJECT_DIR" <<'PY'
import json, pathlib, sys
from g1_move.hardware_control import BoardHTTPClient
root = pathlib.Path(sys.argv[1])
s = BoardHTTPClient('http://127.0.0.1:8877', root / '.tools/ssh/board.token').request('/state')
if s.get('backend_state') != 'DISARMED' or s.get('control_released') is not True or not s.get('feedback_fresh'):
    raise SystemExit('反馈或控制状态未就绪，请检查板端日志；未自动接管')
print('真机反馈已连接，当前未接管。启动控制台：./g1-move control --hardware')
PY
