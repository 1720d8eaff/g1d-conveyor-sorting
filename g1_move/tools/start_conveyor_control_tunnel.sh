#!/usr/bin/env bash
# Control HTTP only: never reuse the RGB-D/legacy SSH transport or issue motion.
set -euo pipefail
umask 077
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
board=$(python3 - "$project_root/config/hardware.json" <<'PY'
import json,re,sys
with open(sys.argv[1],encoding='utf-8') as stream:
    board=json.load(stream).get('board','unitree@192.168.123.164')
if not isinstance(board,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.:-]+',board):
    raise SystemExit('hardware.json 的 board 必须为有效的 SSH 用户@地址')
print(board)
PY
)
control_socket=/tmp/g1d-conveyor-control.sock
control_forward=127.0.0.1:8878:127.0.0.1:8877

# A symlink could silently put video and control back on the same connection.
if [[ -L "$control_socket" ]]; then
    printf '%s\n' '控制专用 socket 不能是软链接；未使用其他 SSH 会话。' >&2
    exit 1
fi
if ssh -S "$control_socket" -O check "$board" >/dev/null 2>&1; then
    # OpenSSH acknowledges an identical existing forward and adds a missing
    # one. A conflicting occupied port fails instead of borrowing another mux.
    if ! ssh -S "$control_socket" -o ExitOnForwardFailure=yes -O forward \
        -L "$control_forward" "$board"; then
        printf '%s\n' '专用 SSH 已连接，但 8878 转发未确认；请检查端口占用。未改用共享隧道。' >&2
        exit 1
    fi
else
    printf '%s\n' '建立控制专用 SSH 连接；需要时在终端输入机器人密码。'
    ssh -M -S "$control_socket" -o ControlPersist=3600 \
        -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=yes \
        -o ConnectTimeout=5 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
        -fN -L "$control_forward" "$board"
fi
ssh -S "$control_socket" -O check "$board" >/dev/null 2>&1
printf '%s\n' '控制专用隧道已就绪：http://127.0.0.1:8878 → 机器人 127.0.0.1:8877'
printf '%s\n' '此脚本只恢复隧道，不修改配置或服务，不接管控制或发送动作。'
