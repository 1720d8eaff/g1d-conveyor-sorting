#!/usr/bin/env bash
# User enters the normal SSH password in this terminal, never into a file.
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
board=unitree@192.168.123.164
socket=/tmp/g1d-vision-session/socket
mkdir -p -- /tmp/g1d-vision-session
chmod 700 /tmp/g1d-vision-session
if ! ssh -S "$socket" -O check "$board" >/dev/null 2>&1; then
  echo '建立仅用于相机的 SSH 连接；需要时在终端输入板端密码。'
  ssh -M -S "$socket" -o ControlPersist=3600 -o ConnectTimeout=5 \
    -o StrictHostKeyChecking=yes -fN "$board"
fi
unit=g1-move-vision-only
if ! systemctl --user is-active --quiet "${unit}.service"; then
  session="$project_root/runs/vision_only_$(date +%Y%m%d_%H%M%S)"
  mkdir -p -- "$session/snapshots"
  systemd-run --user --collect --unit="$unit" \
    --description='G1 Move camera and Open3D only' \
    --property="WorkingDirectory=$project_root" \
    --property=Restart=on-failure --property=RestartSec=3 \
    --setenv=OMP_NUM_THREADS=2 --setenv=OPENBLAS_NUM_THREADS=2 --setenv=CUDA_VISIBLE_DEVICES= --setenv=PYTHONNOUSERSITE=1 \
    "$project_root/.venv-perception/bin/python" "$project_root/tools/run_vision_only.py" \
    --session "$session" --ssh-socket "$socket" --board "$board" --port 8773
fi
echo '实时定位页面：http://127.0.0.1:8773/live'
echo '没有真实相机时请用仿真入口：http://127.0.0.1:8775/simulation（启动：bash tools/start_conveyor_sim.sh）'
echo '单拍分析页面：http://127.0.0.1:8773/'
echo '实时页面：开始观察 → 核对编号和位置 → 记录 30 秒 → 查看重复性。没有机械臂或灵巧手控制。'
echo 'SSH 会话过期时重新运行此脚本即可登录；不用重拍旧数据。'
