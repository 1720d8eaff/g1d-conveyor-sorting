#!/usr/bin/env bash
# Foreground MuJoCo web launcher. No robot connection or automatic approval.
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "用法：$0 [端口，默认 8775]"
  echo '新启动使用 AnyGrasp、15 cm/s、最左端投放且横向 y 随机、轻度深度扰动；第一步动画 5×。视觉发现和网络候选通过后才开放第二步批准。'
  echo '仿真入口 /simulation；选择页 /entry。本脚本不接入真机两步执行器，/hardware 只提供观察与导航。'
  echo '真机双入口：MUJOCO_GL=egl PYTHONPATH=src ../Documents/MuJoCo/.venv/bin/python tools/run_conveyor_hardware_preview.py --port 8775 --baseline runs/hardware_baseline_20261026/yesterday'
  echo '此脚本不加载真机执行器。昨天基线＋真机两步入口请运行 tools/run_conveyor_hardware_preview.py --baseline runs/hardware_baseline_20261026/yesterday。'
  echo '前台运行，Ctrl+C 停止；重复启动保留已有网页及其当前参数。'
  exit 0
fi
if (( $# > 1 )); then
  echo '只接受一个可选端口参数；使用 --help 查看说明。' >&2
  exit 2
fi
port=${1:-8775}
python=${G1_MOVE_MUJOCO_PYTHON:-"$project_root/../Documents/MuJoCo/.venv/bin/python"}
if [[ ! -x "$python" ]]; then
  echo "找不到 MuJoCo Python：$python；可用 G1_MOVE_MUJOCO_PYTHON 指定。" >&2
  exit 1
fi
# Read-only probe: reuse only this simulation, never reset or stop another service.
probe=0
"$python" - "$port" <<'PY' || probe=$?
import json
import socket
import sys
import urllib.request

try:
    port = int(sys.argv[1])
    if not 1 <= port <= 65535:
        raise ValueError
except ValueError:
    sys.exit('端口必须是 1～65535 的整数。')
url = f'http://127.0.0.1:{port}/'
with socket.socket() as sock:
    sock.settimeout(2)
    if sock.connect_ex(('127.0.0.1', port)) != 0:
        sys.exit(3)
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url + 'api/state', timeout=3) as response:
        state = json.load(response)
    if not (isinstance(state, dict) and state.get('hardware_enabled') is False
            and 'hand_interface' in state and 'hand_physics' in state
            and 'motion_speed_scale' in state.get('config', {})):
        raise ValueError('无法识别为当前传送带仿真')
except Exception as exc:
    sys.exit(f'端口 {port} 已被占用：{exc}。请指定其他端口。')
print(f'网页已在运行，保留当前回合和参数：{url}simulation')
print(f'仿真 / 真机入口：{url}entry')
PY
if (( probe == 0 )); then
  exit 0
elif (( probe != 3 )); then
  exit "$probe"
fi
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
echo '正在加载 G1-D＋RH56H1：AnyGrasp，15 cm/s，最左端投放且横向 y 随机，轻度深度扰动，第一步动画 5×。'
echo '网页就绪后点击“开始”；网络候选准备时冻结仿真，通过筛选后批准一次第二步。Ctrl+C 停止服务。'
exec "$python" -m g1_move.conveyor_web --root "$project_root" --port "$port" \
  --config "$project_root/config/conveyor_web_preset.json"
