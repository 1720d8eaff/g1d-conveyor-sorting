#!/usr/bin/env bash
# Recreate the independent planner environment. Does not touch ROS/old project.
set -euo pipefail
G1_MOVE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$G1_MOVE_DIR/.tools" "$G1_MOVE_DIR/.deps"
if [ ! -x "$G1_MOVE_DIR/.tools/bin/uv" ]; then
  python3 -m pip install --target "$G1_MOVE_DIR/.tools" 'uv==0.13.1'
fi
if [ ! -d "$G1_MOVE_DIR/.deps/curobo/.git" ]; then
  git clone https://github.com/NVlabs/curobo.git "$G1_MOVE_DIR/.deps/curobo"
fi
G1_MOVE_CUROBO_REV="78fd485fa82d9b9a063fb4985e371814587e666a"
git -C "$G1_MOVE_DIR/.deps/curobo" checkout "$G1_MOVE_CUROBO_REV"
"$G1_MOVE_DIR/.tools/bin/uv" venv --python 3.11.17 "$G1_MOVE_DIR/.venv"
if [ -f "$G1_MOVE_DIR/requirements.lock" ]; then
  "$G1_MOVE_DIR/.tools/bin/uv" pip sync --python "$G1_MOVE_DIR/.venv/bin/python" "$G1_MOVE_DIR/requirements.lock"
else
  (cd "$G1_MOVE_DIR/.deps/curobo" && "$G1_MOVE_DIR/.tools/bin/uv" pip install --python "$G1_MOVE_DIR/.venv/bin/python" '.[cu12-torch]' pytest)
fi
"$G1_MOVE_DIR/.tools/bin/uv" pip install --python "$G1_MOVE_DIR/.venv/bin/python" --no-deps "$G1_MOVE_DIR/.deps/curobo"
"$G1_MOVE_DIR/.tools/bin/uv" pip install --python "$G1_MOVE_DIR/.venv/bin/python" --no-deps -e "$G1_MOVE_DIR"
echo '环境已安装；运行 ./g1-move doctor 检查。没有启动机器人服务。'
