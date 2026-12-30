#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PROJECT_DIR/tools/ros_environment.sh" board
if pgrep -af '[t]rajectory_backend' >/dev/null; then
  echo "trajectory_backend 已在运行" >&2
  exit 1
fi
exec /usr/bin/python3 -m g1_d_trajectory_bridge.trajectory_backend
