#!/usr/bin/env bash
set -eo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SERVICE="${1:-}"

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda deactivate 2>/dev/null || true
  conda deactivate 2>/dev/null || true
fi

source "$PROJECT_DIR/tools/ros_environment.sh" board

case "$SERVICE" in
  driver)
    # Run the project-pinned driver source directly while reusing the board's
    # isolated Foxy message packages. This avoids silently selecting a stale
    # rh56h1_udp_driver entry point from an unrelated workspace.
    export PYTHONPATH="$PROJECT_DIR/hand/onboard/rh56h1_udp_driver:${PYTHONPATH:-}"
    exec python3 -u \
      "$PROJECT_DIR/hand/onboard/rh56h1_udp_driver/rh56h1_udp_driver/driver_node.py"
    ;;
  mapper)
    exec python3 -u \
      "$PROJECT_DIR/hand/onboard/rh56h1_virtual_gripper_mapper_v5.py"
    ;;
  controller)
    exec python3 -u \
      "$PROJECT_DIR/hand/onboard/rh56h1_virtual_gripper_controller_v4.py"
    ;;
  *)
    echo "usage: $0 {driver|mapper|controller}" >&2
    exit 2
    ;;
esac
