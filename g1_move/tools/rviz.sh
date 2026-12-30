#!/usr/bin/env bash
set -euo pipefail
G1_MOVE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# System Python is required by ROS Humble; never activate the planning environment.
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=92
export ROS_LOCALHOST_ONLY=1
export PYTHONPATH="${G1_MOVE_ROOT}/src:${PYTHONPATH:-}"
exec /usr/bin/python3 -m g1_move.rviz_preview --root "$G1_MOVE_ROOT" "$@"
