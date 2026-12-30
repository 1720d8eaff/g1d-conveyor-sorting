#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Dedicated system Python/ROS process, independent of the cuRobo venv.
set +u
source /opt/ros/humble/setup.bash
set -u
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec /usr/bin/python3.10 -m g1_move.ros_gateway --root "${PROJECT_ROOT}" "$@"
