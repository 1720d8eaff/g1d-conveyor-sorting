#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PROJECT_DIR/tools/ros_environment.sh" board
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
exec ros2 run g1_d_trajectory_bridge trajectory_frontend
