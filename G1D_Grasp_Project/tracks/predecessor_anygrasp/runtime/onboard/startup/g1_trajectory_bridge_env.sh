#!/usr/bin/env bash
G1D_ENV_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$G1D_ENV_PROJECT/tools/ros_environment.sh" board
