#!/usr/bin/env bash
# 建立 CPU 仿真环境：Linux x86_64，Python 3.10。
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
"${PYTHON:-python3.10}" -m venv "$root/.venv-offline"
"$root/.venv-offline/bin/python" -m pip install --only-binary=:all: \
  -r "$root/requirements/base.txt" -r "$root/requirements/simulation.txt" \
  -r "$root/requirements/analysis.txt" -r "$root/requirements/perception-base.txt"
echo '环境已准备好。启动仿真：bash start-simulation.sh --sorting'
