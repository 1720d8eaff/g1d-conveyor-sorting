#!/bin/bash
# Run explicitly by the operator on the board. No ARM or trial request.
set -eu
g1_bundle="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
g1_root=/home/unitree/g1_move
if [ "$#" -ne 1 ]; then
  echo "Usage: bash install_upper_precision_board.sh /absolute/reviewed-profile.json" >&2
  exit 2
fi
g1_profile="$1"
test -f "$g1_profile"
g1_saved="$g1_root/config/commissioning/$(basename -- "$g1_profile")"
if [ "$g1_saved" != "$g1_profile" ] && [ -e "$g1_saved" ]; then
  if ! cmp -s -- "$g1_profile" "$g1_saved"; then
    echo "Existing reviewed profile differs; refusing to overwrite: $g1_saved" >&2
    exit 2
  fi
fi

# Validate the saved, operator-reviewed configuration before stopping a service.
PYTHONPATH="$g1_bundle/src" python3 - "$g1_profile" "$g1_bundle/config/gravity_runtime.board.json" <<'PY'
import sys
from pathlib import Path
from g1_move.teleop_board import load_precision_components
policy, strategy, runtime = load_precision_components(sys.argv[1], sys.argv[2])
if policy is None or getattr(policy, "strategy_kind", None) != "upper":
    raise SystemExit("An explicitly reviewed upper-gravity profile is required")
for name, path in runtime.config.items():
    if path is not None and not Path(path).exists():
        raise SystemExit("Required existing dynamics path is missing: " + path)
print("Reviewed profile:", policy.describe()["profile_id"])
PY

# The existing helper checks DISARMED/released before gracefully stopping.
python3 "$g1_root/tools/board_teleop_service.py" prepare
g1_backup="$g1_root/run/code_backup_upper_$(date +%Y%m%d_%H%M%S_%N)"
mkdir -p "$g1_backup/tools" "$g1_backup/config"
cp -a "$g1_root/src/g1_move" "$g1_backup/"
cp -a "$g1_root/tools/board_teleop_service.py" "$g1_backup/tools/"
if [ -f "$g1_root/config/gravity_runtime.board.json" ]; then
  cp -a "$g1_root/config/gravity_runtime.board.json" "$g1_backup/config/"
fi
cp "$g1_bundle"/src/g1_move/*.py "$g1_root/src/g1_move/"
cp "$g1_bundle/tools/board_teleop_service.py" "$g1_root/tools/"
mkdir -p "$g1_root/config/commissioning"
cp "$g1_bundle/config/gravity_runtime.board.json" "$g1_root/config/"
if [ "$g1_saved" != "$g1_profile" ] && [ ! -e "$g1_saved" ]; then
  cp -n "$g1_profile" "$g1_saved"
  cmp -s -- "$g1_profile" "$g1_saved"
fi
printf 'Backup: %s\n' "$g1_backup"
python3 "$g1_root/tools/board_teleop_service.py" start \
  --precision-pilot-config "$g1_saved" \
  --gravity-runtime-config "$g1_root/config/gravity_runtime.board.json"
