#!/usr/bin/env python3
"""Select one saved run, then delegate confirmation and execution to v0.3.14."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path, help='Explicit saved plan directory; never auto-select latest')
    parser.add_argument('--dry-run', action='store_true', help='Print invocation without ROS or robot access')
    args, original_args = parser.parse_known_args()
    run_dir = args.run.expanduser().resolve()
    if not run_dir.is_dir():
        parser.error(f'run directory does not exist: {run_dir}')
    command = ['/usr/bin/python3', '-u', str(ROOT / 'laptop/pipeline/execute_full_taught_to_anygrasp_continuous.py'), '--execute-saved', '--grasp-cycle', *original_args]
    env = os.environ.copy()
    env['G1D_RUN_DIR'] = str(run_dir)
    env['G1D_GEOMETRY_PROFILE'] = str(run_dir / 'geometry.json' if (run_dir / 'geometry.json').is_file() else ROOT / 'config/active_geometry.json')
    if args.dry_run:
        print(json.dumps({'command': command, 'env': {key: env[key] for key in ('G1D_RUN_DIR', 'G1D_GEOMETRY_PROFILE')}}, indent=2))
        return 0
    # Sourcing only selects the restored ROS packages. The original program owns
    # the confirmation phrase and never receives an automatic ARM from here.
    os.execvpe('bash', ['bash', '-c', 'set -eo pipefail; source "$1" laptop; shift; exec "$@"', 'predecessor-execute', str(ROOT / 'tools/ros_environment.sh'), *command], env)

if __name__ == '__main__':
    raise SystemExit(main())
