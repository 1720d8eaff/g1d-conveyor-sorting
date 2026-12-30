#!/usr/bin/env python3
"""Build only restored ROS packages in a dedicated user workspace; never start nodes."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    'laptop': {
        'g1_d_description': 'laptop/ros_packages/g1_d_description',
        'g1_d_moveit_config': 'laptop/ros_packages/g1_d_moveit_config',
        'g1_d_moveit_bridge': 'laptop/bridge',
    },
    'board': {
        'g1_d_state_bridge': 'onboard/state/g1_d_state_bridge',
        'g1_d_trajectory_bridge': 'onboard/trajectory_bridge',
        'service_interfaces': 'hand/onboard/service_interfaces',
        'rh56h1_udp_driver': 'hand/onboard/rh56h1_udp_driver',
    },
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=PACKAGES)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--mesh-dir', type=Path, default=Path.home() / 'g1_ws/src/g1_d_description/meshes', help='Read-only existing mesh assets (laptop only)')
    args = parser.parse_args()
    workspace = Path.home() / '.local/share/g1d-predecessor/ros_ws'
    packages = {name: str(ROOT / source) for name, source in PACKAGES[args.role].items()}
    build = ['colcon', 'build', '--symlink-install', '--packages-select', *packages]
    if args.role == 'laptop':
        build += ['--cmake-args', f'-DG1D_EXTERNAL_MESH_DIR={args.mesh_dir.expanduser().resolve()}']
    if args.dry_run:
        print(json.dumps({'workspace': str(workspace), 'packages': packages, 'build_command': build}, indent=2))
        return 0
    if args.role == 'laptop' and not args.mesh_dir.expanduser().is_dir():
        parser.error(f'existing mesh directory not found: {args.mesh_dir}; use --mesh-dir')
    source_dir = workspace / 'src'
    source_dir.mkdir(parents=True, exist_ok=True)
    for name, source in packages.items():
        target = source_dir / name
        if target.is_symlink() and target.resolve() == Path(source):
            continue
        if target.exists() or target.is_symlink():
            parser.error(f'refusing to replace an unrelated package: {target}')
        target.symlink_to(source, target_is_directory=True)
    distro = 'humble' if args.role == 'laptop' else 'foxy'
    env = os.environ.copy()
    for key in ('AMENT_PREFIX_PATH', 'COLCON_PREFIX_PATH', 'CMAKE_PREFIX_PATH', 'ROS_PACKAGE_PATH', 'PYTHONPATH', 'LD_LIBRARY_PATH'):
        env.pop(key, None)
    # System ROS is the only underlay recorded by colcon; no old g1 workspace.
    result = subprocess.run(['bash', '-c', 'set -eo pipefail; source "$1"; shift; exec "$@"', 'predecessor-build', f'/opt/ros/{distro}/setup.bash', *build], cwd=workspace, env=env, check=False)
    return result.returncode

if __name__ == '__main__':
    raise SystemExit(main())
