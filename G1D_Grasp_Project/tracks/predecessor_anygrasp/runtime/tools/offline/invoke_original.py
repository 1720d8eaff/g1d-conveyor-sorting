#!/usr/bin/python3
"""Invoke recovered original plan-only/scene main with offline ROS remaps."""
import argparse
import importlib
import json
import sys
from pathlib import Path
from common import (RUNTIME, NAMESPACE, execution_disabled, import_preserving_offline_environment,
                    install_offline_init, require_offline_environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['scene', 'plan'])
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--check-import-only', action='store_true',
        help='verify actual RMW binding without rclpy.init or creating nodes')
    args = parser.parse_args()
    require_offline_environment()
    # rclpy loads its RMW library during import. Bind FastDDS before a legacy
    # module temporarily overwrites RMW_IMPLEMENTATION, then restore its ENV.
    import rclpy
    middleware = rclpy.get_rmw_implementation_identifier()
    if middleware != 'rmw_fastrtps_cpp':
        raise RuntimeError(f'Offline import requires rmw_fastrtps_cpp; loaded {middleware}')
    if args.mode == 'scene':
        sys.path.insert(0, str(RUNTIME / 'laptop/moveit'))
        module = import_preserving_offline_environment(
            lambda: importlib.import_module('add_g1_table_collision'))
        sys.argv = [str(module.__file__), '--profile', str(args.profile)]
    else:
        sys.path.insert(0, str(RUNTIME / 'laptop/pipeline'))
        module = import_preserving_offline_environment(
            lambda: importlib.import_module('execute_full_taught_to_anygrasp_continuous'))
        # This Humble ActionClient keeps absolute hidden _action endpoint names
        # despite the top-level ROS remap. Give the original client constructor
        # the explicit replay name; leave production files/algorithms untouched.
        module.pipeline.base.MOVE_ACTION = NAMESPACE + '/move_action'
        module.pipeline.base.EXECUTE_ACTION = NAMESPACE + '/execute_trajectory'
        print('ORIGINAL_ACTION_ENDPOINTS move=' + module.pipeline.base.MOVE_ACTION
              + ' execute=' + module.pipeline.base.EXECUTE_ACTION, flush=True)
        # The original CLI sees no execution flags. Block both execution helpers
        # as a second boundary; no trajectory controller is loaded in replay.
        module.pipeline.base.TaughtReplay.execute_trajectory = execution_disabled
        module.execute_saved_full = execution_disabled
        module.RH56H1GripperStage = execution_disabled
        sys.argv = [str(module.__file__)]
        sources = {name: str(Path(loaded.__file__).resolve())
            for name, loaded in sys.modules.items()
            if name in ('execute_full_taught_to_anygrasp_continuous',
                        'execute_left_taught_then_anygrasp', 'execute_left_taught_with_auto_start',
                        'left_taught_segment', 'anygrasp_segment', 'g1d_project_paths')}
        if any(not Path(path).is_relative_to(RUNTIME) for path in sources.values()):
            raise RuntimeError('Replay imported a planner outside the restored runtime')
        print('ORIGINAL_PLANNER_SOURCES ' + json.dumps(sources), flush=True)
    install_offline_init(module.rclpy)
    require_offline_environment()
    middleware = rclpy.get_rmw_implementation_identifier()
    if middleware != 'rmw_fastrtps_cpp':
        raise RuntimeError(f'Legacy import changed actual RMW binding: {middleware}')
    print(f'OFFLINE_IMPORT_READY rmw={middleware} context_initialized={rclpy.ok()}', flush=True)
    if args.check_import_only:
        return
    module.main()


if __name__ == '__main__':
    main()
