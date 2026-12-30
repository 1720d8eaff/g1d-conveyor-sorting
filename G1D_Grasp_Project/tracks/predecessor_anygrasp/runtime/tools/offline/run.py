#!/usr/bin/python3
"""Run the restored original planner once against recorded inputs, offline only."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import RUNTIME, load_recorded_inputs, require_offline_environment

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True, help='saved full-plan metadata with raw candidate A')
    parser.add_argument('--state', type=Path, required=True, help='saved full joint-state report')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--profile', type=Path, default=RUNTIME / 'config/active_geometry.json')
    args = parser.parse_args()
    require_offline_environment()
    data = load_recorded_inputs(args.metadata, args.state)
    run_dir = args.run_dir.resolve()
    if not run_dir.is_relative_to(RUNTIME / 'runs'):
        parser.error('--run-dir must be inside the predecessor runtime/runs directory')
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'replay-inputs.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.environ.update(G1D_RUN_DIR=str(run_dir), G1D_GEOMETRY_PROFILE=str(args.profile.resolve()),
        G1D_REPLAY_METADATA=str(args.metadata.resolve()), G1D_REPLAY_STATE=str(args.state.resolve()))
    summary = {'schema': 'g1d_predecessor_offline_plan_v1', 'execution_allowed': False,
        'hardware_connected': False, 'started_unix_time': time.time(),
        'source': data['source'], 'geometry_profile': str(args.profile.resolve()),
        'planner': str(RUNTIME / 'laptop/pipeline/execute_full_taught_to_anygrasp_continuous.py'),
        'outcome': 'startup_failed', 'exit_code': 2}
    launch = None
    try:
        with (run_dir / 'moveit.log').open('w') as launch_log:
            launch = subprocess.Popen(['ros2', 'launch', str(HERE / 'replay.launch.py')],
                stdout=launch_log, stderr=subprocess.STDOUT, start_new_session=True)
            # Scene service waits up to 10 s, so it also acts as startup readiness.
            for mode in ('scene', 'plan'):
                with (run_dir / (mode + '.log')).open('w') as log:
                    proc = subprocess.Popen([sys.executable, '-u', str(HERE / 'invoke_original.py'),
                        mode, '--profile', str(args.profile.resolve())], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
                    try:
                        for line in proc.stdout:
                            print(line, end='', flush=True)
                            log.write(line)
                        code = proc.wait()
                    except BaseException:
                        proc.terminate()
                        proc.wait(timeout=10)
                        raise
                summary[mode + '_exit_code'] = code
                if code:
                    summary.update(outcome=mode + '_rejected_or_failed', exit_code=code)
                    break
            else:
                summary.update(outcome='plan_only_complete', exit_code=0)
    finally:
        if launch is not None and launch.poll() is None:
            os.killpg(launch.pid, signal.SIGINT)
            try:
                launch.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(launch.pid, signal.SIGTERM)
                launch.wait(timeout=5)
        summary['finished_unix_time'] = time.time()
        (run_dir / 'replay-result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print('Offline result: ' + str(run_dir / 'replay-result.json'), flush=True)
    raise SystemExit(summary['exit_code'])


if __name__ == '__main__':
    main()
