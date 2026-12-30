"""Offline predecessor adapters do not import ROS or open robot connections."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPERS = ROOT / 'tracks/predecessor_anygrasp/runtime/tools/offline'


def load_common():
    spec = importlib.util.spec_from_file_location('predecessor_replay_common', HELPERS / 'common.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def recorded(tmp_path):
    names = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
        'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint',
        'left_wrist_pitch_joint', 'left_wrist_yaw_joint']
    metadata = {'joint_names': names, 'initial_measured_positions_rad': [i / 10 for i in range(7)],
        'target_frame': 'torso_link', 'live_anygrasp_position_before_manual_reference': [.3,.14,-.08],
        'live_anygrasp_quaternion_before_manual_reference': [0.,0.,0.,1.]}
    state = {'joint_state': {'name': ['torso_Joint', *names, 'right_elbow_joint'],
        'position': [-.1, *([1.] * 7), 1.45]}, 'execution_allowed': False}
    paths = [tmp_path / 'metadata.json', tmp_path / 'state.json']
    for path, data in zip(paths, [metadata, state]):
        path.write_text(json.dumps(data))
    return paths


def test_saved_candidate_and_formal_left_start_are_used_without_changing_other_joints(recorded):
    data = load_common().load_recorded_inputs(*recorded)
    assert data['joint_state']['position'] == [-.1, 0., .1, .2, .3, .4, .5, .6, 1.45]
    assert data['candidate']['position'] == [.3,.14,-.08]
    assert data['candidate']['frame_id'] == 'torso_link'
    assert data['execution_allowed'] is False
    assert 'recorded' in data['source']


def test_runtime_import_restores_domain_and_checks_before_init(monkeypatch):
    common = load_common()
    monkeypatch.setenv('ROS_DOMAIN_ID', '91')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp')
    monkeypatch.delenv('CYCLONEDDS_URI', raising=False)
    calls = []

    def import_old_module():
        monkeypatch.setenv('ROS_DOMAIN_ID', '0')
        monkeypatch.setenv('ROS_LOCALHOST_ONLY', '0')
        monkeypatch.setenv('RMW_IMPLEMENTATION', 'rmw_cyclonedds_cpp')
        monkeypatch.setenv('CYCLONEDDS_URI', '/historical/path')
        return 'original module'

    assert common.import_preserving_offline_environment(import_old_module) == 'original module'
    import os
    assert os.environ['RMW_IMPLEMENTATION'] == 'rmw_fastrtps_cpp'
    assert 'CYCLONEDDS_URI' not in os.environ
    fake_ros = SimpleNamespace(init=lambda **kwargs: calls.append(kwargs))
    common.install_offline_init(fake_ros)
    fake_ros.init()
    assert '__ns:=/predecessor_replay' in calls[0]['args']
    assert '/move_action:=/predecessor_replay/move_action' in calls[0]['args']
    monkeypatch.setenv('ROS_DOMAIN_ID', '0')
    with pytest.raises(RuntimeError, match='91'):
        fake_ros.init()
    assert len(calls) == 1


def test_offline_moveit_keeps_plan_action_but_disables_execution():
    params = load_common().offline_moveit_parameters({'moveit_controller_manager': 'old',
        'moveit_simple_controller_manager': {'controller_names': ['arm']}})
    assert params['allow_trajectory_execution'] is False
    assert 'move_group/MoveGroupMoveAction' not in params['disable_capabilities']
    assert 'move_group/MoveGroupExecuteTrajectoryAction' in params['disable_capabilities']
    assert 'moveit_controller_manager' not in params
    assert 'moveit_simple_controller_manager' not in params


def test_execution_blocker_cannot_send_commands():
    with pytest.raises(RuntimeError, match='plan-only'):
        load_common().execution_disabled()


def test_nonfinite_recorded_positions_fail_before_ros(recorded):
    state = json.loads(recorded[1].read_text())
    state['joint_state']['position'][0] = float('nan')
    recorded[1].write_text(json.dumps(state))
    with pytest.raises(ValueError, match='finite'):
        load_common().load_recorded_inputs(*recorded)


@pytest.mark.parametrize('plan_code, expected', [(0, 'plan_only_complete'), (2, 'plan_rejected_or_failed')])
def test_offline_run_propagates_original_main_exit_and_records_rejection(
        recorded, tmp_path, monkeypatch, plan_code, expected):
    import io
    import sys
    common = load_common()
    monkeypatch.setitem(sys.modules, 'common', common)
    spec = importlib.util.spec_from_file_location('predecessor_replay_runner', HELPERS / 'run.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runtime = tmp_path / 'runtime'
    monkeypatch.setattr(runner, 'RUNTIME', runtime)
    monkeypatch.setenv('ROS_DOMAIN_ID', '91')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    for key in ('G1D_RUN_DIR', 'G1D_GEOMETRY_PROFILE', 'G1D_REPLAY_METADATA', 'G1D_REPLAY_STATE'):
        monkeypatch.setenv(key, __import__('os').environ.get(key, ''))
    run_dir = runtime / 'runs/fixture'
    monkeypatch.setattr(sys, 'argv', ['offline-plan', '--metadata', str(recorded[0]),
        '--state', str(recorded[1]), '--run-dir', str(run_dir)])
    launches = []

    def fake_popen(command, **kwargs):
        launches.append(command)
        if command[0] == 'ros2':
            return SimpleNamespace(poll=lambda: 0)
        code = plan_code if command[3] == 'plan' else 0
        return SimpleNamespace(stdout=io.StringIO('original planner diagnostic\n'), wait=lambda: code)

    monkeypatch.setattr(runner.subprocess, 'Popen', fake_popen)
    with pytest.raises(SystemExit) as result:
        runner.main()
    assert result.value.code == plan_code
    report = json.loads((run_dir / 'replay-result.json').read_text())
    assert report['outcome'] == expected
    assert report['exit_code'] == report['plan_exit_code'] == plan_code
    assert report['scene_exit_code'] == 0
    assert report['execution_allowed'] is False
    assert (run_dir / 'plan.log').read_text() == 'original planner diagnostic\n'
    assert len(launches) == 3


def test_original_continuous_main_returns_two_on_planning_rejection():
    from test_predecessor_timing import load_functions, MOTION
    from types import SimpleNamespace as NS
    logs, cleanup = [], []

    def reject():
        raise RuntimeError('original planner rejection fixture')

    node = NS(get_logger=lambda: NS(warn=lambda _: None, error=logs.append),
              validate_scene=reject, destroy_node=lambda: cleanup.append('node'))
    pipeline = NS(base=NS(), TaughtThenAnyGrasp=lambda: node,
        load_local_taught_artifacts=lambda: (object(), {
            'taught_start_positions_rad': [0.] * 7, 'taught_end_positions_rad': [0.] * 7}))
    ns = load_functions(MOTION, ['main'], {'parse_args': lambda: NS(execute_saved=False, with_hand=False),
        'pipeline': pipeline, 'rclpy': NS(init=lambda: None, ok=lambda: True,
            shutdown=lambda: cleanup.append('rclpy'))})
    with pytest.raises(SystemExit) as result:
        ns['main']()
    assert result.value.code == 2
    assert logs == ['original planner rejection fixture']
    assert cleanup == ['node', 'rclpy']


@pytest.mark.parametrize('mode', ['scene', 'plan'])
def test_real_original_import_locks_fastdds_before_legacy_environment_changes(tmp_path, mode):
    import os
    import subprocess
    import sys
    if importlib.util.find_spec('rclpy') is None:
        pytest.skip('source /opt/ros/humble/setup.bash for actual RMW import check')
    env = os.environ.copy()
    env.update(RMW_IMPLEMENTATION='rmw_fastrtps_cpp', ROS_DOMAIN_ID='91',
               ROS_LOCALHOST_ONLY='1', G1D_RUN_DIR=str(tmp_path / 'run'))
    env.pop('CYCLONEDDS_URI', None)
    result = subprocess.run([sys.executable, str(HELPERS / 'invoke_original.py'), mode,
        '--profile', str(tmp_path / 'unused-profile.json'), '--check-import-only'],
        env=env, text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'OFFLINE_IMPORT_READY rmw=rmw_fastrtps_cpp context_initialized=False' in result.stdout
    if mode == 'plan':
        assert 'ORIGINAL_ACTION_ENDPOINTS move=/predecessor_replay/move_action execute=/predecessor_replay/execute_trajectory' in result.stdout
