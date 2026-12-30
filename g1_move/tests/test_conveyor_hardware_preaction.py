"""First-step orchestration with fake subprocesses, no ROS or robot access."""
import importlib
import json
from pathlib import Path
import threading
import subprocess
import sys

import pytest


def implementation():
    name = 'g1_move.conveyor_hardware_preaction'
    assert importlib.util.find_spec(name) is not None, 'fixed preaction worker is missing'
    return importlib.import_module(name)


def fixed_scene():
    return dict(model_shoulder_world_m=[.1, .2, .3], model_torso_world_m=[0., 0., .8],
        candidate_geometry=[dict(id='work_table', frame='world', center=[.43, 0., .785], padded_size=[.204, 1.104, .074]),
                            dict(id='support_table', frame='world', center=[.65, 0., .735], padded_size=[.704, 1.104, .174])])


@pytest.mark.parametrize('current, expected', [(.002756, .3), (.3, None), (.624, None)])
def test_outward_departure_only_opens_shoulder(current, expected):
    assert implementation().outward_departure_target(current, .3) == expected


@pytest.mark.parametrize('current, target', [(float('nan'), .3), (True, .3),
    (.0, float('inf')), (.0, .1), (.0, 1.), (.0, True)])
def test_outward_departure_rejects_invalid_or_unreviewed_values(current, target):
    with pytest.raises(ValueError):
        implementation().outward_departure_target(current, target)


def test_fixed_scene_retains_world_geometry_and_copies_values():
    module = implementation()
    source = fixed_scene()
    result = module.fixed_scene_geometry(source)
    assert result['candidate_geometry'][0]['center'] == [.43, 0., .785]
    assert result['candidate_geometry'][0]['padded_size'] == [.204, 1.104, .074]
    assert result['model_shoulder_world_m'] == [.1, .2, .3]
    result['candidate_geometry'][0]['center'][0] = 9
    assert source['candidate_geometry'][0]['center'][0] == .43


@pytest.mark.parametrize('scale', [None, 1., 2.])
def test_plan_only_snapshots_adjusted_scene_for_same_preaction_and_grasp(tmp_path, monkeypatch, scale):
    module = implementation()
    root = tmp_path
    (root/'config').mkdir()
    settings = dict(shoulder_gap_m=.28, lateral_offset_m=-.025, belt_height_adjust_m=.055)
    config = dict(conveyor_scene_settings=settings)
    if scale is not None:
        config['conveyor_preaction_speed_scale'] = scale
    (root/'config/hardware.json').write_text(json.dumps(config))
    worker = module.RealPreactionWorker(root)
    worker.template.mkdir(parents=True)
    original = json.loads((Path(__file__).parents[1]/'runs/hardware_baseline_20261026'
        /'waist_outward_preaction/moveit_preaction_plan.json').read_text())
    worker.fixed_scene_plan.write_text(json.dumps(original))
    commands = []
    def process(command, run, cancel, phase):
        commands.append(command)
        scene = json.loads((run/'fixed_scene_plan.json').read_text())
        (run/'moveit_preaction_plan.json').write_text(json.dumps(scene))
    monkeypatch.setattr(worker, '_run_process', process)
    monkeypatch.setattr(worker, 'preopen_hand', lambda cancel, progress, run:
                        (calls.append(('preopening', None, run)), progress(stage='preopening', message='fixture')))
    class Runner:
        def prepare(self, path, **kwargs):
            saved = json.loads(path.read_text())
            assert saved['preaction_speed_scale'] == (1. if scale is None else scale)
            return saved, {'segments': [], 'actual_duration_s': 27.7}
    monkeypatch.setattr(worker, '_load_runner', lambda: Runner())
    result = worker.plan_only(threading.Event(), lambda **_: None)
    scene = json.loads(Path(result['scene_path']).read_text())
    plan = json.loads(Path(result['plan_path']).read_text())
    assert plan['scene_readback'] == scene['scene_readback']
    assert scene['operator_scene_settings'] == settings
    assert commands[0][commands[0].index('--fixed-scene-plan')+1] == result['scene_path']
    assert result['hardware_commands_sent'] == 0
    assert result['preaction_speed_scale'] == (1. if scale is None else scale)
    assert result['planned_duration_s'] == 27.7


@pytest.mark.parametrize('preaction_mode', ['with_waist', 'without_waist'])
def test_planner_reader_uses_configured_lift_without_running_ros(tmp_path, monkeypatch, preaction_mode):
    import types
    from types import SimpleNamespace
    path = (Path(__file__).parents[1]/'runs/hardware_baseline_20261026'
            /'waist_outward_preaction/plan_measured_preaction.py')
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setenv('G1D_RUN_DIR', 'fixture')
    imports = {
        'add_g1_table_collision': 'compose_pose normalized_quaternion orientation_distance',
        'rclpy.time': 'Time', 'sensor_msgs.msg': 'JointState',
        'trajectory_msgs.msg': 'JointTrajectoryPoint', 'builtin_interfaces.msg': 'Duration',
        'geometry_msgs.msg': 'Pose',
        'moveit_msgs.msg': 'RobotState CollisionObject PlanningScene PlanningSceneComponents AllowedCollisionEntry',
        'moveit_msgs.srv': 'ApplyPlanningScene GetPlanningScene GetStateValidity',
        'rcl_interfaces.srv': 'GetParameters', 'shape_msgs.msg': 'SolidPrimitive',
        'tf2_ros': 'Buffer TransformListener',
        'rosidl_runtime_py.convert': 'message_to_ordereddict',
        'execute_left_taught_then_anygrasp': 'TaughtThenAnyGrasp load_local_taught_artifacts',
    }
    for name, fields in imports.items():
        module = types.ModuleType(name)
        vars(module).update({field: object for field in fields.split()})
        monkeypatch.setitem(sys.modules, name, module)
    ros = types.ModuleType('rclpy')
    ros.init = ros.shutdown = lambda: None
    monkeypatch.setitem(sys.modules, 'rclpy', ros)
    spec = importlib.util.spec_from_file_location('measured_planner_lift_test', path)
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    monkeypatch.setattr(planner, 'ROOT', tmp_path)
    monkeypatch.setattr(planner, 'RUN', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['planner', '--preaction-mode', preaction_mode])
    source = dict(kind='column_motion_result_snapshot', boot_id='new-boot', continuous_feedback=False)
    (tmp_path/'config').mkdir()
    (tmp_path/'config/hardware.json').write_text(json.dumps(dict(
        forwarded_url='http://127.0.0.1:8877', token_file='unused-token',
        lift_reference_m=.14924370215279245, lift_reference_source=source)))
    monkeypatch.setattr(planner, 'TaughtThenAnyGrasp', lambda: SimpleNamespace(destroy_node=lambda: None))
    monkeypatch.setattr(planner, 'GetParameters', SimpleNamespace(Request=lambda **kw: None))
    monkeypatch.setattr(planner, 'call', lambda *a: SimpleNamespace(values=[SimpleNamespace(type=1, bool_value=False)]))
    monkeypatch.setattr(planner, 'BoardHTTPClient', lambda *a: None)
    references = []
    def reader(*a, **kw):
        references.append(kw['lift_reference_m'])
        raise RuntimeError('fixture stops before any TF or planning request')
    monkeypatch.setattr(planner, 'JointStateReader', reader)
    with pytest.raises(RuntimeError, match='fixture stops'):
        planner.main()
    assert references == [.14924370215279245]
    assert planner.REPORT['lift_reference_source'] == source
    assert planner.REPORT['preaction_mode'] == preaction_mode
    assert planner.REPORT['waist_motion_requested'] is (preaction_mode == 'with_waist')
    if preaction_mode == 'without_waist':
        assert planner.REPORT['motion_scope'] == 'arm_preparation_fixed_measured_waist'


@pytest.mark.parametrize('mutate', [
    lambda scene: scene['candidate_geometry'][0].update(frame='torso_link'),
    lambda scene: scene['candidate_geometry'][0]['center'].__setitem__(0, float('nan')),
    lambda scene: scene['candidate_geometry'][0]['padded_size'].__setitem__(0, 0.),
    lambda scene: scene['candidate_geometry'].pop(),
])
def test_fixed_scene_rejects_unknown_frame_nonfinite_or_missing_geometry(mutate):
    module = implementation()
    scene = fixed_scene()
    mutate(scene)
    with pytest.raises(ValueError):
        module.fixed_scene_geometry(scene)


def fixture_worker(tmp_path, monkeypatch, failure=None):
    module = implementation()
    (tmp_path/'config').mkdir()
    (tmp_path/'config/hardware.json').write_text('{}')
    base = tmp_path/'runs/hardware_baseline_20261026'
    template = base/'waist_outward_preaction'
    template.mkdir(parents=True)
    for name in ['plan_measured_preaction.py', 'audit_preaction_cad.py']:
        (template/name).write_text('# fixed existing helper\n')
    (template/'moveit_preaction_plan.json').write_text((Path(__file__).parents[1]
        /'runs/hardware_baseline_20261026/waist_outward_preaction/moveit_preaction_plan.json').read_text())
    calls = []
    worker = module.RealPreactionWorker(tmp_path, review_policy='cad_checked')

    def process(command, run, cancel, phase):
        calls.append((phase, command, run))
        if phase == failure:
            raise RuntimeError('fixture ' + phase)
        if phase == 'planning':
            (run/'moveit_preaction_plan.json').write_text(json.dumps(dict(
                preaction_mode=command[command.index('--preaction-mode')+1])))
        elif phase == 'executing_preaction':
            (run/'real_first_step.json').write_text(json.dumps(dict(
                completed=True, full_preaction_completed=True, holding_observation_pose=True,
                control_released=False, nominal_joint_positions={'torso_Joint': 1.},
                preaction_mode=('with_waist' if failure == 'result_mode'
                                else command[command.index('--preaction-mode')+1]),
                stage='watching_green_belt')))

    monkeypatch.setattr(worker, '_run_process', process)
    reviewed = []
    monkeypatch.setattr(worker, 'preopen_hand', lambda cancel, progress, run:
                        (calls.append(('preopening', None, run)), progress(stage='preopening', message='fixture')))
    def load_runner():
        class Runner:
            def prepare(self, path, *, require_review=True, preaction_mode=None):
                reviewed.append((path, require_review))
                assert preaction_mode == json.loads(path.read_text())['preaction_mode']
                if failure == 'review' and require_review:
                    raise ValueError('CAD review mismatch')
                return {}, {'trajectories': [{'joint_names': ['fixture'], 'points': []}]}
        return Runner()
    monkeypatch.setattr(worker, '_load_runner', load_runner)
    return worker, calls, reviewed, base


def test_preopen_uses_5cm_command_before_arm_and_records_ack(tmp_path):
    module = implementation()
    (tmp_path/'config').mkdir()
    (tmp_path/'config/hardware.json').write_text('{}')
    worker = module.RealPreactionWorker(tmp_path)
    commands = []
    class Hand:
        def __init__(self, **kwargs): pass
        def start(self): return self
        def read_latest(self):
            ack = {'status': 'controller_ack'} if commands else {}
            return {'ready': True, 'error': None, 'angle': {'values': [0]*6},
                    'command_acks': {1: ack} if commands else {}}
        def preopen(self, width):
            commands.append(width)
            return 1
        def close_transport(self): commands.append('closed')
    stages = []
    result = worker.preopen_hand(threading.Event(), lambda **row: stages.append(row['stage']),
                                 tmp_path, hand_factory=Hand)
    assert commands == [.05, 'closed']
    assert stages == ['preopening']
    assert result['controller_ack']['status'] == 'controller_ack'
    assert json.loads((tmp_path/'first_step_preopen.json').read_text())['object_width_m'] == .05


def test_worker_replans_and_reviews_new_run_before_fixed_motion_command(tmp_path, monkeypatch):
    worker, calls, reviewed, base = fixture_worker(tmp_path, monkeypatch)
    stages = []
    result = worker.prepare(threading.Event(), lambda **fields: stages.append(fields['stage']))
    assert [row[0] for row in calls] == ['planning', 'checking_path', 'preopening', 'executing_preaction']
    run = calls[0][2]
    assert run.parent == base and run.name.startswith('web_preaction_')
    assert run != base/'waist_outward_preaction'
    planner = calls[0][1]
    assert '--fixed-scene-plan' in planner
    assert planner[planner.index('--fixed-scene-plan')+1] == str(run/'fixed_scene_plan.json')
    assert planner[planner.index('--departure-shoulder-roll')+1] == '0.3'
    assert all(path == run/'moveit_preaction_plan.json' for path, _ in reviewed)
    assert [strict for _, strict in reviewed] == [False, True]
    command = calls[-1][1]
    assert '--execute' in command and '--leave-holding' in command
    assert '--reuse-held-control' not in command
    assert result['holding_observation_pose'] is True
    assert result['run_dir'] == str(run)
    assert stages == ['planning', 'checking_path', 'preopening', 'executing_preaction']


def test_without_waist_mode_bound_to_planning_review_and_execution(tmp_path, monkeypatch):
    worker, calls, _, _ = fixture_worker(tmp_path, monkeypatch)
    stages = []
    result = worker.prepare(threading.Event(), lambda **fields: stages.append(fields),
                            preaction_mode='without_waist')
    for phase, command, _ in calls:
        if phase not in ('checking_path', 'preopening'):
            assert command[command.index('--preaction-mode')+1] == 'without_waist'
    assert result['preaction_mode'] == 'without_waist'
    assert result['full_preaction_completed'] is True
    assert all('转腰' not in item['message'] for item in stages)


@pytest.mark.parametrize('mode',['with_waist','without_waist'])
def test_supervised_web_policy_skips_cad_process_and_keeps_original_execution(tmp_path,monkeypatch,mode):
    worker,calls,reviewed,_ = fixture_worker(tmp_path,monkeypatch)
    worker.review_policy = 'supervised_taught'
    result = worker.prepare(threading.Event(),lambda **kw: None,preaction_mode=mode)
    assert [phase for phase,_,_ in calls] == ['planning','preopening','executing_preaction']
    command = calls[0][1]
    assert any(str(value).endswith('plan_conveyor_supervised_preaction.py') for value in command)
    assert '--departure-shoulder-roll' not in command
    assert not list(calls[0][2].glob('*review*.json'))
    assert result['completed'] is True


def test_web_preaction_defaults_to_user_requested_supervised_taught(tmp_path):
    assert implementation().RealPreactionWorker(tmp_path).review_policy == 'supervised_taught'


def test_without_waist_cannot_adopt_with_waist_result(tmp_path, monkeypatch):
    worker, _, _, _ = fixture_worker(tmp_path, monkeypatch, failure='result_mode')
    with pytest.raises(RuntimeError, match='模式'):
        worker.prepare(threading.Event(), lambda **fields: None, preaction_mode='without_waist')


@pytest.mark.parametrize('mode', ['invalid', True, None])
def test_invalid_mode_rejected_before_any_process_or_run(tmp_path, monkeypatch, mode):
    worker, calls, _, base = fixture_worker(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        worker.prepare(threading.Event(), lambda **fields: None, preaction_mode=mode)
    assert calls == []
    assert [path.name for path in base.iterdir()] == ['waist_outward_preaction']


@pytest.mark.parametrize('failure', ['planning', 'checking_path', 'review'])
def test_failed_fresh_planning_or_exact_review_never_launches_motion(tmp_path, monkeypatch, failure):
    worker, calls, _, _ = fixture_worker(tmp_path, monkeypatch, failure)
    with pytest.raises((RuntimeError, ValueError)):
        worker.prepare(threading.Event(), lambda **fields: None)
    assert all(phase != 'executing_preaction' for phase, _, _ in calls)


def test_cancel_before_prepare_never_starts_any_process(tmp_path, monkeypatch):
    worker, calls, _, _ = fixture_worker(tmp_path, monkeypatch)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match='取消'):
        worker.prepare(cancel, lambda **fields: None)
    assert calls == []


def test_cancel_terminates_only_worker_child_and_preserves_other_process(tmp_path):
    module = implementation()
    worker = module.RealPreactionWorker(tmp_path)
    cancel = threading.Event()
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])
    timer = threading.Timer(.1, cancel.set)
    timer.start()
    try:
        with pytest.raises(RuntimeError, match='取消'):
            worker._run_process([sys.executable, '-c', 'import time; time.sleep(10)'],
                                tmp_path, cancel, 'fixture')
        assert other.poll() is None
        assert (tmp_path/'fixture.log').exists()
    finally:
        timer.cancel()
        other.terminate()
        other.wait(timeout=2)


def test_nonzero_child_exit_cannot_advance_to_motion(tmp_path):
    module = implementation()
    worker = module.RealPreactionWorker(tmp_path)
    with pytest.raises(RuntimeError, match='退出码 7'):
        worker._run_process([sys.executable, '-c', 'raise SystemExit(7)'],
                            tmp_path, threading.Event(), 'planning')
