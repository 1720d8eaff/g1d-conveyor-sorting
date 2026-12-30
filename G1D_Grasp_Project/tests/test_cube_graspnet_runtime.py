"""Candidate-source integration tests; no ROS node, camera, or robot commands."""
from pathlib import Path
import copy
import importlib
import types

import pytest


def parse_cube(arguments):
    from tools import cube_cli
    parse = getattr(cube_cli, 'parse_args', None)
    assert callable(parse), 'cube plan must expose validated candidate-source arguments'
    _, args = parse(arguments)
    return args


def test_cli_accepts_a_paired_graspnet_source_or_the_original_template():
    args = parse_cube(['plan', '--color', 'yellow', '--graspnet-candidates', 'candidates.json',
                       '--grasp-calibration', 'calibration.json'])
    assert args.graspnet_candidates == Path('candidates.json')
    assert args.grasp_calibration == Path('calibration.json')
    assert args.template is None
    assert parse_cube(['plan', '--color', 'yellow', '--template', 'tcp.json']).template == Path('tcp.json')


@pytest.mark.parametrize('source', [[], ['--graspnet-candidates', 'candidates.json'],
    ['--template', 'tcp.json', '--grasp-calibration', 'calibration.json'],
    ['--template', 'tcp.json', '--graspnet-candidates', 'candidates.json', '--grasp-calibration', 'calibration.json']])
def test_cli_rejects_missing_mixed_or_incomplete_sources(source):
    with pytest.raises(SystemExit):
        parse_cube(['plan', '--color', 'yellow'] + source)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    pytest.importorskip('rclpy', reason='ROS message libraries only; no ROS node is started')
    monkeypatch.setenv('G1D_RUN_DIR', str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'laptop/pipeline'))
    result = importlib.import_module('color_cube_runtime')
    monkeypatch.setattr(result, 'source_fingerprints', lambda: {})
    return result


def test_runtime_parser_requires_the_same_paired_candidate_source(runtime, tmp_path):
    parse = getattr(runtime, 'parse_args', None)
    assert callable(parse), 'direct runtime invocation must validate the same source contract'
    base = ['plan', '--run', str(tmp_path), '--color', 'yellow']
    _, args = parse(base+['--graspnet-candidates', 'c.json', '--grasp-calibration', 'tcp.json'])
    assert args.graspnet_candidates == Path('c.json')
    for flags in ([], ['--graspnet-candidates', 'c.json'],
                  ['--template', 't.json', '--grasp-calibration', 'tcp.json'],
                  ['--template', 't.json', '--graspnet-candidates', 'c.json', '--grasp-calibration', 'tcp.json']):
        with pytest.raises(SystemExit):
            parse(base+flags)


def trajectory(runtime, start=0., end=.001):
    from trajectory_msgs.msg import JointTrajectoryPoint
    result = runtime.RobotTrajectory()
    result.joint_trajectory.joint_names = list(runtime.pipeline.base.LEFT_ARM_JOINTS)
    for i, value in enumerate((start, end)):
        point = JointTrajectoryPoint()
        point.positions = [value]*7
        point.time_from_start.sec = i
        result.joint_trajectory.points.append(point)
    return result


def save_metadata(runtime, run, metadata):
    runtime.write_json(run/'plan.json', metadata)
    (run/'plan.sha256').write_text(runtime.file_digest(run/'plan.json')+'\n')


@pytest.fixture
def frozen_plan(runtime, tmp_path):
    from cube_grasp.graspnet_targets import graspnet_options
    from test_graspnet_live_targets import live_records
    bundle, calibration, observed, config = live_records()
    half = 2**-.5
    bundle['candidates'][0]['rotation_matrix'] = [
        [half, -half, 0.], [half, half, 0.], [0., 0., 1.]]
    target, = graspnet_options(bundle, calibration, observed, config, now=1010.,
                              scene_camera_serial=calibration['camera']['serial'])
    observed['scene_sha256'] = runtime.digest(observed['scene'])
    for name, value in [('graspnet_candidates', bundle), ('grasp_calibration', calibration)]:
        runtime.write_json(tmp_path/(name+'.json'), value)
    metadata = dict(policy=runtime.POLICY, settings_sha256=observed['settings_sha256'],
        sources={}, robot_model_sha256='synthetic-model', target_source='graspnet',
        observation=observed, observed_scene_sha256=observed['scene_sha256'],
        target=target, object_width_m=target['object_width_m'], artifacts={})
    for name, value in [('main', trajectory(runtime)), ('lift', trajectory(runtime, .001, .002))]:
        path = tmp_path/(name+'.cdr')
        path.write_bytes(runtime.serialize_message(value))
        metadata['artifacts'][name] = dict(sha256=runtime.file_digest(path), points=2)
    save_metadata(runtime, tmp_path, metadata)
    return tmp_path, metadata, config, bundle, calibration


def test_frozen_graspnet_plan_reloads_original_axis_and_projected_width(runtime, frozen_plan):
    run, expected, config, _, calibration = frozen_plan
    metadata, cube, paths = runtime.load_plan(run, config, expected['settings_sha256'],
        scene_calibration={'camera_serial': calibration['camera']['serial']})
    assert metadata['target']['pregrasp'] == expected['target']['pregrasp']
    assert metadata['object_width_m'] == pytest.approx(.04*2**.5)
    assert metadata['object_width_m'] != cube['edge_m']
    assert len(paths) == 2


@pytest.mark.parametrize('change', ['target', 'pregrasp', 'width', 'calibration', 'source_scene', 'source_kind', 'live_serial'])
def test_frozen_graspnet_plan_rejects_inconsistent_targets_or_source(runtime, frozen_plan, change):
    run, metadata, config, bundle, calibration = frozen_plan
    if change == 'target':
        metadata['target']['position_m'][0] += .01
    elif change == 'pregrasp':
        metadata['target']['pregrasp']['position_m'][0] += .01
    elif change == 'width':
        metadata['object_width_m'] = .04
    elif change == 'calibration':
        calibration['tcp']['status'] = 'unverified'
        runtime.write_json(run/'grasp_calibration.json', calibration)
    elif change == 'source_scene':
        bundle['source_observation']['scene']['work_table']['center_xyz_m'][0] += .02
        runtime.write_json(run/'graspnet_candidates.json', bundle)
    elif change == 'source_kind':
        metadata['target_source'] = 'unknown'
    # Update the outer metadata checksum so this exercises the semantic checks.
    save_metadata(runtime, run, metadata)
    with pytest.raises((ValueError, RuntimeError)):
        runtime.load_plan(run, config, metadata['settings_sha256'], scene_calibration={
            'camera_serial': 'another-camera' if change == 'live_serial' else calibration['camera']['serial']})


def test_template_plan_without_source_discriminator_remains_loadable(runtime, frozen_plan):
    run, metadata, config, _, calibration = frozen_plan
    cube = metadata['observation']['cubes'][0]
    template = runtime.create_template(cube, cube['center_m'], [0., 0., 0., 1.],
                                       metadata['settings_sha256'], {'test_only': True})
    template.update(status='operator_verified', robot_model_sha256='synthetic-model')
    runtime.write_json(run/'template.json', template)
    metadata.pop('target_source')
    metadata.update(template_sha256=runtime.digest(template), object_width_m=cube['edge_m'],
                    target=runtime.candidates(cube, template, metadata['settings_sha256'], config)[0])
    save_metadata(runtime, run, metadata)
    actual, _, _ = runtime.load_plan(run, config, metadata['settings_sha256'])
    assert actual['target'] == metadata['target']


def test_plan_passes_candidate_pregrasp_to_existing_planner_and_saves_its_width(
        runtime, frozen_plan, monkeypatch):
    from sensor_msgs.msg import JointState
    import cube_grasp.graspnet_targets as targets
    run, metadata, config, _, calibration = frozen_plan
    monkeypatch.setattr(targets.time, 'time', lambda: 1010.)
    calls = []
    measured = JointState()
    measured.name = list(runtime.pipeline.base.LEFT_ARM_JOINTS)
    measured.position = [0.]*7
    noop = lambda *args, **kwargs: None
    node = types.SimpleNamespace(model_fingerprint=lambda: 'synthetic-model',
        calibration={'camera_serial': calibration['camera']['serial']},
        acquire_scene=lambda color: copy.deepcopy(metadata['observation']),
        validate_scene=noop, wait_fresh_state=lambda **kwargs: measured,
        densify_trajectory=lambda path, label: path,
        validate_path_shape=noop, validate_path_collisions=noop,
        publish_planned_target_frames=noop, get_logger=lambda: types.SimpleNamespace(warn=noop),
        fk=types.SimpleNamespace(compute_fk=lambda state: runtime.stamped_pose(metadata['target'])))
    scene = types.SimpleNamespace(install_tables=noop, install=noop, restore_world=noop)
    monkeypatch.setattr(runtime, 'CubeScene', lambda *args: scene)
    monkeypatch.setattr(runtime.pipeline, 'load_local_taught_artifacts',
                        lambda: (None, {'taught_end_positions_rad': [0.]*7}))
    monkeypatch.setattr(runtime, 'plan_left_taught_segment',
        lambda *args: {'trajectory': trajectory(runtime), 'start_state': runtime.RobotState()})
    def approach(*args, **kwargs):
        calls.append(kwargs['pregrasp_target'])
        return (trajectory(runtime, .001, .002), None, None, None, None, None, None, None, 0.)
    monkeypatch.setattr(runtime.approach, 'plan_low_detour_top_down', approach)
    monkeypatch.setattr(runtime, 'plan_lift', lambda *args: trajectory(runtime, .002, .003))
    monkeypatch.setattr(runtime.motion, 'publish_saved_grasp_cycle_preview', noop)
    args = types.SimpleNamespace(template=None, color='yellow',
        graspnet_candidates=run/'graspnet_candidates.json', grasp_calibration=run/'grasp_calibration.json')
    runtime.plan(node, args, config, metadata['settings_sha256'], run)
    saved = runtime.read_json(run/'plan.json')
    assert runtime.pose_data(calls[0]) == metadata['target']['pregrasp']
    assert saved['target_source'] == 'graspnet'
    assert saved['object_width_m'] == pytest.approx(.04*2**.5)
    assert saved['target'] == metadata['target']
    runtime.load_plan(run, config, metadata['settings_sha256'], scene_calibration=node.calibration)
