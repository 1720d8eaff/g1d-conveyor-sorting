import datetime as dt
from pathlib import Path
import shutil

import pytest

from cube_grasp.adaptive import load_adaptive_settings
from cube_grasp.core import create_template, file_digest, read_json
from cube_grasp.calibration_review import write
from cube_grasp.tcp_review import prepare, inspect, LEFT_JOINTS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def record(tmp_path):
    root = tmp_path/'project'
    (root/'config').mkdir(parents=True)
    for n in ('cube_grasp.json', 'cube_scene_calibration.json'):
        shutil.copyfile(ROOT/'config'/n, root/'config'/n)
    cal = read_json(root/'config/cube_scene_calibration.json')
    cal.update(verified=True, camera_to_torso_status='verified')
    write(root/'config/cube_scene_calibration.json', cal)
    _, _, h = load_adaptive_settings(root)
    obs = read_json(ROOT/'runs/cube-observe-20261012-153935-132360/observation.json')
    obs['settings_sha256'] = h
    # Synthetic fixture: satisfy the stricter approved-scene 8/8 ring gate.
    obs['cubes'][0]['table_ring_hits'] = 8
    source = tmp_path/'observation.json'
    write(source, obs)
    cube = obs['cubes'][0]
    t = create_template(cube, cube['center_m'], [0, 0, 0, 1], h,
        {'observation_file': str(source), 'observation_sha256': file_digest(source),
         'operator_cube_unmoved': True, 'note': 'SYNTHETIC TEMPLATE TEST, not a physical capture',
         'joint_names': LEFT_JOINTS, 'joint_positions': [0.]*7, 'stability_ranges_rad': [.001]*7,
         'captured_utc': dt.datetime.fromtimestamp(obs['capture_unix_s']+10, dt.timezone.utc).isoformat()})
    t['robot_model_sha256'] = 'a'*64
    path = tmp_path/'template.json'
    write(path, t)
    return root, path, source


def test_inspector_is_readonly_and_requires_model_comparison(record):
    root, path, _ = record
    before = file_digest(path)
    report = inspect(root, path)
    assert report['blockers'] == ['current_robot_model_not_compared']
    report = inspect(root, path, robot_model_sha256='a'*64)
    assert report['status'] == 'record_consistent_pending_physical_review'
    assert report['approved'] is False and report['execution_allowed'] is False
    assert len(report['geometric_branches_for_review_only']) == 4
    assert file_digest(path) == before


@pytest.mark.parametrize('mutation', ['old_time', 'hash', 'cube', 'joint', 'unstable', 'model', 'settings'])
def test_bad_template_is_blocked(record, mutation):
    root, path, source = record
    t = read_json(path)
    if mutation == 'old_time':
        t['provenance']['captured_utc'] = '2026-10-13T00:00:00+00:00'
    elif mutation == 'hash':
        t['provenance']['observation_sha256'] = 'b'*64
    elif mutation == 'cube':
        t['reference_cube']['center_m'][0] += .01
    elif mutation == 'joint':
        t['provenance']['joint_names'][0] = 'wrong_joint'
    elif mutation == 'unstable':
        t['provenance']['stability_ranges_rad'][0] = .01
    elif mutation == 'model':
        t['robot_model_sha256'] = 'b'*64
    else:
        t['settings_sha256'] = 'b'*64
    write(path, t)
    assert inspect(root, path, robot_model_sha256='a'*64)['status'] == 'blocked'


def test_preparation_preserves_unapproved_state(tmp_path):
    out = tmp_path/'kit'
    report = prepare(ROOT, out, 'yellow')
    assert report['blockers'] == ['camera_and_scene_calibration_not_approved']
    assert report['template_created'] is False
    assert not (out/'cube_tcp_left.json').exists()
    assert '/REPLACE_WITH_CURRENT_RUN/' in (out/'FIELD_STEPS.txt').read_text()


def test_observation_only_ring_support_cannot_be_used_for_motion(record):
    root, path, source = record
    obs = read_json(source)
    obs['cubes'][0]['table_ring_hits'] = 7
    write(source, obs)
    t = read_json(path)
    t['reference_cube'] = obs['cubes'][0]
    t['provenance']['observation_sha256'] = file_digest(source)
    write(path, t)
    report = inspect(root, path, robot_model_sha256='a'*64)
    assert '8/8' in report['checks']['observation_binding_and_capture_time']['reason']
