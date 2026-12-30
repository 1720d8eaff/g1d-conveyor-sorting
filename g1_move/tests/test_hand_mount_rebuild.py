"""Exercise rebuild entrypoint in temporary roots; never contact hardware."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def builder():
    spec = importlib.util.spec_from_file_location('hand_mount_rebuild', ROOT / 'tools/build_model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_rebuild_rejects_same_revision_drift_before_writing(builder, tmp_path, monkeypatch):
    configuration = json.loads((ROOT / 'config/hand_mount.json').read_text())
    previous = {'hand_mount_correction': {'revision': configuration['revision'],
                                         'configuration': copy.deepcopy(configuration)}}
    configuration['sides']['left']['pivot_m'][0] += .001
    write_json(tmp_path / 'config/hand_mount.json', configuration)
    write_json(tmp_path / 'models/PROVENANCE.json', previous)
    sentinel = tmp_path / 'models/g1_move.urdf'
    sentinel.write_text('existing model must not be touched')
    before = {path.relative_to(tmp_path): path.read_bytes()
              for path in tmp_path.rglob('*') if path.is_file()}
    monkeypatch.setattr(sys, 'argv', ['build_model.py', '--root', str(tmp_path)])

    with pytest.raises(ValueError, match='without a new revision'):
        builder.main()

    after = {path.relative_to(tmp_path): path.read_bytes()
             for path in tmp_path.rglob('*') if path.is_file()}
    assert after == before


@pytest.mark.parametrize('has_existing_model', [False, True], ids=['fresh_root', 'new_revision'])
def test_rebuild_revision_matches_geometry_and_preserves_user_settings(
        builder, tmp_path, monkeypatch, has_existing_model):
    configuration = json.loads((ROOT / 'config/hand_mount.json').read_text())
    old_configuration = copy.deepcopy(configuration)
    configuration['revision'] = 'hand_mount_rebuild_test_revision'
    write_json(tmp_path / 'config/hand_mount.json', configuration)
    user_model = None
    if has_existing_model:
        user_model = json.loads((ROOT / 'config/model.json').read_text())
        user_model.update(model_verified=True, tcp_verified=True, collision_verified=True,
                          planning_acceleration_limit=.123, review_note='keep this user setting')
        for key in ('model_verified', 'gravity_frame_verified', 'load_dynamics', 'torque_compensation_enabled'):
            user_model['dynamics'][key] = True
        write_json(tmp_path / 'config/model.json', user_model)
        write_json(tmp_path / 'models/PROVENANCE.json', {
            'hand_mount_correction': {'revision': old_configuration['revision'],
                                     'configuration': old_configuration}})
    station = json.loads((ROOT / 'config/station.json').read_text())
    station['station_id'] = 'user_station_preserved'
    write_json(tmp_path / 'config/station.json', station)
    scene = {'sentinel': 'user scene preserved'}
    offline = {'sentinel': 'user offline pose preserved'}
    write_json(tmp_path / 'config/scene.json', scene)
    write_json(tmp_path / 'config/offline_state.json', offline)
    monkeypatch.setattr(sys, 'argv', ['build_model.py', '--root', str(tmp_path)])

    builder.main()

    model = json.loads((tmp_path / 'config/model.json').read_text())
    geometry = json.loads((tmp_path / 'models/collision_geometry.json').read_text())
    provenance = json.loads((tmp_path / 'models/PROVENANCE.json').read_text())
    assert model['geometry_revision'] == configuration['revision']
    assert model['model_id'].endswith(configuration['revision'])
    assert geometry['hand_mount_revision'] == configuration['revision']
    assert provenance['hand_mount_correction']['configuration'] == configuration
    assert all(model[key] is False for key in ('model_verified', 'tcp_verified', 'collision_verified'))
    assert all(model['dynamics'][key] is False for key in (
        'model_verified', 'gravity_frame_verified', 'load_dynamics', 'torque_compensation_enabled'))
    if user_model:
        assert model['planning_acceleration_limit'] == .123
        assert model['review_note'] == 'keep this user setting'
        assert model['joint_names'] == user_model['joint_names']
        assert model['velocity_limits'] == user_model['velocity_limits']
    assert json.loads((tmp_path / 'config/station.json').read_text()) == station
    assert json.loads((tmp_path / 'config/scene.json').read_text()) == scene
    assert json.loads((tmp_path / 'config/offline_state.json').read_text()) == offline
