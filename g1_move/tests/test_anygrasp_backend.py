"""File contract only: these tests never import SDK, Torch, ROS or hardware."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from contextlib import nullcontext
from types import SimpleNamespace
import sys
import hashlib


def worker():
    path = Path(__file__).resolve().parents[1] / 'tools/run_anygrasp_backend.py'
    spec = importlib.util.spec_from_file_location('anygrasp_worker_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_input(path, **extra):
    points = np.zeros((120, 3), dtype=np.float32)
    points[:, 2] = .6
    np.savez(path, points=points, colors=np.ones_like(points) * .5,
             metadata=json.dumps({'frame': 'color_optical_frame', 'units': 'metres'}), **extra)


def test_request_accepts_optical_points_and_optional_region(tmp_path):
    mod = worker()
    path = tmp_path / 'cloud.npz'
    write_input(path)
    points, colors, region, metadata = mod.load_request(path)
    assert region is None and metadata['units'] == 'metres'
    region = np.arange(len(points)) < 40
    write_input(path, region=region)
    loaded, _, actual, _ = mod.load_request(path)
    np.testing.assert_array_equal(loaded, points)
    np.testing.assert_array_equal(actual, region)


@pytest.mark.parametrize('region', [np.ones(120, dtype=int), np.ones(119, dtype=bool),
                                   np.ones((120, 1), dtype=bool), np.zeros(120, dtype=bool)])
def test_invalid_or_empty_region_cannot_request_full_scene(tmp_path, region):
    mod = worker()
    path = tmp_path / 'cloud.npz'
    write_input(path, region=region)
    with pytest.raises(ValueError, match='region'):
        mod.load_request(path)


@pytest.mark.parametrize('suffix', ['.json', '.raw.npz', '.json.tmp'])
def test_existing_outputs_are_never_replaced(tmp_path, suffix):
    mod = worker()
    output = tmp_path / 'result.json'
    (tmp_path / ('result' + suffix)).write_text('existing evidence')
    with pytest.raises(FileExistsError, match='existing result'):
        mod.require_new_outputs(tmp_path / 'input.npz', output, tmp_path / 'config.json')


def test_output_cannot_alias_input_or_config(tmp_path):
    mod = worker()
    with pytest.raises(ValueError, match='overwrite'):
        mod.require_new_outputs(tmp_path / 'result.raw.npz', tmp_path / 'result.json',
                                tmp_path / 'config.json')


def test_main_preserves_model_contract_without_loading_sdk(tmp_path, monkeypatch):
    mod = worker()
    source = tmp_path / 'input.npz'
    write_input(source, region=np.ones(120, dtype=bool))
    monkeypatch.setattr(mod, 'runtime_paths', lambda config: {})
    row = np.r_[.8, .06, .02, .03, np.eye(3).ravel(), .1, .2, .6, -1.][None]
    def infer(points, region, paths, count, seed):
        assert points.shape == (120, 3) and region.all()
        return mod.serialize_graspnet(row), {'rows': row, 'nms_rows': row}, {
            'timing': {'model_load_s': .1, 'inference_s': .2}, 'resources': {},
            'model_inference_verified': True, 'sdk_collision_detection': True}
    monkeypatch.setattr(mod, 'infer_anygrasp', infer)
    output = tmp_path / 'result.json'
    assert mod.main(['--input', str(source), '--output', str(output),
                     '--external-config', str(tmp_path / 'config.json')]) == 0
    result = json.loads(output.read_text())
    assert result['backend'] == 'anygrasp'
    assert result['frame'] == 'color_optical_frame'
    assert result['grasp_frame'] == 'graspnet_parallel_jaw'
    assert result['execution_allowed'] is False
    assert result['physical_grasp_verified'] is False
    assert result['hand_model_validated'] is False
    assert result['convention']['approach_axis'] == '+X'
    assert result['candidates'][0]['width_m'] == .06
    with np.load(output.with_suffix('.raw.npz'), allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['rows'], row)
    with pytest.raises(FileExistsError):
        mod.main(['--input', str(source), '--output', str(output)])


def fake_session(tmp_path, monkeypatch):
    mod = worker()
    calls = dict(load=0, license=0, inputs=[])
    def check_license(path):
        calls['license'] += 1
        return calls.get('licensed', True)
    class Detector:
        def get_grasp(self, points, options):
            calls['inputs'].append(points.copy())
            assert options['collision_detection'] is True
            if calls.get('fail'):
                raise RuntimeError('private native license detail must not escape')
            row = np.r_[.8, .06, .02, .03, np.eye(3).ravel(), points[0], -1.][None]
            return SimpleNamespace(grasp_group_array=row)
    def create_detector(args):
        calls['load'] += 1
        assert Path(args.checkpoint_path) == tmp_path/'checkpoint.tar'
        return Detector()
    cuda = SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None)
    torch = SimpleNamespace(cuda=cuda, manual_seed=lambda _: None)
    class Group:
        def __init__(self, rows): self.grasp_group_array = rows
        def nms(self): return self
        def sort_by_score(self): return self
    monkeypatch.setitem(sys.modules, 'gsnet', SimpleNamespace(check_license=check_license, create_detector=create_detector))
    monkeypatch.setitem(sys.modules, 'graspnetAPI', SimpleNamespace(GraspGroup=Group))
    monkeypatch.setattr(mod, '_cuda', lambda _: torch)
    monkeypatch.setattr(mod, 'quiet_sdk_output', nullcontext)
    monkeypatch.setattr(mod, '_metrics', lambda *args: {'timing': {'total_s': .1}, 'resources': {}})
    paths = dict(anygrasp_python=Path(sys.executable), anygrasp_sdk_root=tmp_path,
                 anygrasp_checkpoint=tmp_path/'checkpoint.tar')
    return mod, mod.AnyGraspSession(paths), calls, paths


def test_warm_detector_reused_for_distinct_inputs_with_license_rechecked(tmp_path, monkeypatch):
    mod, session, calls, paths = fake_session(tmp_path, monkeypatch)
    session.warmup(); session.warmup()
    assert calls['load'] == 1 and calls['license'] == 1 and calls['inputs'] == []
    for index in (1, 2):
        source = tmp_path/f'input{index}.npz'
        write_input(source, region=np.ones(120, dtype=bool))
        with np.load(source, allow_pickle=False) as data:
            values = dict(data)
        values['points'][:, 0] = index*.01
        values['metadata'] = json.dumps(dict(frame='color_optical_frame', units='metres',
            request_id=f'visual-{index}', source_session='camera-session', seq=index))
        np.savez(source, **values)
        output = tmp_path/f'out{index}.json'
        reply = mod.publish_request(source, output, tmp_path/'config.json', paths, session=session,
            expected_digest=hashlib.sha256(source.read_bytes()).hexdigest(), request_id=f'ipc-{index}')
        result = json.loads(output.read_text())
        assert result['input_metadata']['seq'] == index
        assert result['runtime']['worker_request_id'] == f'ipc-{index}'
        assert result['timing']['model_load_s'] == 0
        assert result['candidates'][0]['T_camera_grasp'][0][3] == pytest.approx(index*.01)
        assert reply['output'] == str(output)
    assert calls['load'] == 1 and calls['license'] == 3
    assert len(calls['inputs']) == 2
    assert not np.array_equal(*calls['inputs'])


def test_request_license_failure_and_native_error_do_not_publish(tmp_path, monkeypatch):
    mod, session, calls, paths = fake_session(tmp_path, monkeypatch)
    session.warmup()
    source = tmp_path/'input.npz'; write_input(source)
    calls['licensed'] = False
    with pytest.raises(RuntimeError, match='license validation failed'):
        mod.publish_request(source, tmp_path/'failed.json', tmp_path/'config.json', paths, session=session)
    assert not (tmp_path/'failed.json').exists() and not calls['inputs']
    calls.update(licensed=True, fail=True)
    with pytest.raises(RuntimeError) as error:
        mod.publish_request(source, tmp_path/'error.json', tmp_path/'config.json', paths, session=session)
    assert str(error.value) == 'AnyGrasp inference failed (RuntimeError)'
    assert not (tmp_path/'error.json').exists()


def test_changed_input_digest_rejected_before_inference(tmp_path, monkeypatch):
    mod, session, calls, paths = fake_session(tmp_path, monkeypatch)
    source = tmp_path/'input.npz'; write_input(source)
    with pytest.raises(ValueError, match='input changed'):
        mod.publish_request(source, tmp_path/'out.json', tmp_path/'config.json', paths,
            session=session, expected_digest='wrong')
    assert calls['load'] == 0 and not calls['inputs']


def test_ipc_publication_is_exclusive(tmp_path):
    mod = worker()
    target = tmp_path/'response.json'
    mod._write_ipc(target, {'request_id': 'first'})
    with pytest.raises(FileExistsError):
        mod._write_ipc(target, {'request_id': 'second'})
    assert json.loads(target.read_text()) == {'request_id': 'first'}
