"""File-only model boundary: reject corrupt geometry and preserve native axes."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def worker():
    path = Path(__file__).resolve().parents[1] / 'tools' / 'run_grasp_backend.py'
    assert path.exists(), 'independent offline model worker is missing'
    spec = importlib.util.spec_from_file_location('grasp_backend_worker', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_input_rejects_nonfinite_and_wrong_color_count(tmp_path):
    mod = worker()
    p = tmp_path / 'input.npz'
    points = np.zeros((120, 3)); points[:, 2] = .5
    colors = np.ones((120, 3)) * .5
    np.savez(p, points=points, colors=colors)
    actual, rgb = mod.load_input(p)
    np.testing.assert_array_equal(actual, points)
    np.testing.assert_array_equal(rgb, colors)
    points[0, 0] = np.nan
    np.savez(p, points=points, colors=colors)
    with pytest.raises(ValueError, match='finite'):
        mod.load_input(p)
    np.savez(p, points=np.zeros((120, 3)), colors=colors[:119])
    with pytest.raises(ValueError, match='colors'):
        mod.load_input(p)


def test_graspgenx_preserves_native_pose_and_has_no_invented_width():
    mod = worker()
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [.13, -.02, .7]
    result = mod.serialize_graspgenx(pose[None], np.array([.83]))
    np.testing.assert_allclose(result[0]['T_camera_grasp'], pose)
    assert result[0]['width_m'] is None
    assert result[0]['depth_m'] is None
    assert result[0]['score'] == .83
    pose[0, 0] = 2
    with pytest.raises(ValueError, match='rotation'):
        mod.serialize_graspgenx(pose[None], np.array([.83]))


def test_graspnet_dimensions_and_gripper_origin_are_preserved():
    mod = worker()
    row = np.zeros(17)
    row[:4] = [.7, .06, .02, .03]
    row[4:13] = np.eye(3).ravel()
    row[13:16] = [.1, .2, .5]
    result = mod.serialize_graspnet(row[None])
    assert result[0]['width_m'] == .06
    assert result[0]['depth_m'] == .03
    np.testing.assert_allclose(np.array(result[0]['T_camera_grasp'])[:3, 3], row[13:16])
    row[1] = -1
    with pytest.raises(ValueError, match='dimensions'):
        mod.serialize_graspnet(row[None])


def test_output_paths_cannot_replace_source_or_runtime_config(tmp_path):
    mod = worker()
    source = tmp_path / 'cloud.raw.npz'
    config = tmp_path / 'runtime.json'
    with pytest.raises(ValueError, match='overwrite'):
        mod.validate_output_paths(source, tmp_path / 'cloud.json', config)
    with pytest.raises(ValueError, match='overwrite'):
        mod.validate_output_paths(source, config, config)
    with pytest.raises(ValueError, match='JSON'):
        mod.validate_output_paths(source, tmp_path / 'result.npz', config)
    mod.validate_output_paths(source, tmp_path / 'result.json', config)


def test_declared_input_frame_cannot_be_relabelled_as_camera(tmp_path):
    import json
    mod = worker()
    p = tmp_path / 'input.npz'
    cloud = np.zeros((120, 3), dtype=np.float32)
    np.savez(p, points=cloud, colors=cloud,
             metadata=json.dumps({'frame': 'world', 'units': 'metres'}))
    with pytest.raises(ValueError, match='frame'):
        mod.load_input(p)


def test_worker_axes_match_source_bound_hand_adapter():
    from g1_move.grasp_hand import SOURCE_CONVENTIONS
    mod = worker()
    for backend, (_, approach, closing, _) in SOURCE_CONVENTIONS.items():
        result = mod.convention_for_backend(backend)
        assert result['approach_axis'] == approach
        assert result['closing_axis'] == closing
