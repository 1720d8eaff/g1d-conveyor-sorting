"""Optical projection and input rejection for saved synthetic RGB-D only."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


path = Path(__file__).resolve().parents[1]/'tools/prepare_conveyor_grasp_cloud.py'
spec = importlib.util.spec_from_file_location('prepare_conveyor_grasp_cloud', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def capture():
    rgb = np.full((6, 8, 3), [200, 100, 20], dtype=np.uint8)
    return dict(rgb=rgb, depth=np.ones((6, 8), dtype=np.float32),
                camera_position=np.array([1., 2., 3.]), camera_rotation=np.eye(3), fovy_deg=90.)


def test_backprojection_and_optical_world_transform_match_opengl_pixel_centres():
    data = capture()
    clouds, metadata = module.prepare_arrays(**data)
    scene = clouds['scene_camera']
    np.testing.assert_allclose(scene['K'], [[3., 0., 3.5], [0., 3., 2.5], [0., 0., 1.]])
    np.testing.assert_allclose(scene['points'][0], [-3.5/3, -2.5/3, 1.], atol=1e-7)
    world = scene['points'] @ scene['T_world_camera'][:3, :3].T + scene['T_world_camera'][:3, 3]
    rows, cols = np.indices(data['depth'].shape)
    opengl = np.column_stack(((cols.ravel()+.5-4)/3, -(rows.ravel()+.5-3)/3, -np.ones(48)))
    np.testing.assert_allclose(world, opengl+data['camera_position'], atol=1e-7)
    np.testing.assert_allclose(scene['colors'][0], np.array([200, 100, 20])/255., atol=1e-7)
    assert scene['points'].dtype == scene['colors'].dtype == np.float32
    assert scene['frame'].item() == 'color_optical_frame'
    assert not scene['execution_allowed'].item()
    assert metadata['input_pixels_count'] == 48


def test_depth_holes_and_background_are_not_completed_into_object_cloud():
    data = capture()
    data['rgb'][:, 5:] = [0, 160, 0]
    data['depth'][1, 1] = np.nan
    data['depth'][1, 2] = 0.
    data['depth'][2, 1] = 5.
    clouds, metadata = module.prepare_arrays(**data)
    assert len(clouds['object_camera']['points']) == 27
    assert len(clouds['scene_camera']['points']) == 45
    assert (clouds['object_camera']['pixel_uv'][:, 0] < 5).all()
    assert clouds['object_camera']['region'].all()
    assert clouds['scene_camera']['region'].sum() == 27
    assert not metadata['surface_completion']


def test_context_keeps_every_target_pixel_and_samples_background_reproducibly():
    data = capture()
    data['rgb'] = np.full((120, 160, 3), [0, 160, 0], dtype=np.uint8)
    data['rgb'][20:35, 20:40] = [200, 100, 20]
    data['depth'] = np.ones((120, 160), dtype=np.float32)
    clouds, metadata = module.prepare_arrays(**data)
    context = clouds['context_camera']
    assert len(context['points']) == 12000
    assert context['region'].sum() == 300
    assert len(np.unique(context['pixel_uv'], axis=0)) == 12000
    target_pixels = set(map(tuple, context['pixel_uv'][context['region']]))
    assert target_pixels == set(map(tuple, clouds['object_camera']['pixel_uv']))
    again, _ = module.prepare_arrays(**data)
    np.testing.assert_array_equal(context['pixel_uv'], again['context_camera']['pixel_uv'])
    assert metadata['context_sampling']['random_seed'] == 42


@pytest.mark.parametrize('key,value', [
    ('depth', np.ones((5, 8), dtype=np.float32)),
    ('rgb', np.zeros((6, 8, 3), dtype=float)),
    ('camera_position', [np.nan, 0, 0]),
    ('camera_rotation', np.diag([1., 1., -1.])),
    ('camera_rotation', np.eye(3)*2),
    ('fovy_deg', 0), ('fovy_deg', 180), ('fovy_deg', np.nan),
])
def test_invalid_capture_rejected(key, value):
    data = capture()
    data[key] = value
    with pytest.raises(ValueError):
        module.prepare_arrays(**data)


def test_no_orange_component_rejected():
    data = capture()
    data['rgb'][:] = [0, 160, 0]
    with pytest.raises(ValueError, match='orange component'):
        module.prepare_arrays(**data)


def test_export_preserves_capture_time_and_never_overwrites(tmp_path):
    source = tmp_path/'12.20.npz'
    # Non-whitelisted simulator state must never be required or consumed.
    np.savez(source, **capture(), object_truth=np.array({'forbidden': True}, dtype=object))
    out = tmp_path/'out'
    metadata = module.export_capture(source, out)
    assert metadata['sim_timestamp_s'] == 12.2
    assert metadata['timestamp_source'] == 'input_filename_sim_time_rounded_0.01s'
    assert metadata['object_ground_truth_consumed'] is False
    with np.load(out/'object_camera.npz', allow_pickle=False) as saved:
        assert saved['sim_timestamp_s'].item() == 12.2
        assert saved['points'].shape == (48, 3)
        assert 'object_truth' not in saved.files
        import json
        worker_metadata = json.loads(str(saved['metadata'].item()))
        assert worker_metadata['frame'] == 'color_optical_frame'
        assert worker_metadata['sim_timestamp_s'] == 12.2
        assert worker_metadata['surface_completion'] is False
        assert worker_metadata['selection'] == 'object_camera'
    with pytest.raises(FileExistsError):
        module.export_capture(source, out)


def test_missing_capture_field_or_timestamp_rejected_without_output(tmp_path):
    missing = tmp_path/'12.20.npz'
    np.savez(missing, rgb=capture()['rgb'])
    with pytest.raises(ValueError, match='Missing RGB-D'):
        module.export_capture(missing, tmp_path/'missing_output')
    source = tmp_path/'unknown_timestamp.npz'
    np.savez(source, **capture())
    with pytest.raises(ValueError, match='numeric simulation-time filename'):
        module.export_capture(source, tmp_path/'time_output')
    assert not (tmp_path/'missing_output').exists()
    assert not (tmp_path/'time_output').exists()
