import json

import numpy as np
import pytest
from PIL import Image


def snapshot(tmp_path, *, cubes=((278, 215),), belt=True, seq=10, hue='yellow'):
    rgb = np.full((480, 640, 3), 190, np.uint8)
    depth = np.full((480, 640), 900, np.uint16)
    if belt:
        rgb[160:330, 90:550] = [0, 170, 0]
        depth[160:330, 90:550] = 700
    for x, y in cubes:
        rgb[y:y+46, x:x+46] = [255, 255, 0] if hue == 'yellow' else [0, 0, 255]
        depth[y:y+46, x:x+46] = 650
    Image.fromarray(rgb).save(tmp_path/'color.png')
    Image.fromarray(depth).save(tmp_path/'depth_raw.png')
    metadata = {'source_session': 'test-stream', 'seq': seq,
                'color_shape': [480, 640, 3], 'depth_shape': [480, 640],
                'depth_scale_m_per_unit': .001, 'camera_serial': 'test-camera',
                'color_intrinsics': {'fx': 600., 'fy': 600., 'ppx': 320., 'ppy': 240., 'coeffs': [0.]*5},
                'depth_timestamp_ms': 123456., 'depth_timestamp_domain': 'timestamp_domain.global_time'}
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    return metadata


def test_yellow_cube_uses_same_frame_belt_and_top_fit_without_anygrasp_offset(tmp_path):
    from g1_move.conveyor_manual_cube import read_manual_cube_target
    snapshot(tmp_path)
    result = read_manual_cube_target(tmp_path)
    assert result['status'] == 'ready', result
    assert result['source_mode'] == 'manual_cube_geometry_taught_orientation'
    assert result['sample_id'] == 'test-stream:10'
    assert result['seq'] == 10
    assert result['width_m'] == pytest.approx(.0495)
    assert result['observed_top_center_camera_m'][2] == pytest.approx(.650, abs=.001)
    assert result['target_camera_m'][2] == pytest.approx(.67475, abs=.001)
    assert result['target_definition'] == 'cube_geometric_center_not_grasp_tcp'
    assert result['execution_allowed'] is False
    assert result['freshness_verified'] is False
    assert 'T_camera_grasp' not in result


@pytest.mark.parametrize('kwargs', [{'cubes': ()}, {'belt': False},
                                    {'cubes': ((180, 215), (380, 215))},
                                    {'cubes': ((570, 215),)}, {'hue': 'blue'}])
def test_absent_ambiguous_outside_belt_and_other_color_wait(tmp_path, kwargs):
    from g1_move.conveyor_manual_cube import read_manual_cube_target
    snapshot(tmp_path, **kwargs)
    result = read_manual_cube_target(tmp_path)
    assert result['status'] == 'waiting'
    assert result['target_camera_m'] is None
    assert result['execution_allowed'] is False


def test_explicit_color_and_transform_preserve_camera_target(tmp_path):
    from g1_move.conveyor_manual_cube import read_manual_cube_target
    snapshot(tmp_path, hue='blue')
    transform = np.eye(4)
    transform[:3, 3] = [.1, .2, .3]
    result = read_manual_cube_target(tmp_path, color='blue', camera_to_torso=transform)
    assert result['status'] == 'ready', result
    assert np.allclose(result['target_torso_m'], np.array(result['target_camera_m'])+[.1, .2, .3])


def test_explicit_placement_roi_does_not_relax_belt_detector_or_pick_outside_target(tmp_path):
    from g1_move.conveyor_manual_cube import read_manual_cube_target
    snapshot(tmp_path)
    result = read_manual_cube_target(tmp_path, placement_roi=[90, 160, 250, 330])
    assert result['status'] == 'waiting'
    assert result['target_camera_m'] is None


@pytest.mark.parametrize('field,value', [('seq', True), ('source_session', ''),
                                         ('depth_scale_m_per_unit', float('nan'))])
def test_malformed_frame_metadata_waits_without_mechanical_error(tmp_path, field, value):
    from g1_move.conveyor_manual_cube import read_manual_cube_target
    metadata = snapshot(tmp_path)
    metadata[field] = value
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    result = read_manual_cube_target(tmp_path)
    assert result['status'] == 'waiting'
    assert result['target_camera_m'] is None


def test_no_cached_target_survives_a_new_empty_frame(tmp_path):
    from g1_move.conveyor_manual_cube import read_manual_cube_target
    snapshot(tmp_path)
    assert read_manual_cube_target(tmp_path)['status'] == 'ready'
    snapshot(tmp_path, cubes=(), seq=11)
    result = read_manual_cube_target(tmp_path)
    assert result['status'] == 'waiting'
    assert result['sample_id'] == 'test-stream:11'
    assert result['target_camera_m'] is None
