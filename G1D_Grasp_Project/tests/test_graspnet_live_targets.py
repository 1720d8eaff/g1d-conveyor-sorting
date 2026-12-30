"""Synthetic interface cases only; these records are never hardware calibration."""
import copy

import numpy as np
import pytest

from graspnet_offline.rh56h1_adapter import ROOT, read
from test_graspnet_rh56h1_adapter import bundle


def live_records():
    config = read(ROOT / 'config/cube_grasp.json')
    config['T_torso_color_optical'] = np.eye(4).tolist()
    cal = read(ROOT / 'config/rh56h1_candidate_adapter.json')
    for key in ('camera', 'tcp', 'hand_geometry'):
        cal[key].update(status='verified', evidence='SYNTHETIC TEST ONLY')
    cal['camera']['T_parent_child'] = np.eye(4).tolist()
    cal['tcp'].update(T_parent_child=np.eye(4).tolist(),
                      candidate_width_range_m=[.025, .066],
                      candidate_depth_range_m=[.01, .04])
    cube = dict(color='yellow', center_m=[.1, .2, .5], edge_m=.04, yaw_rad=0.)
    scene = {name: dict(center_xyz_m=[.4, 0., .1], yaw_rad=0.)
             for name in ('work_table', 'support_table')}
    observation = dict(selected_color='yellow', cubes=[copy.deepcopy(cube)],
                       scene=copy.deepcopy(scene), settings_sha256='synthetic-settings')
    b = bundle(.064)
    b['source_observation'] = dict(schema='g1d_grasp_source_observation_v1',
        snapshot='/synthetic/frame', captured_unix_s=1000.,
        camera_serial=cal['camera']['serial'], color='yellow', frame_id='torso_link',
        cube=cube, cubes=[copy.deepcopy(cube)], scene=scene,
        settings_sha256='synthetic-settings', calibration_verified=True,
        camera_to_torso_status='verified', T_torso_camera=np.eye(4).tolist(),
        geometry_rejected={}, missing_fields=[])
    return b, cal, observation, config


def test_source_camera_must_match_active_scene_calibration_not_just_adapter():
    from cube_grasp.graspnet_targets import graspnet_options
    b, cal, obs, config = live_records()
    with pytest.raises(ValueError, match='active scene camera'):
        graspnet_options(b, cal, obs, config, now=1010., scene_camera_serial='other-camera')
    with pytest.raises(ValueError, match='active scene camera'):
        graspnet_options(b, cal, obs, config, now=1010., scene_camera_serial=None)


def test_keeps_directed_pregrasp_and_projects_cube_width_for_oblique_grasp():
    from cube_grasp.graspnet_targets import graspnet_options
    b, cal, observed, config = live_records()
    root_half = 2**-.5
    b['candidates'][0]['rotation_matrix'] = [
        [root_half, -root_half, 0.], [root_half, root_half, 0.], [0., 0., 1.]]
    before = copy.deepcopy((b, cal, observed, config))
    option, = graspnet_options(b, cal, observed, config, now=1010., scene_camera_serial=cal['camera']['serial'])
    assert option['object_width_m'] == pytest.approx(.0565685424949238)
    np.testing.assert_allclose(option['pregrasp']['position_m'],
                               [.0646446609406726, .1646446609406726, .5])
    np.testing.assert_allclose(option['position_m'], [.1, .2, .5])
    np.testing.assert_allclose(option['quaternion_xyzw'], [0., 0., .38268343236509, .923879532511287])
    assert option['pregrasp']['quaternion_xyzw'] == option['quaternion_xyzw']
    assert (b, cal, observed, config) == before


@pytest.mark.parametrize('age', [301., -1.])
def test_new_plan_rejects_stale_or_future_source(age):
    from cube_grasp.graspnet_targets import graspnet_options
    b, cal, obs, config = live_records()
    with pytest.raises(ValueError, match='source.*time|stale'):
        graspnet_options(b, cal, obs, config, now=1000.+age, scene_camera_serial=cal['camera']['serial'])


def test_saved_plan_can_recheck_frozen_source_but_not_changed_scene():
    from cube_grasp.graspnet_targets import graspnet_options
    b, cal, obs, config = live_records()
    assert len(graspnet_options(b, cal, obs, config, now=2000., require_fresh_source=False, scene_camera_serial=cal['camera']['serial'])) == 1
    obs['cubes'][0]['center_m'][0] += .02
    with pytest.raises(ValueError, match='moved'):
        graspnet_options(b, cal, obs, config, now=2000., require_fresh_source=False, scene_camera_serial=cal['camera']['serial'])


@pytest.mark.parametrize('part', ['camera', 'tcp', 'hand_geometry'])
def test_unverified_mapping_or_hand_geometry_cannot_supply_live_targets(part):
    from cube_grasp.graspnet_targets import graspnet_options
    b, cal, obs, config = live_records()
    cal[part]['status'] = 'unverified'
    with pytest.raises(ValueError, match=part):
        graspnet_options(b, cal, obs, config, now=1010., scene_camera_serial=cal['camera']['serial'])


@pytest.mark.parametrize('change', ['serial', 'transform', 'missing', 'ambiguous', 'table'])
def test_source_binding_cannot_be_replaced_by_a_different_frame(change):
    from cube_grasp.graspnet_targets import graspnet_options
    b, cal, obs, config = live_records()
    source = b['source_observation']
    if change == 'serial':
        source['camera_serial'] = 'different-camera'
    elif change == 'transform':
        source['T_torso_camera'][0][3] = .01
    elif change == 'missing':
        source['captured_unix_s'] = None
    elif change == 'ambiguous':
        source['geometry_rejected']['yellow'] = 'multiple fragments'
    else:
        source['scene']['work_table']['center_xyz_m'][0] += .02
    with pytest.raises(ValueError):
        graspnet_options(b, cal, obs, config, now=1010., scene_camera_serial=cal['camera']['serial'])


@pytest.mark.parametrize('change', ['collision', 'aperture', 'geometry_proxy'])
def test_rejected_or_too_narrow_candidate_does_not_become_live_target(change):
    from cube_grasp.graspnet_targets import graspnet_options
    b, cal, obs, config = live_records()
    candidate = b['candidates'][0]
    if change == 'collision':
        candidate['checks']['observed_cloud_collision'] = True
    elif change == 'aperture':
        candidate['width_m'] = .035
    else:
        candidate['source'] = 'cube_geometry_side_proxy'
    with pytest.raises(ValueError, match='no usable'):
        graspnet_options(b, cal, obs, config, now=1010., scene_camera_serial=cal['camera']['serial'])
