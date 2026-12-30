"""Exercise the production target binding and trajectory math without devices."""
import ast
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_cube_localization import CUBE_MODE, NETWORK_MODE, camera_center
from g1_move.conveyor_predictive_grasp import ThreeFrameTrack, LockedTrajectory


def prepare(*args, **kwargs):
    path = Path(__file__).parents[1]/'tools/run_conveyor_predictive_grasp.py'
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'prepare_localized_candidates')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['prepare_localized_candidates'](*args, **kwargs)


def fixture():
    I = np.eye(4).tolist()
    config = dict(conveyor_localization_mode=CUBE_MODE, conveyor_grasp_bias_frame='AGV_link',
        conveyor_grasp_base_forward_offset_m=-.0155, conveyor_grasp_base_left_offset_m=.04,
        conveyor_grasp_upward_offset_m=.02, lift_reference_m=.15)
    taught = dict(height_m=.815, rotation=np.eye(3).tolist())
    request = dict(status='ready', source_session='s', camera_serial='cam', seq=3,
        observed_object_center_camera_m=[.42,.12,.8], T_torso_camera=I,
        recognition_roi={'revision': 0}, object_width_m=.05,
        region_observation=dict(accepted=True, cube_geometry_shadow=dict(status='available',
            source_session='s', camera_serial='cam', seq=3,
            full_footprint_within_observed_hull=True, frame_id='color_optical_frame',
            position_definition='cube_geometric_center_shadow_not_active_target',
            geometric_center_camera_m=[.4,.1,.8])))
    target = dict(mapping=dict(T_grasp_tcp_derived=I))
    profile = dict(schema_version=1, kind=CUBE_MODE, experimental=True,
        physical_calibration_verified=False, frame_id='AGV_link', tcp_link='left_grasp_tcp',
        center_definition='cube_geometric_center',
        offset_semantics='total_tcp_minus_cube_center_includes_existing_bias',
        offset_agv_xy_m=[.00934,.0177], context=dict(taught_profile=deepcopy(taught),
            bias_frame='AGV_link', bias_agv_m=[-.0155,.04,.02], camera_serial='cam',
            T_torso_camera=I, recognition_roi={'revision':0}, object_width_m=.05,
            lift_reference_m=.15, T_grasp_tcp=I))
    track = dict(localization_mode=CUBE_MODE, confirmation_frame_id='AGV_link',
        position_definition='cube_geometric_center', samples=[dict(
            position_definition='cube_geometric_center', camera_pose_evidence={'board_clock_id':'boot'})])
    candidates = [dict(id=i, position_m=np.array([.4+x,.13,.815]), rotation=np.eye(3), score=.9-i*.1)
                  for i,x in enumerate([-.025,.035])]
    return target, request, track, np.eye(4), candidates, config, taught, profile


def call(f):
    return prepare(*f[:7], cube_profile=f[7], board_clock_id='boot')


def test_candidate_jitter_removed_without_changing_taught_pose_or_double_bias():
    f = fixture()
    original = deepcopy(f[4])
    center, candidates, evidence = call(f)
    assert center == pytest.approx([.4,.1,.8])
    assert len(candidates) == 1
    assert candidates[0]['id'] == original[0]['id']
    assert evidence['equivalent_candidates_collapsed'] == 1
    assert len(evidence['candidates']) == 2
    for old, new in zip(original, candidates):
        assert new['position_m'] == pytest.approx([.40934,.1177,.815])
        np.testing.assert_array_equal(new['rotation'], old['rotation'])
        assert new['score'] == old['score']
    for old, unchanged in zip(original, f[4]):
        np.testing.assert_array_equal(old['position_m'], unchanged['position_m'])
    assert evidence['existing_bias_included_once'] is True
    assert evidence['physical_calibration_verified'] is False


@pytest.mark.parametrize('speed_cm_s', [0., 1.5, 4., 20.])
def test_one_center_definition_survives_confirmation_replanning_and_trajectory_lock(speed_cm_s):
    f = fixture()
    reference, candidates, _ = call(f)
    track = ThreeFrameTrack('s','cam',speed_cm_s,horizontal_only=True,manual_direction='robot_right')
    velocity = np.array([0.,-speed_cm_s/100.,0.])
    for i, t in enumerate([10.,10.2,10.4], 4):
        observation = deepcopy(f[1])
        observation['seq'] = i
        geometry = observation['region_observation']['cube_geometry_shadow']
        geometry['seq'] = i
        geometry['geometric_center_camera_m'] = (reference+velocity*(t-10.)).tolist()
        # A changing visible subset must not perturb the active cube trajectory.
        observation['observed_object_center_camera_m'] = [i*.1,-i*.07,.9]
        assert track.observe('s','cam',i,t,camera_center(observation,CUBE_MODE))
    assert track.ready
    locked = LockedTrajectory(track,np.asarray(candidates[0]['position_m'])-reference,fixed_tcp_z_m=.815)
    future = locked.estimate(11.4)
    assert future['tcp_m'][:2] == pytest.approx((reference+velocity*1.4)[:2]+[.00934,.0177])
    assert future['tcp_m'][2] == .815


def test_network_route_retains_original_center_and_candidate_identity():
    f = list(fixture())
    f[5] = {}
    f[2] = {}
    f[1]['region_observation'] = None
    center,candidates,evidence = call(f)
    assert center == pytest.approx([.42,.12,.8])
    assert candidates is f[4]
    assert evidence['localization_mode'] == NETWORK_MODE


@pytest.mark.parametrize('change', ['mode','definition','row_definition','boot','geometry','profile_bias'])
def test_mixed_center_frames_or_calibration_cannot_silently_execute(change):
    f = fixture()
    if change == 'mode': f[2]['localization_mode'] = NETWORK_MODE
    if change == 'definition': f[2]['position_definition'] = 'visible_point_cloud_centroid'
    if change == 'row_definition': f[2]['samples'][0]['position_definition'] = 'visible_point_cloud_centroid'
    if change == 'boot': f[2]['samples'][0]['camera_pose_evidence']['board_clock_id'] = 'old'
    if change == 'geometry': f[1]['region_observation']['cube_geometry_shadow']['status'] = 'unavailable'
    if change == 'profile_bias': f[5]['conveyor_grasp_base_left_offset_m'] += .001
    with pytest.raises(ValueError): call(f)
