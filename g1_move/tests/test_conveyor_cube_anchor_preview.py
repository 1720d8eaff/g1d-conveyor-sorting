"""Device-free target-definition comparisons; no execution candidates emitted."""
from copy import deepcopy
import json

import numpy as np
import pytest

from g1_move.conveyor_cube_anchor_preview import build_cube_anchor_preview


def case():
    identity = dict(source_session='session', camera_serial='camera', seq=12)
    geometry = dict(identity, status='available', frame_id='color_optical_frame',
        position_definition='cube_geometric_center_shadow_not_active_target',
        full_footprint_within_observed_hull=True, geometric_center_camera_m=[.02, .04, .5])
    mount = np.eye(4); mount[:3, 3] = [.1, .2, .3]
    paired = np.array([[0., -1., 0., 1.], [1., 0., 0., 2.], [0., 0., 1., 3.], [0., 0., 0., 1.]])
    request = dict(identity, status='ready', request_id='request', sample_id='session:12',
        T_torso_camera=mount.tolist(), region_observation=dict(accepted=True, cube_geometry_shadow=geometry))
    source, active = [], []
    for i, origin in enumerate(([.2, .3, .6], [.1, .4, .9])):
        raw = np.eye(4); raw[:3, 3] = origin
        source.append(dict(id=i, pose_adaptation=dict(T_torso_effective_grasp=raw.tolist())))
        mapped = paired[:3, :3]@raw[:3, 3]+paired[:3, 3]
        active.append(dict(id=i, position_m=[mapped[0]-.01, mapped[1]+.04, .815],
                           rotation=np.diag([1., -1., -1.]).tolist()))
    target = dict(identity, status='ready', request_id='request', sample_id='session:12',
        pose_mapping_strategy='taught_reference_se3', planning_candidates=source,
        region_observation=deepcopy(request['region_observation']))
    evidence = dict(identity, same_frame_bound=True, time_semantics='board_receipt_not_exposure',
                    method='interpolated_measured_receipts', board_clock_id='boot', frame_receipt_monotonic_s=100.)
    return dict(target=target, request=request, T_agv_torso=paired.tolist(),
                transform_evidence=evidence, candidates=active)


def assert_nonexecutable(result):
    assert result['execution_allowed'] is False
    assert result['applied_to_motion'] is False
    assert result['physical_calibration_verified'] is False
    assert result['hardware_commands_sent'] == 0
    assert 'candidates' not in result


def test_rotated_translated_camera_center_preserves_fixed_R_Z_and_removes_origin_variation():
    result = build_cube_anchor_preview(**case())
    assert result['status'] == 'available'
    assert result['cube_center_agv_m'] == pytest.approx([.76, 2.12, 3.8])
    assert result['active_offset_agv_xy_m'] == pytest.approx([-.01, .04])
    for row in result['comparisons']:
        assert row['cube_preview_tcp_agv_m'] == pytest.approx([.75, 2.16, .815])
        assert row['retained_rotation_agv'] == np.diag([1., -1., -1.]).tolist()
        assert row['preview_minus_active_tcp_agv_m'][2] == 0.
    assert result['transform_evidence']['time_semantics'] == 'board_receipt_not_exposure'
    assert_nonexecutable(result)


def test_nonzero_mount_rotation_is_applied_once():
    value = case()
    value['request']['T_torso_camera'] = [[1.,0.,0.,.1],[0.,0.,-1.,.2],[0.,1.,0.,.3],[0.,0.,0.,1.]]
    result = build_cube_anchor_preview(**value)
    assert result['status'] == 'available'
    assert result['cube_center_agv_m'] == pytest.approx([1.3, 2.12, 3.34])


def test_existing_total_offset_is_not_doubled_by_tool_or_bias_metadata():
    value = case()
    value['target']['mapping'] = {'T_grasp_tcp_derived': [[1,0,0,.4],[0,1,0,.5],[0,0,1,.6],[0,0,0,1]]}
    value['target']['grasp_bias'] = {'total_offset_agv_m': [.1, .2, .3]}
    value['request']['recorded_bias_agv_xy_m'] = [.8, .9]
    result = build_cube_anchor_preview(**value)
    assert result['comparisons'][0]['cube_preview_tcp_agv_m'] == pytest.approx([.75, 2.16, .815])
    assert_nonexecutable(result)


def test_distinct_active_and_paired_transforms_are_separated_not_mislabelled_as_center_change():
    value = case()
    active = np.array(value['T_agv_torso']); active[:2, 3] -= .1
    value['candidate_T_agv_torso'] = active.tolist()
    for row in value['candidates']:
        row['position_m'][:2] = (np.array(row['position_m'][:2])-.1).tolist()
    result = build_cube_anchor_preview(**value)
    assert result['status'] == 'available'
    assert result['transform_comparison']['same_transform'] is False
    assert result['transform_comparison']['translation_delta_m'] == pytest.approx([.1,.1,0.])
    assert result['active_offset_agv_xy_m'] == pytest.approx([-.01,.04])
    for row in result['comparisons']:
        assert row['cube_preview_tcp_agv_m'] == pytest.approx([.75,2.16,.815])
        assert row['transform_delta_agv_m'] == pytest.approx([.1,.1,0.])
        split=np.array(row['center_definition_delta_agv_m'])+row['transform_delta_agv_m']
        assert row['preview_minus_active_tcp_agv_m'][:2] == pytest.approx(split[:2])


def test_inputs_and_detached_evidence_are_never_mutated():
    value=case(); before=deepcopy(value)
    result=build_cube_anchor_preview(**value)
    assert value == before
    result['comparisons'][0]['retained_rotation_agv'][0][0]=99
    result['transform_evidence']['method']='modified'
    assert value == before
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('owner', ['target','transform_evidence','request_geometry','target_geometry'])
@pytest.mark.parametrize('key,value', [('source_session','other'),('camera_serial','other'),('seq',13)])
def test_any_frame_identity_mismatch_is_unavailable(owner,key,value):
    args=case()
    row=(args['request' if owner=='request_geometry' else 'target']['region_observation']['cube_geometry_shadow']
         if owner.endswith('_geometry') else args[owner])
    row[key]=value
    result=build_cube_anchor_preview(**args)
    assert result['status']=='unavailable'
    assert result['comparisons']==[]
    assert_nonexecutable(result)


@pytest.mark.parametrize('change', ['missing_geometry','unavailable','unaccepted','no_hull','copied_center_mismatch',
    'not_bound','exposure_claim','bad_sample_id','bool_seq','bad_request_id','legacy_mapping'])
def test_missing_or_unsupported_evidence_never_falls_back(change):
    args=case();region=args['request']['region_observation'];shadow=region['cube_geometry_shadow']
    if change=='missing_geometry': del region['cube_geometry_shadow']
    elif change=='unavailable': shadow['status']='unavailable'
    elif change=='unaccepted': region['accepted']=False
    elif change=='no_hull': shadow['full_footprint_within_observed_hull']=False
    elif change=='copied_center_mismatch': args['target']['region_observation']['cube_geometry_shadow']['geometric_center_camera_m'][0]+=.01
    elif change=='not_bound': args['transform_evidence']['same_frame_bound']=False
    elif change=='exposure_claim': args['transform_evidence']['time_semantics']='camera_exposure'
    elif change=='bad_sample_id': args['target']['sample_id']='session:99'
    elif change=='bool_seq': args['transform_evidence']['seq']=True
    elif change=='bad_request_id': args['target']['request_id']='different'
    elif change=='legacy_mapping': args['target']['pose_mapping_strategy']='legacy_fixed'
    result=build_cube_anchor_preview(**args)
    assert result['status']=='unavailable'
    assert result['comparisons']==[]
    assert_nonexecutable(result)


@pytest.mark.parametrize('change', ['nan_center','negative_depth','bad_shape','nonrigid_transform','reflection',
    'nan_active_transform','nan_tcp','bad_R','missing_raw','unknown_id','duplicate_id','empty_candidates',
    'unequal_offset','unequal_Z','unequal_R','invalid_extra_evidence'])
def test_invalid_numeric_or_candidate_data_returns_unavailable(change):
    args=case()
    if change=='nan_center': args['request']['region_observation']['cube_geometry_shadow']['geometric_center_camera_m'][0]=float('nan')
    elif change=='negative_depth': args['request']['region_observation']['cube_geometry_shadow']['geometric_center_camera_m'][2]=-.5
    elif change=='bad_shape': args['T_agv_torso']=[1,2,3]
    elif change=='nonrigid_transform': args['T_agv_torso'][3][0]=1.
    elif change=='reflection': args['T_agv_torso'][2][2]=-1.
    elif change=='nan_active_transform':
        args['candidate_T_agv_torso']=deepcopy(args['T_agv_torso']);args['candidate_T_agv_torso'][0][0]=float('inf')
    elif change=='nan_tcp': args['candidates'][0]['position_m'][0]=float('nan')
    elif change=='bad_R': args['candidates'][0]['rotation'][0][0]=2.
    elif change=='missing_raw': del args['target']['planning_candidates'][0]['pose_adaptation']
    elif change=='unknown_id': args['candidates'][0]['id']=88
    elif change=='duplicate_id': args['target']['planning_candidates'][1]['id']=0
    elif change=='empty_candidates': args['candidates']=[]
    elif change=='unequal_offset': args['candidates'][1]['position_m'][0]+=.01
    elif change=='unequal_Z': args['candidates'][1]['position_m'][2]+=.01
    elif change=='unequal_R': args['candidates'][1]['rotation']=np.eye(3).tolist()
    elif change=='invalid_extra_evidence': args['transform_evidence']['frame_receipt_monotonic_s']=float('nan')
    result=build_cube_anchor_preview(**args)
    assert result['status']=='unavailable'
    assert result['comparisons']==[]
    assert_nonexecutable(result)
