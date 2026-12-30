"""The narrow quality combination must preserve normal/successful attempts."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from g1_move.conveyor_candidate_consistency import evaluate_candidate_consistency


def fixture():
    identity=dict(request_id='request',source_session='session',seq=7,
                  sample_id='session:7',camera_serial='camera')
    shadow=dict(status='unavailable',diagnostic_only=True,frame_id='color_optical_frame',
                reason='cube_shadow_fit_unavailable',diagnostic_error='ValueError: top face is incomplete',
                source_session='session',seq=7,camera_serial='camera')
    target=dict(**identity,status='ready',object_width_m=.0495,
                planning_candidates=[dict(id=5,rank=.865)],
                region_observation=dict(accepted=True,
                    scope='same_frame_color_cluster_associated_green_support',cube_geometry_shadow=shadow))
    network=dict(backend='anygrasp',frame='color_optical_frame',input_metadata=deepcopy(identity),
                 candidates=[dict(id=5,score=.00649)])
    request=dict(**identity,object_width_m=.0495,input_metadata=deepcopy(identity))
    return target,network,request


def test_only_combination_requests_fresh_observation_without_mutation():
    inputs=fixture()
    before=deepcopy(inputs)
    report=evaluate_candidate_consistency(*inputs)
    assert report['status']=='reobserve'
    assert report['assessment_only'] is True
    assert report['execution_allowed'] is False
    assert report['motion_target_unchanged'] is True
    assert report['evidence']['raw_score_threshold']==.01
    assert report['evidence']['point_count_threshold_used'] is False
    assert report['evidence']['depth_ratio_threshold_used'] is False
    assert report['evidence']['input_content_revalidated'] is False
    assert inputs==before
    json.dumps(report,allow_nan=False)


@pytest.mark.parametrize('changed',['multiple','normal_score','size_mismatch','surface_available'])
def test_any_missing_condition_preserves_existing_candidate_flow(changed):
    target,network,request=fixture()
    shadow=target['region_observation']['cube_geometry_shadow']
    if changed=='multiple':
        target['planning_candidates'].append(dict(id=6,rank=.1))
        network['candidates'].append(dict(id=6,score=.005))
    elif changed=='normal_score':network['candidates'][0]['score']=.1
    elif changed=='size_mismatch':shadow['diagnostic_error']='ValueError: measured cube size disagrees with top/table height'
    else:shadow.update(status='available',reason='top_fit_and_observed_footprint_supported',diagnostic_error=None)
    result=evaluate_candidate_consistency(target,network,request)
    assert result['status']=='pass'
    assert result['request_new_observation'] is False


def test_existing_general_geometry_failure_and_weak_depth_alone_are_not_new_gates():
    target,network,request=fixture()
    target['region_observation'].update(color_pixels=2000,valid_color_depth_points=2,
                                      region_points=2,local_valid_depth_fraction=.001)
    target['region_observation']['cube_geometry_shadow']['diagnostic_error']='ValueError: measured cube size disagrees with top/table height'
    assert evaluate_candidate_consistency(target,network,request)['status']=='pass'


@pytest.mark.parametrize('score,expected',[(0.,'reobserve'),(.01,'reobserve'),(.010001,'pass'),(1.3,'pass')])
def test_score_is_raw_threshold_not_probability(score,expected):
    target,network,_=fixture()
    network['candidates'][0]['score']=score
    assert evaluate_candidate_consistency(target,network)['status']==expected


@pytest.mark.parametrize('width,expected',[(.04,'reobserve'),(.06,'reobserve'),(.0399,'unavailable'),(.061,'unavailable')])
def test_scope_is_existing_four_to_six_cm_cube_only(width,expected):
    target,network,_=fixture()
    target['object_width_m']=width
    assert evaluate_candidate_consistency(target,network)['status']==expected


@pytest.mark.parametrize('change',[
    'network_sequence','target_sample_id','request_metadata','shadow_sequence',
    'missing_shadow','score_nan','score_bool','score_negative','duplicate_raw_id',
    'missing_raw_id','planning_bool_id','request_width','wrong_backend',
    'bad_region','missing_reason','error_not_text','duplicate_planning_id'])
def test_bad_or_missing_evidence_is_unavailable_not_pass(change):
    target,network,request=fixture()
    shadow=target['region_observation']['cube_geometry_shadow']
    if change=='network_sequence':network['input_metadata']['seq']=8
    elif change=='target_sample_id':target['sample_id']='other:7'
    elif change=='request_metadata':request['input_metadata']['seq']=9
    elif change=='shadow_sequence':shadow['seq']=8
    elif change=='missing_shadow':target['region_observation'].pop('cube_geometry_shadow')
    elif change=='score_nan':network['candidates'][0]['score']=float('nan')
    elif change=='score_bool':network['candidates'][0]['score']=True
    elif change=='score_negative':network['candidates'][0]['score']=-.01
    elif change=='duplicate_raw_id':network['candidates'].append(dict(id=5,score=.1))
    elif change=='missing_raw_id':network['candidates'][0]['id']=6
    elif change=='planning_bool_id':target['planning_candidates'][0]['id']=True
    elif change=='request_width':request['object_width_m']=.05
    elif change=='wrong_backend':network['backend']='graspnet'
    elif change=='bad_region':target['region_observation']['accepted']=False
    elif change=='missing_reason':shadow.pop('reason')
    elif change=='error_not_text':shadow['diagnostic_error']=3
    elif change=='duplicate_planning_id':target['planning_candidates'].append(dict(id=5))
    result=evaluate_candidate_consistency(target,network,request)
    assert result['status']=='unavailable'
    assert result['request_new_observation'] is False


@pytest.mark.parametrize('target,network',[(None,{}),({},None),([],[]),({'status':'blocked'}, {})])
def test_invalid_records_never_raise_or_pass(target,network):
    assert evaluate_candidate_consistency(target,network)['status']=='unavailable'


@pytest.mark.parametrize('run,observation,expected',[
    ('web_grasp_20261113_100954_aa9fa42e','observation_0001','pass'),
    ('web_grasp_20261113_104036_b7ee0a32','observation_0001','pass'),
    ('web_grasp_20261113_104234_604cca86','observation_0001','reobserve'),
    ('web_grasp_20261110_100714_70edbcff','observation_0003','pass'),
    ('web_grasp_20261110_100936_d8e95f4f','observation_0001','pass'),
])
def test_saved_field_observations_preserve_known_successes(run,observation,expected):
    # Optional local evidence replay. Missing archived field files do not make
    # the portable synthetic regression depend on a robot or developer machine.
    folder=Path(__file__).resolve().parents[1]/'runs/hardware_baseline_20261026'/run/observation
    if not (folder/'real_target.json').is_file() or not (folder/'network.json').is_file():
        pytest.skip('saved local field evidence not present')
    target=json.loads((folder/'real_target.json').read_text())
    network=json.loads((folder/'network.json').read_text())
    result=evaluate_candidate_consistency(target,network)
    assert result['status']==expected,result
