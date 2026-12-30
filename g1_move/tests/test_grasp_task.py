import copy
from pathlib import Path
import numpy as np
import pytest
from g1_move.core import load_json

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def payload():
    return load_json(ROOT/'config/examples/grasp_task/success.json')


def test_compiler_preserves_rigid_grasp_offset_at_rotated_placement(payload):
    from g1_move.grasp_task import compile_task
    bundle=compile_task(payload)
    assert bundle['ready_for_replay'] is True
    assert np.allclose(bundle['trial']['goals']['preplace']['position'],[.6,-.12,.1])
    assert np.allclose(bundle['motion_segments']['transport'][0]['position'],[.38,.2,.24])
    assert np.allclose(bundle['motion_segments']['transport'][1]['position'],[.6,-.12,.24])
    assert bundle['execution_allowed'] is False and bundle['hardware_ready'] is False


def test_target_moves_from_scene_to_attached_payload_and_back(payload):
    from g1_move.grasp_task import compile_task
    bundle=compile_task(payload)
    assert 'object_001' in {b['name'] for b in bundle['scenes']['empty']['boxes']}
    assert 'object_001' not in {b['name'] for b in bundle['scenes']['loaded']['boxes']}
    box=next(b for b in bundle['scenes']['released']['boxes'] if b['name']=='object_001')
    assert np.allclose(box['position'],[.6,-.1,.1])
    attached=bundle['catalog']['payloads']['synthetic_payload']['collision']
    assert np.allclose(attached['center_m'],[.02,0,0])
    assert np.all(np.array(attached['size_m'])>=.05-1e-9)
    assert len(payload['scene']['boxes'])==2


def test_missing_tcp_stays_blocked_without_manufactured_phase_goals(payload):
    from g1_move.grasp_task import compile_task
    candidate=payload['adapted']['candidates'][0]
    candidate.update(T_torso_tcp=None,pose_preview_available=False,grasp_goal=None,blockers=['tcp_missing'])
    result=compile_task(payload)
    assert result['ready_for_replay'] is False and result['trial'] is None
    assert 'tcp_missing' in result['blockers']


@pytest.mark.parametrize('mutation',['wrong_scene','missing_target','changed_camera','wrong_hand','live_state'])
def test_task_rejects_incompatible_provenance(payload,mutation):
    from g1_move.grasp_task import compile_task
    if mutation=='wrong_scene':payload['scene']['observation_id']='other'
    if mutation=='missing_target':payload['scene']['boxes']=payload['scene']['boxes'][:1]
    if mutation=='changed_camera':payload['scene']['T_torso_camera_used'][0][3]=.05
    if mutation=='wrong_hand':payload['adapted']['hand']='right_RH56H1'
    if mutation=='live_state':payload['state']['provenance']='live'
    with pytest.raises(ValueError):compile_task(payload)


def test_new_candidate_runs_existing_sorting_state_machine_with_explicit_simulation(payload):
    from g1_move.grasp_task import run_task_replay
    result=run_task_replay(payload)
    assert result['attempt']['terminal_state']=='completed'
    assert [e['stage'] for e in result['attempt']['events'] if e['event']=='motion_finished']==['approach','grasp','transport','preplace']
    assert result['final_payload_id']=='empty'
    assert result['robot_commands_sent']==0 and result['physical_grasp_verified'] is False
    assert result['collision_checked_trajectory'] is False
    assert result['simulation_actions']==['close','open']


@pytest.mark.parametrize('fault',['grasp_missing','grasp_failed','close_ack_failed','planning_failed','state_changed'])
def test_failed_attempt_does_not_transport_or_release(payload,fault):
    from g1_move.grasp_task import run_task_replay
    sim=payload['simulation']
    if fault=='grasp_missing':sim['observations']['hold']=[]
    if fault=='grasp_failed':sim['observations']['hold'][0]['grasp_verified']=False
    if fault=='close_ack_failed':sim['gripper_ack']['close']=False
    if fault=='planning_failed':sim['motion_outcomes']['grasp']['planned']=False
    if fault=='state_changed':sim['state_change_before_dispatch']='grasp'
    result=run_task_replay(payload)
    assert result['attempt']['terminal_state']=='failed'
    stages=[e['stage'] for e in result['attempt']['events'] if e['event']=='motion_started']
    assert 'transport' not in stages and 'open' not in result['simulation_actions']


def test_replay_requires_explicit_synthetic_evidence(payload):
    from g1_move.grasp_task import run_task_replay
    payload['simulation']['observations']['hold'][0]['provenance']='hardware'
    with pytest.raises(ValueError,match='synthetic'):run_task_replay(payload)


def test_unregistered_payload_cannot_default_to_empty_hand(payload):
    from g1_move.grasp_task import compile_task
    payload['catalog']['objects'][0]['payload_id']=None
    result=compile_task(payload)
    assert result['ready_for_replay'] is False
    assert 'registered_payload_missing' in result['blockers']


@pytest.mark.parametrize('field',['object_pose','width','payload_tcp'])
def test_task_rejects_unbound_grasp_geometry_and_load(payload,field):
    from g1_move.grasp_task import compile_task
    if field=='object_pose':payload['request']['object_pose_torso']['position'][0]+=.5
    if field=='width':payload['request']['object_width_m']=.026
    if field=='payload_tcp':payload['catalog']['payloads']['synthetic_payload']['grasp_binding']['T_tcp_object'][0][3]+=.1
    with pytest.raises(ValueError):compile_task(payload)


@pytest.mark.parametrize('field',['trial_id','object_id','stage','binding','captured_time_s'])
def test_stale_or_misbound_hold_cannot_advance_task(payload,field):
    from g1_move.grasp_task import run_task_replay
    row=payload['simulation']['observations']['hold'][0]
    if field=='captured_time_s':row[field]=0.
    else:row.pop(field)
    result=run_task_replay(payload)
    assert result['attempt']['terminal_state']=='failed'
    assert result['simulation_actions']==['close']
    assert result['final_payload_id']=='empty'


@pytest.mark.parametrize('fault',['old_frame','old_clock','changed_scene','cancel_without_stop','stop_then_new_observation'])
def test_monitor_invalidation_never_resumes_task_or_releases(payload,fault):
    from g1_move.grasp_task import run_task_replay
    sequence=payload['simulation']['monitor_sequences']['transport']
    event=sequence['events'][0]
    if fault=='old_frame':event['frame_sequence']=1
    elif fault=='old_clock':event['receipt_time_s']=event['captured_time_s']=0.
    else:
        event['scene_changed']=True
        if fault!='changed_scene':
            sequence['events']=[event,{'type':'cancel_ack','receipt_time_s':.71,'plan_id':sequence['plan']['plan_id'],'accepted':True}]
        if fault=='stop_then_new_observation':
            sequence['events'] += [
                {'type':'stop_evidence','receipt_time_s':.72,'captured_time_s':.72,'stop_sequence':1,'plan_id':sequence['plan']['plan_id'],'stopped':True},
                {**copy.deepcopy(event),'receipt_time_s':.73,'captured_time_s':.73,'frame_sequence':5,'scene_changed':False}]
    result=run_task_replay(payload)
    assert result['attempt']['terminal_state']=='failed'
    assert result['simulation_actions']==['close']
    assert result['final_payload_id']=='synthetic_payload'
    if fault=='stop_then_new_observation':assert result['monitors']['transport']['status']=='replan_required'


def test_scene_must_remain_fresh_before_release_after_motion_ends(payload):
    from g1_move.grasp_task import run_task_replay
    for stage,t in [('preplace',10.),('settle',10.1),('measurement',10.2)]:
        row=payload['simulation']['observations'][stage][0]
        row.update(receipt_time_s=t,captured_time_s=t)
    result=run_task_replay(payload)
    assert result['attempt']['terminal_state']=='failed'
    assert result['simulation_actions']==['close']
