import copy
import math
import pytest
from g1_move.core import validate_goal, validate_scene, validate_trajectory, sample_trajectory, validate_state

MODEL = {'joint_names':['j'], 'joint_limits':{'j':[-1,1]}, 'velocity_limits':{'j':.35}, 'measured_required_joints':['j']}
TRAJ = {'joint_names':['j'], 'points':[{'positions':[0.], 'time_from_start':0.}, {'positions':[.1], 'time_from_start':1.}]}

def test_goal_defaults_and_quaternion_convention():
    assert validate_goal({'position':[.2,0,.1]})['frame'] == 'torso_link'
    assert validate_goal({'position':[.2,0,.1], 'quaternion_xyzw':[0,0,0,1]})['quaternion_xyzw'] == [0,0,0,1]

@pytest.mark.parametrize('goal',[{'position':[float('nan'),0,0]}, {'position':[1,2]}, {'position':[0,0,0], 'frame':'world'}, {'position':[0,0,0], 'quaternion_xyzw':[0,0,0,0]}, {'position':[0,0,0], 'quaternion_xyzw':[0,0,0,2]}])
def test_invalid_goal(goal):
    with pytest.raises(ValueError): validate_goal(goal)

def test_resampling_exact_linear_and_endpoint():
    sampled=sample_trajectory(TRAJ,.3)
    assert [round(p['time_from_start'],4) for p in sampled['points']] == [0,.3,.6,.9,1]
    assert sampled['points'][-1]['positions'] == [.1]
    assert sampled['points'][1]['positions'][0] == pytest.approx(.03)

@pytest.mark.parametrize('mutation', ['limit','time','nan','speed','names','duration','first_time'])
def test_trajectory_rejects_unsafe(mutation):
    t=copy.deepcopy(TRAJ)
    if mutation=='limit': t['points'][1]['positions']=[1.2]
    if mutation=='time': t['points'][1]['time_from_start']=0
    if mutation=='nan': t['points'][1]['positions']=[math.nan]
    if mutation=='speed': t['points'][1]['time_from_start']=.1
    if mutation=='names': t['joint_names']=['other']
    if mutation=='duration': t['points'][1]['time_from_start']=61
    if mutation=='first_time': t['points'][0]['time_from_start']=.2
    with pytest.raises(ValueError): validate_trajectory(t,MODEL)

def test_scene_rejects_duplicate_and_nonpositive():
    b={'name':'table','position':[0,0,0],'size':[1,1,1],'quaternion_xyzw':[0,0,0,1]}
    s={'schema_version':1,'revision':1,'frame':'torso_link','onsite_verified':False,'boxes':[b,b]}
    with pytest.raises(ValueError): validate_scene(s)
    s['boxes']=[dict(b,size=[0,1,1])]
    with pytest.raises(ValueError): validate_scene(s)

def test_zero_filled_measurement_not_accepted():
    state={'schema_version':1,'provenance':'live','joint_positions':{'j':0},'measured_joints':[]}
    with pytest.raises(ValueError): validate_state(state,MODEL,require_live=True)

def test_board_retiming_uses_actual_speed_not_fixed_factor():
    from g1_move.planner import retime_for_board
    trajectory,scale=retime_for_board([[0.],[.1]],['j'],MODEL,.1)
    assert 2.8<scale<3.0
    validate_trajectory(trajectory,MODEL)
