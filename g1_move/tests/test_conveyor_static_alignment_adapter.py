"""Exercise the real adapter with offline IO doubles, never hardware."""
from copy import deepcopy
import json

import pytest

from test_conveyor_candidate_consistency_adapter import make_adapter, motion_calls, NoSleepCancel


STATIC = dict(mode='manual', manual_speed_cm_s=0., manual_direction='robot_right')
HELD = dict(status='static_alignment_held', completed=True, alignment_only=True,
            hand_close_sent=False, lift_command_m=0., physical_grasp_verified=False,
            holding_observation_pose=True, control_released=False)


def test_explicit_alignment_reaches_executor_only_with_both_flags(tmp_path, monkeypatch):
    adapter,calls,_=make_adapter(tmp_path,monkeypatch,['good'],results=[HELD])
    result=adapter.grasp(NoSleepCancel(),lambda **row:None,target_motion=STATIC,
                         static_alignment_only=True,operator_static_confirmed=True)
    assert result==HELD
    commands=motion_calls(calls)
    assert len(commands)==1
    command=commands[0][1]
    assert command.count('--static-alignment-only')==1
    assert command.count('--operator-static-confirmed')==1
    saved=json.loads(next(tmp_path.glob('runs/**/workflow_request.json')).read_text())
    assert saved['static_alignment_only'] is True
    assert saved['operator_static_confirmed'] is True
    assert saved['target_motion']==STATIC
    assert adapter.execution_contract()['static_alignment_supported'] is True


@pytest.mark.parametrize('kwargs',[
    dict(static_alignment_only=True),
    dict(static_alignment_only=False,operator_static_confirmed=True),
    dict(static_alignment_only=1,operator_static_confirmed=True),
    dict(static_alignment_only=True,operator_static_confirmed='true'),
    dict(static_alignment_only=True,operator_static_confirmed=True,
         target_motion={**STATIC,'manual_speed_cm_s':1.5}),
])
def test_invalid_intent_is_rejected_before_hold_read_or_inference(tmp_path,monkeypatch,kwargs):
    adapter,calls,_=make_adapter(tmp_path,monkeypatch,['good'])
    arguments=dict(target_motion=STATIC,**{k:v for k,v in kwargs.items() if k!='target_motion'})
    if 'target_motion' in kwargs: arguments['target_motion']=kwargs['target_motion']
    with pytest.raises(ValueError):
        adapter.grasp(NoSleepCancel(),lambda **row:None,**arguments)
    assert calls==[]


@pytest.mark.parametrize('profile,mode',[(False,'predictive_topdown'),(True,'continuous_tracking')])
def test_static_mode_requires_taught_predictive_route(tmp_path,monkeypatch,profile,mode):
    adapter,calls,_=make_adapter(tmp_path,monkeypatch,['good'],profile=profile,mode=mode)
    with pytest.raises(ValueError):
        adapter.grasp(NoSleepCancel(),lambda **row:None,target_motion=STATIC,
            static_alignment_only=True,operator_static_confirmed=True)
    assert calls==[]


@pytest.mark.parametrize('result',[
    dict(status='completed',completed=True,physical_grasp_verified=False),
    {**HELD,'hand_close_sent':True}, {**HELD,'lift_command_m':.05},
    {**HELD,'physical_grasp_verified':True},
])
def test_static_request_does_not_accept_ordinary_grasp_or_close_result(tmp_path,monkeypatch,result):
    adapter,calls,_=make_adapter(tmp_path,monkeypatch,['good'],results=[result])
    with pytest.raises(RuntimeError):
        adapter.grasp(NoSleepCancel(),lambda **row:None,target_motion=STATIC,
            static_alignment_only=True,operator_static_confirmed=True)
    assert len(motion_calls(calls))==1


def test_ordinary_grasp_keeps_flags_absent(tmp_path,monkeypatch):
    adapter,calls,_=make_adapter(tmp_path,monkeypatch,['good'])
    adapter.grasp(NoSleepCancel(),lambda **row:None)
    command=motion_calls(calls)[0][1]
    assert '--static-alignment-only' not in command
    assert '--operator-static-confirmed' not in command
