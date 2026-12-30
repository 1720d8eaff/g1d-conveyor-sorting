import copy
from pathlib import Path

import pytest

from g1_move.sorting_motion import ProjectMotionAdapter


def test_sorting_planner_forwards_stage_load_and_speed_without_execution():
    class Service:
        def plan(self,goal,**kwargs):
            self.goal,self.kwargs=goal,kwargs
            return {'plan_id':'new-plan','provenance':'offline','checks':{'passed':True}}
    service=Service();adapter=ProjectMotionAdapter(service)
    trial={'arm':'right','goals':{'transport':{'position':[.3,-.2,.1]}},'payload_id':'right_box'}
    state={'state_revision':'s1','load_revision':'box','payload_id':'right_box','state':{'provenance':'offline'}}
    plan=adapter.plan('transport',trial,state)
    assert plan['valid'] and plan['load_revision']=='box'
    assert service.kwargs['context']['group']=='right_arm'
    assert service.kwargs['context']['payload_id']=='right_box'
    assert 0<service.goal['speed_scale']<1
    assert adapter.native_interface_verified is False


def test_missing_loaded_payload_is_not_silently_empty_hand():
    adapter=ProjectMotionAdapter(object())
    with pytest.raises(ValueError,match='负载'):
        adapter.plan('transport',{'arm':'left','goals':{'transport':{'position':[.2,0,0]}}},
                     {'state':{},'state_revision':'s','load_revision':'loaded'})


def test_correction_frame_mismatch_fails_before_planner():
    adapter=ProjectMotionAdapter(object())
    trial={'arm':'left','payload_id':'box','goals':{'preplace':{'frame':'torso_link','position':[.3,.2,.1],'quaternion_xyzw':[0,0,0,1]}},
           'correction':{'position_delta_m':[.001,0,0],'orientation_delta_deg':0,'delta_frame':'camera'}}
    with pytest.raises(ValueError,match='坐标系'):
        adapter.plan('correction',trial,{'state':{},'state_revision':'s','load_revision':'loaded'})


def test_preview_executor_never_calls_service_execute():
    class Service:
        def execute(self,*args,**kwargs): pytest.fail('preview must not send commands')
    adapter=ProjectMotionAdapter(Service())
    outcome=adapter.execute({'plan_id':'x','state_revision':'s','load_revision':'l'},
                            {'state_revision':'s','load_revision':'l'})
    assert outcome['status']=='preview_only'
    assert outcome['robot_commands_sent']==0
