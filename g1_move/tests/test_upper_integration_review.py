"""Independent integration review: CPU-only, no robot or GPU access."""
import copy
from pathlib import Path
import pytest


def test_station_configuration_changes_model_signature(monkeypatch):
    from g1_move.service import ProjectService
    root=Path(__file__).resolve().parents[1]
    service=ProjectService(root)
    catalog={'payloads':{'empty':{}},'stations':{
        'default':{},'low':{'fixed_joint_positions':{'LZ_mt_Joint':.05,'LZ_it_Joint':.05},'verified':False},
        'high':{'fixed_joint_positions':{'LZ_mt_Joint':.1,'LZ_it_Joint':.1},'verified':False}}}
    monkeypatch.setattr(service,'catalog',lambda:copy.deepcopy(catalog))
    low=service.model_for_context({'station_id':'low'})
    high=service.model_for_context({'station_id':'high'})
    assert low['fixed_joint_defaults']!=high['fixed_joint_defaults']
    assert low['model_signature']!=high['model_signature'], 'worker would reuse old station model'


def test_loading_live_history_preserves_offline_mode_and_does_not_query_hardware():
    from test_web import FakeService,GOAL
    from g1_move.web import WebController
    service=FakeService()
    service.precision_status=lambda:{}
    calls=[]
    service.active_execution=lambda:calls.append('hardware') or {}
    service.plan(GOAL,service.state(offline=False),service.scene())
    controller=WebController(service)
    controller.load_plan('test-plan')
    controller.execution()
    assert calls==[], 'loading a historical record must not opt into hardware access'
    assert controller.offline is True


def test_unified_control_exposes_gateway_ownership_contract():
    from g1_move.board_transport import BoardHTTPTransport
    class Client:
        def request(self,path,payload=None):
            assert path=='/execution/control'
            return dict(state='ARMED',active_goal_id=None,epoch=2,lowcmd_active=True,
                        high_level_released=True,age_sec=0.,age_source='local_receive')
    adapter=BoardHTTPTransport(client=Client())
    value=adapter.get_control()
    assert value['activity_known'] is True
    assert value['gateway_owned_goal_id'] is None
    assert value['outstanding'] is False
