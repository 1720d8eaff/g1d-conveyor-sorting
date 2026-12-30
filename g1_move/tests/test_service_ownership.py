from pathlib import Path
from uuid import uuid4

import pytest

from g1_move.service import ProjectService


def test_pending_owner_cannot_be_replaced_by_other_model(monkeypatch):
    import g1_move.service as module
    service=ProjectService(Path(__file__).resolve().parents[1])
    scene=service.scene();model=service.model
    artifact={'plan_id':str(uuid4()),'provenance':'live','scene':scene}
    monkeypatch.setattr(service,'load_plan',lambda _:artifact)
    monkeypatch.setattr(module,'validate_artifact',lambda *args:None)
    class Owner:
        def get_control(self):return {'outstanding':True,'activity_known':True,'gateway_owned_goal_id':'owned'}
    owner=Owner();service._active_transport=owner
    class Other:
        def execute(self,*a,**kw):pytest.fail('must preserve active owner')
    monkeypatch.setattr(service,'_transport',lambda **kw:Other())
    with pytest.raises(ValueError,match='控制|执行|未结束'):
        service.execute(artifact['plan_id'],True)
    assert service._active_transport is owner


def test_recording_failure_does_not_advance_sorting():
    from g1_move.sorting_motion import ProjectMotionAdapter
    class Service:
        def execute(self,*args,**kwargs):
            return {'state':'record_unverified','board_success':True,'arrival_verified':True}
    adapter=ProjectMotionAdapter(Service(),mode='live',review=lambda a:True)
    adapter.native_interface_verified=True
    plan={'plan_id':'p','state_revision':'s','load_revision':'l','artifact':{}}
    result=adapter.execute(plan,{'state_revision':'s','load_revision':'l'})
    assert result['status']=='failed'
