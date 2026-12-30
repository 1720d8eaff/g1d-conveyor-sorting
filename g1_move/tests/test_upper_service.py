import copy
from pathlib import Path

import pytest

from g1_move.service import ProjectService
from g1_move.web import WebController

ROOT = Path(__file__).resolve().parents[1]


def test_context_unknown_ids_fail_before_any_transport(monkeypatch):
    service = ProjectService(ROOT)
    monkeypatch.setattr(service, '_transport', lambda **kw: pytest.fail('unexpected hardware access'))
    with pytest.raises(ValueError, match='group|关节组'):
        service.resolve_context({'group': 'bad'})
    with pytest.raises(ValueError, match='负载|payload'):
        service.resolve_context({'payload_id': '../private'})
    with pytest.raises(ValueError, match='工位|station'):
        service.resolve_context({'station_id': 'missing'})


def test_context_change_consumes_web_review():
    from test_web import FakeService
    service = FakeService()
    service.resolve_context = lambda c: dict(group=c.get('group', 'left_arm'), payload_id=c.get('payload_id','empty'), station_id=c.get('station_id','default'))
    web = WebController(service)
    web.plan_generation = web.generation
    result = web.set_context({'group': 'right_arm'})
    assert result['context']['group'] == 'right_arm'
    assert web.plan_generation is None
    generation = web.generation
    web.set_context({'group': 'right_arm'})
    assert web.generation == generation
    web.executing = True
    with pytest.raises(ValueError):
        web.set_context({'group': 'waist'})


def test_doctor_and_catalog_are_offline(monkeypatch):
    service = ProjectService(ROOT)
    monkeypatch.setattr(service, '_transport', lambda **kw: pytest.fail('unexpected hardware access'))
    report = service.precision_status()
    assert report['hardware_acceptance'] is False
    assert report['lift']['measured'] is False
    assert report['target']['position_m'] == .010
    assert len(report['catalog']['objects']) == 4


def test_offline_extended_plan_records_context_without_hardware(tmp_path, monkeypatch):
    real = ProjectService(ROOT)
    model = copy.deepcopy(real.model)
    model.update(planning_group='right_arm', model_id='fake-right',model_signature='fake-right')
    class Worker:
        def __init__(self, root, model): self.model=model
        def close(self): pass
        def plan(self,goal,state,scene,fixed):
            return {'checks':{'passed':False,'reason':'test no solution'},'timing':{}}
    service = ProjectService(tmp_path,planning_worker_factory=Worker)
    monkeypatch.setattr(service, 'model_for_context', lambda context: model)
    monkeypatch.setattr(service, 'resolve_context', lambda c: {'group':'right_arm','payload_id':'empty','station_id':'default'})
    monkeypatch.setattr(service, '_transport', lambda **kw: pytest.fail('unexpected hardware access'))
    result = service.plan({'position':[.4,-.2,.1]},state=real.state(offline=True),scene=real.scene(),context={'group':'right_arm'})
    assert result['context']['group']=='right_arm'
    assert result['provenance']=='offline'
    assert result['checks']['passed'] is False
