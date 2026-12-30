import copy
from pathlib import Path
from uuid import uuid4
import pytest
from g1_move.core import load_json,save_json
from g1_move.service import ProjectService


def test_scene_edit_invalidates_onsite_confirmation_and_advances_version(tmp_path):
    (tmp_path/'config').mkdir()
    scene={'schema_version':1,'revision':2,'frame':'torso_link','onsite_verified':True,'boxes':[]}
    save_json(tmp_path/'config/scene.json',scene)
    svc=ProjectService(tmp_path)
    updated=svc.update_scene(scene)
    assert updated['revision']==3 and updated['onsite_verified'] is False
    assert svc.scene()==updated


def test_load_plan_cannot_escape_runs(tmp_path):
    svc=ProjectService(tmp_path)
    with pytest.raises(ValueError): svc.load_plan('../config/model.json')


def test_offline_artifact_stays_nonexecutable_before_any_transport(monkeypatch):
    from g1_move.core import project_root
    svc=ProjectService(project_root())
    model=svc.model
    state=svc.state(offline=True)
    artifact={'schema_version':1,'plan_id':str(uuid4()),'model_id':model['model_id'],'model_signature':model['model_signature'],
              'scene':svc.scene(),'source_state':state,'provenance':'offline','checks':{'passed':True},
              'goal':{'position':[.4,.3,.1]},'trajectory':{'joint_names':model['joint_names'],'points':[{'positions':[state['joint_positions'][n] for n in model['joint_names']],'time_from_start':t} for t in [0,1]]}}
    monkeypatch.setattr(svc,'load_plan',lambda _:artifact)
    monkeypatch.setattr(svc,'_transport',lambda: (_ for _ in ()).throw(AssertionError('should never contact gateway')))
    with pytest.raises(ValueError,match='离线'):svc.execute(artifact['plan_id'],reviewed=True)


def test_failed_plan_saved_with_reason(tmp_path,monkeypatch):
    from g1_move.core import project_root
    from test_planning_worker import CpuPlanner, worker_type
    from g1_move import gpu_health
    monkeypatch.setattr(gpu_health,'gpu_recovery_status',lambda:{'requires_system_recovery':False})
    real=ProjectService(project_root());model=real.model;state=real.state(offline=True);scene=real.scene()
    model['_cpu_mode']='fatal_always'
    svc=ProjectService(tmp_path,planning_worker_factory=lambda root,model:worker_type()(root,model,planner_factory=CpuPlanner))
    monkeypatch.setattr(ProjectService,'model',property(lambda self:model))
    try:
        result=svc.plan({'position':[.4,.3,.1]},state=state,scene=scene)
    finally:
        svc.close()
    assert result['checks']['passed'] is False
    assert 'unspecified launch failure' in result['checks']['reason']
    assert result['checks']['category']=='planner_runtime'
    assert result['planning_runtime']['recovery_count']==1
    assert len(set(result['planning_runtime']['worker_pids']))==2
    assert 'Traceback' in Path(result['planning_runtime']['log_path']).read_text()
    assert 'trajectory' not in result
    assert (tmp_path/'runs'/result['plan_id']/'plan.json').exists()


def test_model_change_replaces_worker_and_service_close_reaps_it(tmp_path,monkeypatch):
    import multiprocessing
    from g1_move.core import project_root
    from g1_move import gpu_health
    from test_planning_worker import CpuPlanner, worker_type
    monkeypatch.setattr(gpu_health,'gpu_recovery_status',lambda:{'requires_system_recovery':False})
    real=ProjectService(project_root());model=real.model;state=real.state(offline=True);scene=real.scene()
    model['_cpu_mode']='no_solution'
    monkeypatch.setattr(ProjectService,'model',property(lambda self:copy.deepcopy(model)))
    svc=ProjectService(tmp_path,planning_worker_factory=lambda root,model:worker_type()(root,model,planner_factory=CpuPlanner))
    monkeypatch.setattr(svc,'_transport',lambda:(_ for _ in ()).throw(AssertionError('planning must not contact hardware')))
    try:
        first=svc.plan({'position':[.4,.3,.1]},state=state,scene=scene)
        second=svc.plan({'position':[.41,.3,.1]},state=state,scene=scene)
        model['model_signature']='different-test-model'
        third=svc.plan({'position':[.42,.3,.1]},state=state,scene=scene)
        old_pid=first['planning_runtime']['worker_pid'];new_pid=third['planning_runtime']['worker_pid']
        assert old_pid==second['planning_runtime']['worker_pid']
        assert old_pid!=new_pid
        assert old_pid not in {p.pid for p in multiprocessing.active_children()}
        assert third['checks']['category']=='no_solution'
    finally:
        svc.close()
    assert new_pid not in {p.pid for p in multiprocessing.active_children()}

def test_preview_uses_explicit_station_not_bridge_zero_fill(monkeypatch):
    from g1_move.core import project_root
    import g1_move.model
    svc=ProjectService(project_root());state=svc.state(offline=True)
    for name in svc.model['fixed_joint_defaults']:state['joint_positions'][name]=0
    monkeypatch.setattr(g1_move.model,'web_geometry',lambda model,q:q)
    geometry=svc.geometry(state)
    assert geometry['LZ_mt_Joint']==.075 and geometry['LZ_it_Joint']==.075

def test_cancel_active_only_targets_this_gateways_owned_goal(monkeypatch):
    svc=ProjectService()
    class Transport:
        def get_control(self):return {'active_goal_id':str(uuid4()),'gateway_owned_goal_id':None}
        def cancel(self,goal_id):raise AssertionError('must not cancel another controller')
    monkeypatch.setattr(svc,'_transport',lambda:Transport())
    with pytest.raises(ValueError,match='没有可取消'):svc.cancel('active')
