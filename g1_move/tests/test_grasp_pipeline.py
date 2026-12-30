import copy
from pathlib import Path
import numpy as np
import pytest
from g1_move.core import save_json


def test_prepare_camera_serial_mismatch_is_rejected_before_writing(tmp_path, monkeypatch):
    from g1_move import grasp_pipeline as p
    monkeypatch.setattr(p, 'load_observation', lambda *a, **k: {'metadata': {'camera_serial':'A'}})
    monkeypatch.setattr(p, 'read_calibration', lambda *a: {'camera_serial':'B'})
    with pytest.raises(ValueError, match='serial'):
        p.prepare('input', tmp_path/'out', 'calibration')
    assert not (tmp_path/'out').exists()


def test_backend_launch_is_file_only_and_isolated(tmp_path, monkeypatch):
    from g1_move import grasp_pipeline as p
    from g1_move.perception_io import save_cloud
    cloud=tmp_path/'cloud.npz';save_cloud(cloud, np.ones((100,3)), np.zeros((100,3)))
    config=tmp_path/'runtime.json';save_json(config, {'backends': {'graspnet': {'python':'/test/python'}}})
    output=tmp_path/'result.json';calls=[]
    def run(cmd, **kwargs):
        calls.append((cmd,kwargs));save_json(output, {'execution_allowed':False,'candidates':[]})
        return type('Completed',(),{'returncode':0})()
    monkeypatch.setattr(p.subprocess,'run',run)
    result=p.infer(tmp_path,cloud,output,'graspnet',config)
    command,kwargs=calls[0]
    assert command[0]=='/test/python' and '--input' in command
    assert 'PYTHONPATH' not in kwargs['env'] and kwargs.get('shell',False) is False
    assert result['input_observation']['frame']=='color_optical_frame'
    assert result['execution_allowed'] is False


def test_sparse_model_input_fails_before_launch(tmp_path,monkeypatch):
    from g1_move import grasp_pipeline as p
    from g1_move.perception_io import save_cloud
    cloud=tmp_path/'cloud.npz';save_cloud(cloud,np.ones((99,3)),np.zeros((99,3)))
    monkeypatch.setattr(p.subprocess,'run',lambda *a,**k:pytest.fail('must not launch'))
    with pytest.raises(ValueError,match='100'):p.infer(tmp_path,cloud,tmp_path/'out','graspgenx',tmp_path/'config')


def test_existing_outputs_are_not_overwritten(tmp_path):
    from g1_move.grasp_pipeline import reserve_output
    path=tmp_path/'scene.json';path.write_text('keep')
    with pytest.raises(FileExistsError):reserve_output(path)
    assert path.read_text()=='keep'


def test_preview_missing_tcp_never_constructs_service(tmp_path):
    from g1_move.grasp_pipeline import preview
    candidate={'id':0,'pose_preview_available':False,'pregrasp_goal':None,'blockers':['tcp_missing']}
    result=preview(tmp_path,{'execution_allowed':False,'candidates':[candidate]}, {}, {})
    assert result['status']=='blocked' and 'tcp_missing' in result['blockers']


def test_preview_rejects_live_state_and_retains_target_collision(tmp_path):
    from g1_move.grasp_pipeline import preview
    adapted={'execution_allowed':False,'input_observation':{'scene_observation_id':'capture-1','object_id':'target','T_torso_camera_used':np.eye(4).tolist()},'candidates':[{'id':0,'pose_preview_available':True,
        'pregrasp_goal':{'frame':'torso_link','position':[.4,.2,.1]},'blockers':['offline_only']}]}
    with pytest.raises(ValueError,match='offline'):
        preview(tmp_path,adapted,{}, {'provenance':'live'})
    scene={'schema_version':1,'frame':'torso_link','revision':0,'onsite_verified':False,'observation_id':'capture-1','T_torso_camera_used':np.eye(4).tolist(),'boxes':[
        {'name':'target','position':[.4,.2,0],'size':[.05]*3,'quaternion_xyzw':[0,0,0,1]}]}
    class Service:
        def __init__(self,root):pass
        def plan(self,goal,**kwargs):
            assert kwargs['scene']==scene and kwargs['state']['provenance']=='offline'
            return {'plan_id':'offline-id','checks':{'passed':True},'timing':{}}
        def close(self):pass
    result=preview(tmp_path,adapted,scene,{'provenance':'offline'},service_factory=Service)
    assert result['status']=='planned' and result['execution_allowed'] is False
    assert result['stage']=='pregrasp' and result['hardware_grasp_verified'] is False


def test_compare_backends_requires_same_input_and_does_not_rank_scores():
    from g1_move.grasp_pipeline import compare_backends
    a={'backend':'graspnet','input_file':'/same','candidates':[{'score':.9,'width_m':.05}]}
    b={'backend':'graspgenx','input_file':'/same','candidates':[{'score':.8,'width_m':None}]}
    report=compare_backends(a,b)
    assert report['scores_comparable'] is False and report['hardware_success_rate'] is None
    b['input_file']='/other'
    with pytest.raises(ValueError,match='same input'):compare_backends(a,b)


def test_adaptation_rejects_wrong_camera_even_without_prepare(tmp_path,monkeypatch):
    from g1_move import grasp_pipeline as p
    source=tmp_path/'candidate.json';save_json(source,{'input_observation':{'camera_serial':'A'}})
    monkeypatch.setattr(p,'read_calibration',lambda *a:{'camera_serial':'B'})
    with pytest.raises(ValueError,match='serial'):p.adapt(source,'calibration','profiles')


def test_direct_worker_metadata_cannot_bypass_camera_check(tmp_path,monkeypatch):
    from g1_move import grasp_pipeline as p
    source=tmp_path/'candidate.json';save_json(source,{'input_metadata':{'camera_serial':'A'}})
    monkeypatch.setattr(p,'read_calibration',lambda *a:{'camera_serial':'B'})
    with pytest.raises(ValueError,match='serial'):p.adapt(source,'calibration','profiles')


@pytest.mark.parametrize('scene_id,target_present',[('different-capture',True),('capture-1',False)])
def test_preview_requires_matching_capture_and_retained_target(tmp_path,scene_id,target_present):
    from g1_move.grasp_pipeline import preview
    adapted={'execution_allowed':False,'input_observation':{'scene_observation_id':'capture-1','object_id':'target'},
             'candidates':[{'id':0,'pose_preview_available':True,'pregrasp_goal':{'position':[0,0,0]}}]}
    scene={'schema_version':1,'frame':'torso_link','revision':0,'onsite_verified':False,'observation_id':scene_id,
           'boxes':[{'name':'target','position':[0,0,0],'size':[.1]*3,'quaternion_xyzw':[0,0,0,1]}] if target_present else []}
    result=preview(tmp_path,adapted,scene,{'provenance':'offline'},service_factory=lambda *a:pytest.fail('must not plan'))
    assert result['status']=='blocked' and 'scene_or_target_not_bound_to_observation' in result['blockers']


def test_public_grasp_command_does_not_construct_robot_service(tmp_path,monkeypatch,capsys):
    from g1_move import cli,grasp_pipeline
    monkeypatch.setattr(cli,'ProjectService',lambda *a:pytest.fail('robot service must not be constructed'))
    monkeypatch.setattr(grasp_pipeline,'doctor',lambda *a:{'hardware_ready':False,'execution_allowed':False})
    assert cli.main(['--root',str(tmp_path),'grasp','doctor'])==0
    assert 'false' in capsys.readouterr().out


def test_camera_transform_change_requires_scene_rebuild(tmp_path,monkeypatch):
    from g1_move import grasp_pipeline as p
    source=tmp_path/'candidate.json'
    save_json(source,{'input_metadata':{'camera_serial':'A','T_torso_camera_used':np.eye(4).tolist()}})
    changed=np.eye(4);changed[0,3]=.02
    monkeypatch.setattr(p,'read_calibration',lambda *a:{'camera_serial':'A','T_torso_camera':changed.tolist()})
    with pytest.raises(ValueError,match='rebuild|prepare'):p.adapt(source,'calibration','profiles')
