import json
import shlex
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from g1_move.field_preflight import inspect_snapshot, main


def fixture(tmp_path):
    root = tmp_path / 'project with spaces'; root.mkdir()
    config = root / 'config'; config.mkdir()
    identity = np.eye(4).tolist()
    (config/'grasp_calibration.json').write_text(json.dumps({
        'T_torso_camera': identity, 'camera_serial': 'camera-a',
        'camera_status': 'inherited_unverified', 'T_grasp_tcp': None,
        'tcp_status': 'missing', 'execution_allowed': False}))
    (config/'grasp_hand_profiles.json').write_text(json.dumps({'hand':'left_RH56H1',
        'execution_allowed':False, 'profiles': {'legacy_two_finger': {
            'active_for_offline_preview': True, 'execution_allowed': False,
            'evidence_status': 'inherited_unverified', 'object_width_range_m':[.025,.078]}}}))
    (config/'grasp_backends.local.json').write_text(json.dumps({'backends':{'graspnet':{
        'python':str(root/'missing python'), 'repo':str(root/'missing repo'),
        'checkpoint':str(root/'missing checkpoint')}}}))
    snapshot = tmp_path / 'capture with spaces'; snapshot.mkdir()
    Image.fromarray(np.full((2,3,3),128,dtype=np.uint8)).save(snapshot/'color.png')
    Image.fromarray(np.array([[1000,0,1500],[500,100,600]],dtype=np.uint16)).save(snapshot/'depth_raw.png')
    metadata = {'color_shape':[2,3,3], 'depth_shape':[2,3], 'camera_serial':'camera-a',
        'captured_unix_s':100., 'depth_scale_m_per_unit':.001,
        'color_intrinsics':{'fx':2.,'fy':2.,'ppx':1.,'ppy':0.,'coeffs':[0]*5}}
    (snapshot/'metadata.json').write_text(json.dumps(metadata))
    return root, snapshot, metadata


def test_real_layout_quality_missing_tcp_and_historical_time_are_separate(tmp_path):
    root, source, _ = fixture(tmp_path)
    result = inspect_snapshot(root, source)
    assert result['input_valid'] is True
    assert result['quality']['point_count'] == 3
    assert result['quality']['zero_depth_pixels'] == 1
    assert result['quality']['valid_depth_fraction'] == pytest.approx(.5)
    assert result['identity']['serial_match'] is True
    assert result['calibration']['tcp_present'] is False
    assert result['capture']['captured_unix_s'] == 100
    assert result['capture']['fresh_capture_verified'] is False
    assert result['execution_allowed'] is False and result['deployment_pass'] is False
    assert 'tcp_missing' in {x['code'] for x in result['issues']}
    assert not any(k in result for k in ['points_camera','colors'])
    json.dumps(result, allow_nan=False)


def test_serial_mismatch_is_an_explicit_prepare_blocker(tmp_path):
    root, source, metadata = fixture(tmp_path)
    metadata['camera_serial']='wrong-camera'
    (source/'metadata.json').write_text(json.dumps(metadata))
    result = inspect_snapshot(root, source)
    assert result['identity']['serial_match'] is False
    assert any(x['code']=='camera_serial_mismatch' for x in result['issues'])
    assert next(x for x in result['commands'] if x['id']=='prepare')['ready'] is False


@pytest.mark.parametrize('mutation,code', [
    ('distortion','distortion_requires_rectification'),
    ('shape','observation_invalid'), ('bad_json','observation_invalid'),
    ('metadata_list','observation_invalid')])
def test_bad_capture_metadata_returns_actionable_structured_error(tmp_path, mutation, code):
    root, source, metadata = fixture(tmp_path)
    if mutation=='distortion':metadata['color_intrinsics']['coeffs'][0]=.1
    if mutation=='shape':metadata['color_shape']=[10,10,3]
    (source/'metadata.json').write_text('{' if mutation=='bad_json' else
        json.dumps([] if mutation=='metadata_list' else metadata))
    result = inspect_snapshot(root, source)
    assert result['input_valid'] is False
    assert code in {x['code'] for x in result['issues']}
    assert result['diagnosis']['next_actions']
    assert result['deployment_pass'] is False


def test_missing_input_is_structured(tmp_path):
    root, _, _ = fixture(tmp_path)
    result = inspect_snapshot(root, tmp_path/'absent')
    assert result['input_valid'] is False
    assert any(x['code']=='input_missing' for x in result['issues'])


def test_npz_preserves_source_and_reports_no_raw_pixel_statistics(tmp_path):
    root, _, _ = fixture(tmp_path)
    cloud = tmp_path/'object.npz'
    np.savez(cloud, points=np.array([[.1,0,.5],[.2,0,.6]]), colors=np.zeros((2,3)),
        metadata=json.dumps({'frame':'color_optical_frame','units':'metres',
                            'provenance':'synthetic','camera_serial':'camera-a'}))
    result=inspect_snapshot(root,cloud)
    assert result['input_valid'] is True
    assert result['capture']['declared_provenance']=='synthetic'
    assert result['quality']['point_count']==2
    assert result['quality']['zero_depth_pixels'] is None
    assert result['quality']['depth_filter_applied'] is False
    assert inspect_snapshot(root,cloud,roi=[0,0,1,1])['input_valid'] is False


def test_commands_quote_spaces_and_select_manifest_cloud_not_assumed_object(tmp_path):
    root, source, _ = fixture(tmp_path)
    output=tmp_path/'planned results'
    report=inspect_snapshot(root,source,output_dir=output,roi=[0,0,2,2])
    commands={x['id']:x for x in report['commands']}
    assert set(commands)=={'inspect','prepare','infer','adapt'}
    prepare=shlex.split(commands['prepare']['command'])
    assert prepare[0]==str(root/'g1-move')
    assert prepare[prepare.index('--input')+1]==str(source)
    assert prepare[prepare.index('--output')+1]==str(output/'prepared')
    assert prepare[-5:]==['--roi','0','0','2','2']
    assert 'manifest.json' in commands['infer']['command']
    assert 'cloud_file' in commands['infer']['command']
    assert 'scene_camera.npz' not in commands['infer']['command']
    assert 'object_001.npz' not in commands['infer']['command']
    assert report['paths']['scene_file']==str(output/'prepared/scene.json')
    assert not output.exists()


def test_cli_writes_once_and_never_replaces_existing_report(tmp_path,capsys):
    root, source, _=fixture(tmp_path)
    output=tmp_path/'report.json'
    assert main(['--root',str(root),'--input',str(source),'--output',str(output)])==0
    report=json.loads(output.read_text()); assert report['deployment_pass'] is False
    original=output.read_bytes()
    assert main(['--root',str(root),'--input',str(source),'--output',str(output)])==2
    assert output.read_bytes()==original
    assert 'already exists' in capsys.readouterr().err


def test_cli_invalid_input_still_saves_structured_report(tmp_path):
    root, _, _=fixture(tmp_path)
    output=tmp_path/'bad_report.json'
    assert main(['--root',str(root),'--input',str(tmp_path/'absent'),'--output',str(output)])==2
    assert json.loads(output.read_text())['input_valid'] is False


def test_dependency_readiness_is_file_only_and_does_not_import_backend(tmp_path):
    root, source, _=fixture(tmp_path)
    report=inspect_snapshot(root,source)
    deps={x['id']:x for x in report['dependencies']}
    assert deps['graspnet_checkpoint']['exists'] is False
    assert deps['perception_python']['exists'] is False
    assert report['inference_executed'] is False
    assert report['hardware_commands_sent']==0


def test_capture_timestamp_invalid_is_not_promoted_to_verified_capture(tmp_path):
    root, source, metadata=fixture(tmp_path)
    metadata['captured_unix_s']='not a date'
    (source/'metadata.json').write_text(json.dumps(metadata))
    report=inspect_snapshot(root,source)
    assert report['capture']['captured_unix_s'] is None
    assert report['capture']['fresh_capture_verified'] is False
    assert any(x['code']=='capture_time_invalid' for x in report['issues'])


@pytest.mark.parametrize('object_count,source_matches,selected_id,available,allowed', [
    (1,True,'',True,True), (2,True,'',True,False), (1,False,'',True,False),
    (2,True,'actual_target_9',True,True), (2,True,'not_in_manifest',True,False),
    (2,True,'actual_target_9',False,False),
])
def test_generated_selector_uses_same_scene_and_refuses_ambiguous_targets(tmp_path,monkeypatch,capsys,object_count,source_matches,selected_id,available,allowed):
    root, source, _=fixture(tmp_path)
    output=tmp_path/'planned results'
    report=inspect_snapshot(root,source,output_dir=output)
    command=next(x['command'] for x in report['commands'] if x['id']=='infer')
    tokens=shlex.split(command)
    selector=tokens[tokens.index('-c')+1]
    prepared=output/'prepared'; prepared.mkdir(parents=True)
    objects=[]; boxes=[]
    for i in range(object_count):
        object_id='actual_target_'+str(i+8)
        cloud=prepared/(object_id+'.npz')
        np.savez(cloud,points=np.ones((100,3)),colors=np.zeros((100,3)),
                 metadata=json.dumps({'object_id':object_id,'scene_observation_id':'scene-1',
                                      'T_torso_camera_used':np.eye(4).tolist()}))
        objects.append({'id':object_id,'cloud_file':str(cloud),'inference_available':available if object_id==selected_id else True})
        boxes.append({'name':object_id})
    manifest=prepared/'manifest.json'
    manifest.write_text(json.dumps({'source':str(source if source_matches else tmp_path/'other'),
                                   'scene_file':str(prepared/'scene.json'),'objects':objects}))
    (prepared/'scene.json').write_text(json.dumps({'observation_id':'scene-1','boxes':boxes,
                                                  'T_torso_camera_used':np.eye(4).tolist()}))
    monkeypatch.setattr('sys.argv',['selector',str(manifest),str(source),selected_id])
    if allowed:
        exec(compile(selector,'generated-selector','exec'),{})
        assert capsys.readouterr().out.strip()==str(prepared/((selected_id or 'actual_target_8')+'.npz'))
    else:
        with pytest.raises(SystemExit):exec(compile(selector,'generated-selector','exec'),{})


def test_invalid_npz_metadata_shape_returns_structured_diagnosis(tmp_path):
    root,_,_=fixture(tmp_path)
    path=tmp_path/'bad.npz'
    np.savez(path,points=np.ones((5,3)),colors=np.zeros((5,3)),metadata=json.dumps([]))
    report=inspect_snapshot(root,path)
    assert report['input_valid'] is False
    assert any(x['code']=='observation_invalid' for x in report['issues'])


def test_cli_serial_mismatch_returns_blocked_exit_code(tmp_path):
    root,source,metadata=fixture(tmp_path)
    metadata['camera_serial']='other-camera';(source/'metadata.json').write_text(json.dumps(metadata))
    output=tmp_path/'mismatch.json'
    assert main(['--root',str(root),'--input',str(source),'--output',str(output)])==2
    report=json.loads(output.read_text())
    assert report['input_valid'] is True and report['status']=='blocked'


def test_nonexecutable_python_and_launcher_are_reported_not_ready(tmp_path):
    root,source,_=fixture(tmp_path)
    for path in [root/'g1-move',root/'.venv/bin/python',root/'.venv-perception/bin/python']:
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('not executable');path.chmod(0o600)
    (root/'config/perception_scene.json').write_text('{}')
    report=inspect_snapshot(root,source)
    assert any(x['code']=='dependency_not_executable' for x in report['issues'])
    deps={x['id']:x for x in report['dependencies']}
    assert deps['launcher']['executable'] is False
    assert deps['main_python']['executable'] is False
    assert not next(x for x in report['commands'] if x['id']=='inspect')['ready']
    assert not next(x for x in report['commands'] if x['id']=='prepare')['ready']
