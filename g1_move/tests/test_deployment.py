"""Deployment records are local attestations, never a hardware control path."""
import importlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


def test_deployment_tracker_module_is_available():
    assert importlib.util.find_spec('g1_move.deployment') is not None, 'deployment state layer is missing'


STAGES = ['software', 'hardware_identity', 'safety_stop', 'feedback_precision',
          'hand_camera_calibration', 'scene_payload_registration', 'empty_trajectory',
          'single_grasp', 'sorting', 'robustness']


def write_json(root, path, data):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data), encoding='utf-8')
    return target


def config(root, path, **updates):
    p = root / 'config' / (path + '.json')
    data = json.loads(p.read_text())
    data.update(updates)
    write_json(root, 'config/' + path + '.json', data)


@pytest.fixture
def project(tmp_path):
    values = {
        'hardware': {'board': 'unitree@test', 'automatic_arm': False,
                     'automatic_motion_retry': False, 'lift_enabled': False,
                     'lift_interface_verified': True},
        'execution': {'automatic_arm': False, 'automatic_retry': False,
                      'backend_policy': {'verified': True, 'endpoint_setpoint_compensation_enabled': False}},
        'model': {'model_verified': True, 'tcp_verified': True,
                  'station_verified': True, 'collision_verified': True},
        'station': {'station_verified': True},
        'grasp_calibration': {'camera_status': 'verified', 'tcp_status': 'verified',
                              'camera_serial': 'camera-a', 'T_grasp_tcp': [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                              'T_torso_camera': [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
        'hand_mount': {'physical_calibration_verified': True},
        'grasp_hand_geometry': {'verified': True},
        'scene': {'onsite_verified': True},
        'sorting_catalog': {'objects': [{'id': 'cube', 'verified': True, 'geometry_measured': True, 'payload_id': 'cube'}],
                            'regions': [{'id': 'table', 'verified': True}],
                            'payloads': {'cube': {'verified': True}},
                            'stations': {'default': {'verified': True}},
                            'waist_postures': [{'id': 'waist', 'verified': True}]},
    }
    from precision_fixtures import catalog
    measured = catalog(verified=True)
    measured['stations']['default']['verified'] = True
    measured['payloads']['cube'] = {'id':'cube','attachment_link':'left_grasp_tcp','mass_kg':0.05,
        'com_m':[0,0,0], 'inertia_kg_m2':[0.001,0,0,0.001,0,0.001],
        'collision':{'center_m':[0,0,0], 'size_m':[0.05,0.05,0.05]}, 'verified':True}
    for obj in measured['objects']:
        obj['payload_id'] = 'cube'
    values['sorting_catalog'] = measured
    for name, data in values.items():
        write_json(tmp_path, 'config/' + name + '.json', data)
    write_json(tmp_path, 'runs/prehardware_20261022/integration/acceptance.json', {
        'schema_version': 1, 'all_cli_checks_passed': True, 'semantic_checks_passed': True,
        'hardware_commands_sent': 0, 'execution_allowed': False,
        'cases': [{'name': 'cli', 'passed': True}],
        'regression': {'main': {'exit_code': 0}},
    })
    return tmp_path


@pytest.fixture
def tracker(project):
    assert importlib.util.find_spec('g1_move.deployment') is not None, 'deployment state layer is missing'
    module = importlib.import_module('g1_move.deployment')
    return module.DeploymentTracker(project)


def stage(tracker, stage_id):
    return next(x for x in tracker.snapshot()['stages'] if x['id'] == stage_id)


def begin(tracker):
    return tracker.start_session({'robot_id': 'robot-a', 'station_id': 'station-a', 'note': '现场编号登记'})['session']


def pass_payload(tracker, project, target_stage, **evidence_updates):
    stage_id = target_stage
    snap = tracker.snapshot()
    session = snap['session']
    criteria = {x['id']: True for x in stage(tracker, stage_id)['criteria']}
    artifact_path = 'runs/evidence/' + stage_id + '.json'
    evidence = {'schema_version': 1, 'kind': 'onsite_step_evidence', 'stage_id': stage_id,
                'session_id': session['id'], 'robot_id': session['robot_id'],
                'station_id': session['station_id'], 'provenance': 'hardware',
                'outcome': 'passed', 'checks': criteria, 'operator': '测试操作员',
                'observed_at': datetime.now(timezone.utc).isoformat()}
    evidence.update(evidence_updates)
    write_json(project, artifact_path, evidence)
    return {'stage_id': stage_id, 'result': 'passed', 'note': '实测并记录',
            'artifact_path': artifact_path, 'operator': '测试操作员',
            'session_id': session['id'], 'criteria': criteria}


def complete_to(tracker, project, last):
    if tracker.snapshot()['session'] is None:
        begin(tracker)
    for name in STAGES[1:]:
        tracker.record(pass_payload(tracker, project, name))
        if name == last:
            return


def test_initial_snapshot_has_ten_dependency_gated_stages(tracker):
    snap = tracker.snapshot()
    assert set(snap) == {'schema_version', 'project_name', 'generated_at', 'session', 'summary', 'stages', 'experiments', 'scan_errors', 'execution_allowed'}
    assert [x['id'] for x in snap['stages']] == STAGES
    assert snap['execution_allowed'] is False
    assert stage(tracker, 'software')['status'] == 'complete'
    assert stage(tracker, 'hardware_identity')['status'] == 'blocked'
    assert snap['summary']['complete'] == 1
    assert snap['summary']['workflow_complete'] is False
    for item in snap['stages']:
        assert {'id','title','phase','description','dependencies','status','criteria','checks','blockers','next_action','evidence'} <= set(item)
        assert all('passed' in check for check in item['checks'])
        assert all({'label','path','scope'} <= set(e) for e in item['evidence'])


def test_begin_session_then_record_unlocks_dependency_and_preserves_provenance(tracker, project):
    session = begin(tracker)
    assert session['robot_id'] == 'robot-a'
    assert stage(tracker, 'hardware_identity')['status'] == 'ready'
    out = tracker.record(pass_payload(tracker, project, 'hardware_identity'))
    assert stage(tracker, 'hardware_identity')['status'] == 'complete'
    assert stage(tracker, 'safety_stop')['status'] == 'ready'
    assert out['execution_allowed'] is False
    record = next(x for x in out['experiments'] if x['stage_id'] == 'hardware_identity')
    assert record['provenance'] == 'operator_attested'
    assert record['execution_allowed'] is False
    assert record['current_hardware_state'] is False


def test_dependency_cannot_be_bypassed(tracker, project):
    begin(tracker)
    with pytest.raises(ValueError, match='前置|依赖'):
        tracker.record(pass_payload(tracker, project, 'single_grasp'))


@pytest.mark.parametrize('mutation', [
    {'provenance': 'synthetic'}, {'provenance': 'replay'}, {'outcome': 'failed'},
    {'session_id': 'old'}, {'robot_id': 'other'}, {'station_id': 'other'},
    {'stage_id': 'single_grasp'}, {'operator': 'other'}, {'kind': 'random'},
    {'schema_version': 2}, {'observed_at': 'yesterday'},
    {'observed_at': (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()},
    {'observed_at': (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()},
    {'checks': {}},
])
def test_invalid_onsite_evidence_cannot_pass(tracker, project, mutation):
    begin(tracker)
    payload = pass_payload(tracker, project, 'hardware_identity', **mutation)
    with pytest.raises(ValueError):
        tracker.record(payload)
    assert stage(tracker, 'hardware_identity')['status'] == 'ready'


@pytest.mark.parametrize('field,value', [('operator',''), ('note',''), ('session_id','wrong'), ('criteria',{}), ('artifact_path','')])
def test_incomplete_record_rejected(tracker, project, field, value):
    begin(tracker)
    payload = pass_payload(tracker, project, 'hardware_identity')
    payload[field] = value
    with pytest.raises(ValueError):
        tracker.record(payload)


def test_truthy_values_are_not_boolean_evidence(tracker, project):
    begin(tracker)
    payload = pass_payload(tracker, project, 'hardware_identity')
    payload['criteria'] = {key: 1 for key in payload['criteria']}
    with pytest.raises(ValueError):
        tracker.record(payload)


def test_false_active_config_blocks_passed_even_with_all_checkboxes(tracker, project):
    config(project, 'model', model_verified=False)
    begin(tracker)
    complete_to(tracker, project, 'safety_stop')
    with pytest.raises(ValueError, match='model_verified|配置'):
        tracker.record(pass_payload(tracker, project, 'feedback_precision'))
    item = stage(tracker, 'feedback_precision')
    assert item['status'] == 'blocked'
    assert any('model_verified' in b for b in item['blockers'])


def test_new_session_marks_previous_confirmation_stale(tracker, project):
    complete_to(tracker, project, 'hardware_identity')
    previous = tracker.snapshot()['session']['id']
    session = begin(tracker)
    assert session['id'] != previous
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'
    assert any(e['provenance'] == 'operator_attested' for e in tracker.snapshot()['experiments'])
    tracker.record(pass_payload(tracker, project, 'hardware_identity'))
    assert stage(tracker, 'hardware_identity')['status'] == 'complete'


def test_config_content_change_invalidates_related_stage_and_blocks_dependents(tracker, project):
    complete_to(tracker, project, 'safety_stop')
    config(project, 'hardware', board='unitree@new-address')
    snap = tracker.snapshot()
    assert snap['session']['configuration_changed'] is True
    assert 'config/hardware.json' in snap['session']['changed_paths']
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'
    assert stage(tracker, 'safety_stop')['status'] == 'blocked'
    tracker.record(pass_payload(tracker, project, 'hardware_identity'))
    assert stage(tracker, 'hardware_identity')['status'] == 'complete'


def test_failure_history_survives_success_reload_and_request_retry(tracker, project):
    session = begin(tracker)
    failed = {'stage_id': 'hardware_identity', 'result': 'failed', 'note': '右手无反馈',
              'operator': '测试操作员', 'session_id': session['id'], 'request_id': 'attempt-1'}
    tracker.record(failed)
    tracker.record(failed)
    assert stage(tracker, 'hardware_identity')['status'] == 'failed'
    tracker.record(pass_payload(tracker, project, 'hardware_identity'))
    new = importlib.import_module('g1_move.deployment').DeploymentTracker(project)
    records = [x for x in new.snapshot()['experiments'] if x['provenance'] == 'operator_attested']
    assert [x['status'] for x in records].count('failed') == 1
    assert any(x['status'] == 'passed' for x in records)
    assert stage(new, 'hardware_identity')['status'] == 'complete'
    changed = dict(failed, note='不一样的请求')
    with pytest.raises(ValueError, match='request_id'):
        new.record(changed)


def test_failure_and_in_progress_require_explanation_but_no_artifact(tracker):
    session = begin(tracker)
    payload = {'stage_id': 'feedback_precision', 'result': 'in_progress', 'note': '等待测量仪',
               'operator': '测试操作员', 'session_id': session['id']}
    tracker.record(payload)
    assert stage(tracker, 'feedback_precision')['status'] == 'in_progress'
    payload['note'] = ''
    with pytest.raises(ValueError):
        tracker.record(payload)


def test_missing_invalid_configuration_is_visible(tracker, project):
    (project/'config/model.json').unlink()
    (project/'config/grasp_calibration.json').write_text('{broken')
    snap = tracker.snapshot()
    checks = [c for s in snap['stages'] for c in s['checks']]
    assert any(c['source_path'] == 'config/model.json' and c['status'] == 'missing' for c in checks)
    assert any(c['source_path'] == 'config/grasp_calibration.json' and c['status'] == 'blocked' for c in checks)


def test_offline_acceptance_failure_and_missing_does_not_complete(tracker, project):
    p = project/'runs/prehardware_20261022/integration/acceptance.json'
    report = json.loads(p.read_text()); report['semantic_checks_passed'] = False
    p.write_text(json.dumps(report))
    assert stage(tracker, 'software')['status'] != 'complete'
    p.unlink()
    assert stage(tracker, 'software')['status'] != 'complete'


def test_all_confirmations_complete_workflow_without_execution(tracker, project):
    complete_to(tracker, project, 'robustness')
    snap = tracker.snapshot()
    assert snap['summary']['workflow_complete'] is True
    assert snap['summary']['complete'] == 10
    assert snap['execution_allowed'] is False


@pytest.mark.parametrize('bad', ['../secret.json', '/etc/passwd', 'src/secret.json', 'runs/test.txt'])
def test_artifact_path_boundary(tracker, bad):
    with pytest.raises(ValueError):
        tracker.read_artifact(bad)


def test_artifact_json_jsonl_and_symlink_size_limits(tracker, project):
    write_json(project, 'runs/good.json', {'ok': True})
    assert tracker.read_artifact('runs/good.json')['content'] == {'ok': True}
    (project/'runs/good.jsonl').write_text('{"n":1}\n{"n":2}\n')
    assert tracker.read_artifact('runs/good.jsonl')['content'] == [{'n':1},{'n':2}]
    outside = project.parent/'outside.json'; outside.write_text('{}')
    (project/'runs/escape.json').symlink_to(outside)
    with pytest.raises(ValueError):
        tracker.read_artifact('runs/escape.json')
    (project/'runs/huge.json').write_text(' ' * (2*1024*1024+1))
    with pytest.raises(ValueError):
        tracker.read_artifact('runs/huge.json')
    (project/'runs/malformed.json').write_text('{')
    with pytest.raises(ValueError):
        tracker.read_artifact('runs/malformed.json')


def test_state_storage_is_only_inside_deployment_directory(project):
    assert importlib.util.find_spec('g1_move.deployment') is not None
    cls = importlib.import_module('g1_move.deployment').DeploymentTracker
    with pytest.raises(ValueError):
        cls(project, state_path=project/'config/state.json')


def test_observed_config_change_cannot_be_undone_to_revive_old_confirmation(tracker, project):
    complete_to(tracker, project, 'hardware_identity')
    original = (project/'config/hardware.json').read_text()
    config(project, 'hardware', board='changed')
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'
    (project/'config/hardware.json').write_text(original)
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'
    assert tracker.snapshot()['session']['configuration_changed'] is True


def test_invalid_optional_config_content_change_invalidates_session(tracker, project):
    (project/'config/planner.json').write_text('{a')
    complete_to(tracker, project, 'empty_trajectory')
    (project/'config/planner.json').write_text('{b')
    assert stage(tracker, 'empty_trajectory')['status'] == 'stale'
    assert stage(tracker, 'hardware_identity')['status'] == 'complete'


def test_passed_matrix_flags_cannot_validate_invalid_transform(tracker, project):
    config(project, 'grasp_calibration', T_grasp_tcp=[['x']*4]*4)
    begin(tracker)
    complete_to(tracker, project, 'safety_stop')
    with pytest.raises(ValueError, match='T_grasp_tcp|变换'):
        tracker.record(pass_payload(tracker, project, 'hand_camera_calibration'))


def test_payload_id_with_invalid_shape_does_not_crash_snapshot(tracker, project):
    catalog = json.loads((project/'config/sorting_catalog.json').read_text())
    catalog['objects'][0]['payload_id'] = []
    write_json(project, 'config/sorting_catalog.json', catalog)
    assert stage(tracker, 'scene_payload_registration')['status'] == 'blocked'


def test_artifact_non_regular_file_is_rejected_before_opening(tracker, project, monkeypatch):
    import os
    os.mkfifo(project/'runs/pipe.json')
    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        assert path.name != 'pipe.json', 'must reject FIFO before a blocking open'
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded_open)
    with pytest.raises(ValueError, match='普通文件'):
        tracker.read_artifact('runs/pipe.json')


def test_calibration_and_catalog_updates_allow_same_session_progress(tracker, project):
    complete_to(tracker, project, 'feedback_precision')
    session_id = tracker.snapshot()['session']['id']
    config(project, 'grasp_calibration', calibration_revision='measured-new')
    config(project, 'model', tcp_verified=False)
    assert stage(tracker, 'hardware_identity')['status'] == 'complete'
    assert stage(tracker, 'safety_stop')['status'] == 'complete'
    assert stage(tracker, 'feedback_precision')['status'] == 'complete'
    config(project, 'model', tcp_verified=True)
    tracker.record(pass_payload(tracker, project, 'hand_camera_calibration'))
    config(project, 'scene', revision=2)
    tracker.record(pass_payload(tracker, project, 'scene_payload_registration'))
    assert tracker.snapshot()['session']['id'] == session_id
    assert stage(tracker, 'empty_trajectory')['status'] == 'ready'


def test_updated_camera_serial_invalidates_identity_and_descendants(tracker, project):
    complete_to(tracker, project, 'safety_stop')
    config(project, 'grasp_calibration', camera_serial='new-camera')
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'
    assert stage(tracker, 'safety_stop')['status'] == 'blocked'


def test_verified_catalog_with_missing_mass_cannot_pass(tracker, project):
    catalog = json.loads((project/'config/sorting_catalog.json').read_text())
    del catalog['payloads']['cube']['mass_kg']
    write_json(project, 'config/sorting_catalog.json', catalog)
    complete_to(tracker, project, 'hardware_identity')
    with pytest.raises(ValueError, match='catalog|目录'):
        tracker.record(pass_payload(tracker, project, 'scene_payload_registration'))


@pytest.mark.parametrize('mutation', ['overwrite','delete'])
def test_accepted_artifact_changed_after_record_is_stale(tracker, project, mutation):
    complete_to(tracker, project, 'hardware_identity')
    p = project/'runs/evidence/hardware_identity.json'
    if mutation == 'delete':
        p.unlink()
    else:
        p.write_text('{}')
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'
    assert any('证据' in b for b in stage(tracker, 'hardware_identity')['blockers'])


def test_reaccepting_changed_hardware_does_not_revive_old_safety_record(tracker, project):
    complete_to(tracker, project, 'safety_stop')
    config(project, 'hardware', board='unitree@other-board')
    assert stage(tracker, 'safety_stop')['status'] == 'blocked'
    tracker.record(pass_payload(tracker, project, 'hardware_identity'))
    assert stage(tracker, 'safety_stop')['status'] == 'stale'
    tracker.record(pass_payload(tracker, project, 'safety_stop'))
    assert stage(tracker, 'safety_stop')['status'] == 'complete'


@pytest.mark.parametrize('field,value', [('stage_id',[]), ('result',[])])
def test_malformed_record_fields_raise_validation_error(tracker, field, value):
    session = begin(tracker)
    payload = {'stage_id':'hardware_identity','result':'failed','note':'检查失败',
               'operator':'测试操作员','session_id':session['id']}
    payload[field] = value
    with pytest.raises(ValueError):
        tracker.record(payload)


def test_nonfinite_extra_payload_cannot_corrupt_history(tracker):
    session = begin(tracker)
    with pytest.raises(ValueError):
        tracker.record({'stage_id':'hardware_identity','result':'failed','note':'检查失败',
                        'operator':'测试操作员','session_id':session['id'], 'extra':float('nan')})
    assert tracker.snapshot()['execution_allowed'] is False


def test_old_safety_observation_cannot_be_reused_after_identity_reacceptance(tracker, project):
    complete_to(tracker, project, 'safety_stop')
    old_payload = pass_payload(tracker, project, 'safety_stop')
    config(project, 'hardware', board='unitree@new-controller')
    tracker.snapshot()
    tracker.record(pass_payload(tracker, project, 'hardware_identity'))
    assert stage(tracker, 'safety_stop')['status'] == 'stale'
    with pytest.raises(ValueError, match='observed_at|前置|重新采集'):
        tracker.record(old_payload)
    assert stage(tracker, 'safety_stop')['status'] != 'complete'


def test_old_observation_cannot_wash_away_own_configuration_invalidation(tracker, project):
    complete_to(tracker, project, 'hardware_identity')
    record = next(row for row in tracker.snapshot()['experiments']
                  if row['stage_id'] == 'hardware_identity' and row['provenance'] == 'operator_attested')
    old_payload = record['submitted_payload']
    config(project, 'hardware', board='unitree@new-controller')
    tracker.snapshot()
    with pytest.raises(ValueError, match='observed_at|重新采集'):
        tracker.record(old_payload)
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'


@pytest.mark.parametrize('key,value', [('forwarded_url','http://127.0.0.1:9999'), ('token_file','other.token')])
def test_changed_actual_hardware_connection_invalidates_identity(tracker, project, key, value):
    complete_to(tracker, project, 'robustness')
    config(project, 'hardware', **{key:value})
    snap = tracker.snapshot()
    assert snap['summary']['workflow_complete'] is False
    assert 'hardware_identity' in snap['session']['affected_stage_ids']
    assert stage(tracker, 'hardware_identity')['status'] == 'stale'


def test_new_observation_before_first_change_detection_can_be_recorded(tracker, project):
    complete_to(tracker, project, 'hardware_identity')
    previous = next(row for row in tracker.snapshot()['experiments']
                    if row['stage_id'] == 'hardware_identity' and row['provenance'] == 'operator_attested')
    config(project, 'hardware', board='unitree@new-controller')
    payload = previous['submitted_payload']
    artifact = tracker.read_artifact(payload['artifact_path'])['content']
    artifact['observed_at'] = datetime.now(timezone.utc).isoformat()
    write_json(project, payload['artifact_path'], artifact)
    tracker.record(payload)
    assert stage(tracker, 'hardware_identity')['status'] == 'complete'
