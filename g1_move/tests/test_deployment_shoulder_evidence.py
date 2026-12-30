import copy
import json

import pytest

from g1_move.deployment_evidence import normalize_report, scan_reports


def report():
    return {
        'schema': 'g1_move_manual_shoulder_analysis/v1',
        'mode': 'read_only_offline', 'execution_allowed': False,
        'trace': '/recorded/shoulder.jsonl', 'capture_end_marker_seen': True,
        'record_counts': {'command': 300, 'state': 310},
        'strict_pairing': {'max_age_s': .020, 'accepted': 290,
                           'rejected': {'command_age_over_20ms': 20},
                           'source_identity_verified': False, 'hardware_clock_synchronized': False},
        'held_pose_quality': {'min_duration_s': 3., 'max_abs_dq_rad_s': .03,
                              'max_position_span_rad': .005, 'max_command_span_rad': .002,
                              'max_record_gap_s': .05},
        'stationary_holds': [],
        'constant_command_window': {
            'duration_s': 3.5, 'samples': 290, 'qualified_continuous_hold': False,
            'actual_deg': 53., 'target_deg': 60., 'error_deg': 7.,
            'max_command_pair_age_s': .019, 'position_span_deg': 1.2,
            'target_span_deg': 0., 'raw_velocity_threshold_exceeded_samples': 4,
            'raw_abs_velocity_quantiles_rad_s': {'0.5': .01, '1.0': .2}},
        'source_metadata': [{'kind': 'capture_metadata', 'created_at_utc': '2026-10-20T09:30:00+00:00'}],
        'conclusion': 'Constant-command statistics available; strict hold criterion did not pass.',
        'limitations': ['Reception-time pairing is not hardware synchronization.'],
    }


def normalized(value=None):
    return normalize_report(report() if value is None else value, 'runs/trial/shoulder_analysis.json')


def test_shoulder_analysis_keeps_data_quality_failure_and_raw_measurements():
    data = report(); original = copy.deepcopy(data)
    row = normalized(data)
    assert row is not None
    assert row['stage_id'] == 'feedback_precision'
    assert row['status'] == 'blocked'
    assert row['diagnosis']['code'] == 'held_pose_unqualified'
    assert row['metrics']['record_counts'] == data['record_counts']
    assert row['metrics']['strict_pairing'] == data['strict_pairing']
    assert row['metrics']['constant_command_window'] == data['constant_command_window']
    assert row['metrics']['stationary_hold_count'] == 0
    assert row['diagnosis']['possible_causes'] == []
    assert data == original


def test_empty_command_counter_is_zero_not_a_successful_analysis():
    data = report()
    data['record_counts'] = {'state': 310}
    data['strict_pairing'].update(accepted=0, rejected={'no_prior_command': 310})
    data['constant_command_window'] = None
    row = normalized(data)
    assert row['status'] == 'blocked'
    assert row['diagnosis']['code'] == 'command_state_pairs_missing'
    assert row['metrics']['command_count'] == 0
    assert row['metrics']['feedback_count'] == 310
    assert row['metrics']['paired_count'] == 0
    assert 'no_prior_command' in '\n'.join(row['diagnosis']['observed'])


def test_diagnostic_limits_are_explicitly_separate_from_hardware_protection():
    row = normalized()
    by_name = {item['id']: item for item in row['diagnosis']['constraints']}
    speed = by_name['constant_window_peak_speed']
    assert speed['name'] == '恒定目标窗口：原始速度峰值'
    assert speed['actual'] == .2
    assert speed['limit'] == .03
    assert speed['delta'] == pytest.approx(.17)
    assert speed['unit'] == 'rad/s'
    span = by_name['constant_window_position_span']
    assert span['actual'] == 1.2
    assert span['limit'] == pytest.approx(.005 * 180 / 3.141592653589793)
    assert span['unit'] == 'deg'
    assert all(item['scope'] == 'offline_diagnostic_threshold' for item in by_name.values())
    assert all('不是硬件保护限值' in item['assessment'] for item in by_name.values())


def test_qualified_holds_are_recorded_without_hardware_or_deployment_pass():
    data = report()
    data['stationary_holds'] = [{'duration_s': 3.1, 'samples': 220,
        'peak_abs_dq_rad_s': .02, 'max_command_pair_age_s': .015,
        'position_span_rad': .004, 'command_span_rad': .001,
        'actual_deg': 53., 'target_deg': 60., 'error_deg': 7.}]
    row = normalized(data)
    assert row['status'] == 'recorded'
    assert row['metrics']['stationary_hold_count'] == 1
    assert row['metrics']['stationary_holds'] == data['stationary_holds']
    assert row['provenance'] == 'offline'
    assert row['execution_allowed'] is False
    assert row['current_hardware_state'] is False
    assert row['deployment_pass'] is False
    assert row['metrics']['physical_stop_verified'] is False
    assert row['timestamp'] == '2026-10-20T09:30:00+00:00'
    assert '自动验收' in '\n'.join(row['diagnosis']['observed'])


def test_missing_values_stay_unknown_and_incomplete_capture_is_visible():
    data = report()
    data.pop('record_counts')
    data['strict_pairing'] = {}
    data['held_pose_quality'] = {}
    data['constant_command_window'] = None
    data['capture_end_marker_seen'] = False
    data['source_metadata'] = []
    row = normalized(data)
    assert row['status'] == 'blocked'
    assert row['metrics']['command_count'] is None
    assert row['metrics']['paired_count'] is None
    assert row['timestamp'] is None
    assert '结束标记' in '\n'.join(row['diagnosis']['observed'])
    assert all(item['actual'] is None and item['limit'] is None for item in row['diagnosis']['constraints'])


@pytest.mark.parametrize("filename", ["shoulder_analysis.json", "shoulder_manual_capture_20261019_01.analysis.json"])
def test_report_scanner_finds_the_documented_shoulder_analysis_filename(tmp_path, filename):
    path = tmp_path / "runs/trial_001" / filename
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report()))
    result = scan_reports(tmp_path)
    assert result['scan_errors'] == []
    assert len(result['experiments']) == 1
    assert result['experiments'][0]['source_path'] == 'runs/trial_001/' + filename


def test_diagnose_wrapper_remains_an_offline_action():
    row = normalize_report({'kind': 'deployment_action', 'action_id': 'diagnose_report',
                            'stage_id': 'feedback_precision', 'result': report()}, 'runs/report.json')
    assert row['provenance'] == 'offline'
    assert row['diagnosis']['code'] == 'held_pose_unqualified'
    assert row['metrics']['paired_count'] == 290
    assert row['current_hardware_state'] is False


@pytest.mark.parametrize('field,value', [
    ('stationary_holds', 'yes'), ('record_counts', []), ('strict_pairing', None),
    ('constant_command_window', 42), ('source_metadata', {}),
])
def test_malformed_fields_do_not_crash_or_claim_pass(field, value):
    data = report(); data[field] = value
    row = normalized(data)
    assert row is not None and row['status'] != 'passed'
    json.dumps(row, allow_nan=False)


def snapshot_preflight():
    return {'schema_version': 1, 'kind': 'field_snapshot_preflight',
        'created_at': '2026-10-23T00:00:00+00:00', 'status': 'checked',
        'provenance': 'offline_saved_observation', 'input_valid': True,
        'source_path': '/saved/d435_snapshot', 'quality': {'point_count': 270682},
        'capture': {'captured_unix_s': 1791853431.88, 'historical_record': True},
        'identity': {'serial_match': True}, 'calibration': {'tcp_present': False},
        'dependencies': [{'id': 'main_python', 'exists': True}],
        'hand_profile': {'verified': False}, 'issues': [{'code': 'tcp_missing'}],
        'commands': [{'id': 'infer', 'label': '运行后续离线推理', 'command': 'x' * 4000, 'ready': False}],
        'diagnosis': {'title': '实拍文件预检完成', 'code': 'tcp_missing',
            'observed': ['T_grasp_tcp 缺失'], 'possible_causes': [],
            'next_actions': ['核验标定'], 'constraints': []},
        'execution_allowed': False, 'deployment_pass': False}


def test_snapshot_preflight_preserves_full_commands_and_data_without_passing_deployment():
    data = snapshot_preflight()
    row = normalize_report(data, 'runs/trial/snapshot_preflight.json')
    assert row is not None
    assert row['kind'] == 'field_snapshot_preflight'
    assert row['status'] == 'recorded'
    assert row['provenance'] == 'offline'
    assert row['diagnosis']['code'] == data['diagnosis']['code']
    assert row['commands'] == data['commands']
    assert row['observation_source_path'] == data['source_path']
    assert row['source_path'] == 'runs/trial/snapshot_preflight.json'
    for key in ['input_valid', 'quality', 'capture', 'identity', 'calibration', 'dependencies', 'hand_profile']:
        assert row[key] == data[key]
        assert row['metrics'][key] == data[key]
    assert row['current_hardware_state'] is False and row['deployment_pass'] is False
    assert row['execution_allowed'] is False and row['fresh_capture_verified'] is False


def test_invalid_snapshot_is_blocked_and_failed_input_is_not_current_hardware():
    data = snapshot_preflight()
    data.update(status='blocked', input_valid=False, execution_allowed=True, deployment_pass=True)
    row = normalize_report(data, 'runs/field_snapshot.json')
    assert row['status'] == 'blocked'
    assert row['execution_allowed'] is False and row['deployment_pass'] is False
    assert row['current_hardware_state'] is False


@pytest.mark.parametrize('filename', ['snapshot_preflight.json', 'field_snapshot.json'])
def test_scanner_finds_snapshot_preflight_reports(tmp_path, filename):
    path = tmp_path / 'runs' / filename; path.parent.mkdir()
    path.write_text(json.dumps(snapshot_preflight()))
    rows = scan_reports(tmp_path)['experiments']
    assert len(rows) == 1
    assert rows[0]['kind'] == 'field_snapshot_preflight'


def test_snapshot_diagnosis_action_keeps_commands_available():
    row = normalize_report({'kind': 'deployment_action', 'action_id': 'diagnose_report',
        'stage_id': 'scene_payload_registration', 'result': snapshot_preflight()}, 'runs/action_report.json')
    assert row['kind'] == 'field_snapshot_preflight'
    assert len(row['commands'][0]['command']) == 4000
    assert row['status'] == 'recorded'


def scene_geometry_report():
    return {'schema_version': 1, 'frame': 'torso_link', 'provenance': 'offline_geometry',
        'execution_allowed': False,
        'support_plane': {'rmse_m': .003, 'inlier_count': 13088},
        'registration': {'status': 'local_plane_fit_only', 'full_pose_observed': False,
            'observability': {'normal': True, 'height': True, 'in_plane_translation': False,
                              'yaw': False, 'complete_footprint': False},
            'warnings': ['multiple_eligible_support_planes']},
        'diagnostics': {'input_point_count': 270682, 'eligible_support_planes': 8,
                        'detected_object_count': 5},
        'blockers': ['support_plane_selection_ambiguous', 'table_registration_incomplete'],
        'source': '/saved/rgbd', 'created_at': '2026-10-23T00:00:00+00:00'}


def test_scene_geometry_reports_ambiguity_and_unobserved_axes_without_inventing_cause():
    data = scene_geometry_report()
    row = normalize_report(data, 'runs/scene_report.json')
    assert row is not None and row['status'] == 'blocked'
    assert row['stage_id'] == 'scene_payload_registration'
    assert row['blockers'] == data['blockers']
    assert row['metrics']['diagnostics'] == data['diagnostics']
    assert row['observability'] == data['registration']['observability']
    assert row['diagnosis']['possible_causes'] == []
    text = '\n'.join(row['diagnosis']['observed'])
    assert '8' in text and '候选承载平面' in text
    assert '面内平移' in text and '航向' in text
    assert row['current_hardware_state'] is False and row['execution_allowed'] is False


def test_scene_geometry_without_blockers_is_recorded_and_requires_specific_shape():
    data = scene_geometry_report(); data['blockers'] = []
    row = normalize_report(data, 'runs/scene_report.json')
    assert row['status'] == 'recorded' and row['deployment_pass'] is False
    for field, value in [('provenance', 'hardware'), ('frame', 'color_optical_frame'), ('registration', None)]:
        changed = dict(data, **{field: value})
        assert normalize_report(changed, 'runs/scene_report.json') is None


def test_scene_report_filename_is_visible_in_bounded_report_scan(tmp_path):
    path = tmp_path / 'runs/prepared/scene_report.json'; path.parent.mkdir(parents=True)
    path.write_text(json.dumps(scene_geometry_report()))
    rows = scan_reports(tmp_path)['experiments']
    assert len(rows) == 1 and rows[0]['kind'] == 'offline_scene_geometry_report'
