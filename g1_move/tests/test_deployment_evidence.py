import json
import os
from pathlib import Path

import pytest

from g1_move.deployment_evidence import normalize_report, scan_reports


def write_report(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def task_report(error=None):
    return {'schema_version': 1, 'provenance': 'synthetic',
            'status': 'failed_simulated' if error else 'completed_simulated',
            'physical_grasp_verified': False, 'robot_commands_sent': 0,
            'attempt': {'attempt_id': 'attempt-1', 'trial_id': 'trial-1',
                        'terminal_state': 'failed' if error else 'completed',
                        'started_at_utc': '2026-10-22T10:00:00Z',
                        'error': error, 'grasp_verified': True,
                        'events': [{'event': 'motion_started', 'stage': 'transport'}]}}


def test_synthetic_grasp_success_cannot_claim_physical_success():
    row = normalize_report(task_report(), 'runs/task_success.json')
    assert row['status'] == 'passed'
    assert row['provenance'] == 'synthetic'
    assert row['stage_id'] == 'single_grasp'
    assert row['execution_allowed'] is False
    assert row['current_hardware_state'] is False
    assert any('合成' in x for x in row['diagnosis']['observed'])


def test_task_failure_retains_phase_and_specific_error():
    row = normalize_report(task_report('ValueError: scene monitor blocked phase: replan_required'), 'runs/task_scene_change.json')
    assert row['status'] == 'failed'
    assert row['diagnosis']['code'] == 'scene_changed'
    assert row['metrics']['last_stage'] == 'transport'
    assert 'replan_required' in row['error']
    assert row['source_path'] == 'runs/task_scene_change.json'


def test_specific_experiment_error_wins_over_outer_hold_message():
    report = {'kind': 'terminal', 'backend_state': 'RECOVERY_REQUIRED',
              'reason': '精度实验停止更新；保留最后命令，需明确释放控制',
              'precision_experiment': {'run_id': 'run-7', 'phase': 'faulted',
                  'reason': 'update interval exceeds limit', 'commits': 10,
                  'compensation_updates': 10, 'candidate': {'phase': 'cancelled'}},
              'holding': True, 'control_released': False}
    row = normalize_report(report, 'runs/upper_terminal.json')
    assert row['provenance'] == 'historical_hardware'
    assert row['error'] == 'update interval exceeds limit'
    assert row['diagnosis']['code'] == 'update_timeout'
    assert row['metrics']['compensation_updates'] == 10
    assert row['status'] == 'failed'
    assert row['current_hardware_state'] is False
    assert row['diagnosis']['possible_causes']


def test_prepared_process_does_not_mean_experiment_completed():
    report = {'backend_state': 'DISARMED', 'precision_experiment': {
        'run_id': None, 'phase': 'idle', 'commits': 0, 'compensation_updates': 0,
        'entry': {'qualified': False, 'reason': 'waiting for bounded hold'}},
        'precision_runtime': {'status': 'ready'}}
    row = normalize_report(report, 'runs/precision_ready.json')
    assert row['status'] == 'blocked'
    assert row['diagnosis']['code'] == 'entry_not_ready'
    assert row['provenance'] == 'historical_hardware'


def test_arrival_unverified_keeps_board_success_separate():
    row = normalize_report({'goal_id': 'g', 'state': 'arrival_unverified',
        'board_success': True, 'arrival_verified': False,
        'arrival': {'verified': False, 'reason': 'measured arrival did not stay within limits',
                    'max_error_rad': .18, 'stable_sec': 0}}, 'runs/execution-g.json')
    assert row['status'] == 'failed'
    assert row['stage_id'] == 'feedback_precision'
    assert row['diagnosis']['code'] == 'arrival_unverified'
    assert row['metrics']['board_success'] is True
    assert row['metrics']['arrival_verified'] is False
    assert row['provenance'] == 'historical_hardware'


def test_monitor_cancel_ack_is_not_stop_confirmation():
    report = {'evidence_level': 'offline_event_replay', 'provenance': 'synthetic',
              'status': 'failure_latched', 'plan_id': 'plan-1',
              'reasons': ['scene_changed', 'stop_confirmation_timeout'],
              'physical_stop_verified': False}
    row = normalize_report(report, 'runs/monitor_stop.json')
    assert row['stage_id'] == 'safety_stop'
    assert row['status'] == 'failed'
    assert row['diagnosis']['code'] == 'stop_unconfirmed'
    assert 'stop_confirmation_timeout' in row['error']


def test_blocked_candidate_exposes_each_missing_requirement():
    row = normalize_report({'ready_for_replay': False, 'hardware_ready': False,
         'provenance': 'recorded_candidate_readiness_probe',
         'blockers': ['tcp_missing', 'registered_payload_missing', 'placement_pose_missing'],
         'hardware_blockers': ['physical_evidence_missing']}, 'runs/recorded_blocked.json')
    assert row['status'] == 'blocked'
    assert row['stage_id'] == 'hand_camera_calibration'
    assert row['provenance'] == 'offline'
    assert row['diagnosis']['code'] == 'tcp_missing'
    assert len(row['diagnosis']['observed']) >= 3


def test_benchmark_wrapper_never_turns_replay_pass_into_hardware_pass():
    row = normalize_report({'artifact_kind': 'report', 'created_at': '2026-10-22T13:00:00Z',
        'hardware_action': False, 'result': {'manifest_id': 'm', 'replay_pass': True,
        'integrity_pass': True, 'performance_pass': True, 'precision_hardware_pass': False,
        'hardware_pass': False, 'overall': {'success_rate': .99}, 'attempts': [], 'issues': []}},
        'runs/precision/report-a.json')
    assert row['stage_id'] == 'sorting'
    assert row['status'] == 'passed'
    assert row['provenance'] == 'synthetic'
    assert row['metrics']['hardware_pass'] is False
    assert row['timestamp'] == '2026-10-22T13:00:00Z'


def test_unknown_failure_does_not_invent_a_root_cause():
    row = normalize_report(task_report('driver returned mystery code 771'), 'runs/task_failure.json')
    assert row['diagnosis']['code'] == 'unclassified_failure'
    assert '未定位' in row['diagnosis']['title']
    assert row['error'] == 'driver returned mystery code 771'
    assert normalize_report({'some_config': True}, 'runs/config.json') is None


def test_offline_precision_failure_remains_offline():
    row = normalize_report({'kind': 'synthetic_precision_envelope',
        'hardware_precision_verified': False, 'execution_allowed': False,
        'runs': [{'status': 'faulted', 'fault': 'update interval exceeds limit'}]},
        'runs/offline_precision/envelope/summary.json')
    assert row['provenance'] == 'synthetic'
    assert row['stage_id'] == 'feedback_precision'
    assert row['status'] == 'failed'


def test_scan_returns_recent_reports_and_reports_corrupt_large_and_symlink_files(tmp_path):
    old = write_report(tmp_path, 'runs/old/task_result.json', task_report())
    recent = write_report(tmp_path, 'runs/task_failure.json', task_report('unknown failure'))
    os.utime(old, (10, 10)); os.utime(recent, (20, 20))
    damaged = tmp_path / 'runs/report_broken.json'; damaged.write_text('{')
    large = tmp_path / 'runs/report_large.json'; large.write_text(' ' * (2 * 1024 * 1024 + 1))
    outside = write_report(tmp_path, 'secret.json', task_report())
    (tmp_path / 'runs/report_link.json').symlink_to(outside)
    write_report(tmp_path, 'models/task_hidden.json', task_report())
    result = scan_reports(tmp_path, limit=1)
    assert len(result['experiments']) == 1
    assert result['experiments'][0]['source_path'] == 'runs/task_failure.json'
    codes = {x['code'] for x in result['scan_errors']}
    assert {'invalid_json', 'file_too_large', 'symlink_rejected'} <= codes
    assert all('secret' not in row['source_path'] for row in result['experiments'])


def test_scan_refuses_symlink_runs_directory(tmp_path):
    outside = tmp_path / 'elsewhere'; outside.mkdir()
    write_report(outside, 'task_result.json', task_report())
    (tmp_path / 'runs').symlink_to(outside, target_is_directory=True)
    result = scan_reports(tmp_path)
    assert result['experiments'] == []
    assert result['scan_errors'][0]['code'] == 'symlink_rejected'


def test_scan_jsonl_terminal_attempt_and_invalid_lines(tmp_path):
    path = tmp_path / 'runs' / 'task_events.jsonl'; path.parent.mkdir()
    attempt = task_report('grasp not independently verified')['attempt']
    attempt['provenance'] = 'synthetic'
    path.write_text(json.dumps({'event': 'attempt_started'}) + '\nBAD LINE\n' +
                    json.dumps({'event': 'attempt_finished', 'attempt': attempt}) + '\n')
    result = scan_reports(tmp_path)
    assert len(result['experiments']) == 1
    assert result['experiments'][0]['diagnosis']['code'] == 'grasp_unverified'
    assert any(row['code'] == 'invalid_jsonl_line' for row in result['scan_errors'])


def test_scan_has_a_read_budget_without_scanning_other_trees(tmp_path):
    for index in range(185):
        write_report(tmp_path, f'runs/report-{index:03d}.json', task_report())
    result = scan_reports(tmp_path, limit=300)
    assert len(result['experiments']) <= 160
    assert any(x['code'] == 'scan_limit' for x in result['scan_errors'])


def test_malformed_untrusted_fields_do_not_crash_report_normalization():
    for data in [None, [], {'attempt': []}, {'precision_experiment': []},
                 {'ready_for_replay': False, 'blockers': {'bad': 'shape'}},
                 {'manifest_id': 'm', 'integrity_pass': False, 'issues': [None, {'x': 2}]}]:
        row = normalize_report(data, 'runs/report_malformed.json')
        assert row is None or isinstance(row['diagnosis']['observed'], list)


def test_constraints_show_actual_limit_without_claiming_limit_is_wrong():
    row = normalize_report({'precision_experiment': {'run_id': 'r', 'phase': 'faulted',
        'reason': 'update interval exceeds limit', 'actual_update_interval_s': .062,
        'max_update_interval_s': .05,
        'entry': {'qualified': False, 'required_duration_s': 3.0,
                  'evidence': {'window': {'duration_s': 1.732}}}}}, 'runs/precision_terminal.json')
    by_name = {c['name']: c for c in row['diagnosis']['constraints']}
    assert by_name['update_interval']['actual'] == .062
    assert by_name['update_interval']['limit'] == .05
    assert by_name['update_interval']['relation'] == '<='
    assert by_name['update_interval']['delta'] == pytest.approx(.012)
    assert by_name['entry_duration']['actual'] == 1.732
    assert by_name['entry_duration']['limit'] == 3.0
    assert any('不代表' in c['assessment'] for c in by_name.values())


def test_missing_constraint_values_remain_unknown():
    row = normalize_report({'precision_experiment': {'phase': 'faulted',
        'reason': 'update interval exceeds limit'}}, 'runs/precision_terminal.json')
    update = next(c for c in row['diagnosis']['constraints'] if c['name'] == 'update_interval')
    assert update['actual'] is None and update['limit'] is None and update['delta'] is None


def test_isolated_precision_fixture_is_never_historical_hardware():
    report = {'scope': 'board-isolated control-loop timing; no DDS commands',
              'hardware_commands_sent': 0, 'precision_experiment': {
              'run_id': 'isolated', 'phase': 'faulted', 'reason': 'update interval exceeds limit'}}
    row = normalize_report(report, 'runs/upper_loop_timing/results/fixture.json')
    assert row['provenance'] == 'offline'
    assert row['current_hardware_state'] is False


def test_explicit_offline_execution_provenance_wins_over_board_shape():
    report = {'provenance': 'offline', 'goal_id': 'g', 'board_success': True,
              'arrival_verified': True}
    assert normalize_report(report, 'runs/execution_result.json')['provenance'] == 'offline'


def test_scan_reports_symlink_directories_without_following(tmp_path):
    outside = tmp_path / 'elsewhere'; outside.mkdir()
    write_report(outside, 'task_secret.json', task_report())
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'runs' / 'reports').symlink_to(outside, target_is_directory=True)
    result = scan_reports(tmp_path)
    assert result['experiments'] == []
    assert any(x['code'] == 'symlink_rejected' for x in result['scan_errors'])


def test_isolated_timing_benchmark_has_its_own_offline_result():
    row = normalize_report({'schema': 'upper_control_wallclock_benchmark/v1',
        'passed': True, 'ready_to_track': True, 'hardware_execution': False,
        'dds_initialized': False, 'robot_commands_sent': 0,
        'accepted_update_interval': {'max_ms': 38.338},
        'terminal': {'precision_experiment': {'phase': 'ready_to_track'}}},
        'runs/upper_control_timing.json')
    assert row is not None
    assert row['provenance'] == 'offline'
    assert row['status'] == 'passed'
    assert row['stage_id'] == 'feedback_precision'


def test_scan_parent_replacement_cannot_redirect_file_read(tmp_path, monkeypatch):
    parent = tmp_path / 'runs' / 'nested'
    report_path = write_report(tmp_path, 'runs/nested/task_result.json', task_report())
    outside = tmp_path / 'elsewhere'; outside.mkdir()
    external = task_report(); external['attempt']['attempt_id'] = 'outside-secret'
    write_report(outside, 'task_result.json', external)
    real_open = os.open
    swapped = False

    def replace_parent_then_open(path, flags, *args, **kwargs):
        nonlocal swapped
        if not swapped and str(path) in (str(report_path), 'task_result.json'):
            parent.rename(tmp_path / 'retained')
            parent.symlink_to(outside, target_is_directory=True)
            swapped = True
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', replace_parent_then_open)
    result = scan_reports(tmp_path)
    assert not any('outside-secret' in row['id'] for row in result['experiments'])


def test_nonfinite_input_cannot_break_json_response_serialization():
    report = task_report(); report['attempt']['duration_s'] = float('nan')
    row = normalize_report(report, 'runs/task_result.json')
    assert row['metrics']['duration_s'] is None
    json.dumps(row, allow_nan=False)


def test_jsonl_budget_keeps_terminal_tail_instead_of_old_running_state(tmp_path):
    path = tmp_path / 'runs' / 'task_events.jsonl'; path.parent.mkdir()
    running = task_report()['attempt']; running['terminal_state'] = 'running'
    failed = task_report('grasp not independently verified')['attempt']
    path.write_text(json.dumps({'attempt': running}) + '\n' +
                    ('{"event":"sample"}\n' * 2050) +
                    json.dumps({'event': 'attempt_finished', 'attempt': failed}) + '\n')
    result = scan_reports(tmp_path)
    assert len(result['experiments']) == 1
    assert result['experiments'][0]['status'] == 'failed'
    assert any(x['code'] == 'scan_limit' for x in result['scan_errors'])


def test_action_diagnosing_history_stays_an_offline_action():
    original = normalize_report({'backend_state': 'RECOVERY_REQUIRED', 'precision_experiment': {
        'run_id': 'old-run', 'phase': 'faulted', 'reason': 'update interval exceeds limit'}},
        'runs/original_terminal.json')
    row = normalize_report({'kind': 'deployment_action', 'created_at': '2026-10-22T17:00:00Z',
        'action_id': 'diagnose_report', 'stage_id': 'feedback_precision', 'status': 'failed',
        'provenance': 'offline', 'input_path': 'runs/original_terminal.json',
        'result': original, 'error': original['error']}, 'runs/deployment_console/actions/new.json')
    assert row is not None
    assert row['provenance'] == 'offline'
    assert row['diagnosis']['code'] == 'update_timeout'
    assert row['timestamp'] == '2026-10-22T17:00:00Z'
    assert row['metrics']['input_provenance'] == 'historical_hardware'
    assert row['source_path'] == 'runs/deployment_console/actions/new.json'


def test_action_preserves_synthetic_task_source():
    row = normalize_report({'kind': 'deployment_action', 'action_id': 'task_replay',
        'stage_id': 'single_grasp', 'status': 'completed_simulated', 'provenance': 'offline',
        'result': task_report()}, 'runs/deployment_console/actions/one.json')
    assert row['provenance'] == 'synthetic'
    assert row['status'] == 'passed'


def test_many_new_tool_actions_do_not_hide_every_hardware_failure(tmp_path):
    old = write_report(tmp_path, 'runs/upper_terminal.json', {
        'backend_state': 'RECOVERY_REQUIRED', 'precision_experiment': {
        'run_id': 'old-run', 'phase': 'faulted', 'reason': 'update interval exceeds limit'}})
    os.utime(old, (1, 1))
    for index in range(170):
        write_report(tmp_path, f'runs/deployment_console/actions/{index}.json', {
            'kind': 'deployment_action', 'action_id': 'inspect_constraints', 'stage_id': 'feedback_precision',
            'status': 'completed_offline', 'provenance': 'offline', 'result': {'safe': True}})
    result = scan_reports(tmp_path, limit=20)
    assert len(result['experiments']) == 20
    assert any(x['provenance'] == 'historical_hardware' for x in result['experiments'])
    assert any(x['source_path'].startswith('runs/deployment_console/actions/') for x in result['experiments'])


def test_diagnosing_a_previous_action_preserves_outer_action_identity():
    inner = normalize_report({'kind': 'deployment_action', 'action_id': 'task_replay',
        'stage_id': 'single_grasp', 'status': 'completed_simulated', 'result': task_report()},
        'runs/deployment_console/actions/inner.json')
    row = normalize_report({'kind': 'deployment_action', 'action_id': 'diagnose_report',
        'stage_id': 'single_grasp', 'status': 'passed', 'result': inner},
        'runs/deployment_console/actions/outer.json')
    assert row['metrics']['action_id'] == 'diagnose_report'
    assert row['provenance'] == 'synthetic'


def test_action_untrusted_stage_shape_does_not_crash_normalization():
    row = normalize_report({'kind': 'deployment_action', 'stage_id': [],
                            'result': {'stage_id': {}, 'diagnosis': {}}}, 'runs/actions.json')
    assert row['stage_id'] == 'software'


def test_action_keeps_explicit_synthetic_source_for_unrecognized_tool_output():
    row = normalize_report({'kind': 'deployment_action', 'action_id': 'check_hand',
        'stage_id': 'hand_camera_calibration', 'status': 'completed_offline',
        'result': {'provenance': 'synthetic', 'collision_free_for_proxy': True}},
        'runs/deployment_console/actions/geometry.json')
    assert row['provenance'] == 'synthetic'


def test_empty_onsite_template_is_saved_not_passed():
    row = normalize_report({'kind': 'deployment_action', 'action_id': 'evidence_template',
        'stage_id': 'safety_stop', 'status': 'completed_offline', 'provenance': 'offline',
        'result': {'kind': 'onsite_step_evidence', 'outcome': 'pending',
                   'provenance': 'unverified', 'checks': {'physical_stop': False}}},
        'runs/deployment_console/actions/template.json')
    assert row['status'] == 'recorded'
    assert row['provenance'] == 'offline'
    assert row['diagnosis']['code'] != 'recorded_pass'
