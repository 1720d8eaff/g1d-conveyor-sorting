"""Pure recorded-event supervisor checks; no robot, clock or camera access."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path

import pytest


BINDING = {'scene_id': 'scene-a', 'camera_id': 'camera-a',
           'camera_transform_id': 'extrinsic-a', 'target_id': 'target-a',
           'T_torso_camera_used': [[1., 0., 0., .1], [0., 1., 0., .2],
                                   [0., 0., 1., .3], [0., 0., 0., 1.]]}


def replay(events, **overrides):
    # An assertion gives a useful initial red before the module is implemented.
    assert importlib.util.find_spec('g1_move.grasp_monitor') is not None, 'offline monitor implementation missing'
    monitor = importlib.import_module('g1_move.grasp_monitor')
    payload = {'schema_version': 1, 'provenance': 'synthetic',
               'clock_source': 'local_monotonic_recording',
               'plan': {'plan_id': 'plan-a', 'binding': copy.deepcopy(BINDING)},
               'events': events}
    payload.update(overrides)
    return monitor.run_monitor_replay(payload)


def observation(now=0., sequence=1, **overrides):
    event = {'type': 'observation', 'receipt_time_s': now, 'captured_time_s': now,
             'frame_sequence': sequence, 'binding': copy.deepcopy(BINDING), 'scene_changed': False}
    event.update(overrides)
    return event


def stop(now=.3, **overrides):
    event = {'type': 'stop_evidence', 'receipt_time_s': now, 'captured_time_s': now,
             'stop_sequence': 1, 'plan_id': 'plan-a', 'stopped': True}
    event.update(overrides)
    return event


def changed():
    return observation(.1, 2, scene_changed=True)


def assert_disabled(result):
    assert result['execution_allowed'] is False
    assert result['physical_stop_verified'] is False
    assert result['hardware_commands_sent'] == 0
    json.dumps(result, allow_nan=False)


def test_changed_scene_cancels_once_and_old_completion_cannot_resume():
    result = replay([observation(), changed(), observation(.2, 3, scene_changed=True),
                     {'type': 'completion', 'receipt_time_s': .25, 'plan_id': 'plan-a'}])
    assert result['status'] == 'waiting_for_stop'
    assert [a['kind'] for a in result['actions']] == ['simulated_cancel']
    assert result['simulated_stop_confirmed'] is False
    assert any(e['decision'] == 'completion_ignored_after_cancel' for e in result['event_log'])
    assert_disabled(result)


def test_ack_is_not_stop_and_late_stop_cannot_clear_timeout_latch():
    result = replay([observation(), changed(),
                     {'type': 'cancel_ack', 'receipt_time_s': .2, 'plan_id': 'plan-a', 'accepted': True},
                     {'type': 'tick', 'receipt_time_s': 2.1}, stop(2.2), observation(2.3, 3)])
    assert result['status'] == 'failure_latched'
    assert 'stop_confirmation_timeout' in result['reasons']
    assert result['simulated_stop_confirmed'] is False
    assert len(result['actions']) == 1


def test_stop_then_fresh_reobservation_requires_replan_without_execute():
    new_binding = dict(BINDING, scene_id='scene-b')
    result = replay([observation(), changed(), stop(),
                     observation(.4, 3, binding=new_binding),
                     {'type': 'completion', 'receipt_time_s': .5, 'plan_id': 'plan-a'}])
    assert result['status'] == 'replan_required'
    assert result['simulated_stop_confirmed'] is True
    assert result['reobservation']['binding']['scene_id'] == 'scene-b'
    assert [a['kind'] for a in result['actions']] == ['simulated_cancel', 'request_reobservation', 'request_replan']
    assert_disabled(result)


def test_observation_before_stop_or_captured_before_stop_does_not_count_as_reobservation():
    result = replay([observation(), changed(), observation(.2, 3), stop(.3),
                     observation(.4, 4, captured_time_s=.25)])
    assert result['status'] == 'stopped_reobserve_required'
    assert result['reobservation'] is None
    assert 'reobservation_not_after_stop' in result['reasons']


@pytest.mark.parametrize('event,reason', [
    ({'type': 'tick', 'receipt_time_s': 1.01}, 'observation_gap_exceeded'),
    (observation(.2, 1), 'observation_sequence_not_increasing'),
    (observation(1.1, 2, captured_time_s=0.), 'observation_stale'),
    (observation(.1, 2, captured_time_s=.2), 'observation_capture_in_future'),
    (observation(.1, 2, captured_time_s=-.1), 'observation_capture_invalid'),
    (observation(.2, 2, captured_time_s=0.), 'observation_capture_not_increasing'),
])
def test_bad_observation_or_gap_invalidates_active_plan(event, reason):
    result = replay([observation(), event])
    assert result['status'] == 'waiting_for_stop'
    assert reason in result['reasons']
    assert len(result['actions']) == 1


def test_missing_first_observation_is_not_ready():
    result = replay([{'type': 'tick', 'receipt_time_s': 0.}])
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_missing' in result['reasons']


@pytest.mark.parametrize('key', ['scene_id', 'camera_id', 'camera_transform_id', 'target_id'])
def test_binding_mismatch_cancels_even_with_unchanged_geometry(key):
    mismatch = dict(BINDING, **{key: 'wrong'})
    result = replay([observation(), observation(.1, 2, binding=mismatch)])
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_binding_mismatch' in result['reasons']


@pytest.mark.parametrize('evidence,reason', [
    (stop(plan_id='plan-other'), 'stop_plan_mismatch'),
    (stop(captured_time_s=.05), 'stop_evidence_predates_cancel'),
    (stop(captured_time_s=.4), 'stop_capture_in_future'),
    (stop(stopped=False), 'stop_not_confirmed'),
    (stop(1.5, captured_time_s=.2), 'stop_evidence_stale'),
])
def test_unmatched_or_stale_stop_never_releases_wait(evidence, reason):
    result = replay([observation(), changed(), evidence])
    assert result['status'] == 'waiting_for_stop'
    assert result['simulated_stop_confirmed'] is False
    assert reason in result['reasons']


def test_cancel_failure_is_latched_despite_later_valid_stop():
    result = replay([observation(), changed(),
                     {'type': 'cancel_ack', 'receipt_time_s': .2, 'plan_id': 'plan-a', 'accepted': False},
                     stop(), observation(.4, 3)])
    assert result['status'] == 'failure_latched'
    assert 'cancel_rejected' in result['reasons']
    assert result['simulated_stop_confirmed'] is False


def test_wrong_plan_ack_cannot_fail_current_cancel():
    result = replay([observation(), changed(),
                     {'type': 'cancel_ack', 'receipt_time_s': .2, 'plan_id': 'other', 'accepted': False}])
    assert result['status'] == 'waiting_for_stop'
    assert 'cancel_ack_plan_mismatch' in result['reasons']
    assert 'cancel_rejected' not in result['reasons']


def test_matching_fresh_observations_allow_only_simulated_completion():
    result = replay([observation(), observation(.2, 2),
                     {'type': 'completion', 'receipt_time_s': .3, 'plan_id': 'plan-a'}])
    assert result['status'] == 'completed_simulated'
    assert result['actions'] == []
    assert_disabled(result)


def test_stale_observation_cannot_be_hidden_by_fresh_arrival_at_completion():
    result = replay([observation(), {'type': 'completion', 'receipt_time_s': 1.1, 'plan_id': 'plan-a'}])
    assert result['status'] == 'waiting_for_stop'
    assert len(result['actions']) == 1


@pytest.mark.parametrize('now', [float('nan'), float('inf'), float('-inf'), -.1])
def test_invalid_receipt_time_latches_failure_and_serializes_finite_output(now):
    result = replay([observation(), {'type': 'tick', 'receipt_time_s': now}])
    assert result['status'] == 'failure_latched'
    assert 'receipt_time_invalid' in result['reasons']
    assert len(result['actions']) == 1
    assert_disabled(result)


def test_backward_local_clock_latches_instead_of_resetting_deadline():
    result = replay([observation(), changed(), {'type': 'tick', 'receipt_time_s': .05}, stop()])
    assert result['status'] == 'failure_latched'
    assert 'receipt_clock_not_monotonic' in result['reasons']


@pytest.mark.parametrize('capture', [float('nan'), float('inf'), float('-inf')])
def test_nonfinite_capture_is_rejected_with_serializable_report(capture):
    result = replay([observation(), observation(.1, 2, captured_time_s=capture)])
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_capture_invalid' in result['reasons']
    assert_disabled(result)


def test_bound_scene_comparison_can_invalidate_without_open3d():
    comparison = {'reference_binding': dict(BINDING), 'current_binding': dict(BINDING),
                  'current_frame_sequence': 2, 'current_captured_time_s': .1,
                  'report': {'old_plan_invalidated': True, 'execution_allowed': False}}
    event = observation(.1, 2, comparison=comparison)
    del event['scene_changed']
    result = replay([observation(), event])
    assert result['status'] == 'waiting_for_stop'
    assert 'scene_changed' in result['reasons']


def test_unbound_comparison_is_not_accepted_as_unchanged_evidence():
    event = observation(.1, 2, comparison={'report': {'old_plan_invalidated': False}})
    del event['scene_changed']
    result = replay([observation(), event])
    assert result['status'] == 'waiting_for_stop'
    assert 'comparison_binding_invalid' in result['reasons']


@pytest.mark.parametrize('overrides', [
    {'clock_source': 'camera_wall_clock'}, {'provenance': 'live'},
    {'policy': {'stop_timeout_s': float('inf')}}, {'policy': {'max_observation_age_s': 0}},
])
def test_invalid_recording_or_policy_rejected(overrides):
    with pytest.raises(ValueError):
        replay([observation()], **overrides)


def test_empty_event_sequence_is_explicitly_blocked_and_not_monitoring():
    result = replay([])
    assert result['status'] == 'waiting_for_observation'
    assert 'observation_missing' in result['blockers']
    assert_disabled(result)


def test_changed_camera_transform_values_under_same_id_invalidates_plan():
    binding = copy.deepcopy(BINDING)
    binding['T_torso_camera_used'][0][3] += .01
    result = replay([observation(), observation(.1, 2, binding=binding)])
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_binding_mismatch' in result['reasons']


@pytest.mark.parametrize('matrix', [
    [[1, 0], [0, 1]],
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
    [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    [[1, 0, 0, float('nan')], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
])
def test_nonrigid_or_nonfinite_transform_cannot_be_used_as_plan_binding(matrix):
    plan = {'plan_id': 'plan-a', 'binding': dict(BINDING, T_torso_camera_used=matrix)}
    with pytest.raises(ValueError):
        replay([observation()], plan=plan)


@pytest.mark.parametrize('comparison_update', [
    {'current_frame_sequence': 1}, {'current_captured_time_s': 0.},
])
def test_stale_comparison_cannot_be_relabelled_as_current_frame(comparison_update):
    comparison = {'reference_binding': copy.deepcopy(BINDING), 'current_binding': copy.deepcopy(BINDING),
                  'current_frame_sequence': 2, 'current_captured_time_s': .1,
                  'report': {'old_plan_invalidated': False, 'execution_allowed': False}}
    comparison.update(comparison_update)
    event = observation(.1, 2, comparison=comparison)
    del event['scene_changed']
    result = replay([observation(), event])
    assert result['status'] == 'waiting_for_stop'
    assert 'comparison_frame_mismatch' in result['reasons']


def test_repeated_stop_sequence_cannot_turn_moving_sample_into_confirmed_stop():
    result = replay([observation(), changed(), stop(.2, stopped=False), stop(.3)])
    assert result['status'] == 'waiting_for_stop'
    assert 'stop_sequence_not_increasing' in result['reasons']
    assert result['simulated_stop_confirmed'] is False


def test_custom_age_limit_is_enforced_before_completion():
    result = replay([observation(), {'type': 'completion', 'receipt_time_s': .06, 'plan_id': 'plan-a'}],
                    policy={'max_observation_age_s': .05})
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_stale' in result['reasons']


def test_fresh_arrival_cannot_hide_missing_frames_gap():
    result = replay([observation(), observation(.06, 2)], policy={'max_observation_gap_s': .05})
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_gap_exceeded' in result['reasons']


def test_fresh_arrival_cannot_hide_previous_capture_age_deadline():
    result = replay([observation(), observation(.2, 2),
                     {'type': 'completion', 'receipt_time_s': .21, 'plan_id': 'plan-a'}],
                    policy={'max_observation_age_s': .05, 'max_observation_gap_s': 1.})
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_stale' in result['reasons']
    assert result['simulated_cancel_count'] == 1
    assert any(e['decision'] == 'completion_ignored_after_cancel' for e in result['event_log'])


@pytest.mark.parametrize('change', ['camera', 'stream'])
def test_post_stop_new_capture_source_can_start_its_own_frame_sequence(change):
    replacement = observation(.4, 1)
    if change == 'camera':
        replacement['binding']['camera_id'] = 'replacement-camera'
    else:
        replacement['stream_id'] = 'replacement-stream'
    result = replay([observation(0., 100), observation(.1, 101, scene_changed=True), stop(), replacement])
    assert result['status'] == 'replan_required'
    assert result['reobservation']['frame_sequence'] == 1
    assert [a['kind'] for a in result['actions']] == ['simulated_cancel', 'request_reobservation', 'request_replan']
    assert_disabled(result)


def test_new_camera_cannot_reset_global_capture_clock_after_stop():
    replacement = observation(.4, 1, captured_time_s=.05)
    replacement['binding']['camera_id'] = 'replacement-camera'
    result = replay([observation(0., 100), observation(.1, 101, scene_changed=True), stop(), replacement])
    assert result['status'] == 'stopped_reobserve_required'
    assert 'observation_capture_not_increasing' in result['reasons']


def test_replacement_camera_frame_seen_before_stop_cannot_be_reused_after_stop():
    before_stop = observation(.2, 1)
    before_stop['binding']['camera_id'] = 'replacement-camera'
    repeated = copy.deepcopy(before_stop)
    repeated.update(receipt_time_s=.4, captured_time_s=.4)
    result = replay([observation(0., 100), observation(.1, 101, scene_changed=True),
                     before_stop, stop(), repeated])
    assert result['status'] == 'stopped_reobserve_required'
    assert 'observation_sequence_not_increasing' in result['reasons']


@pytest.mark.parametrize('stream', ['', 3, None])
def test_invalid_declared_stream_identity_cancels_active_plan(stream):
    result = replay([observation(), observation(.1, 2, stream_id=stream)])
    assert result['status'] == 'waiting_for_stop'
    assert 'observation_stream_invalid' in result['reasons']


@pytest.mark.parametrize('event_update', [
    {'clock_source': 'camera_wall_clock'}, {'captured_clock_source': 'unsynchronised_sensor_clock'},
])
def test_observation_cannot_override_recorded_local_clock(event_update):
    result = replay([observation(), observation(.1, 2, **event_update)])
    assert result['status'] == 'failure_latched'
    assert 'event_clock_source_mismatch' in result['reasons']


def test_result_snapshot_cannot_reset_monitor_latch():
    module = importlib.import_module('g1_move.grasp_monitor')
    monitor = module.SceneExecutionMonitor({'plan_id': 'plan-a', 'binding': BINDING})
    monitor.process(observation())
    monitor.process(changed())
    snapshot = monitor.result()
    snapshot['actions'].clear()
    snapshot['binding']['T_torso_camera_used'][0][3] = 999
    monitor.process(stop())
    result = monitor.result()
    assert result['status'] == 'stopped_reobserve_required'
    assert len(result['actions']) == 2
    assert result['binding']['T_torso_camera_used'][0][3] == .1


@pytest.mark.parametrize('path', sorted((Path(__file__).resolve().parents[1] /
                          'config/examples/scene_monitor').glob('*.input.json')), ids=lambda p: p.stem)
def test_saved_scenario_replays_to_its_explicit_expected_gate(path):
    module = importlib.import_module('g1_move.grasp_monitor')
    payload = json.loads(path.read_text())
    result = module.run_monitor_replay(payload)
    for key, value in payload['expected'].items():
        assert result[key] == value
    assert result['simulated_cancel_count'] <= 1
    assert_disabled(result)
