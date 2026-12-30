"""Offline isolation and frame/waist pairing of post-lock shadow sampling."""
from copy import deepcopy
import threading
import time

import pytest

from g1_move.conveyor_precision_shadow import PrecisionShadowSampler


def packet(seq=11, stamp=100.4):
    return dict(metadata=dict(source_session='camera-session', camera_serial='serial',
                              seq=seq, board_received_monotonic_s=stamp),
                measurement=dict(status='ready', source_session='camera-session',
                    camera_serial='serial', seq=seq, sample_id=f'camera-session:{seq}',
                    supported_object_count=1, target_camera_m=[.3, .4, .8],
                    target_definition='visible_color_cluster_centroid_not_true_cube_center_or_tcp'),
                ready=True, error=None)


def live(stamp=100.4, *, board_clock_id='board-boot'):
    return dict(board_clock_id=board_clock_id, sample_monotonic=stamp+.05,
                feedback_fresh=True, positions={'torso_Joint': .1, 'Yaw_Joint': 0.},
                waist_feedback_history_available=True,
                waist_feedback_history=[dict(received_monotonic_s=at,
                    positions={'torso_Joint': angle, 'Yaw_Joint': 0.})
                    for at, angle in ((stamp-.05, 0.), (stamp+.05, .2))])


class CachedVision:
    def __init__(self, value=None):
        self.value = packet() if value is None else value
        self.calls = 0

    def read_latest(self):
        self.calls += 1
        return self.value


def sampler(vision=None, **kwargs):
    return PrecisionShadowSampler(vision or CachedVision(), session='camera-session',
        camera_serial='serial', board_clock_id='board-boot', locked_seq=10, **kwargs)


def sample_once(recorder, state=None):
    recorder.publish_live(live() if state is None else state)
    recorder._sample_once()
    return recorder._snapshot


def test_publish_only_assigns_the_existing_reference_and_does_not_read_vision():
    class Uncopyable(dict):
        def __deepcopy__(self, memo):
            raise AssertionError('control-side copying is forbidden')

    vision = CachedVision()
    recorder = sampler(vision)
    state = Uncopyable(live())
    recorder.publish_live(state)
    assert recorder._latest_live is state
    assert vision.calls == 0


def test_valid_pair_keeps_original_receipts_and_detaches_only_in_background():
    vision = CachedVision()
    state = live()
    state['unused_board_payload'] = {'very_large': object()}
    vision.value['display'] = object()
    recorder = sampler(vision)
    sample_once(recorder, state)
    result = recorder.finish()
    assert len(result['frames']) == 1
    observed, paired = result['frames'][0]
    assert 'display' not in observed
    assert 'unused_board_payload' not in paired
    assert paired['waist_feedback_history'] == state['waist_feedback_history']
    assert paired['precision_shadow_pose_evidence']['method'] == 'interpolated_measured_receipts'
    assert result['stats']['time_semantics'] == 'board_receipt_not_exposure'
    assert result['stats']['persistent_object_identity_verified'] is False
    assert observed['precision_shadow']['applied_to_motion'] is False
    state['positions']['torso_Joint'] = 10.
    vision.value['measurement']['target_camera_m'][0] = 10.
    assert paired['positions']['torso_Joint'] == .1
    assert observed['measurement']['target_camera_m'][0] == .3


def test_future_frame_waits_for_next_live_state_then_is_recorded_once():
    recorder = sampler()
    before = live()
    before['sample_monotonic'] = 100.3
    sample_once(recorder, before)
    recorder._sample_once()
    assert not recorder._snapshot['frames']
    assert recorder._snapshot['stats']['future_frame_wait_poll_count'] == 2
    assert recorder._snapshot['stats']['reasons']['waiting_for_future_frame_state'] == 1
    sample_once(recorder)
    recorder._sample_once()
    result = recorder.finish()
    assert result['stats']['captured_frame_count'] == 1
    assert result['stats']['duplicate_poll_count'] == 1


def test_missing_live_state_is_not_consumed_as_a_rejected_frame():
    recorder = sampler()
    recorder._sample_once()
    assert recorder._snapshot['stats']['missing_live_poll_count'] == 1
    sample_once(recorder)
    assert recorder.finish()['stats']['captured_frame_count'] == 1


@pytest.mark.parametrize('section,changes,reason', [
    ('metadata', {'source_session': 'other-session'}, 'camera_identity_changed'),
    ('metadata', {'camera_serial': 'other-camera'}, 'camera_identity_changed'),
    ('metadata', {'seq': True}, 'invalid_frame_sequence'),
    ('measurement', {'sample_id': 'wrong'}, 'measurement_frame_identity_mismatch'),
    ('measurement', {'status': 'waiting'}, 'measurement_not_ready'),
    ('measurement', {'supported_object_count': 2}, 'not_one_supported_object'),
    ('measurement', {'supported_object_count': True}, 'not_one_supported_object'),
    ('measurement', {'target_camera_m': [0., float('nan'), 0.]}, 'invalid_camera_point'),
    ('metadata', {'board_clock_id': 'another-boot'}, 'frame_board_clock_mismatch'),
    ('metadata', {'board_received_monotonic_s': float('inf')}, 'invalid_board_timestamp'),
])
def test_rejected_packet_cannot_become_an_accepted_shadow_frame(section, changes, reason):
    source = packet()
    source[section].update(changes)
    recorder = sampler(CachedVision(source))
    sample_once(recorder)
    result = recorder.finish()
    assert result['frames'] == []
    assert result['stats']['reasons'][reason] == 1
    assert result['stats']['recent_rejections'][-1]['reason'] == reason


@pytest.mark.parametrize('changes,reason', [
    ({'board_clock_id': 'restarted-board'}, 'board_clock_changed'),
    ({'feedback_fresh': False}, 'waiting_for_fresh_feedback'),
    ({'sample_monotonic': 101.2}, 'frame_not_fresh'),
    ({'waist_feedback_history_available': False}, 'waiting_for_frame_pose'),
])
def test_wrong_or_unavailable_board_evidence_is_recorded_only(changes, reason):
    state = live()
    state.update(changes)
    recorder = sampler()
    sample_once(recorder, state)
    result = recorder.finish()
    assert not result['frames']
    assert result['stats']['reasons'][reason] == 1


def test_same_frame_waits_for_waist_history_to_bracket_its_receipt():
    recorder = sampler()
    state = live()
    state['sample_monotonic'] = 100.45
    state['waist_feedback_history'] = [dict(received_monotonic_s=100.35,
        positions={'torso_Joint': 0., 'Yaw_Joint': 0.})]
    sample_once(recorder, state)
    recorder._sample_once()
    assert not recorder._snapshot['frames']
    assert recorder._snapshot['stats']['frame_pose_wait_poll_count'] == 2
    assert recorder._snapshot['stats']['reasons']['waiting_for_frame_pose'] == 1
    assert recorder._snapshot['stats']['rejected_frame_count'] == 0

    complete = deepcopy(state)
    complete['sample_monotonic'] = 100.46
    complete['waist_feedback_history'].append(dict(received_monotonic_s=100.45,
        positions={'torso_Joint': .2, 'Yaw_Joint': 0.}))
    sample_once(recorder, complete)
    recorder._sample_once()
    result = recorder.finish()
    assert result['stats']['captured_frame_count'] == 1
    assert result['stats']['duplicate_poll_count'] == 1
    assert result['frames'][0][1]['precision_shadow_pose_evidence']['method'] == 'interpolated_measured_receipts'


@pytest.mark.parametrize('temporary_change', [
    {'feedback_fresh': False},
    {'waist_feedback_history_available': False},
])
def test_temporary_feedback_or_pose_failure_can_recover_but_cannot_outlive_frame(temporary_change):
    recovering = sampler()
    pending = live()
    pending.update(temporary_change)
    sample_once(recovering, pending)
    sample_once(recovering)
    assert recovering.finish()['stats']['captured_frame_count'] == 1

    expiring = sampler()
    sample_once(expiring, pending)
    stale = deepcopy(pending)
    stale['sample_monotonic'] = 101.101  # Receipt 100.4 is older than 0.7 s.
    sample_once(expiring, stale)
    sample_once(expiring)  # A consumed stale frame is not revived.
    result = expiring.finish()
    assert not result['frames']
    assert result['stats']['reasons']['frame_not_fresh'] == 1
    assert result['stats']['rejected_frame_count'] == 1


def test_malformed_history_is_rejected_instead_of_waiting_for_more_samples():
    recorder = sampler()
    malformed = live()
    malformed['waist_feedback_history'][0]['positions']['torso_Joint'] = float('nan')
    sample_once(recorder, malformed)
    sample_once(recorder)
    result = recorder.finish()
    assert not result['frames']
    assert result['stats']['reasons']['frame_pose_invalid'] == 1
    assert result['stats']['frame_pose_wait_poll_count'] == 0
    assert result['stats']['duplicate_poll_count'] == 1


def test_worker_error_and_duplicate_error_are_explicit_without_inflating_frame_count():
    source = packet()
    source.update(error='source_frame_stale')
    source['measurement']['status'] = 'error'
    recorder = sampler(CachedVision(source))
    sample_once(recorder)
    recorder._sample_once()
    result = recorder.finish()
    assert result['stats']['reasons']['vision_worker_error'] == 1
    assert result['stats']['duplicate_poll_count'] == 1
    assert result['stats']['recent_rejections'][0]['detail'] == 'source_frame_stale'


def test_out_of_order_sequence_or_time_cannot_enter_buffer():
    vision = CachedVision()
    recorder = sampler(vision)
    sample_once(recorder)
    vision.value = packet(seq=9, stamp=100.5)
    sample_once(recorder, live(100.5))
    vision.value = packet(seq=12, stamp=100.3)
    sample_once(recorder, live(100.5))
    result = recorder.finish()
    assert result['stats']['captured_frame_count'] == 1
    assert result['stats']['reasons']['nonadvancing_frame_sequence'] == 1
    assert result['stats']['reasons']['nonadvancing_frame_time'] == 1


def test_geometry_and_visible_centroid_are_preserved_as_separate_definitions():
    source = packet()
    geometry = dict(status='available', geometric_center_camera_m=[.31, .39, .775],
                    position_definition='cube_geometric_center_shadow_not_active_target')
    source['measurement']['region_observation'] = {'cube_geometry_shadow': geometry}
    recorder = sampler(CachedVision(source))
    sample_once(recorder)
    observed = recorder.finish()['frames'][0][0]
    assert observed['measurement']['target_camera_m'] == [.3, .4, .8]
    assert observed['measurement']['region_observation']['cube_geometry_shadow'] == geometry
    assert observed['precision_shadow']['geometry_reference_separate_from_visible_centroid'] is True
    assert 'phase_offset_m' not in observed


def test_buffer_is_bounded_and_reports_overwritten_frames():
    vision = CachedVision()
    recorder = sampler(vision, max_frames=2)
    for seq, stamp in ((11, 100.4), (12, 100.5), (13, 100.6)):
        vision.value = packet(seq, stamp)
        sample_once(recorder, live(stamp))
    result = recorder.finish()
    assert [row[0]['metadata']['seq'] for row in result['frames']] == [12, 13]
    assert result['stats']['captured_frame_count'] == 3
    assert result['stats']['overwritten_frame_count'] == 1


def test_oversized_measurement_does_not_enter_the_bounded_buffer():
    source = packet()
    source['measurement']['region_observation'] = {'large': 'x' * 140000}
    recorder = sampler(CachedVision(source))
    sample_once(recorder)
    assert recorder.finish()['stats']['reasons']['oversized_shadow_pair'] == 1


def test_finish_returns_stable_snapshot_when_cache_reader_is_stuck():
    entered, release = threading.Event(), threading.Event()

    class StuckVision:
        def read_latest(self):
            entered.set()
            release.wait(2.)
            return packet()

    recorder = sampler(StuckVision())
    recorder.publish_live(live())
    recorder.start()
    assert entered.wait(.5)
    start = time.monotonic()
    result = recorder.finish(timeout_s=.01)
    assert time.monotonic()-start < .2
    assert result['stats']['worker_still_running'] is True
    stable = deepcopy(result)
    # The control-side state publication still performs no wait on this reader.
    recorder.publish_live(live(100.5))
    release.set()
    recorder._thread.join(.5)
    assert not recorder._thread.is_alive()
    assert result == stable
    assert recorder.finish()['frames'] == []


def test_real_background_thread_reads_existing_cache_and_stops_cleanly():
    seen = threading.Event()

    class SignallingVision(CachedVision):
        def read_latest(self):
            value = super().read_latest()
            seen.set()
            return value

    vision = SignallingVision()
    recorder = sampler(vision)
    recorder.publish_live(live())
    recorder.start()
    assert seen.wait(.5)
    # The read can signal just before the background pairing completes.
    deadline = time.monotonic()+.5
    while not recorder._snapshot['frames'] and time.monotonic() < deadline:
        time.sleep(.005)
    result = recorder.finish()
    assert result['stats']['worker_still_running'] is False
    assert result['stats']['captured_frame_count'] == 1


def test_optional_failure_is_diagnostic_but_base_exceptions_are_not_swallowed():
    class FailedVision:
        failure = OSError('cache disconnected')

        def read_latest(self):
            raise self.failure

    vision = FailedVision()
    recorder = sampler(vision)
    recorder._sample_once()
    assert recorder._snapshot['stats']['reasons']['sampler_error'] == 1
    vision.failure = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        recorder._sample_once()
    vision.failure = SystemExit()
    with pytest.raises(SystemExit):
        recorder._sample_once()


def test_invalid_optional_configuration_disables_sampler_without_starting_worker():
    vision = CachedVision()
    recorder = sampler(vision, max_frames=-1).start()
    result = recorder.finish()
    assert vision.calls == 0
    assert result['stats']['configuration_error']
    assert result['stats']['reasons']['configuration_error'] == 1
