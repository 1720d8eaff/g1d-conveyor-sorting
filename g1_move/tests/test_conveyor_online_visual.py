"""Offline evidence and bounds for post-lock conveyor visual correction."""

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_online_visual import (
    LockedVisualCorrection, frame_time_from_metadata,
    observe_latest_locked_frame,
)


def correction(**kwargs):
    return LockedVisualCorrection(
        session='session-a', camera_serial='camera-1',
        locked_center_agv_m=[.30, .40, .80],
        locked_velocity_agv_m_s=[0., -.015, 0.],
        locked_source_board_s=100., locked_seq=10, **kwargs)


def observe_series(model, *, phase_m=.004, speed_m_s=.017,
                   times=(100.4, 100.8, 101.2, 101.6, 102., 102.4),
                   cross_m=0.):
    results = []
    for i, stamp in enumerate(times, 11):
        results.append(model.observe(
            session='session-a', camera_serial='camera-1', seq=i,
            sample_board_s=stamp, now_board_s=stamp+.05,
            center_agv_m=[.30+cross_m,
                          .40-phase_m-speed_m_s*(stamp-100.), .80]))
    return results


def test_six_consistent_frames_over_two_seconds_enable_bounded_smooth_update():
    model = correction()
    results = observe_series(model)
    assert all(not result['ready'] for result in results[:5])
    assert results[-1]['ready'] is True
    assert results[-1]['observation_count'] == 6
    assert results[-1]['observation_span_s'] == pytest.approx(2.)
    assert results[-1]['phase_offset_m'] == pytest.approx(.0088)
    assert results[-1]['speed_delta_m_s'] == pytest.approx(.002)

    first = model.estimate(102.45)
    assert first['status'] == 'tracking'
    assert 0. < first['phase_offset_m'] <= .0021
    for i in range(1, 6):
        next_result = model.estimate(102.45+i*.1)
        assert (next_result['phase_offset_m']-first['phase_offset_m']
                <= .008*(i*.1)+1e-12)
        assert abs(next_result['speed_delta_m_s']) <= .003
        assert next_result['center_agv_m'][0] == pytest.approx(.30)
        assert next_result['center_agv_m'][2] == pytest.approx(.80)


def test_wrong_camera_duplicate_reversed_time_and_stale_frame_cannot_change_fit():
    model = correction()
    observe_series(model)
    accepted = model.fit.copy()
    common = dict(session='session-a', camera_serial='camera-1', seq=17,
                  sample_board_s=102.8, now_board_s=102.85,
                  center_agv_m=[.30, .35, .80])
    wrong = model.observe(**{**common, 'camera_serial': 'camera-2'})
    assert wrong['reason'] == 'camera_identity_changed'
    duplicate = model.observe(**{**common, 'seq': 16})
    assert duplicate['reason'] == 'nonadvancing_frame_sequence'
    reversed_stamp = model.observe(**{**common, 'sample_board_s': 102.3})
    assert reversed_stamp['reason'] == 'nonadvancing_capture_time'
    stale = model.observe(**{**common, 'now_board_s': 104.})
    assert stale['reason'] == 'frame_not_fresh'
    assert model.fit == accepted


def test_new_object_or_depth_outlier_does_not_poison_existing_fit():
    model = correction(target_identity='cube-a')
    observe_series_with_id = [model.observe(
        session='session-a', camera_serial='camera-1', seq=i,
        sample_board_s=t, now_board_s=t+.05,
        center_agv_m=[.30, .40-.004-.017*(t-100.), .80],
        target_identity='cube-a') for i, t in enumerate(
            (100.4, 100.8, 101.2, 101.6, 102., 102.4), 11)]
    assert observe_series_with_id[-1]['ready']
    previous = model.fit.copy()
    assert model.observe(session='session-a', camera_serial='camera-1', seq=17,
        sample_board_s=102.8, now_board_s=102.85,
        center_agv_m=[.30, .35, .80], target_identity='cube-b')['reason'] == 'target_identity_changed'
    assert model.observe(session='session-a', camera_serial='camera-1', seq=17,
        sample_board_s=102.8, now_board_s=102.85,
        center_agv_m=[.42, .35, .80], target_identity='cube-a')['reason'] == 'outside_locked_target_corridor'
    assert model.fit == previous


def test_inconsistent_motion_and_out_of_window_correction_need_new_plan():
    inconsistent = correction()
    speeds = (.015, .015, .015, .023, .023, .023)
    times = (100.4, 100.8, 101.2, 101.6, 102., 102.4)
    positions = []
    position = .40
    before = 100.
    for speed, stamp in zip(speeds, times):
        position -= speed*(stamp-before)
        before = stamp
        positions.append(position)
    result = None
    for i, (stamp, y) in enumerate(zip(times, positions), 11):
        result = inconsistent.observe(session='session-a', camera_serial='camera-1',
            seq=i, sample_board_s=stamp, now_board_s=stamp+.05,
            center_agv_m=[.30, y, .80])
    assert result['reason'] == 'unstable_visual_motion'
    assert inconsistent.fit is None

    excess_phase = correction()
    result = observe_series(excess_phase, phase_m=.020, speed_m_s=.015)[-1]
    assert result['reason'] == 'correction_exceeds_checked_window'
    assert result['replan_required'] is True
    assert excess_phase.fit is None

    excess_speed = correction()
    result = observe_series(excess_speed, phase_m=0., speed_m_s=.020)[-1]
    assert result['reason'] == 'correction_exceeds_checked_window'
    assert result['replan_required'] is True
    assert excess_speed.fit is None


def test_short_occlusion_extrapolates_then_freezes_only_correction():
    model = correction()
    observe_series(model)
    for stamp in (102.45, 102.55, 102.65, 102.75, 102.85, 102.95, 103.05,
                  103.15):
        result = model.estimate(stamp)
    assert result['status'] == 'short_occlusion'
    frozen = model.estimate(103.25)
    assert frozen['status'] == 'frozen_correction'
    frozen_phase = frozen['phase_offset_m']
    later = model.estimate(104.45)
    assert later['status'] == 'stale_correction'
    assert later['ready'] is False
    assert later['phase_offset_m'] == pytest.approx(frozen_phase)
    # The belt's original velocity continues; only visual correction freezes.
    assert later['center_agv_m'][1] < frozen['center_agv_m'][1]
    assert math.isclose(later['center_agv_m'][1]-frozen['center_agv_m'][1],
                        -.015*(104.45-103.25), abs_tol=1e-9)


def test_global_exposure_is_mapped_to_board_time_or_receipt_is_labelled_proxy():
    metadata = dict(board_received_monotonic_s=50.,
                    board_received_unix_s=1000.05,
                    depth_timestamp_ms=1000000.,
                    depth_timestamp_domain='timestamp_domain.global_time')
    mapped = frame_time_from_metadata(metadata)
    assert mapped['sample_board_s'] == pytest.approx(49.95)
    assert mapped['time_semantics'] == 'global_exposure_mapped_to_board'
    proxy = frame_time_from_metadata({**metadata,
        'depth_timestamp_domain': 'timestamp_domain.hardware_clock'})
    assert proxy['sample_board_s'] == 50.
    assert proxy['time_semantics'] == 'board_receipt_proxy'


class RotatingCameraModel:
    _torso_chain = object()

    def _resolve(self, positions):
        return dict(positions)

    def _fk(self, chain, positions):
        angle = positions['torso_Joint']
        c, s = math.cos(angle), math.sin(angle)
        transform = np.eye(4)
        transform[:3, :3] = [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]
        return transform


def frame_packet(seq, stamp, camera_point, **measurement_changes):
    measurement = dict(status='ready', source_session='session-a',
        camera_serial='camera-1', seq=seq, sample_id=f'session-a:{seq}',
        supported_object_count=1, target_camera_m=camera_point)
    measurement.update(measurement_changes)
    return dict(metadata=dict(source_session='session-a', camera_serial='camera-1',
                             seq=seq, board_received_monotonic_s=stamp),
                measurement=measurement, error=None)


def live_at(stamp, angle, *, history=None):
    if history is None:
        history = [dict(received_monotonic_s=stamp,
                        positions=dict(torso_Joint=angle, Yaw_Joint=0.))]
    return dict(sample_monotonic=stamp+.05,
                waist_feedback_history_available=True,
                waist_feedback_history=history,
                positions=dict(torso_Joint=angle, Yaw_Joint=0.))


def test_live_frame_uses_its_own_measured_waist_pose_and_receipt_time():
    model = correction()
    first = observe_latest_locked_frame(
        frame_packet(11, 100.4, [.30, .394, .80]),
        live=live_at(100.4, 0.), model=RotatingCameraModel(),
        mount=np.eye(4), correction=model)
    assert first['accepted'] is True
    assert first['center_agv_m'] == pytest.approx([.30, .394, .80])
    assert first['raw_xy_residual_m'] == pytest.approx(0.)
    assert first['time_semantics'] == 'board_receipt_not_exposure'

    # The same fixed-workcell path is seen by a camera now rotated 90 degrees.
    # Transform it with this frame's waist angle, not the original camera pose.
    second = observe_latest_locked_frame(
        frame_packet(12, 100.8, [.388, -.30, .80]),
        live=live_at(100.8, math.pi/2), model=RotatingCameraModel(),
        mount=np.eye(4), correction=model)
    assert second['accepted'] is True
    assert second['center_agv_m'] == pytest.approx([.30, .388, .80])
    assert second['raw_xy_residual_m'] == pytest.approx(0., abs=1e-12)
    assert second['camera_pose_evidence']['method'] == 'measured_receipt'
    assert second['source_board_s'] == 100.8


@pytest.mark.parametrize('change,reason', [
    ({'metadata': {'source_session': 'session-b'}}, 'camera_identity_changed'),
    ({'measurement': {'sample_id': 'session-a:wrong'}}, 'measurement_frame_identity_mismatch'),
    ({'measurement': {'status': 'waiting'}}, 'measurement_not_ready'),
    ({'measurement': {'supported_object_count': 2}}, 'not_one_supported_object'),
])
def test_live_frame_rejects_identity_and_target_ambiguity(change, reason):
    packet = frame_packet(11, 100.4, [.30, .394, .80])
    for section, updates in change.items():
        packet[section].update(updates)
    model = correction()
    result = observe_latest_locked_frame(packet, live=live_at(100.4, 0.),
        model=RotatingCameraModel(), mount=np.eye(4), correction=model)
    assert result['accepted'] is False
    assert result['reason'] == reason
    assert model.last_seq == 10


def test_live_frame_rejects_staleness_or_missing_frame_pose_without_throwing():
    packet = frame_packet(11, 100.4, [.30, .394, .80])
    model = correction()
    stale_live = live_at(100.4, 0.)
    stale_live['sample_monotonic'] = 101.2
    stale = observe_latest_locked_frame(packet, live=stale_live,
        model=RotatingCameraModel(), mount=np.eye(4), correction=model)
    assert stale['reason'] == 'frame_not_fresh'
    missing_history = live_at(100.4, 0.)
    missing_history['waist_feedback_history_available'] = False
    missing = observe_latest_locked_frame(packet, live=missing_history,
        model=RotatingCameraModel(), mount=np.eye(4), correction=model)
    assert missing['accepted'] is False
    assert missing['reason'] == 'frame_pose_or_measurement_unavailable'
    assert model.last_seq == 10


def test_buffered_frames_are_analyzed_only_after_control_and_close_time_is_reported():
    runner = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'
    tree = ast.parse(runner.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'write_postlock_vision_diagnostics')
    namespace = {'np': np}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 str(runner), 'exec'), namespace)
    frames = []
    for seq, stamp in enumerate((100.4, 100.8, 101.2, 101.6, 102., 102.4), 11):
        point = [.30, .40-.004-.017*(stamp-100.), .80]
        frames.append((frame_packet(seq, stamp, point), live_at(stamp, 0.)))
    events = []
    namespace['write_postlock_vision_diagnostics'](frames, correction(),
        RotatingCameraModel(), np.eye(4),
        lambda name, **fields: events.append(dict(name=name, **fields)),
        close_board_s=102.5, total_frame_count=8,
        close_command_returned_host_monotonic_s=105.)
    assert [row['name'] for row in events] == ['online_visual_frame']*6 + [
        'online_visual_close_diagnostic']
    assert all(row['applied_to_motion'] is False for row in events)
    assert events[-1]['frame_count'] == 6
    assert events[-1]['total_frame_count'] == 8
    assert events[-1]['truncated_frame_count'] == 2
    assert events[-1]['close_precommand_board_sample_s'] == 102.5
    assert events[-1]['close_command_returned_host_monotonic_s'] == 105.
    assert events[-1]['candidate_fit'] is not None
    assert events[-1]['candidate_phase_at_precommand_sample_m'] > 0.
    assert events[-1]['candidate_visual_age_at_precommand_sample_s'] > 0.
    json.dumps(events, allow_nan=False)
