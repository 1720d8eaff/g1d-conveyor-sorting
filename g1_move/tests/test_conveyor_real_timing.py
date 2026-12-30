"""Offline timing contracts; no ROS, services, SDK, or device fixtures."""
import copy
import importlib
import math

import pytest

from g1_move.joints import LEFT_JOINTS


def retime(value):
    assert importlib.util.find_spec('g1_move.conveyor_real_timing') is not None, 'timing module is missing'
    return importlib.import_module('g1_move.conveyor_real_timing').retime_left_arm_trajectory(value)


def trajectory(times=(0, 100_000_000, 1_100_000_000), positions=(0., .162, .172)):
    return dict(header=dict(frame_id='base_link'), joint_names=list(LEFT_JOINTS), points=[
        dict(positions=[q] + [0.] * 6, velocities=[.5] * 7,
             accelerations=[.8] * 7, effort=[],
             time_from_start=dict(sec=t // 1_000_000_000, nanosec=t % 1_000_000_000))
        for t, q in zip(times, positions)])


def ns(point):
    stamp = point['time_from_start']
    return stamp['sec'] * 1_000_000_000 + stamp['nanosec']


def test_only_fast_segments_lengthen_while_path_source_and_hold_are_preserved():
    raw = trajectory()
    before = copy.deepcopy(raw)
    result = retime(raw)
    assert raw == before
    output = result['trajectory']
    assert output['joint_names'] == raw['joint_names']
    assert output['header'] == raw['header']
    assert [p['positions'] for p in output['points']] == [p['positions'] for p in raw['points']]
    # .162 / .15 = 1.08 s for the first segment; next retains its 5.4 s.
    assert result['actual_duration_s'] == pytest.approx(9.48, abs=2e-8)
    assert result['original_actual_duration_s'] == pytest.approx(8.94)
    assert result['max_segment_speed_rad_s'] <= .15
    assert result['max_step_rad'] == pytest.approx(.054)
    assert result['raw_max_step_rad'] == pytest.approx(.162)
    assert result['relay_point_count'] == 6  # 3 subdivisions, second segment, first, hold
    assert result['fits_backend_duration'] is result['timing_valid'] is True
    assert result['execution_allowed'] is False
    assert result['smoothness_verified'] is False
    assert result['backend_acceleration_limit_rad_s2'] is None
    assert all(p['velocities'] == p['accelerations'] == [] for p in output['points'])
    assert result['source_derivatives'][0]['accelerations'] == [.8] * 7
    assert result['source_derivatives'][0]['velocities'] == [.5] * 7
    assert [ns(p) for p in output['points']] == sorted(ns(p) for p in output['points'])
    for old_a, old_b, new_a, new_b in zip(raw['points'], raw['points'][1:], output['points'], output['points'][1:]):
        assert ns(new_b) - ns(new_a) >= ns(old_b) - ns(old_a)
        assert int(ns(new_b) * 5.4) - int(ns(new_a) * 5.4) >= int(ns(old_b) * 5.4) - int(ns(old_a) * 5.4)


def test_already_slow_timing_is_never_shortened_or_uniformly_stretched():
    raw = trajectory(positions=(0., .01, .02))
    result = retime(raw)
    assert [p['time_from_start'] for p in result['trajectory']['points']] == [p['time_from_start'] for p in raw['points']]
    assert result['actual_duration_s'] == pytest.approx(8.94)


def test_preparation_can_allow_longer_path_without_changing_default_or_speed():
    raw = trajectory(times=(0, 12_000_000_000), positions=(0., .2))
    assert retime(raw)['trajectory'] is None  # Other original arm paths stay at 60 s.
    result = importlib.import_module('g1_move.conveyor_real_timing').retime_left_arm_trajectory(
        raw, max_duration_s=120.)
    assert result['actual_duration_s'] == pytest.approx(67.8)
    assert result['trajectory']['points'][-1]['positions'] == raw['points'][-1]['positions']
    assert result['trajectory']['points'][-1]['time_from_start'] == raw['points'][-1]['time_from_start']
    assert result['max_segment_speed_rad_s'] <= .15
    assert result['timing_valid'] is True
    assert result['execution_allowed'] is False


@pytest.mark.parametrize('field', ['positions', 'velocities', 'accelerations', 'effort'])
@pytest.mark.parametrize('bad', [math.nan, math.inf, True, '0.1', None])
def test_nonfinite_or_nonnumeric_point_data_is_rejected(field, bad):
    raw = trajectory()
    raw['points'][1][field] = [0.] * 7
    raw['points'][1][field][3] = bad
    with pytest.raises(ValueError):
        retime(raw)


@pytest.mark.parametrize('stamp', [None, {'sec': True, 'nanosec': 0},
    {'sec': math.nan, 'nanosec': 0}, {'sec': 0, 'nanosec': -1},
    {'sec': 0, 'nanosec': 1_000_000_000}, {'sec': 0, 'nanosec': .5},
    {'sec': -1, 'nanosec': 0}])
def test_invalid_ros_duration_is_rejected(stamp):
    raw = trajectory()
    raw['points'][1]['time_from_start'] = stamp
    with pytest.raises(ValueError):
        retime(raw)


@pytest.mark.parametrize('times', [(0, 0, 2), (0, 2, 1)])
def test_nonincreasing_raw_timestamps_are_not_repaired(times):
    with pytest.raises(ValueError):
        retime(trajectory(times=times))


def test_nonzero_initial_time_requires_unavailable_measured_entry_and_is_rejected():
    with pytest.raises(ValueError, match='zero'):
        retime(trajectory(times=(10, 100_000_000, 1_100_000_000)))


@pytest.mark.parametrize('fault', ['reordered_joints', 'short_positions', 'short_accelerations', 'empty', 'one_point'])
def test_incomplete_or_nonleft_path_is_rejected(fault):
    raw = trajectory()
    if fault == 'reordered_joints':
        raw['joint_names'].reverse()
    elif fault == 'short_positions':
        raw['points'][1]['positions'].pop()
    elif fault == 'short_accelerations':
        raw['points'][1]['accelerations'].pop()
    elif fault == 'empty':
        raw['points'] = []
    else:
        raw['points'] = raw['points'][:1]
    with pytest.raises(ValueError):
        retime(raw)


@pytest.mark.parametrize('end_ns,fits', [(10_555_555_555, True), (10_555_555_556, False)])
def test_original_sixty_second_limit_includes_relay_settle_without_tolerance(end_ns, fits):
    result = retime(trajectory(times=(0, end_ns), positions=(0., 0.)))
    assert result['fits_backend_duration'] is fits
    assert result['timing_valid'] is fits
    assert (result['trajectory'] is not None) is fits
    assert result['execution_allowed'] is False


def test_path_that_cannot_fit_is_reported_without_compressing_or_splitting():
    result = retime(trajectory(times=(0, 1_000_000_000, 2_000_000_000), positions=(0., 5., 0.)))
    assert result['status'] == 'duration_exceeded'
    assert result['actual_duration_s'] >= 69.666666666
    assert result['trajectory'] is None
    assert result['fits_backend_duration'] is result['timing_valid'] is False
    assert result['execution_allowed'] is False


def test_nanosecond_rounding_and_relay_subdivision_cannot_reintroduce_overspeed():
    result = retime(trajectory(times=(0, 1, 2), positions=(0., .08100000009, .001)))
    assert result['timing_valid']
    assert result['max_segment_speed_rad_s'] <= .15
    assert result['max_step_rad'] <= .08
    output_ns = [ns(p) for p in result['trajectory']['points']]
    assert output_ns[0] == 0 < output_ns[1] < output_ns[2]
