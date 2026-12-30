"""Production launch-wait AST with a fake clock; no models or device transports."""
import ast
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_predictive_grasp import start_decision
from g1_move.conveyor_dynamic_vision import MAX_AGE_S as VISION_MAX_AGE_S


class Clock:
    def __init__(self, now=100.):
        self.now = now

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += max(0., duration)


def exercise_launch_wait(*, nominal_deadline=100., delta=-.018, cross=0., speed=.014,
                         fresh_frames=True, hand_ready=True, read_error=None,
                         read_delay_s=0., blackout=None, sample_age_s=0.):
    """Run the real wait/refresh functions with analytical, fresh camera samples."""
    source = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'
    root = ast.parse(source.read_text())
    run = next(node for node in root.body if isinstance(node, ast.FunctionDef)
               and node.name == 'run')
    names = ('confirmation_status', 'rechecked_state', 'scheduled_intercept_state')
    functions = [next(node for node in run.body if isinstance(node, ast.FunctionDef)
                      and node.name == name) for name in names]
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    clock = Clock()
    start = clock.now
    approach = 5.
    velocity = np.array([speed, 0., 0.])
    center = np.array([delta, cross, 0.])-velocity*approach
    track = SimpleNamespace(ready=True, reason='confirmed', last_seq=10,
        samples=deque([(10, start-sample_age_s,
                        center-velocity*sample_age_s)], maxlen=8), velocity_m_s=velocity)
    track.predict = lambda stamp: (track.samples[-1][2]
                                  +velocity*(stamp-track.samples[-1][1]))
    reads, events = [], []

    def read_state(stage):
        reads.append((stage, clock.now))
        clock.sleep(read_delay_s)
        if read_error is not None:
            raise RuntimeError(read_error)
        return dict(sample_monotonic=clock.now), dict(measured=True)

    def accept_latest_vision(live):
        if fresh_frames and (blackout is None or not blackout[0] <= clock.now < blackout[1]):
            track.last_seq += 1
            stamp = live['sample_monotonic']-sample_age_s
            track.samples.append((track.last_seq, stamp, center+velocity*(stamp-start)))

    ns = dict(time=clock, track=track, taught_height=True, hand_gate_status={},
        VISION_MAX_AGE_S=VISION_MAX_AGE_S,
        start_decision=start_decision, read_state=read_state,
        vision=SimpleNamespace(read_latest=lambda:dict(error='source_frame_stale',
                                                        metadata=dict(seq=track.last_seq))),
        accept_latest_vision=accept_latest_vision, hand_preopen_ready=lambda:hand_ready,
        event=lambda name, **values:events.append(dict(event=name, **values)),
        progress=lambda *args, **kwargs:None)
    exec(compile(module, str(source), 'exec'), ns)
    initial = start_decision(track, now_s=start, arrival_s=start+approach,
                             planned_center_m=np.zeros(3), horizontal_only=True)
    result = ns['scheduled_intercept_state'](planned_center=np.zeros(3),
        planned_arrival_s=nominal_deadline+approach, approach_s=approach, minimum_seq=9,
        live=dict(sample_monotonic=start), positions=dict(measured=True), intercept=initial)
    return result, clock, reads, events


@pytest.mark.parametrize('nominal_deadline', [99.8, 100., 100.2])
def test_fresh_early_target_waits_past_nominal_time_without_widening_start_gate(nominal_deadline):
    result, clock, reads, _ = exercise_launch_wait(nominal_deadline=nominal_deadline)
    assert result[2]['ready'] is True
    assert result[2]['error_m'] <= .01
    assert result[2]['observation_age_s'] <= .7
    assert 100.5 < clock.now < 100.7
    assert reads


def test_cross_axis_offset_uses_original_spherical_tolerance_after_nominal_time():
    result, clock, _, _ = exercise_launch_wait(delta=-.012, cross=.006)
    assert result[2]['ready'] is True
    assert result[2]['error_m'] <= .01
    assert clock.now >= 100.+(.012-.008)/.014


@pytest.mark.parametrize('kwargs', [dict(cross=.010001), dict(speed=0.),
                                   dict(delta=.018), dict(delta=-.009)])
def test_unreachable_cross_error_stopped_belt_late_and_already_ready_do_not_wait(kwargs):
    _, clock, reads, events = exercise_launch_wait(nominal_deadline=102., **kwargs)
    assert clock.now == 100.
    assert reads == []
    assert not events


def test_existing_nominal_wait_budget_is_retained_when_longer_than_observed_delay():
    result, _, _, events = exercise_launch_wait(nominal_deadline=103.)
    assert result[2]['ready'] is True
    assert events[0]['max_wait_s'] == pytest.approx(3.)


def test_window_more_than_twelve_seconds_away_returns_original_mismatch_without_wait():
    result, clock, reads, events = exercise_launch_wait(delta=-.5, nominal_deadline=100.)
    assert result[2]['ready'] is False
    assert result[2]['reason'] == 'future_target_mismatch'
    assert result[2]['error_m'] == pytest.approx(.5)
    assert result[0] == dict(sample_monotonic=100.)
    assert result[1] == dict(measured=True)
    assert clock.now == 100.
    assert reads == []
    assert events == [dict(event='intercept_launch_wait_skipped',
        reason='entry_window_exceeds_wait_budget', earliest_entry_s=pytest.approx(35.),
        max_wait_s=12.)]


def test_slow_fresh_read_cannot_launch_after_wait_budget_even_if_target_is_now_ready():
    # Earliest entry is 11.929 s: waiting is useful, but the last bounded read
    # returns at 12.45 s. Its fresh result must not extend the scheduling budget.
    result, clock, reads, events = exercise_launch_wait(delta=-.177, read_delay_s=.79)
    assert result[0] is None
    assert result[1] is None
    assert result[2]['ready'] is False
    assert result[2]['reason'] == 'intercept_launch_wait_budget_exhausted'
    assert events[0]['max_wait_s'] == 12.
    assert 112. < clock.now <= 112.8
    assert all(stamp < 112. for _, stamp in reads)
    assert events[-1]['event'] == 'intercept_launch_wait_timeout'
    assert events[-1]['reason'] == 'intercept_launch_wait_budget_exhausted'
    assert events[-1]['waited_s'] == pytest.approx(clock.now-100.)


def test_slow_fresh_read_inside_budget_keeps_original_launch_gate():
    result, clock, _, _ = exercise_launch_wait(delta=-.16, read_delay_s=.79)
    assert result[2]['ready'] is True
    assert result[2]['error_m'] <= .01
    assert clock.now < 112.


@pytest.mark.parametrize('delta,cross,speed,expected', [
    (-.5, 0., .014, 35.),
    (-.177, 0., .014, (.177-.01)/.014),
    (-.018, .006, .014, (.018-.008)/.014),
    (-.018, .01, .014, .018/.014),
])
def test_earliest_window_entry_uses_original_spherical_tolerance(delta, cross, speed, expected):
    from g1_move.conveyor_predictive_grasp import early_intercept_window_entry_s
    intercept = dict(ready=False, reason='future_target_mismatch',
        predicted_center_m=[delta, cross, 0.], planned_center_m=[0., 0., 0.])
    assert early_intercept_window_entry_s(intercept, [speed, 0., 0.]) == pytest.approx(expected)


@pytest.mark.parametrize('delta,cross,speed,expected', [
    (-.0154714021553, 0., .015, 1.03142681035+.01/.015),
    (-.018, .006, .014, (.018+.008)/.014),
    (-.018, .01, .014, .018/.014),
])
def test_window_exit_budgets_full_original_sphere_without_widening_it(delta, cross, speed, expected):
    from g1_move.conveyor_predictive_grasp import early_intercept_window_exit_s
    intercept = dict(ready=False, reason='future_target_mismatch',
        predicted_center_m=[delta, cross, 0.], planned_center_m=[0., 0., 0.])
    assert early_intercept_window_exit_s(intercept, [speed, 0., 0.]) == pytest.approx(expected)


def test_no_fresh_frames_still_stops_with_original_age_rejection():
    result, clock, _, events = exercise_launch_wait(delta=-.03, fresh_frames=False)
    assert result[0] is None
    assert result[2]['reason'] == 'latest_location_stale'
    assert sum(e['event'] == 'intercept_launch_vision_grace' for e in events) == 1
    assert clock.now < 112.


def test_short_vision_gap_at_window_edge_can_recover_only_with_a_new_fresh_frame():
    # Approximate the 16:23 run: 1.428 cm/s, 6.2 mm cross error, a camera
    # packet already about 0.5 s old, and a gap just before the launch window.
    result, clock, _, events = exercise_launch_wait(
        nominal_deadline=103.85, delta=-.053, cross=-.0062, speed=.01428,
        blackout=(102.93, 103.95), sample_age_s=.5)
    # The full original spatial window now includes this short gap directly.
    assert not any(e['event'] == 'intercept_launch_vision_grace' for e in events)
    assert result[2]['ready'] is True
    assert result[2]['error_m'] <= .01
    assert result[2]['observation_age_s'] <= .7
    assert max(e.get('latest_seq', 0) for e in events) > 10
    assert 103.95 <= clock.now < 104.85


def test_vision_recovery_after_predicted_window_passed_cannot_authorize_launch():
    result, _, _, events = exercise_launch_wait(
        nominal_deadline=103.85, delta=-.053, cross=-.0062, speed=.01428,
        blackout=(102.93, 104.45), sample_age_s=.5)
    assert any(e['event'] == 'intercept_launch_vision_grace' for e in events)
    assert result[2]['ready'] is False
    assert result[2]['reason'] in ('object_passed_planned_grasp', 'future_target_mismatch')


def test_hand_readiness_failure_still_blocks_wait_completion():
    result, _, _, _ = exercise_launch_wait(hand_ready=False)
    assert result[0] is None
    assert result[2]['reason'] == 'preopen_feedback_not_ready'


@pytest.mark.parametrize('reason', ['STOP requested', 'camera session changed'])
def test_state_or_identity_failure_during_wait_is_never_suppressed(reason):
    with pytest.raises(RuntimeError, match=reason):
        exercise_launch_wait(read_error=reason)
