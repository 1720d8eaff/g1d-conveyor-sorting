"""Pure timing recovery never grants permission to start a grasp."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move import conveyor_predictive_grasp as predictive


def intercept(reason='object_passed_planned_grasp', *, ready=False,
              arrival_s=105., predicted=(.03, 0., 0.), planned=(0., 0., 0.)):
    return dict(ready=ready, reason=reason, arrival_board_s=arrival_s,
                predicted_center_m=list(predicted), planned_center_m=list(planned),
                error_m=float(np.linalg.norm(np.subtract(predicted, planned))))


@pytest.mark.parametrize('planned,arrival,elapsed,lateness,guess', [
    (8156.9471676739995, 8158.903859952, 4.232972238000002,
     1.956692278000446, 6.189664516000448),
    (8604.807061777, 8606.895340874, 4.173086229000546,
     2.088279096999031, 6.261365325999577),
])
def test_retry_uses_complete_measured_time_and_board_lateness_only(
        planned, arrival, elapsed, lateness, guess):
    decision = intercept(arrival_s=arrival)
    before = deepcopy(decision)
    result = predictive.intercept_retry_schedule(decision,
        planned_arrival_s=planned, planning_elapsed_s=elapsed)
    assert result == dict(source='measured_start_timing_recovery',
        planning_guess_s=pytest.approx(guess), previous_planning_s=elapsed,
        timing_lateness_s=pytest.approx(lateness))
    # New observations already move the next planning target: no error/speed term.
    decision.update(error_m=100., predicted_center_m=[100., 100., 100.],
                    velocity_m_s=[.001, 0., 0.])
    assert predictive.intercept_retry_schedule(decision,
        planned_arrival_s=planned, planning_elapsed_s=elapsed) == result
    assert before['arrival_board_s'] == decision['arrival_board_s']


@pytest.mark.parametrize('decision', [None, {},
    intercept(ready=True), intercept(ready=0), intercept(ready=None),
    intercept('ready'), intercept('latest_location_stale'),
    intercept('future_target_mismatch'), intercept('arrival_time_passed'),
    {'ready': False, 'reason': 'object_passed_planned_grasp'},
    intercept(arrival_s=100.), intercept(arrival_s=99.),
])
def test_retry_is_absent_without_failed_late_intercept(decision):
    assert predictive.intercept_retry_schedule(decision,
        planned_arrival_s=100., planning_elapsed_s=4.) is None


@pytest.mark.parametrize('cap,expected', [(12., 12.), (8., 8.), (20., 12.)])
def test_retry_keeps_original_twelve_second_cap(cap, expected):
    result = predictive.intercept_retry_schedule(intercept(arrival_s=120.),
        planned_arrival_s=100., planning_elapsed_s=10., max_planning_s=cap)
    assert result['planning_guess_s'] == expected
    assert result['previous_planning_s'] == 10.
    assert result['timing_lateness_s'] == 20.


@pytest.mark.parametrize('field', ['arrival', 'planned', 'elapsed', 'cap'])
@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf'),
                                     True, np.bool_(False), '4'])
def test_retry_rejects_invalid_numeric_values(field, invalid):
    decision = intercept()
    kwargs = dict(planned_arrival_s=100., planning_elapsed_s=4., max_planning_s=12.)
    if field == 'arrival':
        decision['arrival_board_s'] = invalid
    else:
        kwargs[dict(planned='planned_arrival_s', elapsed='planning_elapsed_s',
                    cap='max_planning_s')[field]] = invalid
    with pytest.raises(ValueError):
        predictive.intercept_retry_schedule(decision, **kwargs)


@pytest.mark.parametrize('field', ['planning_elapsed_s', 'max_planning_s'])
@pytest.mark.parametrize('value', [0., -1.])
def test_retry_requires_positive_cost_and_budget(field, value):
    kwargs = dict(planned_arrival_s=100., planning_elapsed_s=4., max_planning_s=12.)
    kwargs[field] = value
    with pytest.raises(ValueError):
        predictive.intercept_retry_schedule(intercept(), **kwargs)


@pytest.mark.parametrize('predicted,velocity,expected', [
    ((-.03, .005, 0.), (.015, 0., 0.), 2.),
    ((.03, .005, 0.), (-.015, 0., 0.), 2.),
    ((-.03, -.04, 0.), (.015, .02, 0.), 2.),
    ((-.03, .01, 0.), (.015, 0., 0.), 2.),
])
def test_early_delay_requires_approaching_along_velocity_within_cross_axis_tolerance(
        predicted, velocity, expected):
    decision = intercept('future_target_mismatch', predicted=predicted)
    before = deepcopy(decision)
    assert predictive.early_intercept_delay_s(decision, velocity) == pytest.approx(expected)
    assert decision == before


@pytest.mark.parametrize('decision,velocity', [
    (None, (.015, 0., 0.)), ({}, (.015, 0., 0.)),
    (intercept('future_target_mismatch', ready=True, predicted=(-.03, 0., 0.)), (.015, 0., 0.)),
    (intercept('latest_location_stale', predicted=(-.03, 0., 0.)), (.015, 0., 0.)),
    (intercept('object_passed_planned_grasp'), (.015, 0., 0.)),
    (intercept('future_target_mismatch', predicted=(-.03, 0., 0.)), (0., 0., 0.)),
    (intercept('future_target_mismatch', predicted=(.03, 0., 0.)), (.015, 0., 0.)),
    (intercept('future_target_mismatch', predicted=(0., .03, 0.)), (.015, 0., 0.)),
    (intercept('future_target_mismatch', predicted=(-.03, .010001, 0.)), (.015, 0., 0.)),
    ({'ready': False, 'reason': 'future_target_mismatch'}, (.015, 0., 0.)),
])
def test_early_delay_does_not_wait_for_ready_stale_static_late_or_cross_track_error(
        decision, velocity):
    assert predictive.early_intercept_delay_s(decision, velocity) == 0.


def test_early_delay_can_ignore_vertical_motion_only_when_requested():
    decision = intercept('future_target_mismatch', predicted=(-.03, 0., .2))
    assert predictive.early_intercept_delay_s(decision, (.015, 0., .1)) == 0.
    assert predictive.early_intercept_delay_s(decision, (.015, 0., .1),
                                            horizontal_only=True) == pytest.approx(2.)
    assert predictive.early_intercept_delay_s(decision, (0., 0., .1),
                                            horizontal_only=True) == 0.


@pytest.mark.parametrize('field', ['predicted_center_m', 'planned_center_m', 'velocity'])
@pytest.mark.parametrize('invalid', [[float('nan'), 0., 0.], [float('inf'), 0., 0.],
    [True, 0., 0.], [np.bool_(False), 0., 0.], ['.03', 0., 0.], [0., 0.], [[0., 0., 0.]]])
def test_early_delay_rejects_invalid_vectors(field, invalid):
    decision = intercept('future_target_mismatch', predicted=(-.03, 0., 0.))
    velocity = (.015, 0., 0.)
    if field == 'velocity': velocity = invalid
    else: decision[field] = invalid
    with pytest.raises(ValueError):
        predictive.early_intercept_delay_s(decision, velocity)


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), True, -.01, '.01'])
def test_early_delay_rejects_invalid_tolerance(invalid):
    with pytest.raises(ValueError):
        predictive.early_intercept_delay_s(
            intercept('future_target_mismatch', predicted=(-.03, 0., 0.)),
            (.015, 0., 0.), position_tolerance_m=invalid)


def test_wait_suggestion_does_not_widen_original_one_centimeter_start_gate():
    def decision_at(delta):
        track = SimpleNamespace(ready=True, samples=[(1, 100., None)],
            velocity_m_s=np.array([.015, 0., 0.]),
            predict=lambda arrival: np.array([delta, 0., 0.]))
        return predictive.start_decision(track, now_s=100., arrival_s=105.,
                                         planned_center_m=[0., 0., 0.])
    assert decision_at(-.010001)['ready'] is False
    assert predictive.early_intercept_delay_s(decision_at(-.010001),
                                             (.015, 0., 0.)) > 0.
    assert decision_at(-.01)['ready'] is True
    assert predictive.early_intercept_delay_s(decision_at(-.01), (.015, 0., 0.)) == 0.
    assert decision_at(.010001)['reason'] == 'object_passed_planned_grasp'
    assert predictive.early_intercept_delay_s(decision_at(.010001), (.015, 0., 0.)) == 0.
