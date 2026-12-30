"""Pure moving-intercept timing against the actual board integrator, no devices."""
import importlib
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS, MOTOR_INDICES
from g1_move.conveyor_path_progress import bounded_path_waypoint
from test_conveyor_stream_bridge import backend_module


def timing():
    name = 'g1_move.conveyor_intercept_timing'
    assert importlib.util.find_spec(name) is not None, 'pure coarse-handoff estimator is missing'
    return importlib.import_module(name)


def plan():
    a = np.zeros(8)
    b = a+np.array([.12, .06, 0., -.07, .03, 0., .10, .02])
    c = b+np.array([.25, -.16, .06, -.08, -.04, .03, .11, -.24])
    return dict(status='planned', joint_names=LEFT_JOINTS+['torso_Joint'],
                approach_joint_path=[a.tolist(), b.tolist(), c.tolist()])


def real_board_duration(plan, profile, period=.05):
    module = backend_module(SimpleNamespace(board=100.))
    names = plan['joint_names']
    path = np.array(plan['approach_joint_path'])
    initial = dict(zip([MOTOR_INDICES[n] for n in names], path[0]))
    initial[MOTOR_INDICES['Yaw_Joint']] = 0.
    session = module.StreamSetpointSession('offline-timing', LEFT_JOINTS+WAIST_JOINTS,
        initial, 100., .5, 60., profile)
    scale = {'legacy': 1., 'simulation_aligned': 1., 'grasp_2x': 2., 'grasp_3x': 3., 'grasp_3_5x': 3.5, 'grasp_4x': 4.}[profile]
    from g1_move.conveyor_tracking_profile import tracking_profile
    selected = tracking_profile(profile)
    caps = np.array([selected['arm_speed_rad_s' if n in LEFT_JOINTS else 'waist_speed_rad_s'] for n in names])
    index = 1
    transition = None
    quantum = .002
    per_control = round(period/quantum)
    for tick in range(round(60./quantum)):
        now = 100.+tick*quantum
        if tick % per_control == 0:
            command = np.array([session.positions[MOTOR_INDICES[n]] for n in names])
            if np.max(np.abs(command-path[index])) <= .001:
                index += 1
                if index == len(path):
                    return tick*quantum, transition
            if index == len(path)-1 and transition is None:
                transition = tick*quantum
            waypoint = bounded_path_waypoint(path[index-1], path[index], command, .02*scale)
            delta = waypoint-command
            delta *= min(1., 1./max(1e-12, float(np.max(abs(delta)/(caps*period)))))
            requested = dict(initial)
            requested.update(zip([MOTOR_INDICES[n] for n in names], command+delta))
            session.accept(dict(seq=tick, positions=[requested[MOTOR_INDICES[n]] for n in session.joint_names],
                issued_at_monotonic=now, valid_for_s=.45), now)
        session.step(now+quantum)
    raise AssertionError('real board model did not finish within 60 s')


@pytest.mark.parametrize('profile', ['legacy', 'simulation_aligned', 'grasp_2x', 'grasp_3x', 'grasp_3_5x', 'grasp_4x'])
@pytest.mark.parametrize('period', [.05, .10])
def test_pure_estimator_matches_real_board_integrator(profile, period):
    data = plan()
    result = timing().estimate_coarse_handoff(data, speed_profile=profile, control_period_s=period)
    actual, transition = real_board_duration(data, profile, period=period)
    assert result['nominal_handoff_s'] == pytest.approx(actual, abs=.05)
    assert result['final_segment_start_s'] == pytest.approx(transition, abs=.05)
    assert result['nominal_handoff_s'] > result['speed_only_lower_bound_s']
    assert result['physical_arrival_verified'] is False


def test_estimator_preserves_input_and_reports_unfinished_without_inventing_eta():
    import copy
    data = plan()
    original = copy.deepcopy(data)
    result = timing().estimate_coarse_handoff(data, speed_profile='grasp_3x', max_duration_s=.1)
    assert data == original
    assert result['nominal_handoff_s'] is None
    assert result['status'] == 'duration_exceeded'


def test_explicit_local_caps_and_control_period_affect_actual_timing():
    module = timing()
    data = plan()
    fast = module.estimate_coarse_handoff(data, speed_profile='grasp_3x')
    slow = module.estimate_coarse_handoff(data, speed_profile='grasp_3x', joint_speed_caps=[.05]*8)
    assert slow['nominal_handoff_s'] > fast['nominal_handoff_s']
    with pytest.raises(ValueError):
        module.estimate_coarse_handoff(data, speed_profile='grasp_3x', joint_speed_caps=[3.]*8)


@pytest.mark.parametrize('change', [
    {'joint_names': LEFT_JOINTS+['right_shoulder_pitch_joint']},
    {'status': 'search_exhausted'},
    {'approach_joint_path': [[0.]*8]},
    {'approach_joint_path': [[0.]*8, [float('nan')]*8]},
])
def test_incomplete_or_wrong_joint_paths_never_produce_timing(change):
    data = {**plan(), **change}
    with pytest.raises(ValueError):
        timing().estimate_coarse_handoff(data, speed_profile='grasp_3x')


def test_joint_limits_and_invalid_intervals_are_rejected():
    module = timing()
    with pytest.raises(ValueError):
        module.estimate_coarse_handoff(plan(), speed_profile='grasp_3x',
            joint_lower=[-.1]*8, joint_upper=[.1]*8)
    for kwargs in ({'control_period_s': 0.}, {'integration_dt_s': .02},
                   {'control_period_s': .001}, {'joint_lower': [-1.]*8}):
        with pytest.raises(ValueError):
            module.estimate_coarse_handoff(plan(), speed_profile='grasp_3x', **kwargs)


@pytest.mark.parametrize('profile,factor', [('simulation_aligned', 1.), ('grasp_2x', 1.), ('grasp_3x', 2.15), ('grasp_3_5x', 2.15), ('grasp_4x', 2.15)])
def test_moving_estimate_exposes_static_trace_calibration_without_claiming_validation(profile, factor):
    module = timing()
    assert hasattr(module, 'moving_handoff_estimate'), 'moving timing evidence wrapper is missing'
    data = plan()
    nominal = module.estimate_coarse_handoff(data, speed_profile=profile)
    result = module.moving_handoff_estimate(data, speed_profile=profile)
    assert result['nominal_handoff_s'] == nominal['nominal_handoff_s']
    assert result['estimated_handoff_s'] == pytest.approx(factor*nominal['nominal_handoff_s'])
    assert result['physical_arrival_verified'] is False
    assert result['calibration']['moving_execution_validated'] is False
    if profile in ('grasp_3x', 'grasp_3_5x', 'grasp_4x'):
        expected = ('two_static_runs_same_3x_setup' if profile == 'grasp_3x'
                    else 'extrapolated_from_3x_static_runs')
        assert result['calibration']['kind'] == expected
        if profile != 'grasp_3x':
            assert result['calibration']['source_speed_profile'] == 'grasp_3x'
            assert result['calibration']['target_speed_profile'] == profile
            assert result['calibration']['target_profile_measured'] is False
        assert len(result['calibration']['observations']) == 2
        for observed in result['calibration']['observations']:
            assert observed['source'].endswith('dynamic_events.jsonl')
            assert 4. < observed['actual_handoff_s'] < 4.7
    else:
        assert result['calibration']['kind'] == 'nominal_only'
        assert result['calibration']['observations'] == []


def test_timed_out_moving_estimate_remains_unavailable():
    module = timing()
    assert hasattr(module, 'moving_handoff_estimate'), 'moving timing evidence wrapper is missing'
    result = module.moving_handoff_estimate(plan(), speed_profile='grasp_3x', max_duration_s=.1)
    assert result['estimated_handoff_s'] is None
    assert result['status'] == 'duration_exceeded'
