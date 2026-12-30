"""Timing-only first-step speed scaling; no SDK, robot, files or services."""
from copy import deepcopy
import math

import pytest

from g1_move.conveyor_preaction_speed import scale_preaction_timing
from g1_move.conveyor_real_preaction import PREPARATION_JOINTS, build_real_preaction
from g1_move.conveyor_real_timing import FINAL_SETTLE_S, _raw_time, _relay_time, retime_left_arm_trajectory
from g1_move.joints import LEFT_JOINTS


def arm(times=(0, 1, 2), positions=(0., .08100000009, .001)):
    return retime_left_arm_trajectory(dict(joint_names=list(LEFT_JOINTS), points=[
        dict(positions=[q]+[0.]*6,
             time_from_start=dict(sec=t//1_000_000_000, nanosec=t % 1_000_000_000))
        for t, q in zip(times, positions)]))


def with_waist(arm_timing=None, *, yaw=.1):
    return build_real_preaction((arm_timing or arm())['trajectory'],
        measured_waist={'torso_Joint': yaw, 'Yaw_Joint': -.02},
        geometry=dict(belt_center_m=[1., 0., .8], belt_dimensions_m=[.2, 2.06, .07],
                      belt_long_axis_world=[0., -1., 0.], initial_torso_position_m=[0., 0., 1.]),
        public_spawn_config={'fixed_distance_from_left_end_m': .03})


def fixed_waist(arm_timing=None):
    source = arm_timing or arm()
    trajectory = deepcopy(source['trajectory'])
    trajectory['joint_names'] = list(PREPARATION_JOINTS)
    for point in trajectory['points']:
        point['positions'] += [.1, -.02]
        point['velocities'] = point['accelerations'] = point['effort'] = []
    duration = source['actual_duration_s']
    return dict(status='prepared', timing_valid=True, trajectories=[trajectory], trajectory=trajectory,
                actual_duration_s=duration, total_actual_duration_s=duration,
                goal_durations_s=[duration], max_goal_duration_s=source['max_duration_s'],
                phase_durations_s={'arm': duration-3., 'waist': 0.},
                relay_time_scale=5.4, final_settle_per_goal_s=3.)


def positions(timing):
    return [[p['positions'] for p in goal['points']] for goal in timing['trajectories']]


@pytest.mark.parametrize('factory', [fixed_waist, with_waist])
def test_double_speed_preserves_positions_goals_and_fixed_holds(factory):
    baseline = factory()
    original = deepcopy(baseline)
    output = scale_preaction_timing(baseline, 2.)
    assert baseline == original
    assert positions(output) == positions(baseline)
    assert output['trajectory'] == output['trajectories'][0]
    assert output['arm_speed_limit_rad_s'] == .30
    assert output['waist_speed_limit_rad_s'] == .15
    assert output['max_arm_speed_rad_s'] <= .30
    assert output['max_waist_speed_rad_s'] <= .15
    assert output['max_step_rad'] <= .12
    assert output['final_settle_per_goal_s'] == FINAL_SETTLE_S
    for old_duration, new_duration in zip(baseline['goal_durations_s'], output['goal_durations_s']):
        assert new_duration == pytest.approx((old_duration-3.)/2.+3., abs=2e-6)
    assert output['phase_durations_s']['arm'] == baseline['phase_durations_s']['arm']/2.
    assert output['phase_durations_s']['waist'] == baseline['phase_durations_s']['waist']/2.
    assert output['baseline_actual_duration_s'] == pytest.approx(baseline['actual_duration_s'])
    assert output['effective_movement_speedup'] == pytest.approx(2., abs=1e-6)
    assert output['actual_duration_s'] == output['total_actual_duration_s'] == sum(output['goal_durations_s'])
    assert output['execution_allowed'] is False
    assert output['smoothness_verified'] is False
    for goal in output['trajectories']:
        times = [_raw_time(point) for point in goal['points']]
        assert times[0] == 0 and all(b > a for a, b in zip(times, times[1:]))
        assert all(point['velocities'] == point['accelerations'] == [] for point in goal['points'])


def test_scale_one_is_deep_copy_with_identical_trajectories_and_point_fields():
    baseline = with_waist()
    baseline['trajectories'][0]['points'][0]['velocities'] = [.1]*9
    baseline['trajectories'][0]['points'][0]['accelerations'] = [.2]*9
    output = scale_preaction_timing(baseline)
    assert output['trajectories'] == baseline['trajectories']
    assert output['trajectory'] == baseline['trajectory']
    assert output['actual_duration_s'] == pytest.approx(baseline['actual_duration_s'])
    output['trajectories'][0]['points'][0]['positions'][0] = 99.
    assert baseline['trajectories'][0]['points'][0]['positions'][0] == 0.


@pytest.mark.parametrize('mode', ['fixed', 'with_waist', 'split'])
@pytest.mark.parametrize('scale', [1., 1.5, 1.8, 2.])
def test_wrist_roll_retiming_respects_direction_relay_rounding_and_phase_boundaries(mode, scale):
    wrist = LEFT_JOINTS.index('left_wrist_roll_joint')
    # First move the shoulder by itself, then rotate the wrist in each direction.
    # At 2x the first wrist segment needs a rounding adjustment after subdivision.
    samples = [(0, 0., 0.), (1, .12, 0.), (2, .12, .1010000027),
               (3, .12, -.05300000001)]
    if mode == 'split':
        samples.append((8_333_333_333, .12, -.05300000001))
    points = []
    for stamp, shoulder_q, wrist_q in samples:
        q = [0.] * len(LEFT_JOINTS)
        q[0], q[wrist] = shoulder_q, wrist_q
        sec, nanosec = divmod(stamp, 1_000_000_000)
        points.append(dict(positions=q, time_from_start=dict(sec=sec, nanosec=nanosec)))
    arm_timing = retime_left_arm_trajectory(dict(joint_names=list(LEFT_JOINTS), points=points))
    baseline = fixed_waist(arm_timing) if mode == 'fixed' else with_waist(arm_timing, yaw=-.5)
    output = scale_preaction_timing(baseline, scale)
    assert len(output['trajectories']) == (2 if mode == 'split' else 1)
    assert positions(output) == positions(baseline)
    max_wrist_speed = 0.
    measured_arm_s = measured_waist_s = 0.
    for base_goal, goal, reported_duration in zip(
            baseline['trajectories'], output['trajectories'], output['goal_durations_s']):
        nominal = [_relay_time(_raw_time(p)) for p in base_goal['points']]
        stamps = [_relay_time(_raw_time(p)) for p in goal['points']]
        assert reported_duration == pytest.approx(stamps[-1] * 1e-9 + FINAL_SETTLE_S)
        for i, (a, b) in enumerate(zip(goal['points'], goal['points'][1:])):
            before, after = a['positions'], b['positions']
            wrist_delta = after[wrist] - before[wrist]
            dt = (stamps[i+1] - stamps[i]) * 1e-9
            scaled_dt = (nominal[i+1] - nominal[i]) * 1e-9 / scale
            assert dt == pytest.approx(max(scaled_dt, abs(wrist_delta) / .24), abs=2e-8)
            if before[7:] == after[7:]:
                measured_arm_s += dt
            else:
                measured_waist_s += dt
            subdivisions = max(1, math.ceil(max(abs(y-x) for x, y in zip(before, after)) / .08))
            last_q, last_ns = before[wrist], stamps[i]
            for n in range(1, subdivisions+1):
                q = after[wrist] if n == subdivisions else before[wrist] + wrist_delta*(n/subdivisions)
                now_ns = stamps[i] + ((stamps[i+1]-stamps[i])*n)//subdivisions
                speed = abs(q-last_q) / (now_ns*1e-9 - last_ns*1e-9)
                max_wrist_speed = max(max_wrist_speed, speed)
                last_q, last_ns = q, now_ns
    assert output['wrist_roll_speed_limit_rad_s'] == min(.15*scale, .24)
    assert output['wrist_roll_limited_segments'] == (2 if scale > 1.6 else 0)
    assert output['wrist_roll_added_s'] == pytest.approx(
        measured_arm_s - baseline['phase_durations_s']['arm']/scale, abs=2e-6)
    assert max_wrist_speed <= min(.15*scale, .24)
    assert max_wrist_speed == pytest.approx(min(.15*scale, .24), abs=2e-7)
    assert output['max_wrist_roll_speed_rad_s'] == pytest.approx(max_wrist_speed, abs=1e-14)
    assert output['phase_durations_s']['arm'] == pytest.approx(measured_arm_s, abs=2e-6)
    assert output['phase_durations_s']['waist'] == pytest.approx(measured_waist_s, abs=2e-6)
    assert output['movement_duration_s'] == pytest.approx(measured_arm_s + measured_waist_s)


def test_split_goals_retain_exact_seam_and_both_three_second_settles():
    baseline = with_waist(arm((0, 8_333_333_333), (0., .01)), yaw=-.5)
    assert len(baseline['trajectories']) == 2
    output = scale_preaction_timing(baseline, 2.)
    assert len(output['trajectories']) == 2 and output['trajectory'] is None
    assert output['split_reason'] == baseline['split_reason']
    assert positions(output) == positions(baseline)
    assert output['trajectories'][0]['points'][-1]['positions'] == output['trajectories'][1]['points'][0]['positions']
    for old, new in zip(baseline['goal_durations_s'], output['goal_durations_s']):
        assert new == pytest.approx((old-3.)/2.+3., abs=2e-6)
    assert output['actual_duration_s'] == pytest.approx((baseline['actual_duration_s']-6.)/2.+6., abs=2e-6)
    assert output['merged_actual_duration_s'] == output['actual_duration_s']-3.
    assert output['control_handover_between_goals'] is False


def test_actual_relay_rounding_never_exceeds_scaled_bounds_at_joint_limit():
    baseline = with_waist(arm((0, 1, 2, 3), (0., .08100000009, -.00300000009, .22)))
    output = scale_preaction_timing(baseline, 2.)
    max_arm = max_waist = 0.
    for trajectory in output['trajectories']:
        points = trajectory['points']
        for first, last in zip(points, points[1:]):
            start, end = _relay_time(_raw_time(first)), _relay_time(_raw_time(last))
            before, after = first['positions'], last['positions']
            count = max(1, math.ceil(max(abs(b-a) for a, b in zip(before, after))/.08))
            previous, previous_ns = before, start
            for index in range(1, count+1):
                current = after if index == count else [a+(b-a)*index/count for a, b in zip(before, after)]
                current_ns = start+((end-start)*index)//count
                dt = current_ns*1e-9-previous_ns*1e-9
                max_arm = max(max_arm, max(abs(b-a)/dt for a, b in zip(previous[:7], current[:7])))
                max_waist = max(max_waist, max(abs(b-a)/dt for a, b in zip(previous[7:], current[7:])))
                assert max(abs(b-a) for a, b in zip(previous, current)) <= .12
                previous, previous_ns = current, current_ns
    assert max_arm <= .30
    assert max_waist <= .15
    assert output['max_arm_speed_rad_s'] == pytest.approx(max_arm, abs=1e-14)
    assert output['max_waist_speed_rad_s'] == pytest.approx(max_waist, abs=1e-14)


def test_fractional_scale_and_stationary_intervals_keep_the_original_waypoints():
    baseline = fixed_waist(arm((0, 1_000_000_001, 2_000_000_003), (0., 0., .02)))
    output = scale_preaction_timing(baseline, 1.5)
    assert positions(output) == positions(baseline)
    assert output['movement_duration_s'] == pytest.approx((baseline['actual_duration_s']-3.)/1.5, abs=1e-7)
    assert output['effective_movement_speedup'] == pytest.approx(1.5, abs=1e-7)
    assert output['max_waist_speed_rad_s'] == 0.


def test_dense_segments_accumulate_only_nanosecond_rounding_not_old_speed_caps():
    times = tuple(range(200))
    values = tuple((index % 2)*.0001 for index in range(200))
    baseline = fixed_waist(arm(times, values))
    output = scale_preaction_timing(baseline, 2.)
    assert output['movement_duration_s'] == pytest.approx((baseline['actual_duration_s']-3.)/2., abs=2e-6)
    assert .29 < output['max_arm_speed_rad_s'] <= .30
    assert output['effective_movement_speedup'] > 1.999


@pytest.mark.parametrize('scale', [0, .999, 2.001, math.nan, math.inf, True, None, '2'])
def test_invalid_speed_scale_is_rejected(scale):
    with pytest.raises(ValueError):
        scale_preaction_timing(fixed_waist(), scale)


@pytest.mark.parametrize('fault', ['invalid_flag', 'no_goals', 'unknown_joint', 'reordered_joints',
    'short_positions', 'nan_position', 'bad_derivatives', 'one_point', 'nonzero_entry',
    'repeated_timestamp', 'fast_arm', 'fast_waist', 'relay_scale', 'settle', 'double_scaling'])
def test_invalid_prepared_baseline_is_not_silently_repaired(fault):
    timing = fixed_waist()
    goal = timing['trajectories'][0]
    if fault == 'invalid_flag':
        timing['timing_valid'] = False
    elif fault == 'no_goals':
        timing['trajectories'] = []
    elif fault == 'unknown_joint':
        goal['joint_names'][0] = 'unknown'
    elif fault == 'reordered_joints':
        goal['joint_names'].reverse()
    elif fault == 'short_positions':
        goal['points'][0]['positions'].pop()
    elif fault == 'nan_position':
        goal['points'][0]['positions'][0] = math.nan
    elif fault == 'bad_derivatives':
        goal['points'][0]['velocities'] = [0.]
    elif fault == 'one_point':
        goal['points'] = goal['points'][:1]
    elif fault == 'nonzero_entry':
        goal['points'][0]['time_from_start']['nanosec'] = 1
    elif fault == 'repeated_timestamp':
        goal['points'][1]['time_from_start'] = deepcopy(goal['points'][0]['time_from_start'])
    elif fault == 'fast_arm':
        goal['points'][1]['positions'][0] = 100.
    elif fault == 'fast_waist':
        goal['points'][1]['positions'][7] += 100.
    elif fault == 'relay_scale':
        timing['relay_time_scale'] = 1.
    elif fault == 'settle':
        timing['final_settle_per_goal_s'] = 0.
    elif fault == 'double_scaling':
        timing['preaction_speed_scale'] = 2.
    with pytest.raises(ValueError):
        scale_preaction_timing(timing, 2.)


def test_split_goal_discontinuity_is_rejected():
    timing = with_waist(arm((0, 8_333_333_333), (0., .01)), yaw=-.5)
    for point in timing['trajectories'][1]['points']:
        point['positions'][0] += .01
    with pytest.raises(ValueError, match='seam'):
        scale_preaction_timing(timing, 2.)
