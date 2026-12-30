"""Pure fixed-belt observation and nine-axis preparation contracts."""
import copy
import importlib
import math

import pytest

from g1_move.conveyor_real_timing import retime_left_arm_trajectory
from g1_move.joints import LEFT_JOINTS


def api():
    assert importlib.util.find_spec('g1_move.conveyor_real_preaction') is not None, 'preaction module is missing'
    return importlib.import_module('g1_move.conveyor_real_preaction')


def geometry():
    return dict(belt_center_m=[1., 0., .8], belt_dimensions_m=[.2, 2.06, .07],
                belt_long_axis_world=[0., -1., 0.], initial_torso_position_m=[0., 0., 1.])


def raw_arm(end_ns=1_000_000_000):
    return dict(joint_names=list(LEFT_JOINTS), points=[
        dict(positions=[0.] * 7, time_from_start=dict(sec=0, nanosec=0)),
        dict(positions=[.01] * 7, time_from_start=dict(sec=end_ns // 1_000_000_000, nanosec=end_ns % 1_000_000_000))])


def build(arm=None, **kwargs):
    return api().build_real_preaction(arm or retime_left_arm_trajectory(raw_arm())['trajectory'],
        measured_waist=kwargs.pop('measured_waist', {'torso_Joint': .1, 'Yaw_Joint': -.02}),
        geometry=kwargs.pop('geometry', geometry()),
        public_spawn_config={'fixed_distance_from_left_end_m': .03}, **kwargs)


def time_ns(point):
    return point['time_from_start']['sec'] * 1_000_000_000 + point['time_from_start']['nanosec']


def test_random_left_uses_public_fixed_inset_and_ignores_object_truth():
    geo = geometry()
    geo['object_position_world_m'] = [99., 99., 99.]
    target = api().fixed_belt_look_targets(geo, observation_side='left', spawn_mode='random_left',
        public_spawn_config={'fixed_distance_from_left_end_m': .03})[0]
    assert target['endpoint_world_m'] == [1., 1., .8]
    assert target['requested_yaw_rad'] == math.pi / 4
    other = api().fixed_belt_look_targets(geo, observation_side='left', spawn_mode='random_left',
        public_spawn_config={'fixed_distance_from_left_end_m': .23})[0]
    assert other['endpoint_world_m'] == [1., .8, .8]
    assert other['requested_yaw_rad'] == pytest.approx(math.atan2(.8, 1.))


def test_legacy_end_inset_and_scan_order_match_existing_simulation():
    targets = api().fixed_belt_look_targets(geometry(), observation_side='scan', spawn_mode='fixed_legacy')
    assert [x['side'] for x in targets] == ['left', 'right']
    assert targets[0]['endpoint_world_m'][1] == pytest.approx(1.005)
    assert targets[1]['endpoint_world_m'][1] == pytest.approx(-1.005)


def test_combined_goal_preserves_every_arm_point_then_turns_only_measured_yaw():
    arm = retime_left_arm_trajectory(raw_arm())['trajectory']
    before = copy.deepcopy(arm)
    result = build(arm)
    assert arm == before
    assert len(result['trajectories']) == 1
    output = result['trajectory']
    assert output == result['trajectories'][0]
    assert output['joint_names'] == LEFT_JOINTS + ['torso_Joint', 'Yaw_Joint']
    assert output['points'][0]['positions'] == [0.] * 7 + [.1, -.02]
    for index, original in enumerate(arm['points']):
        assert output['points'][index]['positions'] == original['positions'] + [.1, -.02]
        assert output['points'][index]['time_from_start'] == original['time_from_start']
    for point in output['points'][len(arm['points']):]:
        assert point['positions'][:7] == [.01] * 7
        assert point['positions'][8] == -.02
    assert output['points'][-1]['positions'][7] == math.pi / 4
    assert result['max_waist_speed_rad_s'] <= .075
    assert result['max_waist_step_rad'] <= .02
    assert result['actual_duration_s'] == pytest.approx(17.538642179, abs=1e-6)
    assert result['split_reason'] is None
    assert result['execution_allowed'] is False
    assert result['waist_path_geometry_verified'] is False


def test_only_overlong_combined_goal_splits_at_arm_to_waist_nominal_seam():
    arm = retime_left_arm_trajectory(raw_arm(8_333_333_333))['trajectory']
    result = build(arm, measured_waist={'torso_Joint': -.5, 'Yaw_Joint': .01})
    assert result['trajectory'] is None
    assert result['split_reason'] == 'combined_duration_exceeds_60s_at_arm_waist_boundary'
    assert len(result['trajectories']) == 2
    first, second = result['trajectories']
    assert len(first['points']) == len(arm['points'])
    assert all(p['positions'][7:] == [-.5, .01] for p in first['points'])
    assert second['points'][0]['positions'] == first['points'][-1]['positions']
    assert time_ns(second['points'][0]) == 0
    assert all(p['positions'][:7] == arm['points'][-1]['positions'] for p in second['points'])
    assert result['goal_durations_s'][0] == pytest.approx(48.)
    assert result['goal_durations_s'][1] == pytest.approx(20.138642179, abs=1e-6)
    assert all(t <= 60. for t in result['goal_durations_s'])
    assert result['total_actual_duration_s'] == sum(result['goal_durations_s'])
    assert result['total_actual_duration_s'] == pytest.approx(68.138642177, abs=1e-6)
    assert result['control_handover_between_goals'] is False


def test_an_overlong_arm_phase_is_rejected_without_cutting_or_shortening_it():
    result = build(raw_arm(12_000_000_000))
    assert result['status'] == 'duration_exceeded'
    assert result['trajectories'] == [] and result['trajectory'] is None
    assert result['rejection_reason'] == 'arm_phase_exceeds_60s'
    assert result['execution_allowed'] is False


def test_an_overlong_waist_phase_is_rejected_without_partial_turn():
    result = build(measured_waist={'torso_Joint': -5., 'Yaw_Joint': 0.})
    assert result['status'] == 'duration_exceeded'
    assert result['trajectories'] == [] and result['trajectory'] is None
    assert result['rejection_reason'] == 'waist_phase_exceeds_60s'


def test_already_facing_the_endpoint_adds_no_movement_or_duplicate_settle():
    result = build(measured_waist={'torso_Joint': math.pi / 4, 'Yaw_Joint': 0.})
    assert len(result['trajectories']) == 1
    assert len(result['trajectory']['points']) == 2
    assert result['actual_duration_s'] == pytest.approx(8.4)


@pytest.mark.parametrize('bad', [math.nan, math.inf, True, None, '0.1'])
@pytest.mark.parametrize('joint', ['torso_Joint', 'Yaw_Joint'])
def test_measured_waist_requires_finite_numbers(joint, bad):
    waist = {'torso_Joint': .1, 'Yaw_Joint': 0.}
    waist[joint] = bad
    with pytest.raises(ValueError):
        build(measured_waist=waist)


@pytest.mark.parametrize('public', [None, {}, {'fixed_distance_from_left_end_m': math.nan},
                                  {'fixed_distance_from_left_end_m': -.01}])
def test_random_left_requires_its_public_inset(public):
    with pytest.raises(ValueError):
        api().fixed_belt_look_targets(geometry(), observation_side='left', spawn_mode='random_left',
                                     public_spawn_config=public)


def test_fast_unretimed_arm_input_is_not_silently_accepted_or_retimed():
    raw = raw_arm(1)
    with pytest.raises(ValueError, match='retimed'):
        build(raw)
