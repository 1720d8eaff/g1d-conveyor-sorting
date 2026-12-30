"""Pure high alignment checks; no device, model or hand commands."""
from dataclasses import replace
import math

import numpy as np
import pytest

from g1_move.conveyor_predictive_grasp import predictive_grasp_config
from g1_move.conveyor_static_alignment import StaticAlignmentHold, validate_static_alignment_request


def target():
    return dict(ready=True, tcp_m=np.array([.4, .1, .815]), velocity_m_s=np.zeros(3))


def policy():
    return StaticAlignmentHold(predictive_grasp_config(True, overhead_height_m=.08))


def tick(p, position=(.4, .1, .895), velocity=(0., 0., 0.), rotation=0., dt=.05, observed=None):
    result = p.update(dt, position, velocity, target() if observed is None else observed, rotation)
    assert result['close_now'] is False
    assert result['approach_phase'] == result['overhead_alignment_phase']
    assert not result['physical_grasp_verified']
    assert result['stage'] not in ('descending', 'closing', 'lifting', 'completed')
    np.testing.assert_array_equal(result['velocity_m_s'], np.zeros(3))
    return result


def test_raise_at_current_xy_before_high_alignment():
    p = policy()
    first = tick(p, position=(.34, .12, .83))
    assert first['approach_phase'] == 'raising'
    np.testing.assert_allclose(first['position_m'], [.34, .12, .895])
    # Preserve the local raise anchor during measured XY drift.
    again = tick(p, position=(.35, .11, .87))
    np.testing.assert_allclose(again['position_m'], [.34, .12, .895])
    high = tick(p, position=(.35, .11, .891))
    assert high['approach_phase'] == 'aligning_xy'
    np.testing.assert_allclose(high['position_m'], [.4, .1, .895])


def test_later_height_loss_raises_at_new_xy_not_original_anchor():
    p = policy()
    tick(p, position=(.34, .12, .83))
    tick(p, position=(.35, .11, .895))
    low = tick(p, position=(.38, .1, .87))
    assert low['approach_phase'] == 'raising'
    np.testing.assert_allclose(low['position_m'], [.38, .1, .895])


def test_ready_requires_point_three_seconds_of_qualified_samples_and_stays_high():
    p = policy()
    for i in range(6):
        result = tick(p)
        assert not result['hold_ready']
        assert result['stable_elapsed_s'] == pytest.approx(i*.05)
    ready = tick(p)
    assert ready['ready'] and ready['hold_ready']
    assert ready['stage'] == 'static_alignment_ready'
    for _ in range(20):
        result = tick(p)
        assert result['hold_ready']
        np.testing.assert_allclose(result['position_m'], [.4, .1, .895])


@pytest.mark.parametrize('disturbance', [
    dict(position=(.406, .1, .895)), dict(position=(.4, .1, .901)),
    dict(position=(.4, .1, .889)), dict(rotation=math.radians(10.1)),
    dict(velocity=(0., 0., .021)), dict(velocity=(.021, 0., 0.)),
])
def test_position_height_orientation_or_speed_disturbance_clears_dwell(disturbance):
    p = policy()
    for _ in range(7):
        tick(p)
    broken = tick(p, **disturbance)
    assert not broken['hold_ready'] and broken['stable_elapsed_s'] == 0.
    for _ in range(6):
        assert not tick(p)['hold_ready']
    assert tick(p)['hold_ready']


def test_high_overshoot_corrects_to_fixed_plane_without_lowering_graspward():
    p = policy()
    result = tick(p, position=(.4, .1, .91))
    assert not result['hold_ready']
    assert result['position_m'][2] == pytest.approx(.895)
    assert tick(p)['position_m'][2] == pytest.approx(.895)


def test_missing_visual_target_holds_measured_pose_and_requires_fresh_dwell():
    p = policy()
    for _ in range(7):
        tick(p)
    result = tick(p, position=(.38, .12, .88), observed=dict(ready=False))
    assert result['stage'] == 'static_alignment_waiting'
    assert not result['hold_ready']
    np.testing.assert_allclose(result['position_m'], [.38, .12, .88])
    fresh = tick(p, position=(.38, .12, .88))
    assert fresh['approach_phase'] == 'raising'
    np.testing.assert_allclose(fresh['position_m'], [.38, .12, .895])
    for _ in range(6):
        assert not tick(p)['hold_ready']
    assert tick(p)['hold_ready']


def test_changed_target_and_long_sample_gap_do_not_reuse_dwell():
    p = policy()
    for _ in range(7):
        tick(p)
    changed = target()
    changed['tcp_m'][0] += .001
    result = tick(p, observed=changed)
    assert not result['hold_ready'] and result['stable_elapsed_s'] == 0.
    for _ in range(6):
        result = tick(p, observed=changed)
    assert result['hold_ready']
    result = tick(p, dt=.5, observed=changed)
    assert not result['hold_ready'] and result['stable_elapsed_s'] == 0.


@pytest.mark.parametrize('velocity', [(1e-6, 0., 0.), (0., -.015, 0.), (0., 0., .01)])
def test_moving_target_is_rejected_in_every_direction(velocity):
    p = policy()
    moving = target()
    moving['velocity_m_s'] = velocity
    with pytest.raises(ValueError, match='moving target'):
        tick(p, observed=moving)


@pytest.mark.parametrize('args', [
    dict(dt=0.), dict(dt=-.1), dict(dt=.5001), dict(dt=float('nan')), dict(dt=True),
    dict(position=[1., 2.]), dict(position=[1., 2., float('inf')]),
    dict(position=['.4', '.1', '.895']), dict(velocity=[0., float('nan'), 0.]),
    dict(rotation=-.01), dict(rotation=float('nan')), dict(rotation=True),
    dict(observed=dict(ready=True, tcp_m=[.4, .1, .815])),
    dict(observed=dict(ready=True, tcp_m=[.4, .1, float('nan')], velocity_m_s=[0., 0., 0.])),
])
def test_invalid_inputs_are_rejected(args):
    with pytest.raises(ValueError):
        tick(policy(), **args)


@pytest.mark.parametrize('changes', [dict(vertical_approach=False),
    dict(overhead_alignment_height_m=None), dict(overhead_alignment_height_m=.001),
    dict(orientation_tolerance_rad=float('nan')), dict(relative_speed_tolerance_m_s=0.)])
def test_invalid_configuration_rejected(changes):
    cfg = predictive_grasp_config(True, overhead_height_m=.08)
    with pytest.raises(ValueError):
        StaticAlignmentHold(replace(cfg, **changes))


@pytest.mark.parametrize('motion', [None, {}, 'unchanged old workflow', dict(mode='vision')])
def test_normal_request_leaves_motion_validation_to_existing_workflow(motion):
    assert validate_static_alignment_request(enabled=False, operator_static_confirmed=False,
        motion=motion, execution_mode='legacy', taught_height=False) is False


def test_explicit_stopped_taught_request_is_valid():
    assert validate_static_alignment_request(enabled=True, operator_static_confirmed=True,
        motion=dict(mode='manual', manual_speed_cm_s=0.)) is True


@pytest.mark.parametrize('changes', [
    dict(enabled=1), dict(enabled='true'), dict(operator_static_confirmed=1),
    dict(operator_static_confirmed='true'), dict(operator_static_confirmed=False),
    dict(enabled=False), dict(execution_mode='direct'), dict(taught_height=False),
    dict(taught_height=1), dict(motion=None), dict(motion=dict(mode='vision', manual_speed_cm_s=0.)),
    dict(motion=dict(mode='manual', manual_speed_cm_s=.001)),
    dict(motion=dict(mode='manual', manual_speed_cm_s=-1.)),
    dict(motion=dict(mode='manual', manual_speed_cm_s=float('nan'))),
    dict(motion=dict(mode='manual', manual_speed_cm_s=False)),
    dict(motion=dict(mode='manual', manual_speed_cm_s='0')),
])
def test_invalid_static_intent_cannot_fall_back_to_ordinary_grasp(changes):
    request = dict(enabled=True, operator_static_confirmed=True,
                   motion=dict(mode='manual', manual_speed_cm_s=0.))
    request.update(changes)
    with pytest.raises(ValueError):
        validate_static_alignment_request(**request)
