"""Finite measured-height handoff references; no hardware or precision Z gate."""
import copy

import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import DynamicGraspConfig, DynamicGraspPolicy


def policy():
    return DynamicGraspPolicy(DynamicGraspConfig(pregrasp_height_m=.01,
        descent_speed_m_s=.05, horizontal_alignment_only=True, alignment_s=.05,
        close_position_tolerance_m=.02, hold_position_during_close=True,
        hold_planned_height_during_close=True))


def target():
    return dict(ready=True, tcp_m=np.array([.3, .1, .815]),
                center_m=np.array([.3, .1, .815]), velocity_m_s=np.zeros(3))


@pytest.mark.parametrize('entry_z', [.825, .845, .865])
@pytest.mark.parametrize('dt', [.02, .05, .13, .5])
def test_feedback_entry_ramps_to_pregrasp_before_original_descent(entry_z, dt):
    controller = policy()
    measured = np.array([.3, .1, entry_z])
    expected_distance = max(0., entry_z-.825)
    info = controller.begin_feedback_approach(10., measured, target()['tcp_m'])
    assert info['transition_distance_m'] == pytest.approx(expected_distance, abs=1e-12)
    assert info['reference_duration_s'] == pytest.approx(expected_distance/.05, abs=1e-12)
    assert info['initial_reference_position_m'][2] == pytest.approx(entry_z)
    previous_z = entry_z
    steps = 0
    now = 10.
    while previous_z > .825+1e-9:
        now += dt
        action = controller.step(now, measured, 0., target())
        expected_z = max(.825, previous_z-.05*dt)
        assert action['stage'] == 'approaching'
        assert not action['close_now']
        assert action['position_m'][2] == pytest.approx(expected_z)
        assert action['velocity_m_s'][2] == pytest.approx((expected_z-previous_z)/dt)
        assert abs(action['velocity_m_s'][2]) <= .05+1e-10
        previous_z = action['position_m'][2]
        steps += 1
        assert steps <= 50
    # The floor reference was emitted for a complete control cycle before the
    # original last-centimeter descent begins. Measured Z need not match it.
    now += dt
    action = controller.step(now, measured, 0., target())
    assert action['stage'] == 'descending'
    assert not action['close_now']
    assert action['position_m'][2] == pytest.approx(max(.815, .825-.05*dt))
    assert action['velocity_m_s'][2] == 0.
    while action['stage'] != 'closing':
        now += dt
        action = controller.step(now, measured, 0., target())
        assert now <= 12.
    assert action['close_now']
    assert action['position_m'][2] == pytest.approx(.815)


def test_feedback_transition_finishes_while_xy_not_yet_aligned():
    controller = policy()
    measured = np.array([.4, .1, .865])  # deliberately 10 cm away in X
    controller.begin_feedback_approach(1., measured, target()['tcp_m'])
    for step in range(1, 21):
        action = controller.step(1.+step*.05, measured, 0., target())
        assert action['stage'] == 'approaching'
        assert not action['close_now']
    assert action['position_m'][2] == pytest.approx(.825)
    assert action['velocity_m_s'][2] == 0.
    assert controller.height == .01


@pytest.mark.parametrize('entry_z', [.815, .825])
def test_low_or_equal_entry_has_exact_legacy_timing(entry_z):
    new, legacy = policy(), policy()
    measured = [.3, .1, entry_z]
    info = new.begin_feedback_approach(1., measured, target()['tcp_m'])
    legacy.pause_approach(1., measured)
    assert info['reference_duration_s'] == 0.
    for step in range(1, 16):
        now = 1.+step*.05
        a, b = new.step(now, measured, 0., target()), legacy.step(now, measured, 0., target())
        assert a.keys() == b.keys()
        for name in a:
            if isinstance(a[name], np.ndarray):
                assert np.array_equal(a[name], b[name]), name
            else:
                assert a[name] == b[name], name


def test_legacy_high_entry_still_uses_unmodified_short_reference():
    controller = policy()
    controller.pause_approach(1., [.3, .1, .865])
    first = controller.step(1.05, [.3, .1, .865], 0., target())
    assert first['stage'] == 'descending'
    assert first['position_m'][2] == pytest.approx(.8225)
    assert first['velocity_m_s'][2] == 0.


def test_feedback_vertical_feedforward_does_not_mutate_locked_target_velocity():
    controller = policy()
    locked = target()
    locked['velocity_m_s'] = np.array([.04, 0., 0.])
    controller.begin_feedback_approach(1., [.3, .1, .865], locked['tcp_m'])
    action = controller.step(1.05, [.302, .1, .865], 0., locked)
    assert action['velocity_m_s'] == pytest.approx([.04, 0., -.05])
    assert locked['velocity_m_s'] == pytest.approx([.04, 0., 0.])


def test_begin_feedback_approach_requires_approach_and_valid_inputs_before_mutation():
    controller = policy()
    controller.stage = 'descending'
    with pytest.raises(ValueError, match='approach'):
        controller.begin_feedback_approach(1., [.3, .1, .865], target()['tcp_m'])
    assert controller.height == .01
    controller = policy()
    before = copy.deepcopy(vars(controller))
    with pytest.raises(ValueError):
        controller.begin_feedback_approach(1., [.3, .1, .865], [0., 0., float('nan')])
    assert vars(controller) == before
