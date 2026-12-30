"""Offline checks for the sorting-only, stable held-right shoulder-roll band."""
from pathlib import Path
import sys

import pytest

from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS
from g1_move.conveyor_held_right import SortingRightRollWindow


sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from run_conveyor_dynamic_grasp import (  # noqa: E402
    HeldJointDrift, check_live, check_live_with_right_recheck)


FROZEN = dict.fromkeys(LEFT_JOINTS + RIGHT_JOINTS + WAIST_JOINTS, 0.)
RECORD = dict(control_cycle_stop_id='original-stop')
ROLL = 'right_shoulder_roll_joint'


def live(stamp, roll, **changes):
    result = dict(backend_state='ARMED', feedback_fresh=True,
        control_released=False, command_writer_error=None, active_goal_id=None,
        board_clock_id='boot-1', sample_monotonic=stamp,
        stop_status=dict(request_id='original-stop'),
        positions={**FROZEN, ROLL: roll})
    result.update(changes)
    return result


def stable_window(roll=.013):
    window = SortingRightRollWindow()
    for step in range(6):
        window.observe(live(step*.1, roll), FROZEN)
    return window


class Reader:
    def __init__(self, samples):
        self.samples = iter(samples)
        self.count = 0

    def read(self, phase, *, motion_active):
        assert phase == 'sorting_transport' and motion_active is True
        self.count += 1
        return next(self.samples)


def checked(initial, reader, window):
    return check_live_with_right_recheck(initial, reader, 'sorting_transport',
        RECORD, FROZEN, control_mode='coordinated', right_roll_window=window,
        sleep=lambda _: None)


def test_sorting_right_roll_window_needs_roughly_half_second_of_low_spread():
    window = SortingRightRollWindow()
    for t in (.2, .3, .4, .5):
        window.observe(live(t, .013), FROZEN)
    assert window.is_stable(live(.5, .013), FROZEN) is False
    window.observe(live(.61, .013), FROZEN)
    assert window.is_stable(live(.61, .013), FROZEN) is True

    noisy = SortingRightRollWindow()
    for t, roll in ((0., .013), (.1, .015), (.2, .013),
                    (.3, .013), (.4, .013), (.5, .013)):
        noisy.observe(live(t, roll), FROZEN)
    assert noisy.is_stable(live(.5, .013), FROZEN) is False


@pytest.mark.parametrize('roll', [.013, .016])
def test_stable_sorting_roll_in_narrow_band_requires_two_new_feedback_samples(roll):
    window = stable_window(roll)
    reader = Reader([live(.62, roll), live(.64, roll)])
    accepted, positions, diagnostic = checked(live(.6, roll), reader, window)
    assert reader.count == 2
    assert accepted['sample_monotonic'] == pytest.approx(.64)
    assert positions[ROLL] == pytest.approx(roll)
    assert diagnostic['joint'] == ROLL

    # Continuous return calls the same check many times. Once confirmed, each
    # new sample is still range-checked against the rolling history, without
    # adding two board reads to every control update.
    subsequent = live(.7, roll)
    accepted, positions, diagnostic = checked(subsequent, Reader([]), window)
    assert accepted is subsequent and positions[ROLL] == pytest.approx(roll)
    assert diagnostic is None


def test_original_right_roll_band_still_passes_without_a_recheck():
    reader = Reader([])
    original = live(.6, .012)
    accepted, positions, diagnostic = checked(original, reader, SortingRightRollWindow())
    assert accepted is original and positions[ROLL] == pytest.approx(.012)
    assert diagnostic is None and reader.count == 0


def test_sorting_roll_above_narrow_band_never_reads_more_feedback():
    reader = Reader([])
    with pytest.raises(HeldJointDrift, match=ROLL):
        checked(live(.6, .0161), reader, stable_window(.0161))
    assert reader.count == 0


def test_sorting_roll_requires_stable_history_and_cannot_use_other_right_joint():
    short = SortingRightRollWindow()
    short.observe(live(.4, .013), FROZEN)
    short.observe(live(.5, .013), FROZEN)
    with pytest.raises(HeldJointDrift, match=ROLL):
        checked(live(.6, .013), Reader([live(.62, .013), live(.64, .013)]), short)

    initial = live(.6, .0)
    initial['positions']['right_elbow_joint'] = .013
    subsequent = [live(.62, .0), live(.64, .0)]
    for sample in subsequent:
        sample['positions']['right_elbow_joint'] = .013
    with pytest.raises(HeldJointDrift, match='right_elbow_joint'):
        checked(initial, Reader(subsequent), stable_window())


@pytest.mark.parametrize('fault', ['stop', 'stale', 'duplicate_timestamp'])
def test_sorting_roll_recheck_never_accepts_stop_stale_or_old_feedback(fault):
    samples = [live(.62, .013), live(.64, .013)]
    if fault == 'stop':
        samples[0]['backend_state'] = 'DISARMED'
    elif fault == 'stale':
        samples[0]['feedback_fresh'] = False
    else:
        samples[0]['sample_monotonic'] = .6
        samples[1]['sample_monotonic'] = .6
    with pytest.raises((RuntimeError, HeldJointDrift)):
        checked(live(.6, .013), Reader(samples), stable_window())


def test_sorting_only_ignores_right_roll_held_reference_but_keeps_other_gates():
    sample = live(.6, .03)
    assert check_live(sample, RECORD, FROZEN, control_mode='coordinated',
                      ignore_sorting_right_roll_held=True)[ROLL] == .03
    with pytest.raises(HeldJointDrift, match=ROLL):
        check_live(sample, RECORD, FROZEN, control_mode='coordinated')
    accepted, positions, diagnostic = check_live_with_right_recheck(sample, Reader([]),
        'sorting_transport', RECORD, FROZEN, control_mode='coordinated',
        right_roll_window=SortingRightRollWindow(), ignore_sorting_right_roll_held=True)
    assert accepted is sample and positions[ROLL] == .03 and diagnostic is None
    sample['positions']['right_elbow_joint'] = .017
    with pytest.raises(HeldJointDrift, match='right_elbow_joint'):
        check_live(sample, RECORD, FROZEN, control_mode='coordinated',
                   ignore_sorting_right_roll_held=True)
    sample['positions']['right_elbow_joint'] = 0.
    sample['backend_state'] = 'DISARMED'
    with pytest.raises(RuntimeError, match='停止'):
        check_live(sample, RECORD, FROZEN, control_mode='coordinated',
                   ignore_sorting_right_roll_held=True)
