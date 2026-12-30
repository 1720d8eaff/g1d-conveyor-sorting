"""Replay a short prelaunch cube-depth gap without robot or camera transports."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_dynamic_vision import MAX_AGE_S as VISION_MAX_AGE_S
from g1_move.conveyor_predictive_grasp import ThreeFrameTrack, start_decision


RUNNER = Path(__file__).resolve().parents[1] / 'tools/run_conveyor_predictive_grasp.py'


class Clock:
    def __init__(self):
        self.now = 100.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0., seconds)


def replay(*, third_at=1.25, include_third=True, hand_ready=True,
           duplicate_third=False, center_shift_m=0., camera_change=False,
           stop_at=None, observation_age_s=0.):
    """Execute the runner's real confirmation, refresh and scheduled-wait code.

    The initial 1.55 cm lead at 1.5 cm/s puts center alignment at 1.033 s.
    Valid frames after a geometry gap arrive at 0.81, 1.04 and 1.25 s;
    the third is beyond center alignment but inside the original 1 cm gate.
    """
    tree = ast.parse(RUNNER.read_text())
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == 'run')
    names = ('confirmation_status', 'rechecked_state', 'scheduled_intercept_state')
    functions = [next(node for node in run.body if isinstance(node, ast.FunctionDef)
                      and node.name == name) for name in names]
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))

    clock = Clock()
    velocity = np.array([0., -.015, 0.])
    planned_center = np.array([.4, 0., .8])
    approach_s = 5.
    initial_center = planned_center + np.array([0., .0155, 0.]) - velocity*approach_s

    def center_at(stamp):
        return initial_center + velocity*(stamp-100.) + np.array([center_shift_m, 0., 0.])

    track = ThreeFrameTrack('camera-session', 'D435', 1.5,
        horizontal_only=True, manual_direction='robot_right',
        collect_speed_history=True)
    for seq, stamp in ((8, 99.5), (9, 99.75), (10, 100.)):
        assert track.observe(track.session, track.camera_serial, seq, stamp,
                             initial_center+velocity*(stamp-100.))
    assert track.ready
    track.freeze_prediction_speed(100.)

    # Latest-only camera delivery: each sequence is processed once, and a
    # missing-geometry frame clears confirmation just as production does.
    frames = [(100.55, 11, 'geometry_unavailable'),
              (100.81, 12, 'ready'), (101.04, 13, 'ready')]
    if include_third:
        frames.append((100.+third_at, 13 if duplicate_third else 14, 'ready'))
    latest_processed = 10
    events = []
    accepted = []

    def read_state(stage):
        if stop_at is not None and clock.now >= 100.+stop_at:
            raise RuntimeError('STOP requested')
        return dict(sample_monotonic=clock.now, board_clock_id='same-board-boot'), {}

    def accept_latest_vision(live):
        nonlocal latest_processed
        available = [frame for frame in frames if frame[0] <= clock.now]
        if not available:
            return
        stamp, seq, status = available[-1]
        if seq <= latest_processed:
            return
        if camera_change and seq >= 13:
            raise RuntimeError('相机采集会话改变')
        latest_processed = seq
        if status != 'ready':
            track.invalidate(status)
            return
        sample_stamp = stamp-observation_age_s
        if clock.now-sample_stamp > VISION_MAX_AGE_S or sample_stamp > clock.now:
            return
        if track.observe(track.session, track.camera_serial, seq, sample_stamp,
                         center_at(sample_stamp)):
            accepted.append(seq)

    namespace = dict(time=clock, track=track, taught_height=True,
        VISION_MAX_AGE_S=VISION_MAX_AGE_S, hand_gate_status={},
        read_state=read_state, accept_latest_vision=accept_latest_vision,
        hand_preopen_ready=lambda: hand_ready,
        vision=SimpleNamespace(read_latest=lambda: dict(error=None,
            metadata=dict(seq=latest_processed))),
        start_decision=start_decision,
        event=lambda name, **fields: events.append(dict(event=name, **fields)),
        progress=lambda *args, **kwargs: None)
    exec(compile(module, str(RUNNER), 'exec'), namespace)
    initial = start_decision(track, now_s=clock.now,
        arrival_s=clock.now+approach_s, planned_center_m=planned_center,
        horizontal_only=True)
    assert initial['reason'] == 'future_target_mismatch'
    result = namespace['scheduled_intercept_state'](
        planned_center=planned_center, planned_arrival_s=105., approach_s=approach_s,
        minimum_seq=10, live=dict(sample_monotonic=100.), positions={}, intercept=initial)
    return SimpleNamespace(result=result, clock=clock, track=track,
                           events=events, accepted=accepted)


def test_three_fresh_frames_recover_inside_original_launch_sphere():
    run = replay()
    live, _, decision = run.result
    start = next(event for event in run.events
                 if event['event'] == 'intercept_launch_wait_started')
    assert start['center_alignment_s'] == pytest.approx(.0155/.015)
    assert start['predicted_window_exit_s'] == pytest.approx((.0155+.01)/.015)
    assert start['max_wait_s'] >= start['predicted_window_exit_s']
    assert run.accepted == [12, 13, 14]
    assert run.track.ready and run.track.confirmation_span_s >= .35
    assert run.track.velocity_m_s == pytest.approx([0., -.015, 0.])
    assert live is not None and decision['ready'] is True
    assert decision['error_m'] <= .01
    assert decision['observation_age_s'] <= VISION_MAX_AGE_S
    assert run.clock.now-100. > start['center_alignment_s']


@pytest.mark.parametrize('kwargs', [
    dict(include_third=False),
    dict(duplicate_third=True),
    dict(third_at=1.85),
    dict(hand_ready=False),
    dict(center_shift_m=.03),
    dict(observation_age_s=.8),
])
def test_incomplete_stale_late_or_misaligned_reconfirmation_cannot_launch(kwargs):
    run = replay(**kwargs)
    live, _, decision = run.result
    assert live is None or decision['ready'] is False
    assert not any(event['event'] == 'intercept_launch_wait_finished'
                   and event['ready'] for event in run.events)


@pytest.mark.parametrize('kwargs,reason', [
    (dict(stop_at=.9), 'STOP requested'),
    (dict(camera_change=True), '相机采集会话改变'),
])
def test_stop_and_camera_session_change_propagate(kwargs, reason):
    with pytest.raises(RuntimeError, match=reason):
        replay(**kwargs)
