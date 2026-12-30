"""Offline-only tests for the acknowledged RELEASE dwell and empty-hand return."""
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from g1_move.conveyor_dynamic_model import STREAM_JOINTS
from g1_move.conveyor_sorting_return import hold_then_return_after_release


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))


class ReturnHarness:
    def __init__(self, *, fault=None, return_failure=False):
        self.now = 0.
        self.fault = fault
        self.return_failure = return_failure
        self.calls = []
        self.events = []
        self.progress = []
        self.held = {name: index*.01 for index, name in enumerate(STREAM_JOINTS)}
        self.record = dict(nominal_joint_positions=dict(self.held),
                           final_joint_positions=dict(self.held),
                           completed=True, full_preaction_completed=True,
                           control_cycle_stop_id='original-stop')
        self.sorting = dict(status='release_command_acknowledged',
                            release_controller_ack=True, release_seq=7,
                            release_arm_hold=dict(stream_session_id='released-stream',
                                                  held_joint_positions=dict(self.held)))
        harness = self

        class Reader:
            def read(self, phase, *, motion_active):
                assert motion_active
                harness.calls.append(('read', harness.now, phase))
                stream = dict(session_id='released-stream', active=False,
                              finished=True, completed=True,
                              joint_names=STREAM_JOINTS,
                              positions=[harness.held[name] for name in STREAM_JOINTS])
                live = dict(board_clock_id='original-boot', backend_state='ARMED',
                            feedback_fresh=True, control_released=False,
                            stop_status=dict(request_id='original-stop'),
                            stream=stream, positions=dict(harness.held),
                            active_goal_id=None)
                if harness.now >= .5:
                    if harness.fault == 'stop':
                        live['backend_state'] = 'DISARMED'
                    elif harness.fault == 'boot':
                        live['board_clock_id'] = 'new-boot'
                    elif harness.fault == 'replaced_stream':
                        stream['session_id'] = 'other-stream'
                    elif harness.fault == 'hold_drift':
                        stream['positions'][0] += .004
                return live

        class Hand:
            def read_latest(self):
                harness.calls.append(('hand_read', harness.now))
                if harness.now >= .5 and harness.fault == 'hand_lost':
                    return dict(ready=False)
                ack = 'unknown' if harness.now >= .5 and harness.fault == 'release_unknown' else 'controller_ack'
                return dict(ready=True, command_acks={7: dict(status=ack)})

            def close(self):
                raise AssertionError('The open-hand return must never close again')

            def stop(self):
                raise AssertionError('Normal return must not send a second RELEASE')

        class Model:
            speed_profile = 'offline'

            def set_hand_closure(self, closure):
                assert closure == 0.
                harness.calls.append(('empty_hand_model', harness.now, closure))

        class Session:
            session_id = 'return-stream'
            active = False

            def __init__(self, board, *, speed_profile):
                assert board is harness.board and speed_profile == 'offline'
                harness.calls.append(('session_construct', harness.now))

            def start(self):
                self.active = True
                harness.calls.append(('session_start', harness.now))
                return dict(harness.held)

            def update(self, positions):
                harness.calls.append(('arm_update', harness.now, dict(positions)))

        self.reader = Reader()
        self.hand = Hand()
        self.model = Model()
        self.board = object()
        self.session_type = Session

    def clock(self):
        return self.now

    def sleep(self, seconds):
        assert 0. < seconds <= .05
        self.now += seconds

    def check_live(self, live, *_args, **_kwargs):
        assert _kwargs['ignore_sorting_right_roll_held'] is True
        if live['backend_state'] != 'ARMED':
            raise RuntimeError('STOP during release hold')
        return live, live['positions'], None

    def return_to_preaction(self, **kwargs):
        self.calls.append(('return_to_preaction', self.now))
        assert kwargs['record'] is self.record
        assert kwargs['model'] is self.model
        assert kwargs['arm'].active
        assert kwargs['timeout_s'] == 30.
        assert kwargs['sorting_arrival'] is True
        assert ('empty_hand_model', self.now, 0.) in self.calls
        if self.return_failure:
            raise RuntimeError('checked return path failed')
        return dict(returned_to_preaction=True, motion_started=True,
                    preaction_anchor=dict(self.record['nominal_joint_positions']),
                    stream_session_id='return-stream')

    def run(self):
        with (patch('run_conveyor_dynamic_grasp.check_live_with_right_recheck',
                    side_effect=self.check_live),
              patch('g1_move.conveyor_sorting_return.ContinuousArmSession', self.session_type),
              patch('g1_move.conveyor_sorting_return.return_to_preaction',
                    side_effect=self.return_to_preaction)):
            return hold_then_return_after_release(
                sorting=self.sorting, config={'conveyor_sorting_release_hold_s': 2.},
                board=self.board, state_reader=self.reader, record=self.record,
                frozen={}, first_live=dict(board_clock_id='original-boot'),
                model=self.model, hand=self.hand,
                event=lambda kind, **fields: self.events.append((kind, fields)),
                progress=lambda stage, message, **fields:
                    self.progress.append((stage, message, fields)),
                clock=self.clock, sleep=self.sleep)


def test_release_holds_two_seconds_without_motion_then_returns_open_to_original_preaction():
    h = ReturnHarness()
    result = h.run()
    assert result['returned_to_preaction'] is True
    assert result['preaction_anchor'] == h.record['nominal_joint_positions']
    assert h.now >= 2.
    commands = [call for call in h.calls if call[0] in
                ('empty_hand_model', 'session_construct', 'session_start', 'arm_update',
                 'return_to_preaction')]
    assert [call[0] for call in commands] == [
        'empty_hand_model', 'session_construct', 'session_start', 'arm_update',
        'return_to_preaction']
    assert all(call[1] >= 2. for call in commands)
    assert next(call for call in commands if call[0] == 'arm_update')[2] == h.held
    assert [kind for kind, _ in h.events] == [
        'sorting_release_hold_started', 'sorting_return_started', 'sorting_return_completed']
    assert [stage for stage, *_ in h.progress] == [
        'sorting_release_hold', 'sorting_return_completed']
    assert len([call for call in h.calls if call[0] == 'hand_read']) > 2


@pytest.mark.parametrize('fault,match', [
    ('stop', 'STOP'),
    ('boot', '启动会话改变'),
    ('hand_lost', '手部反馈'),
    ('release_unknown', '张手确认'),
    ('replaced_stream', '保持控制已改变'),
    ('hold_drift', '名义保持点发生变化'),
])
def test_fault_during_release_hold_never_starts_return(fault, match):
    h = ReturnHarness(fault=fault)
    with pytest.raises(RuntimeError, match=match):
        h.run()
    assert not any(call[0] in ('empty_hand_model', 'session_construct',
                              'session_start', 'arm_update', 'return_to_preaction')
                   for call in h.calls)


@pytest.mark.parametrize('change', [
    {'release_controller_ack': False},
    {'status': 'blocked_holding'},
    {'release_arm_hold': {}},
])
def test_unconfirmed_release_cannot_begin_hold_or_return(change):
    h = ReturnHarness()
    h.sorting.update(change)
    with pytest.raises(ValueError, match='只有正常到位张手'):
        h.run()
    assert h.calls == []


def test_checked_return_failure_propagates_without_false_completion():
    h = ReturnHarness(return_failure=True)
    with pytest.raises(RuntimeError, match='checked return path failed'):
        h.run()
    assert [kind for kind, _ in h.events] == [
        'sorting_release_hold_started', 'sorting_return_started']
    assert not any(stage == 'sorting_return_completed' for stage, *_ in h.progress)
