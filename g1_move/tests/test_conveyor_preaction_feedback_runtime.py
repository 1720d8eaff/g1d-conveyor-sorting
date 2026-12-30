"""Exercise the real predictive runner's recovery branch with fake I/O only.

The handler is extracted from source so these tests cannot start SSH, a board
writer, or a hand command, even if the runner's setup changes later.
"""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from g1_move.conveyor_planning_recovery import PlanningRejection


RUNNER = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'


def _recovery_handler():
    tree = ast.parse(RUNNER.read_text(encoding='utf-8'), filename=str(RUNNER))
    handlers = [node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler)
                and isinstance(node.type, ast.Name) and node.type.id == 'PlanningRejection']
    assert len(handlers) == 1, 'The predictive runner needs one explicit PlanningRejection handler'
    template = ast.parse('''\
def isolated(exc, arm, watch_motion_started, hand_close_sent, motion_started,
             board, model, hand, state_reader, record, frozen, mode,
             command_origin, recovery_path, height_hold_path):
    pass
''').body[0]
    template.body = copy.deepcopy(handlers[0].body)
    module = ast.fix_missing_locations(ast.Module(body=[template], type_ignores=[]))
    return compile(module, str(RUNNER), 'exec')


class RecoveryCase:
    def __init__(self, *, hand_status='ready', stop=False, hand_closed=False):
        self.events = []
        self.hand_status = hand_status
        self.stop = stop
        self.hand_closed = hand_closed
        self.reason = '启动前速度复核未通过：同一方块的新帧仍显示速度漂移，未启动机械臂'
        self.rejection = PlanningRejection(self.reason, 'waiting')

    def run(self):
        events = self.events
        parent = self

        class Arm:
            active = False
            session_id = 'finished-observation-writer'
            positions = {}
            def __init__(self, _board=None, *, speed_profile=None):
                if _board is not None:
                    events.append(('new_writer_constructed', speed_profile))
            def start(self):
                events.append(('new_writer_started',))
                self.active = True
                return dict(status='started')
            def update(self, _result):
                events.append(('new_writer_updated',))

        def read_state(phase, *, active):
            events.append(('read_state', phase, active))
            if parent.stop:
                raise RuntimeError('STOP remains authoritative')
            return dict(backend_state='ARMED', board_clock_id='same-boot')

        def read_hand():
            events.append(('read_hand',))
            ready = parent.hand_status == 'ready'
            hard_error = parent.hand_status == 'hard_error'
            return dict(ready=ready, transport_ready=not hard_error,
                        error='hand_bridge_eof' if hard_error else None,
                        angle=dict(age_s=.06 if ready else .75),
                        force=dict(age_s=.08 if ready else .80),
                        feedback_errors=[] if ready else ['angle:stale', 'force:stale'])

        def wait_hand(read, check, **_kwargs):
            events.append(('wait_started',))
            check()
            state = read()
            ready = parent.hand_status == 'ready'
            return dict(status='ready' if ready else parent.hand_status, ready=ready,
                        waited_s=.10 if ready else .75,
                        angle_age_s=state['angle']['age_s'],
                        force_age_s=state['force']['age_s'],
                        feedback_errors=state['feedback_errors'],
                        transport_ready=state['transport_ready'], error=state['error'])

        def log_event(name, **fields):
            events.append(('event', name, fields))

        def recover(rejection, **_kwargs):
            events.append(('recover', str(rejection)))
            return dict(status='planning_failure_recovered',
                        recovery=dict(motion_started=False))

        namespace = dict(ContinuousArmSession=Arm,
            wait_for_preaction_hand_feedback=wait_hand,
            recover_planning_failure=recover,
            event=log_event,
            progress=lambda *a, **kw: events.append(('progress',)),
            read_state=read_state,
            check_live=lambda *a, **kw: events.append(('check_live',)),
            persist_recovery_hold=lambda path, row, **kw: row,
            wait_without_motion=lambda exc: events.append(('wait_without_motion', str(exc))),
        )
        exec(_recovery_handler(), namespace)
        reader = SimpleNamespace(read=lambda phase, motion_active:
            (events.append(('state_reader', phase, motion_active)),
             dict(backend_state='ARMED'))[1])
        return namespace['isolated'](self.rejection, Arm(), True,
            self.hand_closed, True, object(), SimpleNamespace(speed_profile='grasp_3_5x'),
            SimpleNamespace(read_latest=read_hand), reader, {}, {}, 'coordinated',
            {}, Path('/nonexistent/recovery.json'), Path('/nonexistent/height.json'))


def _event(case, name):
    rows = [row for row in case.events if row[:2] == ('event', name)]
    assert len(rows) == 1
    return rows[0][2]


@pytest.mark.parametrize('hand_status', ['timeout', 'hard_error'])
def test_unavailable_hand_never_starts_recovery_writer_and_preserves_primary_reason(hand_status):
    case = RecoveryCase(hand_status=hand_status)
    with pytest.raises(RuntimeError) as error:
        case.run()
    assert case.reason in str(error.value)
    assert '返回预动作前手部反馈未恢复' in str(error.value)
    assert not any(row[0].startswith('new_writer_') for row in case.events)
    wait_event = _event(case, 'preaction_recovery_hand_feedback')
    assert wait_event['status'] == hand_status
    assert wait_event['feedback_errors'] == ['angle:stale', 'force:stale']
    assert wait_event['angle_age_s'] == .75 and wait_event['force_age_s'] == .80
    failed = _event(case, 'planning_recovery_failed')
    assert case.reason in str(failed)


def test_fresh_hand_starts_new_writer_only_after_hold_check_and_hand_read():
    case = RecoveryCase()
    assert case.run()['status'] == 'planning_failure_recovered'
    names = [row[0] for row in case.events]
    assert names.index('read_state') < names.index('read_hand') < names.index('new_writer_constructed')
    assert names.index('new_writer_constructed') < names.index('new_writer_started')
    assert ('recover', case.reason) in case.events
    assert _event(case, 'preaction_recovery_hand_feedback')['status'] == 'ready'


def test_stop_during_hand_wait_propagates_without_starting_writer():
    case = RecoveryCase(stop=True)
    with pytest.raises(RuntimeError, match='STOP remains authoritative'):
        case.run()
    assert not any(row[0].startswith('new_writer_') for row in case.events)
    assert ('read_hand',) not in case.events


def test_hand_already_closed_does_not_enter_preaction_wait_or_recovery():
    case = RecoveryCase(hand_closed=True)
    with pytest.raises(RuntimeError, match='闭手后规划失败'):
        case.run()
    assert not any(row[0] in ('wait_started', 'new_writer_constructed', 'recover')
                   for row in case.events)
