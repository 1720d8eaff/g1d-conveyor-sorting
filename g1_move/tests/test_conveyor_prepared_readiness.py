"""Snapshot must agree with the executor's current hold without issuing motion."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from g1_move.conveyor_hardware_context import HardwareContext
from g1_move.conveyor_hardware_workflow import HardwareWorkflow


BOOT = '56a4be91-2e76-4196-bb40-719183930750'
OTHER_BOOT = '9895e68b-1755-47f6-9690-e17155caee8f'


def setup_context(*, column=True):
    state = dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
        lowstate_age=.001, backend_state='ARMED', control_released=False,
        board_clock_id=BOOT, measured_stopped=True, positions={})
    calls = []
    def read(path, payload=None):
        calls.append((path, payload))
        assert path == '/state/live' and payload is None
        if state.get('disconnect'):
            raise OSError('offline')
        return deepcopy(state)
    prepared = dict(completed=True, full_preaction_completed=True,
                    holding_observation_pose=True, control_released=False)
    workflow = HardwareWorkflow(SimpleNamespace(prepared=prepared))
    workflow._stage = 'prepared'
    context = HardwareContext(SimpleNamespace(request=read), lambda: {}, lambda _: b'',
        workflow=workflow, clock=lambda: 0., lift_reference_m=.15,
        lift_reference_source=dict(kind='column_motion_result_snapshot', boot_id=BOOT),
        column_runner=(lambda *args: pytest.fail('snapshot must never operate column')) if column else None)
    context.lift_reference_source['current_boot_verified'] = True
    return context, state, calls, prepared


@pytest.mark.parametrize('changes', [
    dict(board_clock_id=OTHER_BOOT),
    dict(backend_state='DISARMED', control_released=True),
    dict(backend_state='RECOVERY_REQUIRED'),
])
def test_confirmed_hold_loss_revokes_prepared_authority(changes):
    context, board, calls, _ = setup_context()
    board.update(changes)
    result = context.snapshot()
    assert result['workflow']['stage'] == 'idle'
    assert result['workflow']['can_grasp'] is False
    assert context.workflow.adapter.prepared is None
    assert result['hardware_commands_sent'] == 0
    assert calls == [('/state/live', None)]
    if board['board_clock_id'] == OTHER_BOOT:
        assert result['workflow']['can_prepare'] is False
        assert result['lift_reference_source']['current_boot_verified'] is False


@pytest.mark.parametrize('changes', [dict(feedback_fresh=False), dict(lowstate_age=.3), dict(disconnect=True)])
def test_temporary_feedback_loss_blocks_button_but_does_not_destroy_hold(changes):
    context, board, calls, prepared = setup_context()
    board.update(changes)
    result = context.snapshot()
    assert result['workflow']['can_grasp'] is False
    assert result['workflow']['stage'] == 'prepared'
    assert '等待新鲜机器人反馈' in result['workflow']['message']
    assert context.workflow.adapter.prepared is prepared
    board.update(feedback_fresh=True, lowstate_age=.001, disconnect=False)
    recovered = context.snapshot()
    assert recovered['workflow']['can_grasp'] is True
    assert recovered['workflow']['message'] != result['workflow']['message']
    assert context.workflow.adapter.prepared is prepared
    assert calls == [('/state/live', None)] * 2


@pytest.mark.parametrize('column', [False, True])
def test_unchanged_live_hold_stays_ready(column):
    context, _, calls, prepared = setup_context(column=column)
    result = context.snapshot()
    assert result['workflow']['can_grasp'] is True
    assert result['workflow']['stage'] == 'prepared'
    assert context.workflow.adapter.prepared is prepared
    assert calls == [('/state/live', None)]


def test_lift_reference_failure_disables_both_arm_buttons():
    context, _, _, prepared = setup_context()
    context.lift_reference_source['current_boot_verified'] = False
    result = context.snapshot()
    assert result['workflow']['can_grasp'] is False
    assert result['workflow']['can_prepare'] is False
    assert '立柱参考尚未核验' in result['workflow']['message']
    assert context.workflow.adapter.prepared is prepared


def test_active_height_worker_owns_cleanup_even_when_controller_requires_recovery():
    context, board, _, prepared = setup_context()
    board['backend_state'] = 'RECOVERY_REQUIRED'
    context.height_teaching = SimpleNamespace(is_busy=lambda: True)
    result = context.snapshot()
    assert result['workflow']['can_grasp'] is False
    assert context.workflow.adapter.prepared is prepared
    context.height_teaching.is_busy = lambda: False
    context.snapshot()
    assert context.workflow.adapter.prepared is None


def test_old_board_snapshot_cannot_revoke_a_newly_completed_preaction():
    context, board, _, prepared = setup_context()
    context.workflow._request_id = 'older-preaction'
    original_read = context.board.request
    def read(path, payload=None):
        result = original_read(path, payload)
        # A new explicit preaction completes while this older read is in flight.
        context.workflow._request_id = 'newer-preaction'
        result['backend_state'] = 'DISARMED'
        result['control_released'] = True
        return result
    context.board.request = read
    context.snapshot()
    assert context.workflow.snapshot()['stage'] == 'prepared'
    assert context.workflow.adapter.prepared is prepared


def test_height_worker_finishing_mid_snapshot_does_not_publish_known_invalid_hold():
    context, board, _, prepared = setup_context()
    board['backend_state'] = 'RECOVERY_REQUIRED'
    busy = iter([True, False])
    context.height_teaching = SimpleNamespace(is_busy=lambda: next(busy, False))
    result = context.snapshot()
    assert result['workflow']['can_grasp'] is False
    assert result['workflow']['stage'] == 'prepared'
    assert context.workflow.adapter.prepared is prepared
    assert '控制已中止' in result['workflow']['message']
