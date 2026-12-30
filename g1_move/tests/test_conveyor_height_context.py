from types import SimpleNamespace

import pytest

from g1_move.conveyor_hardware_context import HardwareContext


class Teaching:
    def __init__(self): self.busy = False; self.calls = []
    def is_busy(self): return self.busy
    def snapshot(self):
        return dict(available=True, busy=self.busy, can_adjust=True, can_record=True)
    def start(self, action):
        self.calls.append(action); self.busy = True
        return dict(accepted=True, busy=True)
    def stop(self): self.calls.append('stop')


def make_context():
    calls = []
    state = dict(busy=False, stage='prepared', can_prepare=False, can_grasp=True)
    workflow = SimpleNamespace(snapshot=lambda: dict(state),
        start_preaction=lambda **kw: calls.append('prepare'),
        start_grasp=lambda **kw: calls.append('grasp'),
        stop=lambda: calls.append('stop') or {'stage': 'stopping'})
    context = HardwareContext(None, lambda: {}, lambda _: b'', workflow=workflow)
    context.height_teaching = Teaching()
    return context, state, calls


def test_height_snapshot_is_read_only_and_respects_workflow():
    context, state, _ = make_context()
    assert context.grasp_height_snapshot()['can_adjust']
    assert context.height_teaching.calls == []
    state['busy'] = True
    assert not context.grasp_height_snapshot()['can_record']
    assert context.grasp_height_action({'action': 'down'})['accepted'] is False
    assert context.height_teaching.calls == []


def test_height_actions_only_explicitly_start_and_need_prepared_pose():
    context, state, _ = make_context()
    state['stage'] = 'idle'
    assert context.grasp_height_action({'action': 'record'})['accepted'] is False
    state['stage'] = 'prepared'
    assert context.grasp_height_action({'action': 'down'})['accepted']
    assert context.height_teaching.calls == ['down']
    assert not context.grasp_height_action({'action': 'record'})['accepted']


@pytest.mark.parametrize('payload', [{}, {'action': 'move'}, {'action': 'up', 'distance': 1}, None])
def test_height_action_schema(payload):
    context, _, _ = make_context()
    with pytest.raises(ValueError): context.grasp_height_action(payload)


def test_jog_and_grasp_cannot_own_arm_at_same_time_and_stop_cancels_both():
    context, _, calls = make_context()
    context.height_teaching.busy = True
    assert not context.start_preaction()['accepted']
    assert not context.start_grasp()['accepted']
    assert not context.set_motion_settings({'mode': 'manual', 'manual_speed_cm_s': 0})['accepted']
    assert calls == []
    context.stop()
    assert context.height_teaching.calls == ['stop']
    assert calls == ['stop']


def test_no_height_controller_is_unavailable_without_breaking_old_context():
    context = HardwareContext(None, lambda: {}, lambda _: b'')
    assert not context.grasp_height_snapshot()['available']
    with pytest.raises(RuntimeError): context.grasp_height_action({'action': 'up'})


def test_finished_failed_jog_exposes_preaction_recovery_without_sending_motion():
    context, state, calls = make_context()
    def invalidate(reason):
        calls.append('invalidate')
        state.update(stage='idle', can_prepare=True, can_grasp=False, message=reason)
        return {'accepted': True}
    context.workflow.invalidate_prepared = invalidate
    context.board = SimpleNamespace(request=lambda path: dict(mode='hardware', hardware_enabled=True,
        feedback_fresh=True, lowstate_age=.001, backend_state='RECOVERY_REQUIRED', control_released=False))
    # A live worker still owns its cleanup. Polling only changes metadata once idle.
    context.height_teaching.busy = True
    context.snapshot()
    assert calls == []
    context.height_teaching.busy = False
    result = context.snapshot()
    assert calls == ['invalidate']
    assert result['workflow']['can_prepare'] and not result['workflow']['can_grasp']
