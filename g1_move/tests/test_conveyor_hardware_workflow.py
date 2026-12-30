"""Background orchestration with fake adapters; no robot/ROS imports."""
import importlib.util
import json
import threading
import time

import pytest


def workflow(adapter, **kwargs):
    assert importlib.util.find_spec('g1_move.conveyor_hardware_workflow') is not None
    from g1_move.conveyor_hardware_workflow import HardwareWorkflow
    return HardwareWorkflow(adapter, **kwargs)


def until(predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.002)
    assert predicate(), 'background operation did not reach the expected state'


class Adapter:
    def __init__(self):
        self.calls = []
        self.prepare_entered = threading.Event()
        self.finish_prepare = threading.Event()
        self.grasp_entered = threading.Event()
        self.finish_grasp = threading.Event()
        self.stop_entered = threading.Event()
        self.finish_stop = threading.Event()
        self.finish_stop.set()
        self.prepare_error = self.grasp_error = self.stop_error = None
        self.progress = self.cancel = None
        self.preaction_modes = []

    def prepare(self, cancel_event, progress_callback, *, preaction_mode='with_waist'):
        self.calls.append('prepare')
        self.preaction_modes.append(preaction_mode)
        self.cancel, self.progress = cancel_event, progress_callback
        self.prepare_entered.set()
        assert self.finish_prepare.wait(2)
        if self.prepare_error:
            raise RuntimeError(self.prepare_error)
        return {'holding': True}

    def grasp(self, cancel_event, progress_callback, *, grasp_control_mode=None, target_motion=None):
        self.grasp_control_mode = grasp_control_mode
        self.target_motion = target_motion
        self.calls.append('grasp')
        self.cancel, self.progress = cancel_event, progress_callback
        self.grasp_entered.set()
        assert self.finish_grasp.wait(2)
        if self.grasp_error:
            raise RuntimeError(self.grasp_error)
        return {'command_completed': True}

    def stop(self):
        self.calls.append('stop')
        self.stop_entered.set()
        assert self.finish_stop.wait(2)
        if self.stop_error:
            raise RuntimeError(self.stop_error)
        return {'accepted': True, 'release_pending': True}


class Clock:
    def __init__(self):
        self.now = 10.
        self.waits = []

    def __call__(self):
        return self.now

    def wait(self, cancel_event, seconds):
        self.waits.append(seconds)
        self.now += seconds
        return cancel_event.is_set()


class AutomaticAdapter(Adapter):
    execution_mode = 'predictive_topdown'

    def __init__(self):
        super().__init__()
        self.preparation_overrides = {}
        self.grasp_result = {'command_completed': True}

    def prepare(self, cancel_event, progress_callback, *, preaction_mode='with_waist', auto_observe=False):
        self.auto_observe = auto_observe
        super().prepare(cancel_event, progress_callback, preaction_mode=preaction_mode)
        self.prepared = dict(completed=True, full_preaction_completed=True,
                             holding_observation_pose=True, control_released=False,
                             controller_state='ARMED', run_dir='/tmp/prepared',
                             preaction_mode=preaction_mode, control_cycle_stop_id='original-stop',
                             nominal_joint_positions={'torso_Joint': .2})
        self.prepared.update(self.preparation_overrides)
        return self.prepared

    def grasp(self, cancel_event, progress_callback, *, grasp_control_mode=None,
              target_motion=None, sort_after_lift=False):
        self.sort_after_lift = sort_after_lift
        super().grasp(cancel_event, progress_callback, grasp_control_mode=grasp_control_mode,
                      target_motion=target_motion)
        return self.grasp_result


def automatic_settings(*, sort_after_lift=False):
    return dict(grasp_control_mode='coordinated', sort_after_lift=sort_after_lift,
                target_motion=dict(mode='manual', manual_speed_cm_s=1.5, manual_direction='robot_right'))


def prepare(w, adapter):
    adapter.finish_prepare.set()
    w.start_preaction()
    until(lambda: w.snapshot()['stage'] == 'prepared')


def test_initial_state_and_grasp_requires_completed_prepare():
    a = Adapter()
    w = workflow(a)
    initial = w.snapshot()
    assert initial['can_prepare'] is True
    assert initial['can_grasp'] is False
    assert w.start_grasp()['accepted'] is False
    assert a.calls == []


def test_background_prepare_and_busy_clicks_submit_only_once():
    a = Adapter()
    w = workflow(a)
    first = w.start_preaction()
    assert a.prepare_entered.wait(1)
    assert first['accepted'] is True
    for _ in range(10):
        duplicate = w.start_preaction()
        assert duplicate['request_id'] == first['request_id']
        assert w.start_grasp()['accepted'] is False
    assert a.calls == ['prepare']
    a.finish_prepare.set()
    until(lambda: w.snapshot()['stage'] == 'prepared')
    assert w.snapshot()['can_grasp'] is True
    assert w.snapshot()['busy'] is False
    assert a.calls == ['prepare']


def test_grasp_waits_full_two_seconds_and_does_not_claim_physical_success():
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    first = w.start_grasp()
    assert first['accepted'] is True
    assert a.grasp_entered.wait(1)
    assert clock.now >= 12.
    assert sum(clock.waits) == pytest.approx(2.)
    assert w.start_grasp()['request_id'] == first['request_id']
    a.progress(stage='inferring', telemetry={'object_color': 'green'})
    a.progress(stage='planning_grasp', telemetry={'planning_retry_count': 1})
    assert w.snapshot()['telemetry'] == {'planning_retry_count': 1, 'object_color': 'green'}
    a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'completed'
    assert state['physical_grasp_verified'] is False
    assert state['result'] == {'command_completed': True}
    assert a.calls == ['prepare', 'grasp']


def test_auto_grasp_waits_one_second_after_confirmed_preaction_and_freezes_settings():
    a, clock = AutomaticAdapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    settings = automatic_settings(sort_after_lift=True)
    expected_settings = dict(settings['target_motion'])
    assert w.snapshot()['auto_grasp_available'] is True
    assert w.snapshot()['auto_grasp_after_preaction'] is False

    first = w.start_preaction(preaction_mode='without_waist', auto_grasp=settings)
    assert first['accepted'] is True
    assert a.prepare_entered.wait(1)
    same = w.start_preaction(preaction_mode='without_waist', auto_grasp=settings)
    assert same['idempotent'] is True and same['request_id'] == first['request_id']
    cancel = a.cancel
    settings['target_motion']['manual_speed_cm_s'] = 19.
    settings['grasp_control_mode'] = 'fixed'
    settings['sort_after_lift'] = False
    a.progress(stage='prepared', message='Progress is not completion evidence')
    clock.now += 12.5
    assert a.calls == ['prepare']
    assert clock.waits == []
    assert not w.snapshot()['can_grasp']
    assert w.snapshot()['auto_grasp_after_preaction'] is True
    assert not w.start_grasp()['accepted']

    a.finish_prepare.set()
    assert a.grasp_entered.wait(1)
    assert sum(clock.waits) == pytest.approx(1.)
    assert clock.now == pytest.approx(23.5)
    assert a.auto_observe is True
    assert a.preaction_modes == ['without_waist']
    assert a.cancel is cancel
    assert a.grasp_control_mode == 'coordinated'
    assert a.target_motion == expected_settings
    assert a.sort_after_lift is True
    assert w.snapshot()['request_id'] == first['request_id']
    assert not w.snapshot()['can_grasp']
    same = w.start_grasp(grasp_control_mode='coordinated', target_motion=expected_settings,
                         sort_after_lift=True)
    assert same['idempotent'] is True and same['request_id'] == first['request_id']
    a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'completed'
    assert a.calls == ['prepare', 'grasp']


@pytest.mark.parametrize('change', [
    {'completed': False}, {'full_preaction_completed': False},
    {'holding_observation_pose': False}, {'control_released': True},
    {'controller_state': 'DISARMED'}, {'run_dir': ''},
    {'preaction_mode': 'without_waist'},
])
def test_auto_grasp_rejects_unverified_preaction_result(change):
    a, clock = AutomaticAdapter(), Clock()
    a.preparation_overrides = change
    a.finish_prepare.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    assert w.start_preaction(auto_grasp=automatic_settings())['accepted']
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'error'
    assert a.calls == ['prepare', 'stop']
    assert clock.waits == []


@pytest.mark.parametrize('pause_at', ['preaction', 'countdown'])
def test_stop_cancels_auto_grasp_before_adapter_motion(pause_at):
    a = AutomaticAdapter()
    waiting = threading.Event()

    def wait(cancel, seconds):
        waiting.set()
        return cancel.wait(1)

    w = workflow(a, wait=wait)
    assert w.start_preaction(auto_grasp=automatic_settings())['accepted']
    assert a.prepare_entered.wait(1)
    if pause_at == 'countdown':
        a.finish_prepare.set()
        assert waiting.wait(1)
        assert 0 < w.snapshot()['countdown_remaining_s'] <= 1.
        assert not w.snapshot()['can_grasp']
    w.stop()
    a.finish_prepare.set()
    until(lambda: not w.snapshot()['busy'])
    assert a.calls == ['prepare', 'stop']
    assert w.snapshot()['stage'] == 'stopped'
    assert w.snapshot()['can_grasp'] is False


def test_auto_grasp_is_unavailable_in_other_execution_modes():
    a = AutomaticAdapter()
    a.execution_mode = 'legacy_planned'
    w = workflow(a)
    assert w.snapshot()['auto_grasp_available'] is False
    with pytest.raises(ValueError):
        w.start_preaction(auto_grasp=automatic_settings())
    assert a.calls == []


def test_auto_grasp_records_prepare_and_grasp_in_one_episode(tmp_path):
    from g1_move.trajectory_recorder import TrajectoryRecorder

    a, clock = AutomaticAdapter(), Clock()
    recorder = TrajectoryRecorder(tmp_path, lambda: {}, lambda: w.snapshot())
    w = workflow(a, clock=clock, wait=clock.wait, recorder=recorder)
    try:
        first = w.start_preaction(auto_grasp=automatic_settings())
        assert first['accepted'] and a.prepare_entered.wait(1)
        episode_id = recorder.status()['active']['id']
        a.finish_prepare.set()
        assert a.grasp_entered.wait(1)
        assert recorder.status()['active']['id'] == episode_id
        a.finish_grasp.set()
        until(lambda: not w.snapshot()['busy'])
        until(lambda: any(row['status'] == 'pending_save' for row in recorder.status()['recent']))

        episode, = recorder.status()['recent']
        expected_operations = [dict(operation=name, request_id=first['request_id'])
                               for name in ('prepare', 'grasp')]
        assert episode['id'] == episode_id
        assert episode['operations'] == expected_operations
        assert episode['end_reason'] == 'grasp:completed'
        assert recorder.save(episode_id)['accepted']
        rows = [json.loads(line) for line in recorder.artifact(episode_id, 'samples.jsonl').splitlines()]
        assert [(row['event'], row['operation']) for row in rows if row['type'] == 'event'] == [
            ('operation_started', 'prepare'), ('operation_finished', 'prepare'),
            ('operation_started', 'grasp'), ('operation_finished', 'grasp'),
        ]
    finally:
        recorder.close()


def test_manual_speed_is_copied_and_locked_for_this_grasp():
    a, clock=Adapter(),Clock()
    w=workflow(a,clock=clock,wait=clock.wait)
    prepare(w,a)
    settings={'mode':'manual','manual_speed_cm_s':6.}
    assert w.start_grasp(target_motion=settings)['accepted']
    settings['manual_speed_cm_s']=19.
    assert a.grasp_entered.wait(1)
    assert a.target_motion=={'mode':'manual','manual_speed_cm_s':6.}
    assert w.snapshot()['target_motion']==a.target_motion
    assert not w.start_grasp(target_motion=settings)['accepted']
    a.finish_grasp.set()
    until(lambda:not w.snapshot()['busy'])


def test_sorting_is_explicit_bound_once_and_not_reported_as_physical_success():
    class SortingAdapter(Adapter):
        def grasp(self, cancel_event, progress_callback, *, grasp_control_mode=None,
                  target_motion=None, sort_after_lift=False):
            self.sort_after_lift = sort_after_lift
            super().grasp(cancel_event, progress_callback,
                          grasp_control_mode=grasp_control_mode, target_motion=target_motion)
            return dict(completed=True, physical_grasp_verified=False,
                        sorting=dict(release_controller_ack=True, object_landed_verified=False))
    a, clock = SortingAdapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    started = w.start_grasp(sort_after_lift=True)
    assert started['accepted'] is True
    assert a.grasp_entered.wait(1)
    assert a.sort_after_lift is True
    assert not w.start_grasp(sort_after_lift=False)['accepted']
    assert w.start_grasp(sort_after_lift=True)['request_id'] == started['request_id']
    a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'completed'
    assert state['physical_grasp_verified'] is False
    assert '落区尚未判定' in state['message']


def test_stop_during_countdown_never_calls_grasp():
    a = Adapter()
    waiting = threading.Event()

    def wait(cancel, seconds):
        waiting.set()
        return cancel.wait(1)

    w = workflow(a, wait=wait)
    prepare(w, a)
    w.start_grasp()
    assert waiting.wait(1)
    assert 0 < w.snapshot()['countdown_remaining_s'] <= 2
    w.stop()
    until(lambda: not w.snapshot()['busy'])
    assert a.calls == ['prepare', 'stop']
    assert w.snapshot()['stage'] == 'stopped'
    assert w.start_grasp()['accepted'] is False


def test_stop_is_immediate_and_independent_of_blocked_prepare_and_stop_adapter():
    a = Adapter()
    a.finish_stop.clear()
    w = workflow(a)
    w.start_preaction()
    assert a.prepare_entered.wait(1)
    began = time.monotonic()
    w.stop()
    assert time.monotonic() - began < .2
    assert a.cancel.is_set()
    assert a.stop_entered.wait(1)
    for _ in range(5):
        w.stop()
    assert a.calls == ['prepare', 'stop']
    assert w.start_preaction()['accepted'] is False
    a.progress(stage='prepared', message='late result must not resurrect readiness')
    a.finish_prepare.set()
    a.finish_stop.set()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'stopped'
    assert w.snapshot()['can_grasp'] is False


def test_waiting_progress_is_nonterminal_and_never_retries_adapter():
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    w.start_grasp()
    assert a.grasp_entered.wait(1)
    a.progress(stage='waiting', message='目标尚未出现，推理 pending')
    state = w.snapshot()
    assert state['stage'] == 'waiting' and state['busy'] is True
    assert state['error'] is None and state['can_grasp'] is False
    assert 'pending' in state['message']
    assert w.start_grasp()['idempotent'] is True
    w.stop()
    a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    assert a.calls.count('grasp') == 1


@pytest.mark.parametrize('phase', ['prepare', 'grasp'])
def test_mechanical_errors_survive_stop_and_block_grasp(phase):
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    setattr(a, phase + '_error', 'joint speed hardware limit')
    if phase == 'grasp':
        prepare(w, a)
        a.finish_grasp.set()
        w.start_grasp()
    else:
        a.finish_prepare.set()
        w.start_preaction()
    until(lambda: w.snapshot()['error'] is not None)
    assert w.start_grasp()['accepted'] is False
    w.stop()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['error'] == 'joint speed hardware limit'


def test_stop_failure_is_retained_without_retry_or_release_claim():
    a = Adapter()
    a.stop_error = 'DISARM not confirmed'
    w = workflow(a)
    w.stop()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stop_error'] == 'DISARM not confirmed'
    for _ in range(3):
        w.stop()
    assert a.calls == ['stop']
    assert w.snapshot().get('control_released') is not True


@pytest.mark.parametrize('result', [dict(accepted=False, message='owner unavailable'),
    dict(success=False, error='release failed')])
def test_negative_stop_response_is_not_silently_treated_as_stopped(result):
    a = Adapter()
    a.stop = lambda: result
    w = workflow(a)
    w.stop()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stop_error']
    assert w.snapshot()['can_prepare'] is False


def test_negative_stage_result_preserves_error_and_stops_once():
    a = Adapter()
    a.prepare = lambda cancel, progress, **kw: {'success': False, 'error': 'encoder fault'}
    w = workflow(a)
    w.start_preaction()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['error'] == 'encoder fault'
    assert w.snapshot()['can_grasp'] is False
    assert a.calls == ['stop']


def test_progress_callback_cannot_finish_prepare_or_mutate_saved_result():
    a = Adapter()
    w = workflow(a)
    w.start_preaction()
    assert a.prepare_entered.wait(1)
    a.progress({'stage': 'prepared', 'message': 'still working'})
    assert w.snapshot()['stage'] == 'preparing'
    assert w.snapshot()['can_grasp'] is False
    a.finish_prepare.set()
    until(lambda: not w.snapshot()['busy'])
    saved = w.snapshot()
    saved['result']['holding'] = False
    a.progress(stage='waiting', message='stale callback')
    assert w.snapshot()['stage'] == 'prepared'
    assert w.snapshot()['result']['holding'] is True


@pytest.mark.parametrize('mode', ['with_waist', 'without_waist'])
def test_preaction_version_is_bound_to_operation_and_kept_for_second_step(mode):
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    response = w.start_preaction(mode)
    assert a.prepare_entered.wait(1)
    assert response['preaction_mode'] == mode
    assert w.start_preaction(mode)['idempotent'] is True
    other = 'without_waist' if mode == 'with_waist' else 'with_waist'
    assert w.start_preaction(other)['accepted'] is False
    assert a.preaction_modes == [mode]
    a.finish_prepare.set()
    until(lambda: w.snapshot()['stage'] == 'prepared')
    assert w.snapshot()['preaction_mode'] == mode
    assert w.start_preaction(other)['accepted'] is False
    a.finish_grasp.set()
    assert w.start_grasp()['accepted'] is True
    until(lambda: w.snapshot()['stage'] == 'completed')
    assert w.snapshot()['preaction_mode'] == mode
    assert a.calls == ['prepare', 'grasp']


@pytest.mark.parametrize('mode', [None, True, 0, {}, [], 'no_waist'])
def test_invalid_preaction_mode_has_no_side_effect(mode):
    a = Adapter(); w = workflow(a)
    with pytest.raises(ValueError):
        w.start_preaction(mode)
    assert a.calls == []
    assert w.snapshot()['stage'] == 'idle'


@pytest.mark.parametrize('preaction_mode', ['with_waist', 'without_waist'])
@pytest.mark.parametrize('control_mode', ['coordinated', 'fixed'])
def test_second_step_mode_is_independent_and_latched_for_one_trial(preaction_mode, control_mode):
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    a.finish_prepare.set()
    w.start_preaction(preaction_mode)
    until(lambda: w.snapshot()['stage'] == 'prepared')
    assert w.start_grasp(control_mode)['accepted']
    assert a.grasp_entered.wait(1)
    other = 'fixed' if control_mode == 'coordinated' else 'coordinated'
    assert w.start_grasp(other)['accepted'] is False
    assert w.start_grasp(control_mode)['idempotent'] is True
    assert a.grasp_control_mode == control_mode
    assert w.snapshot()['preaction_mode'] == preaction_mode
    assert w.snapshot()['grasp_control_mode'] == control_mode
    a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    assert a.calls == ['prepare', 'grasp']


def test_recovered_planning_failure_enables_explicit_retry_without_release():
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    result = dict(status='planning_failure_recovered', completed=False, control_released=False,
                  physical_grasp_verified=False, planning_failure_reason='no checked path',
                  recovery=dict(returned_to_preaction=True, measured_arrival=True, nominal_arrival=True))
    a.grasp = lambda *args, **kwargs: result
    w.start_grasp()
    until(lambda: not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'prepared' and state['can_grasp'] is True
    assert state['result'] == result and 'no checked path' in state['message']
    assert a.calls == ['prepare']


def taught_height_wait_result():
    return dict(status='planning_waiting_taught_height', completed=False,
        control_released=False, physical_grasp_verified=False, motion_goals_submitted=0,
        holding_taught_height=True, planning_failure_reason='no XY path',
        recovery=dict(returned_to_preaction=False, measured_arrival=False,
                      nominal_arrival=True, motion_started=False, held_origin_verified=True))


def test_taught_height_planning_wait_enables_retry_without_claiming_return_or_stop():
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    result = taught_height_wait_result()
    a.grasp = lambda *args, **kwargs: result
    w.start_grasp()
    until(lambda: not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'prepared' and state['can_grasp']
    assert state['result'] == result and '保持手调高度' in state['message']
    assert '已返回' not in state['message'] and a.calls == ['prepare']


@pytest.mark.parametrize('scope,key,value', [
    ('result', 'completed', True), ('result', 'control_released', True),
    ('result', 'physical_grasp_verified', True), ('result', 'holding_taught_height', False),
    ('result', 'motion_goals_submitted', 1), ('result', 'motion_goals_submitted', False),
    ('recovery', 'returned_to_preaction', True), ('recovery', 'measured_arrival', True),
    ('recovery', 'motion_started', True), ('recovery', 'nominal_arrival', False),
    ('recovery', 'held_origin_verified', False),
])
def test_invalid_taught_height_wait_contract_is_rejected(scope, key, value):
    from g1_move.conveyor_hardware_workflow import validate_taught_height_waiting
    result = taught_height_wait_result()
    (result if scope == 'result' else result['recovery'])[key] = value
    with pytest.raises(RuntimeError):
        validate_taught_height_waiting(result)


def test_column_invalidation_rejects_busy_and_removes_previous_grasp_readiness():
    a = Adapter(); w = workflow(a)
    w.start_preaction(); assert a.prepare_entered.wait(1)
    assert hasattr(w, 'invalidate_prepared'), 'workflow invalidation gate missing'
    assert w.invalidate_prepared('column changed')['accepted'] is False
    a.finish_prepare.set(); until(lambda: not w.snapshot()['busy'])
    a.prepared = {'run_dir': 'previous'}
    assert w.invalidate_prepared('column changed')['accepted'] is True
    assert a.prepared is None and w.snapshot()['can_grasp'] is False


def test_stop_during_return_cannot_restore_prepared_or_retry():
    a, clock = Adapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    def grasp(cancel, progress, **kwargs):
        progress(stage='returning', message='checking saved anchor')
        a.grasp_entered.set()
        assert a.finish_grasp.wait(2)
        return dict(status='planning_failure_recovered', completed=False, control_released=False,
            physical_grasp_verified=False,
            recovery=dict(returned_to_preaction=True, measured_arrival=True, nominal_arrival=True))
    a.grasp = grasp
    w.start_grasp(); assert a.grasp_entered.wait(1)
    assert w.snapshot()['stage'] == 'returning' and not w.snapshot()['can_grasp']
    w.stop(); a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'stopped' and not w.snapshot()['can_grasp']
    assert a.calls == ['prepare', 'stop']


def static_hold_result():
    return dict(status='static_alignment_held', completed=True, alignment_only=True,
                hand_close_sent=False, lift_command_m=0., physical_grasp_verified=False,
                holding_observation_pose=True, control_released=False)


class StaticAlignmentAdapter(Adapter):
    execution_mode = 'predictive_topdown'

    def __init__(self):
        super().__init__()
        self.alignment_result = static_hold_result()
        self.alignment_options = None

    def grasp(self, cancel_event, progress_callback, **kwargs):
        self.alignment_options = kwargs
        super().grasp(cancel_event, progress_callback,
                      grasp_control_mode=kwargs.get('grasp_control_mode'),
                      target_motion=kwargs.get('target_motion'))
        return self.alignment_result


def static_request(w, **kwargs):
    return w.start_static_alignment(grasp_control_mode='fixed',
        target_motion={'mode': 'manual', 'manual_speed_cm_s': 0.},
        operator_static_confirmed=True, **kwargs)


def test_static_alignment_has_separate_two_second_request_and_requires_new_preaction():
    a, clock = StaticAlignmentAdapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    assert static_request(w)['accepted'] is False
    assert not a.calls
    prepare(w, a)
    first = static_request(w)
    assert first['accepted'] and first['operation'] == 'static_alignment'
    assert a.grasp_entered.wait(1)
    assert sum(clock.waits) == pytest.approx(2.)
    assert a.alignment_options == dict(grasp_control_mode='fixed',
        target_motion={'mode': 'manual', 'manual_speed_cm_s': 0.},
        static_alignment_only=True, operator_static_confirmed=True)
    assert static_request(w)['idempotent']
    assert not w.start_grasp()['accepted']
    a.progress(stage='static_alignment_held', message='premature progress')
    assert w.snapshot()['stage'] != 'static_alignment_held'
    a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'static_alignment_held'
    assert state['can_prepare'] and not state['can_grasp']
    assert not state['physical_grasp_verified']
    assert '8 cm' in state['message'] and '重新完成第一步' in state['message']
    assert not w.start_grasp()['accepted']
    assert not static_request(w)['accepted']
    assert a.calls == ['prepare', 'grasp']
    assert w.start_preaction()['accepted']
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'prepared' and w.snapshot()['can_grasp']


@pytest.mark.parametrize('confirmation', [False, None, 1, 'true'])
def test_static_speed_zero_does_not_imply_operator_confirmation(confirmation):
    a = StaticAlignmentAdapter(); w = workflow(a)
    with pytest.raises(ValueError, match='本次明确确认'):
        w.start_static_alignment(target_motion={'mode':'manual', 'manual_speed_cm_s':0.},
                                 operator_static_confirmed=confirmation)
    assert a.calls == []


@pytest.mark.parametrize('settings', [None, {'mode':'vision','manual_speed_cm_s':0.},
                                     {'mode':'manual','manual_speed_cm_s':1.5}])
def test_static_alignment_rejects_missing_or_moving_input_before_adapter(settings):
    a = StaticAlignmentAdapter(); w = workflow(a)
    with pytest.raises(ValueError, match='手动速度为 0'):
        w.start_static_alignment(target_motion=settings, operator_static_confirmed=True)
    assert a.calls == []


@pytest.mark.parametrize('mode', ['legacy_planned', 'continuous', None])
def test_static_alignment_requires_predictive_executor(mode):
    a = StaticAlignmentAdapter(); a.execution_mode = mode
    with pytest.raises(ValueError, match='predictive_topdown'):
        static_request(workflow(a))
    assert a.calls == []


@pytest.mark.parametrize('changed', [dict(status='completed'), dict(completed=1),
    dict(alignment_only=False), dict(hand_close_sent=True), dict(lift_command_m=.05),
    dict(lift_command_m=False), dict(physical_grasp_verified=True),
    dict(holding_observation_pose=False), dict(control_released=True)])
def test_static_alignment_rejects_incompatible_result_and_stops(changed):
    a, clock = StaticAlignmentAdapter(), Clock()
    a.alignment_result.update(changed)
    a.finish_grasp.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a); static_request(w)
    until(lambda: a.stop_entered.is_set() and not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'error' and '静态对准未确认' in state['error']
    assert not state['physical_grasp_verified'] and not state['can_grasp']
    assert a.calls == ['prepare', 'grasp', 'stop']


def test_static_alignment_stop_cancels_countdown_without_adapter_motion():
    a = StaticAlignmentAdapter(); waiting = threading.Event()
    def wait(cancel, seconds):
        waiting.set()
        return cancel.wait(1.)
    w = workflow(a, wait=wait)
    prepare(w, a); static_request(w)
    assert waiting.wait(1.)
    assert w.snapshot()['stage'] == 'countdown'
    w.stop()
    until(lambda: not w.snapshot()['busy'])
    assert a.calls == ['prepare', 'stop']
    assert w.snapshot()['stage'] == 'stopped'


def test_static_alignment_stop_during_execution_does_not_publish_late_hold():
    a, clock = StaticAlignmentAdapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a); static_request(w)
    assert a.grasp_entered.wait(1.)
    w.stop(); a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'stopped' and not w.snapshot()['can_grasp']
    assert a.calls == ['prepare', 'grasp', 'stop']


def test_static_alignment_held_keeps_stop_available():
    a, clock = StaticAlignmentAdapter(), Clock()
    a.finish_grasp.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a); static_request(w)
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'static_alignment_held'
    assert w.stop()['accepted']
    until(lambda: not w.snapshot()['busy'])
    assert a.calls == ['prepare', 'grasp', 'stop']


def test_static_alignment_failed_plan_keeps_reason_in_stop_error():
    a, clock = StaticAlignmentAdapter(), Clock()
    a.alignment_result = dict(status='planning_failure_recovered', completed=False,
        planning_failure_reason='IK 没有可用高位路径', control_released=False,
        physical_grasp_verified=False)
    a.finish_grasp.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a); static_request(w)
    until(lambda: a.stop_entered.is_set() and not w.snapshot()['busy'])
    assert 'IK 没有可用高位路径' in w.snapshot()['error']
    assert w.snapshot()['stage'] == 'error' and not w.snapshot()['can_grasp']


def sorted_and_returned_result():
    from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS
    anchor = dict.fromkeys(LEFT_JOINTS + WAIST_JOINTS, 0.)
    anchor['torso_Joint'] = .2  # This is the actual waist yaw in the robot model.
    return dict(status='completed', completed=True, control_released=False,
                physical_grasp_verified=False, prepared_for_next_grasp=True,
                sorting=dict(status='release_command_acknowledged',
                    release_controller_ack=True, release_seq=7,
                    object_landed_verified=False,
                    return_to_preaction=dict(returned_to_preaction=True,
                        measured_arrival=True, nominal_arrival=True,
                        control_cycle_stop_id='original-stop',
                        preaction_anchor=anchor,
                        stream_session_id='return-stream', saved=True),
                    preaction_hold_verified=dict(
                        stream_session_id='return-stream',
                        board_boot_id='original-boot', measured_error_rad=0.)))


class RepeatedSortingAdapter(Adapter):
    def __init__(self, result=None):
        super().__init__()
        self.prepared = dict(full_preaction_completed=True, preaction_mode='with_waist',
            control_cycle_stop_id='original-stop',
            nominal_joint_positions=sorted_and_returned_result()['sorting'][
                'return_to_preaction']['preaction_anchor'])
        self.sort_result = sorted_and_returned_result() if result is None else result

    def grasp(self, cancel_event, progress_callback, *, grasp_control_mode=None,
              target_motion=None, sort_after_lift=False):
        assert sort_after_lift is True
        super().grasp(cancel_event, progress_callback,
                      grasp_control_mode=grasp_control_mode, target_motion=target_motion)
        return self.sort_result


def test_confirmed_sort_return_reenables_explicit_second_step_without_repeating_first_step():
    a, clock = RepeatedSortingAdapter(), Clock()
    a.finish_grasp.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    original_prepared = a.prepared
    assert w.start_grasp(sort_after_lift=True)['accepted']
    until(lambda: not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'prepared' and state['can_grasp'] is True
    assert '预动作' in state['message']
    assert state['physical_grasp_verified'] is False
    assert a.prepared is original_prepared
    assert a.calls == ['prepare', 'grasp']  # No automatic second grasp.
    assert w.start_grasp(sort_after_lift=True)['accepted']
    until(lambda: not w.snapshot()['busy'])
    assert a.calls == ['prepare', 'grasp', 'grasp']


def test_auto_grasp_runs_only_once_even_after_confirmed_sorting_return():
    a, clock = AutomaticAdapter(), Clock()
    a.grasp_result = sorted_and_returned_result()
    a.finish_prepare.set()
    a.finish_grasp.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    assert w.start_preaction(auto_grasp=automatic_settings(sort_after_lift=True))['accepted']
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'prepared'
    assert w.snapshot()['can_grasp'] is True
    assert a.calls == ['prepare', 'grasp']
    assert sum(clock.waits) == pytest.approx(1.)


@pytest.mark.parametrize('change', [
    {'prepared_for_next_grasp': False},
    {'sorting': {'status': 'blocked_holding'}},
    {'sorting': {'status': 'release_command_acknowledged',
                 'release_controller_ack': False}},
    {'sorting': {'status': 'release_command_acknowledged',
                 'release_controller_ack': True}},
    {'sorting': {'status': 'release_command_acknowledged',
                 'release_controller_ack': True,
                 'return_to_preaction': {'returned_to_preaction': False,
                                         'measured_arrival': False,
                                         'nominal_arrival': False}}},
    {'sorting': {'status': 'release_command_acknowledged',
                 'release_controller_ack': True,
                 'return_to_preaction': {'returned_to_preaction': True,
                                         'measured_arrival': True,
                                         'nominal_arrival': True}}},
])
def test_sort_without_confirmed_return_cannot_reenable_second_step(change):
    result = sorted_and_returned_result()
    result.update(change)
    a, clock = RepeatedSortingAdapter(result), Clock()
    a.finish_grasp.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    assert w.start_grasp(sort_after_lift=True)['accepted']
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['can_grasp'] is False
    assert w.start_grasp(sort_after_lift=True)['accepted'] is False
    assert a.calls.count('grasp') == 1


def test_sort_return_failure_stops_and_does_not_reenable_second_step():
    a, clock = RepeatedSortingAdapter(), Clock()
    a.grasp_error = 'checked return path failed'
    a.finish_grasp.set()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)
    assert w.start_grasp(sort_after_lift=True)['accepted']
    until(lambda: not w.snapshot()['busy'])
    state = w.snapshot()
    assert state['stage'] == 'error' and state['can_grasp'] is False
    assert 'checked return path failed' in state['error']
    assert w.start_grasp(sort_after_lift=True)['accepted'] is False
    assert a.calls == ['prepare', 'grasp', 'stop']


def test_stop_during_sort_return_cannot_publish_a_late_prepared_state():
    a, clock = RepeatedSortingAdapter(), Clock()
    w = workflow(a, clock=clock, wait=clock.wait)
    prepare(w, a)

    def grasp(cancel, progress, **kwargs):
        assert kwargs['sort_after_lift'] is True
        a.calls.append('grasp')
        progress(stage='sorting_return', message='returning after release')
        a.grasp_entered.set()
        assert a.finish_grasp.wait(2)
        return sorted_and_returned_result()

    a.grasp = grasp
    assert w.start_grasp(sort_after_lift=True)['accepted']
    assert a.grasp_entered.wait(1)
    assert w.snapshot()['stage'] == 'sorting_return'
    assert w.snapshot()['can_grasp'] is False
    w.stop()
    a.finish_grasp.set()
    until(lambda: not w.snapshot()['busy'])
    assert w.snapshot()['stage'] == 'stopped'
    assert w.snapshot()['can_grasp'] is False
    assert w.start_grasp(sort_after_lift=True)['accepted'] is False
    assert a.calls == ['prepare', 'grasp', 'stop']
