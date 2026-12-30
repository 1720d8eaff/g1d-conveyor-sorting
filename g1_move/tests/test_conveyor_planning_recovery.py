"""Recovery uses an injected original stream; no hardware transports."""
import importlib
import importlib.util
from types import SimpleNamespace

import pytest

from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS

NAMES = LEFT_JOINTS + WAIST_JOINTS


def recovery_module():
    assert importlib.util.find_spec('g1_move.conveyor_planning_recovery'), 'checked recovery helper missing'
    return importlib.import_module('g1_move.conveyor_planning_recovery')


class Rig:
    def __init__(self, active=True):
        self.now = 0.
        self.arm = SimpleNamespace(active=active, session_id='original-stream', token='token',
                                   positions=dict.fromkeys(NAMES, .2), finish_timeout_s=1., finishing=False)
        self.events = []
        self.record = dict(nominal_joint_positions=dict.fromkeys(NAMES, 0.), control_cycle_stop_id='original-stop')
        self.positions = dict(self.arm.positions if active else self.record['nominal_joint_positions'])
        self.stopped = False
        self.fault = False
        self.finished = False
        def update(values):
            assert not self.stopped
            self.events.append('update')
            self.arm.positions = dict(values)
            self.positions = dict(values)
        def finish():
            self.events.append('finish')
            self.arm.finishing = True
            self.finished = True
        def confirm(state):
            self.arm.active = False
            return state['completed']
        self.arm.update, self.arm.finish, self.arm.confirm_finished = update, finish, confirm
        def sync(stream):
            assert not self.arm.finishing
            self.events.append('writer_sync')
            self.arm.positions = dict(zip(stream['joint_names'], stream['positions']))
        self.arm.sync_writer_snapshot = sync
        self.model = SimpleNamespace(joint_names=LEFT_JOINTS + ['torso_Joint'])
        def propose(positions, waypoint, dt, command):
            self.events.append('cad_step')
            return dict(blocked=False, positions={**command, **dict(zip(self.model.joint_names, waypoint))})
        self.model.propose_joint_step = propose
        # Held waist pitch is already the anchor, as required by the real model.
        self.arm.positions[WAIST_JOINTS[1]] = self.positions[WAIST_JOINTS[1]] = 0.

    def live(self):
        if self.fault:
            raise TimeoutError('feedback lost')
        return dict(backend_state='DISARMED' if self.stopped else 'ARMED', feedback_fresh=True,
                    control_released=self.stopped, command_writer_error=None,
                    active_goal_id=None if self.finished or not self.arm.active else self.arm.session_id,
                    positions=dict(self.positions), stop_status=dict(request_id='changed' if self.stopped else 'original-stop'),
                    stream=dict(session_id=self.arm.session_id, stream_token=self.arm.token, finished=self.finished,
                                completed=True, joint_names=NAMES, positions=[self.arm.positions[n] for n in NAMES]))

    def validate(self, live):
        if live['backend_state'] != 'ARMED' or live['stop_status']['request_id'] != 'original-stop':
            raise RuntimeError('STOP remains authoritative')
        return live['positions']

    def sleep(self, seconds):
        self.now += seconds

    def plan(self, model, measured, command, target, pulse):
        self.events.append('plan')
        pulse()
        return dict(status='planned', joint_names=model.joint_names,
                    path=[[command[n] for n in model.joint_names], [target[n] for n in model.joint_names]])

    def recover(self, **kwargs):
        module = recovery_module()
        return module.recover_planning_failure(module.PlanningRejection('no local solution', 'descending'),
            arm=self.arm, read_live=self.live, validate_live=self.validate, record=self.record,
            model=self.model, hand_check=lambda: None, report=lambda **kw: self.events.append(kw['stage']),
            clock=lambda: self.now, sleep=self.sleep, planner=kwargs.pop('planner', self.plan), **kwargs)


def test_pre_motion_rejection_retains_original_hold_without_stream_or_release():
    rig = Rig(active=False)
    result = rig.recover()
    assert result['status'] == 'planning_failure_recovered'
    assert result['completed'] is False and result['control_released'] is False
    assert result['recovery']['motion_started'] is False
    assert result['recovery']['returned_to_preaction'] is True
    assert result['recovery']['control_cycle_stop_id'] == 'original-stop'
    assert 'update' not in rig.events and 'plan' not in rig.events and 'finish' not in rig.events


def test_partial_approach_checks_return_then_finishes_same_writer_in_hold():
    rig = Rig()
    original_anchor = dict(rig.record['nominal_joint_positions'])
    result = rig.recover()
    assert rig.events.index('plan') < rig.events.index('cad_step') < rig.events.index('finish')
    assert result['recovery']['measured_arrival'] and result['recovery']['nominal_arrival']
    assert result['recovery']['motion_started'] is True
    assert rig.arm.session_id == 'original-stream' and rig.record['nominal_joint_positions'] == original_anchor
    assert result['physical_grasp_verified'] is False


def test_common_return_uses_original_anchor_without_planning_rejection():
    module = recovery_module()
    rig = Rig()
    reports = []
    anchor = dict(rig.record['nominal_joint_positions'])
    recovery = module.return_to_preaction(
        arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
        record=rig.record, model=rig.model, hand_check=lambda: None,
        report=lambda **row: reports.append(row), clock=lambda: rig.now,
        sleep=rig.sleep, planner=rig.plan)
    assert recovery['returned_to_preaction'] is True
    assert recovery['measured_arrival'] is True and recovery['nominal_arrival'] is True
    assert recovery['preaction_anchor'] == anchor
    assert rig.record['nominal_joint_positions'] == anchor
    assert rig.events.index('plan') < rig.events.index('cad_step') < rig.events.index('finish')
    assert reports[0] == dict(stage='returning', message='正在检查并返回原预动作位',
                              telemetry=dict(return_to_preaction=dict(
                                  status='planning', motion_started=True)))


def test_common_return_reaches_nonzero_turned_waist_preaction_anchor():
    module = recovery_module()
    rig = Rig()
    rig.record['nominal_joint_positions']['torso_Joint'] = .35
    recovery = module.return_to_preaction(
        arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
        record=rig.record, model=rig.model, hand_check=lambda: None,
        report=lambda **kw: None, clock=lambda: rig.now,
        sleep=rig.sleep, planner=rig.plan)
    assert recovery['returned_to_preaction'] is True
    assert recovery['preaction_anchor']['torso_Joint'] == pytest.approx(.35)
    assert recovery['held_joint_positions']['torso_Joint'] == pytest.approx(.35)
    assert rig.positions['torso_Joint'] == pytest.approx(.35)
    assert recovery['measured_arrival'] and recovery['nominal_arrival']
    assert 'plan' in rig.events and 'finish' in rig.events


def sorting_arrival_rig(*, first_step=.0803, returned=.1047, active=True, joint=LEFT_JOINTS[0]):
    rig = Rig(active=active)
    rig.record.update(completed=True, full_preaction_completed=True)
    first_step_positions = dict(rig.record['nominal_joint_positions'])
    first_step_positions[joint] = first_step
    rig.record['final_joint_positions'] = first_step_positions
    original_live = rig.live

    def live_after_return():
        live = original_live()
        if (not rig.arm.active or
                rig.arm.positions[joint] == rig.record['nominal_joint_positions'][joint]):
            live['positions'][joint] = returned
        return live

    rig.live = live_after_return
    return rig


@pytest.mark.parametrize('first_step,returned', [(.0803, .1047), (.08, .14)])
def test_sorting_return_accepts_same_run_measured_repeat_without_rewriting_nominal_anchor(first_step, returned):
    module = recovery_module()
    rig = sorting_arrival_rig(first_step=first_step, returned=returned)
    anchor = dict(rig.record['nominal_joint_positions'])
    recovery = module.return_to_preaction(
        arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
        record=rig.record, model=rig.model, hand_check=lambda: None,
        report=lambda **kw: None, clock=lambda: rig.now,
        sleep=rig.sleep, planner=rig.plan, sorting_arrival=True)
    assert recovery['returned_to_preaction'] is True
    assert recovery['measured_arrival'] is True and recovery['nominal_arrival'] is True
    assert recovery['measured_error_rad'] == pytest.approx(returned)
    assert recovery['measured_reference_error_rad'] == pytest.approx(returned-first_step)
    assert recovery['first_step_error_rad'] == pytest.approx(first_step)
    assert recovery['nominal_error_rad'] == pytest.approx(0.)
    assert recovery['preaction_anchor'] == anchor
    assert recovery['held_joint_positions'] == anchor
    assert rig.record['nominal_joint_positions'] == anchor


def test_sorting_return_accepts_recorded_nov20_shoulder_yaw_offset_and_keeps_anchor():
    module = recovery_module()
    joint = 'left_shoulder_yaw_joint'
    rig = sorting_arrival_rig(first_step=-.0537065975, returned=-.0865074508, joint=joint)
    anchor = dict(rig.record['nominal_joint_positions'])
    reports = []
    recovery = module.return_to_preaction(
        arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
        record=rig.record, model=rig.model, hand_check=lambda: None,
        report=lambda **row: reports.append(row), clock=lambda: rig.now,
        sleep=rig.sleep, planner=rig.plan, sorting_arrival=True)
    assert recovery['returned_to_preaction'] is True
    assert recovery['measured_reference_error_rad'] == pytest.approx(.0328008533)
    assert recovery['measured_reference_error_joint'] == joint
    assert recovery['measured_reference_errors_rad'][joint] == pytest.approx(.0328008533)
    assert recovery['preaction_anchor'] == recovery['held_joint_positions'] == anchor
    assert rig.record['nominal_joint_positions'] == anchor
    assert rig.now >= .35  # Existing settling and final feedback verification remain.
    assert 'finish' in rig.events


@pytest.mark.parametrize('joint', NAMES)
@pytest.mark.parametrize('repeat_error,accepted', [(.08, True), (.100001, False)])
def test_operator_approved_sorting_repeat_bound_applies_to_each_return_axis(joint, repeat_error, accepted):
    module = recovery_module()
    rig = sorting_arrival_rig(first_step=0., returned=repeat_error, joint=joint)
    measured = dict(rig.record['nominal_joint_positions'], **{joint: repeat_error})
    errors = module.sorting_preaction_arrival_errors(measured, rig.record)
    assert module.sorting_preaction_arrived(errors) is accepted
    assert errors['measured_reference_blocking_joints'] == ([] if accepted else [joint])


@pytest.mark.parametrize('first_step,returned', [(0., .100001), (.08, .151)])
def test_sorting_yaw_keeps_repeat_and_nominal_bounds(first_step, returned):
    module = recovery_module()
    joint = 'left_shoulder_yaw_joint'
    rig = sorting_arrival_rig(first_step=first_step, returned=returned, joint=joint)
    measured = dict(rig.record['nominal_joint_positions'], **{joint: returned})
    assert not module.sorting_preaction_arrived(module.sorting_preaction_arrival_errors(measured, rig.record))


def test_sorting_yaw_timeout_reports_joint_and_does_not_finish():
    module = recovery_module()
    joint = 'left_shoulder_yaw_joint'
    rig = sorting_arrival_rig(first_step=0., returned=.12, joint=joint)
    with pytest.raises(TimeoutError, match=r'left_shoulder_yaw_joint 0.12000 > 0.10000'):
        module.return_to_preaction(
            arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
            record=rig.record, model=rig.model, hand_check=lambda: None,
            report=lambda **kw: None, clock=lambda: rig.now,
            sleep=rig.sleep, planner=rig.plan, sorting_arrival=True, timeout_s=.2)
    assert 'finish' not in rig.events


def test_sorting_return_still_checks_feedback_after_finish():
    module = recovery_module()
    joint = 'left_shoulder_yaw_joint'
    rig = sorting_arrival_rig(first_step=0., returned=.0328, joint=joint)
    live = rig.live
    def changed_on_finish():
        state = live()
        if rig.finished:
            state['positions'][joint] = .12
        return state
    with pytest.raises(RuntimeError, match='返回预动作未确认到位'):
        module.return_to_preaction(
            arm=rig.arm, read_live=changed_on_finish, validate_live=rig.validate,
            record=rig.record, model=rig.model, hand_check=lambda: None,
            report=lambda **kw: None, clock=lambda: rig.now,
            sleep=rig.sleep, planner=rig.plan, sorting_arrival=True)


def test_ordinary_planning_return_keeps_original_measured_endpoint_limit():
    module = recovery_module()
    rig = sorting_arrival_rig(active=False)
    with pytest.raises(RuntimeError, match='返回预动作未确认到位'):
        module.return_to_preaction(
            arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
            record=rig.record, model=rig.model, hand_check=lambda: None,
            report=lambda **kw: None, clock=lambda: rig.now,
            sleep=rig.sleep, planner=rig.plan)


@pytest.mark.parametrize('first_step,returned', [
    (.01, .1101),      # Repeat error exceeds .10; nominal remains within .15.
    (.095, .151),      # Nominal error exceeds .15; repeat and first step pass.
])
def test_sorting_arrival_rejects_each_independent_error_limit(first_step, returned):
    module = recovery_module()
    rig = sorting_arrival_rig(first_step=first_step, returned=returned)
    errors = module.sorting_preaction_arrival_errors(
        rig.live()['positions'] | {LEFT_JOINTS[0]: returned}, rig.record)
    assert module.sorting_preaction_arrived(errors) is False


def test_sorting_arrival_rejects_first_step_reference_outside_original_limit():
    module = recovery_module()
    rig = sorting_arrival_rig(first_step=.1001, returned=.102)
    with pytest.raises(RuntimeError, match='第一步实测姿态'):
        module.sorting_preaction_arrival_errors(
            rig.live()['positions'] | {LEFT_JOINTS[0]: .102}, rig.record)


@pytest.mark.parametrize('fault', [
    'incomplete_first_step', 'missing_reference', 'missing_reference_joint', 'nan_reference',
    'missing_measured_joint', 'nan_measured',
])
def test_sorting_arrival_requires_complete_finite_same_run_reference(fault):
    module = recovery_module()
    rig = sorting_arrival_rig()
    measured = rig.live()['positions']
    measured[LEFT_JOINTS[0]] = .1047
    if fault == 'incomplete_first_step':
        rig.record['full_preaction_completed'] = False
    elif fault == 'missing_reference':
        del rig.record['final_joint_positions']
    elif fault == 'missing_reference_joint':
        del rig.record['final_joint_positions'][LEFT_JOINTS[0]]
    elif fault == 'nan_reference':
        rig.record['final_joint_positions'][LEFT_JOINTS[0]] = float('nan')
    elif fault == 'missing_measured_joint':
        del measured[LEFT_JOINTS[0]]
    else:
        measured[LEFT_JOINTS[0]] = float('nan')
    with pytest.raises((RuntimeError, ValueError)):
        module.sorting_preaction_arrival_errors(measured, rig.record)


def test_sorting_return_rejects_missing_first_step_measurement_before_any_command():
    module = recovery_module()
    rig = sorting_arrival_rig()
    del rig.record['final_joint_positions']
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        module.return_to_preaction(
            arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
            record=rig.record, model=rig.model, hand_check=lambda: None,
            report=lambda **kw: None, clock=lambda: rig.now,
            sleep=rig.sleep, planner=rig.plan, sorting_arrival=True)
    assert rig.events == []


def test_common_return_still_propagates_stop_before_any_return_command():
    module = recovery_module()
    rig = Rig()
    def stopped_plan(*args):
        rig.stopped = True
        return rig.plan(*args)
    with pytest.raises(RuntimeError, match='STOP remains authoritative'):
        module.return_to_preaction(
            arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
            record=rig.record, model=rig.model, hand_check=lambda: None,
            report=lambda **kw: None, clock=lambda: rig.now,
            sleep=rig.sleep, planner=stopped_plan)
    assert 'finish' not in rig.events and 'cad_step' not in rig.events


def test_planning_failure_wrapper_keeps_original_progress_reason_and_type_gate():
    module = recovery_module()
    rig = Rig(active=False)
    reports = []
    rejection = module.PlanningRejection('original planning failure', 'waiting')
    result = module.recover_planning_failure(rejection,
        arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
        record=rig.record, model=rig.model, hand_check=lambda: None,
        report=lambda **row: reports.append(row), clock=lambda: rig.now,
        sleep=rig.sleep, planner=rig.plan)
    assert result['status'] == 'planning_failure_recovered'
    assert result['planning_failure_reason'] == 'original planning failure'
    assert reports == [dict(stage='returning',
        message='规划不可行，正在检查并返回原预动作；完成后可重新点击第二步',
        telemetry=dict(recovery=dict(status='verifying',
                                     reason='original planning failure', motion_started=False)))]
    with pytest.raises(ValueError, match='explicit planning rejection'):
        module.recover_planning_failure(RuntimeError('not planning'),
            arm=rig.arm, read_live=rig.live, validate_live=rig.validate,
            record=rig.record, model=rig.model, hand_check=lambda: None,
            report=lambda **kw: None)


def test_return_planning_hold_uses_current_writer_and_finish_skips_sync():
    rig = Rig()
    live, update = rig.live, rig.arm.update
    holds = []
    reads = 0
    def advanced_writer():
        nonlocal reads
        reads += 1
        result = live()
        if reads == 1:
            result['stream']['positions'][0] += .025
        return result
    def record_update(command):
        holds.append(dict(command))
        return update(command)
    rig.live, rig.arm.update = advanced_writer, record_update
    assert rig.recover()['recovery']['returned_to_preaction']
    assert holds[0][LEFT_JOINTS[0]] == pytest.approx(.225)
    assert 'writer_sync' not in rig.events[rig.events.index('finish')+1:]


def test_return_waits_for_goal_cleanup_before_retiring_original_session():
    rig = Rig()
    live, validate = rig.live, rig.validate
    finish_reads = 0
    def delayed_cleanup():
        nonlocal finish_reads
        result = live()
        if rig.finished:
            finish_reads += 1
            if finish_reads <= 2:
                result['active_goal_id'] = rig.arm.session_id
        return result
    def validate_owner(state):
        validate(state)
        allowed = (None, rig.arm.session_id) if rig.arm.active else (None,)
        if state['active_goal_id'] not in allowed:
            raise RuntimeError('original goal still awaiting cleanup')
    rig.live, rig.validate = delayed_cleanup, validate_owner
    result = rig.recover()
    assert result['recovery']['returned_to_preaction']
    assert finish_reads == 3 and not rig.arm.active
    assert 'writer_sync' not in rig.events[rig.events.index('finish')+1:]


@pytest.mark.parametrize('failure', ['stop', 'feedback', 'blocked_return', 'bad_finish'])
def test_fault_or_unverified_return_never_reports_recovered(failure):
    rig = Rig()
    def plan(*args):
        if failure == 'stop': rig.stopped = True
        if failure == 'feedback': rig.fault = True
        if failure == 'blocked_return': return dict(status='blocked', reason='CAD return collision')
        return rig.plan(*args)
    if failure == 'bad_finish':
        def finish():
            rig.finished = True
            rig.arm.positions[LEFT_JOINTS[0]] = .04
        rig.arm.finish = finish
    with pytest.raises((RuntimeError, TimeoutError)):
        rig.recover(planner=plan)


def test_only_preclose_planning_rejection_is_recoverable():
    module = recovery_module()
    for stage in ('closing', 'lifting', 'holding', 'completed'):
        with pytest.raises(ValueError): module.PlanningRejection('path failed', stage)


def test_finished_hold_command_is_used_as_next_origin_without_rewriting_anchor():
    module = recovery_module()
    rig = Rig(active=False)
    rig.finished = True
    rig.arm.positions = dict(rig.record['nominal_joint_positions'])
    rig.arm.positions[LEFT_JOINTS[0]] = .001
    recovery = dict(control_cycle_stop_id='original-stop', preaction_anchor=rig.record['nominal_joint_positions'],
                    stream_session_id=rig.arm.session_id, held_joint_positions=dict(rig.arm.positions))
    origin = module.prepared_command_origin(rig.live(), rig.record, recovery)
    assert origin[LEFT_JOINTS[0]] == .001
    assert rig.record['nominal_joint_positions'][LEFT_JOINTS[0]] == 0.
    rig.arm.positions[LEFT_JOINTS[0]] = .04
    with pytest.raises(RuntimeError): module.prepared_command_origin(rig.live(), rig.record, recovery)


def test_real_return_checker_checks_measured_seam_and_connector_without_old_path():
    import numpy as np
    module = recovery_module()
    names = LEFT_JOINTS+['torso_Joint']
    applied = []
    model = SimpleNamespace(joint_names=names, lower=np.full(8, -1.), upper=np.full(8, 1.),
        data=SimpleNamespace(qpos=np.zeros(8)), _resolve=lambda q: dict(q),
        _command=lambda q: dict(q), sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    def seam(values, command, candidate):
        actual = np.array([values[n] for n in NAMES])
        held = np.array([command[n] for n in NAMES])
        return command, actual, held-actual, 4
    model._command_seam = seam
    model._apply = lambda q: applied.append(dict(q))
    model._cad = lambda: (dict(passed=True, minimum_distance_m=.01), [], [])
    measured = dict.fromkeys(NAMES, .12)
    command = dict.fromkeys(NAMES, .1)
    target = dict.fromkeys(NAMES, 0.)
    measured[WAIST_JOINTS[1]] = command[WAIST_JOINTS[1]] = 0.
    pulses = []
    plan = module.plan_checked_return(model, measured, command, target, lambda: pulses.append(True))
    assert plan['status'] == 'planned'
    assert plan['path'][0] == [.1]*8 and plan['path'][-1] == [0.]*8
    assert applied[0] == measured and pulses
    model._cad = lambda: (dict(passed=False, minimum_distance_m=-.01), [], [])
    blocked = module.plan_checked_return(model, measured, command, target, lambda: None)
    assert blocked['status'] == 'blocked' and blocked['reason'] == 'return_measured_nominal_seam_cad'


def _hand_feedback(*, ready=False, errors=(), transport=True, error=None,
                   angle_age=.6, force_age=.6):
    return dict(ready=ready, feedback_errors=list(errors), transport_ready=transport,
                error=error, angle=dict(age_s=angle_age), force=dict(age_s=force_age))


def test_preaction_hand_wait_accepts_only_a_new_fresh_frame_without_commands():
    module = recovery_module()
    now = [0.]
    events = []
    states = iter([
        _hand_feedback(errors=['angle:stale', 'force:stale']),
        _hand_feedback(errors=['angle:clock_sync_unavailable', 'force:clock_sync_unavailable'],
                       angle_age=None, force_age=None),
        _hand_feedback(ready=True, angle_age=.08, force_age=.10),
    ])
    def check_hold():
        events.append('check_hold')
    def read_hand():
        events.append('read_hand')
        return next(states)
    def sleep(seconds):
        events.append('sleep')
        now[0] += seconds
    result = module.wait_for_preaction_hand_feedback(read_hand, check_hold,
        clock=lambda: now[0], sleep=sleep)
    assert result == dict(status='ready', ready=True, waited_s=pytest.approx(.10),
        angle_age_s=.08, force_age_s=.10, feedback_errors=[], transport_ready=True,
        error=None)
    assert events == ['check_hold', 'read_hand', 'sleep']*2 + ['check_hold', 'read_hand']


def test_preaction_hand_wait_times_out_with_last_diagnostics_and_no_extra_poll():
    module = recovery_module()
    now = [0.]
    counts = dict(hold=0, read=0)
    def check_hold():
        counts['hold'] += 1
    def read_hand():
        counts['read'] += 1
        return _hand_feedback(errors=['force:stale'], angle_age=.09, force_age=.74)
    def sleep(seconds):
        now[0] += seconds
    result = module.wait_for_preaction_hand_feedback(read_hand, check_hold,
        timeout_s=.15, poll_s=.05, clock=lambda: now[0], sleep=sleep)
    assert result == dict(status='timeout', ready=False, waited_s=pytest.approx(.15),
        angle_age_s=.09, force_age_s=.74, feedback_errors=['force:stale'],
        transport_ready=True, error=None)
    assert now[0] == pytest.approx(.15)
    assert counts == dict(hold=4, read=4)


def test_preaction_hand_wait_propagates_stop_before_next_hand_poll():
    module = recovery_module()
    now = [0.]
    reads = []
    checks = []
    def check_hold():
        checks.append(now[0])
        if len(checks) == 2:
            raise RuntimeError('STOP remains authoritative')
    def read_hand():
        reads.append(now[0])
        return _hand_feedback(errors=['angle:stale'])
    def sleep(seconds):
        now[0] += seconds
    with pytest.raises(RuntimeError, match='STOP remains authoritative'):
        module.wait_for_preaction_hand_feedback(read_hand, check_hold,
            clock=lambda: now[0], sleep=sleep)
    assert len(checks) == 2 and len(reads) == 1


@pytest.mark.parametrize('state', [
    _hand_feedback(transport=False, errors=['angle:stale']),
    _hand_feedback(error='hand_bridge_eof', errors=['angle:stale']),
    _hand_feedback(errors=['angle:invalid']),
    _hand_feedback(errors=['force:unexpected_publisher']),
    _hand_feedback(errors=['angle:missing']),
    _hand_feedback(),
])
def test_preaction_hand_wait_hard_errors_do_not_wait(state):
    module = recovery_module()
    events = []
    def sleep(_seconds):
        events.append('sleep')
    result = module.wait_for_preaction_hand_feedback(
        lambda: (events.append('read_hand'), state)[1],
        lambda: events.append('check_hold'), sleep=sleep)
    assert result['status'] == 'hard_error' and result['ready'] is False
    assert result['feedback_errors'] == state['feedback_errors']
    assert result['transport_ready'] == state['transport_ready']
    assert result['error'] == state['error']
    assert events == ['check_hold', 'read_hand']


def test_preaction_hand_wait_cannot_extend_beyond_075_seconds():
    module = recovery_module()
    with pytest.raises(ValueError, match='Invalid preaction hand feedback wait interval'):
        module.wait_for_preaction_hand_feedback(lambda: None, lambda: None, timeout_s=.751)
