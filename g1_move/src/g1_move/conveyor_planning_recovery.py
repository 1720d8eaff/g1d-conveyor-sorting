"""Checked return to preaction and bounded pre-CLOSE planning recovery.

Construction and imports are passive. The caller owns STOP on any exception;
this helper never releases the writer or retries a grasp.
"""
import math
import time

from .joints import LEFT_JOINTS, WAIST_JOINTS

STREAM_JOINTS = LEFT_JOINTS + WAIST_JOINTS
MEASURED_TOLERANCE_RAD = .10  # Original preaction endpoint gate.
NOMINAL_TOLERANCE_RAD = .003
# Operator-approved post-release arrival range (2026-11-20): tolerate modest
# measured offsets at the unchanged first-step command, instead of waiting
# forever for a settled joint to cross the old 0.03 rad repeatability gate.
# Only normal sorting returns use these bounds. The first-step validity gate,
# ordinary planning recovery and exact nominal anchor checks remain separate.
SORTING_PREACTION_REPEAT_TOLERANCE_RAD = .10
SORTING_PREACTION_NOMINAL_ENVELOPE_RAD = .15
HAND_FEEDBACK_WAIT_MAX_S = .75
_TRANSIENT_HAND_FEEDBACK_ERRORS = frozenset(
    f'{kind}:{reason}' for kind in ('angle', 'force')
    for reason in ('stale', 'clock_sync_unavailable'))


def wait_for_preaction_hand_feedback(read_hand, check_hold, *, timeout_s=HAND_FEEDBACK_WAIT_MAX_S,
                                     poll_s=.05, clock=time.monotonic, sleep=time.sleep):
    """Wait briefly for a fresh hand frame before creating a recovery writer.

    The caller must use this only before CLOSE, after the observation writer has
    finished, and before starting a return writer. ``check_hold`` must read and
    validate the original STOP/boot/control state without issuing a command.
    Each poll checks that state before reading the hand. This helper never
    changes the hand client's own feedback-age limit or commands a device.
    """
    if (not 0. <= timeout_s <= HAND_FEEDBACK_WAIT_MAX_S
            or not 0. < poll_s <= HAND_FEEDBACK_WAIT_MAX_S):
        raise ValueError('Invalid preaction hand feedback wait interval')
    started = clock()
    while True:
        check_hold()
        state = read_hand()
        if not isinstance(state, dict):
            raise ValueError('Hand feedback reader must return a dictionary')
        errors = state.get('feedback_errors')
        angle = state.get('angle')
        force = state.get('force')
        result = dict(waited_s=max(0., clock()-started),
            angle_age_s=angle.get('age_s') if isinstance(angle, dict) else None,
            force_age_s=force.get('age_s') if isinstance(force, dict) else None,
            feedback_errors=list(errors) if isinstance(errors, list) else errors,
            transport_ready=state.get('transport_ready'), error=state.get('error'))
        if (state.get('transport_ready') is not True or state.get('error')
                or not isinstance(errors, list) or any(
                    not isinstance(error, str) or error not in _TRANSIENT_HAND_FEEDBACK_ERRORS
                    for error in errors)):
            return dict(result, status='hard_error', ready=False)
        if state.get('ready') is True:
            if errors:
                return dict(result, status='hard_error', ready=False)
            return dict(result, status='ready', ready=True)
        if not errors:
            return dict(result, status='hard_error', ready=False)
        remaining = timeout_s-result['waited_s']
        if remaining <= 0.:
            return dict(result, status='timeout', ready=False)
        sleep(min(poll_s, remaining))


class PlanningRejection(RuntimeError):
    def __init__(self, reason, stage):
        if stage not in ('waiting', 'approaching', 'descending'):
            raise ValueError('Only a pre-CLOSE planning rejection may return to preaction')
        self.stage = stage
        super().__init__(reason)


def _error(positions, target):
    if (not isinstance(positions, dict) or any(type(positions.get(n)) not in (int, float)
            or not math.isfinite(positions[n]) for n in STREAM_JOINTS)):
        raise RuntimeError('返回预动作缺少完整有限关节状态')
    return max(abs(positions[n]-target[n]) for n in STREAM_JOINTS)


def sorting_preaction_arrival_errors(measured, record):
    """Audit a sorting return against this run's valid physical first step."""
    if (not isinstance(record, dict) or record.get('completed') is not True
            or record.get('full_preaction_completed') is not True):
        raise RuntimeError('缺少本轮已完成的完整预动作记录')
    target = record.get('nominal_joint_positions')
    reference = record.get('final_joint_positions')
    _error(target, target)
    first_step_error = _error(reference, target)
    if first_step_error > MEASURED_TOLERANCE_RAD:
        raise RuntimeError('本轮第一步实测姿态不在原预动作到位范围内')
    measured_error = _error(measured, target)
    reference_errors = {name: abs(measured[name]-reference[name]) for name in STREAM_JOINTS}
    reference_joint = max(reference_errors, key=reference_errors.get)
    return dict(first_step_error_rad=first_step_error,
                measured_error_rad=measured_error,
                measured_error_joint=max(STREAM_JOINTS, key=lambda name: abs(measured[name]-target[name])),
                measured_reference_error_rad=reference_errors[reference_joint],
                measured_reference_error_joint=reference_joint,
                measured_reference_errors_rad=reference_errors,
                measured_reference_blocking_joints=[name for name in STREAM_JOINTS
                    if reference_errors[name] > SORTING_PREACTION_REPEAT_TOLERANCE_RAD])


def sorting_preaction_arrived(errors):
    return (errors['measured_error_rad'] <= SORTING_PREACTION_NOMINAL_ENVELOPE_RAD
            and errors['measured_reference_error_rad'] <= SORTING_PREACTION_REPEAT_TOLERANCE_RAD)


def stream_positions(stream):
    if (not isinstance(stream, dict) or stream.get('joint_names') != STREAM_JOINTS
            or not isinstance(stream.get('positions'), list)
            or len(stream['positions']) != len(STREAM_JOINTS)):
        raise RuntimeError('返回预动作缺少原控制器名义保持回读')
    result = dict(zip(STREAM_JOINTS, stream['positions']))
    _error(result, result)
    return result


def prepared_command_origin(live, record, recovery=None):
    """A sidecar binds recovered writer origin, without editing taught anchor.

    Old finished streams survive later ARM/preaction cycles on the controller;
    never use them unless this prepared run explicitly recorded that recovery.
    """
    target = dict(record['nominal_joint_positions'])
    _error(target, target)
    if recovery is None:
        return target
    stream = live.get('stream') or {}
    if (recovery.get('control_cycle_stop_id') != record.get('control_cycle_stop_id')
            or recovery.get('preaction_anchor') != target
            or stream.get('session_id') != recovery.get('stream_session_id')
            or stream.get('finished') is not True or stream.get('completed') is not True):
        raise RuntimeError('上次返回保持状态与本次预动作绑定不一致')
    origin = stream_positions(stream)
    if (_error(origin, target) > NOMINAL_TOLERANCE_RAD
            or origin != recovery.get('held_joint_positions')):
        raise RuntimeError('原控制器名义保持点没有回到预动作范围')
    return origin


def plan_checked_return(model, measured, command, target, pulse, *, budget_s=5.):
    """Check measured/writer seam and a bounded connector in real CAD geometry."""
    import numpy as np
    from .conveyor_grasp_planner import GraspStagePlanner, SearchBudgetExceeded
    from .conveyor_ompl import connect

    class ReturnChecker(GraspStagePlanner):
        def _check_budget(self):
            pulse()
            super()._check_budget()

    check = ReturnChecker(model, budget_s=budget_s)
    check.deadline = time.monotonic()+budget_s
    check.fixed = model._resolve(measured)
    check.cache, check.checks, check.minimum = {}, 0, float('inf')
    initial = model.data.qpos.copy()
    names = model.joint_names
    start = np.array([command[n] for n in names])
    end = np.array([target[n] for n in names])
    try:
        nominal = model._command(command)
        _, actual, delta, steps = model._command_seam(check.fixed, nominal, start)
        for i in range(steps+1):
            check._check_budget()
            model._apply({**check.fixed, **dict(zip(STREAM_JOINTS, actual+delta*i/steps))})
            report, _, _ = model._cad()
            if not report['passed']:
                return dict(status='blocked', reason='return_measured_nominal_seam_cad')
        check.fixed.update({n: v for n, v in nominal.items() if n not in names})
        # Held pitch/fixed waist must already retain the original anchor.
        if any(abs(nominal[n]-target[n]) > NOMINAL_TOLERANCE_RAD for n in STREAM_JOINTS if n not in names):
            return dict(status='blocked', reason='held_joint_not_at_preaction_anchor')
        if check._edge(start, end):
            path = [start.tolist(), end.tolist()]
        else:
            remaining = check.deadline-time.monotonic()
            check._check_budget()
            connection = connect(start, end, model.lower, model.upper, check._valid,
                                 timeout_s=min(2., remaining), max_joint_step=.02)
            if connection['status'] != 'exact':
                return dict(status='blocked', reason='return_connector_'+connection['status'])
            path = connection['path']
            if not all(check._edge(np.asarray(a), np.asarray(b)) for a, b in zip(path, path[1:])):
                return dict(status='blocked', reason='return_connector_cad')
        return dict(status='planned', path=path, joint_names=list(names),
                    cad_queries=check.checks, sample_max_joint_step_rad=.02)
    except SearchBudgetExceeded:
        return dict(status='blocked', reason='return_search_budget')
    finally:
        model.data.qpos[:] = initial
        model.sequence.core._forward()


def return_to_preaction(*, arm, read_live, validate_live, record, model, hand_check,
                        report, clock=time.monotonic, sleep=time.sleep,
                        planner=plan_checked_return, timeout_s=20., command_origin=None,
                        sorting_arrival=False):
    """Return an already-owned stream to the original checked preaction anchor.

    The caller owns STOP on failure. This helper does not start a writer, issue
    hand commands, or claim that a grasp succeeded. A post-release caller uses
    an empty-hand model and keeps the hand feedback checks for its session.
    """
    target = dict(record['nominal_joint_positions'])
    _error(target, target)
    if sorting_arrival:
        sorting_preaction_arrival_errors(record.get('final_joint_positions'), record)
    moved = bool(arm.active)
    started = clock()
    last_pulse = -float('inf')

    def read():
        live = read_live()
        validate_live(live)
        hand_check()
        if (live.get('backend_state') != 'ARMED' or live.get('feedback_fresh') is not True
                or live.get('control_released') is not False or live.get('command_writer_error')
                or (live.get('stop_status') or {}).get('request_id') != record.get('control_cycle_stop_id')):
            raise RuntimeError('返回预动作期间原控制周期已停止或反馈异常')
        if arm.active and not arm.finishing:
            arm.sync_writer_snapshot(live.get('stream'))
        return live

    def progress(status, **details):
        report(stage='returning', message='正在检查并返回原预动作位',
               telemetry=dict(return_to_preaction=dict(status=status, motion_started=moved,
                                                      **details)))

    def pulse():
        nonlocal last_pulse
        now = clock()
        if now-started > timeout_s:
            raise TimeoutError('返回预动作超出有界执行窗口')
        if now-last_pulse >= .08:
            read()
            arm.update(dict(arm.positions))
            last_pulse = now

    progress('planning' if moved else 'verifying')
    live = read()
    if moved:
        pulse()
        live = read()
        plan = planner(model, live['positions'], dict(arm.positions), target, pulse)
        if plan.get('status') != 'planned' or plan.get('joint_names') != list(model.joint_names):
            raise RuntimeError('返回预动作路径未通过检查：'+str(plan.get('reason')))
        path = plan.get('path') or []
        if len(path) < 2:
            raise RuntimeError('返回预动作路径为空')
        progress('returning', waypoint_count=len(path)-1, timeout_s=timeout_s)
        last_progress_report = -float('inf')
        arrival = None
        for waypoint_index, waypoint in enumerate(path[1:], start=1):
            while True:
                if clock()-started > timeout_s:
                    detail = ''
                    if arrival is not None:
                        blocked = arrival['measured_reference_blocking_joints']
                        detail = '；相对第一步超差关节：' + (', '.join(
                            f'{name} {arrival["measured_reference_errors_rad"][name]:.5f}'
                            f' > {SORTING_PREACTION_REPEAT_TOLERANCE_RAD:.5f} rad'
                            for name in blocked) or '无')
                        detail += (f'；相对名义最大偏差 {arrival["measured_error_joint"]}'
                                   f' {arrival["measured_error_rad"]:.5f} rad')
                    raise TimeoutError('返回预动作超出有界执行窗口'+detail)
                live = read()
                measured = live['positions']
                nominal_error = max(abs(arm.positions[n]-waypoint[i]) for i, n in enumerate(model.joint_names))
                measured_error = max(abs(measured[n]-waypoint[i]) for i, n in enumerate(model.joint_names))
                final_waypoint = waypoint_index == len(path)-1
                arrival = (sorting_preaction_arrival_errors(measured, record)
                           if sorting_arrival and final_waypoint else None)
                if clock()-last_progress_report >= 1.:
                    progress('returning', waypoint_index=waypoint_index,
                             waypoint_count=len(path)-1, elapsed_s=max(0., clock()-started),
                             timeout_s=timeout_s, nominal_error_rad=nominal_error,
                             measured_error_rad=measured_error,
                             measured_reference_error_rad=(arrival or {}).get('measured_reference_error_rad'),
                             measured_reference_error_joint=(arrival or {}).get('measured_reference_error_joint'),
                             measured_reference_errors_rad=(arrival or {}).get('measured_reference_errors_rad'),
                             measured_reference_blocking_joints=(arrival or {}).get('measured_reference_blocking_joints'))
                    last_progress_report = clock()
                measured_arrived = (sorting_preaction_arrived(arrival) if arrival is not None
                                    else measured_error <= MEASURED_TOLERANCE_RAD)
                if nominal_error <= .001 and measured_arrived:
                    break
                proposal = model.propose_joint_step(measured, waypoint, .05, arm.positions)
                if proposal.get('blocked'):
                    raise RuntimeError('返回预动作实测接缝不可行：'+str(proposal.get('report')))
                read()  # STOP/transport faults during CAD cannot be followed by an update.
                arm.update(proposal['positions'])
                sleep(.02)
        # Let the acceleration limiter settle against the exact final target.
        # FINISH brakes from its actual velocity, so verify the final hold too.
        settled_at = clock()
        while clock()-settled_at < .35:
            live = read()
            proposal = model.propose_joint_step(live['positions'], path[-1], .05, arm.positions)
            if proposal.get('blocked'):
                raise RuntimeError('返回预动作最终保持接缝未通过 CAD')
            read()
            arm.update(proposal['positions'])
            sleep(.02)
        progress('verifying')
        read()
        arm.finish()
        deadline = clock()+arm.finish_timeout_s
        while True:
            live = read()
            stream = live.get('stream') or {}
            if (stream.get('session_id') == arm.session_id and stream.get('finished') is True
                    and live.get('active_goal_id') is None):
                if not arm.confirm_finished(stream):
                    raise RuntimeError('返回预动作控制流没有正常结束')
                break
            if clock() >= deadline:
                raise TimeoutError('返回预动作未收到原控制器结束保持确认')
            sleep(.02)
        held = stream_positions(live['stream'])
    else:
        if live.get('active_goal_id') is not None:
            raise RuntimeError('预动作保持被其他轨迹接管')
        held = dict(command_origin or target)
    measured_error = _error(live['positions'], target)
    nominal_error = _error(held, target)
    arrival = (sorting_preaction_arrival_errors(live['positions'], record)
               if sorting_arrival else None)
    measured_arrived = (sorting_preaction_arrived(arrival) if arrival is not None
                        else measured_error <= MEASURED_TOLERANCE_RAD)
    if not measured_arrived or nominal_error > NOMINAL_TOLERANCE_RAD:
        raise RuntimeError(f'返回预动作未确认到位：实测 {measured_error:.5f}，名义 {nominal_error:.5f} rad')
    recovery = dict(returned_to_preaction=True, motion_started=moved, measured_arrival=True,
        nominal_arrival=True, measured_error_rad=measured_error, nominal_error_rad=nominal_error,
        control_cycle_stop_id=record.get('control_cycle_stop_id'), preaction_anchor=target,
        held_joint_positions=held, stream_session_id=arm.session_id if moved else None)
    if arrival is not None:
        recovery.update(measured_reference_error_rad=arrival['measured_reference_error_rad'],
                        measured_reference_errors_rad=arrival['measured_reference_errors_rad'],
                        measured_reference_error_joint=arrival['measured_reference_error_joint'],
                        first_step_error_rad=arrival['first_step_error_rad'],
                        arrival_reference='this_run_measured_first_step')
    return recovery


def recover_planning_failure(rejection, *, arm, read_live, validate_live, record, model,
                             hand_check, report, clock=time.monotonic, sleep=time.sleep,
                             planner=plan_checked_return, timeout_s=20., command_origin=None):
    """Preserve the pre-CLOSE planning-rejection recovery API and result."""
    if not isinstance(rejection, PlanningRejection):
        raise ValueError('Recovery requires an explicit planning rejection')

    def recovery_report(*, stage, message, telemetry):
        progress = telemetry['return_to_preaction']
        report(stage=stage,
               message='规划不可行，正在检查并返回原预动作；完成后可重新点击第二步',
               telemetry=dict(recovery=dict(status=progress['status'], reason=str(rejection),
                                            motion_started=progress['motion_started'])))

    recovery = return_to_preaction(arm=arm, read_live=read_live, validate_live=validate_live,
        record=record, model=model, hand_check=hand_check, report=recovery_report,
        clock=clock, sleep=sleep, planner=planner, timeout_s=timeout_s,
        command_origin=command_origin)
    return dict(status='planning_failure_recovered', completed=False, physical_grasp_verified=False,
                planning_failure_reason=str(rejection), control_released=False,
                holding_observation_pose=True, recovery=recovery)
