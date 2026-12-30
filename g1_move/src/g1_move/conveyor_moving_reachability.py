"""Bounded nominal future-path checks for a moving conveyor grasp.

No transport or motion commands. Timing is an explicit estimate, not a model of
real PD lag or a physical grasp claim. Existing joint limits and CAD remain in
force; a failed local IK search does not prove that every grasp is unreachable.
"""
from copy import deepcopy
import math
import time

import numpy as np

from .conveyor_grasp_planner import GraspStagePlanner, SearchBudgetExceeded
from .conveyor_sim import _rotation_error


def _positive(value, name, maximum=60.):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
            or not math.isfinite(value) or not 0. < value <= maximum):
        raise ValueError('Invalid '+name)
    return float(value)


def check_moving_reachability(model, plan, velocity_m_s, estimated_closure_delay_s, *,
                              estimated_alignment_delay_s=2., estimated_hand_close_s=.5,
                              estimated_high_follow_s=0.,
                              lift_duration_s=None, budget_s=6., min_wrist_margin_rad=.05):
    """Check high alignment/follow, descent, closure and decelerating 5 cm lift.

    ``plan.target_position_m`` is the grasp TCP at estimated coarse handoff,
    not the object center or the future close location. All geometry is AGV_link.
    The supplied delay is the original handoff-to-CLOSE duration, excluding
    any added high follow. A nonzero moving-only follow extends that delay;
    it does not replace descent time or move the coarse handoff anchor.
    For example, 9.5 seconds is a historical estimate, not guaranteed execution
    time. The returned path is diagnostic
    only and must not replace the feedback controller's trajectory.
    """
    base_delay = _positive(estimated_closure_delay_s, 'estimated closure delay')
    if (isinstance(estimated_high_follow_s, (bool, np.bool_))
            or not isinstance(estimated_high_follow_s, (int, float, np.number))
            or not math.isfinite(estimated_high_follow_s)
            or not 0. <= estimated_high_follow_s <= 5.):
        raise ValueError('Invalid estimated high follow duration')
    requested_follow = float(estimated_high_follow_s)
    alignment = _positive(estimated_alignment_delay_s, 'estimated alignment delay')
    alignment = min(alignment, base_delay*.5)
    closing = _positive(estimated_hand_close_s, 'estimated hand closing time')
    budget = _positive(budget_s, 'future check budget')
    if lift_duration_s is None:
        scale = _positive(getattr(model, 'motion_speed_scale', 1.), 'model motion speed scale')
        lift_duration_s = 2.5/scale
    lift_duration = _positive(lift_duration_s, 'lift duration')
    velocity = np.asarray(velocity_m_s, dtype=float)
    target = np.asarray(plan.get('target_position_m'), dtype=float)
    rotation = np.asarray(plan.get('target_rotation'), dtype=float)
    names = list(getattr(model, 'joint_names', []))
    path = np.asarray(plan.get('approach_joint_path'), dtype=float)
    caps = np.asarray(model.speed_caps, dtype=float)
    if (plan.get('status') != 'planned' or plan.get('frame_id') != 'AGV_link'
            or plan.get('joint_names') != names or not names
            or path.ndim != 2 or path.shape[1:] != (len(names),) or len(path) < 2
            or not np.isfinite(path).all() or target.shape != (3,) or not np.isfinite(target).all()
            or rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)
            or velocity.shape != (3,) or not np.isfinite(velocity).all()
            or abs(velocity[2]) > 1e-9 or np.linalg.norm(velocity) > .2+1e-9
            or caps.shape != (len(names),) or not np.isfinite(caps).all() or np.any(caps <= 0)
            or not isinstance(plan.get('start_positions'), dict)):
        raise ValueError('Invalid fixed-frame future grasp input')
    # A stationary belt retains the original path and timing even when a
    # moving-mode configuration supplied the follow duration.
    high_follow = requested_follow if np.linalg.norm(velocity[:2]) > 1e-9 else 0.
    delay = base_delay+high_follow
    # The taught overhead controller retains at least 5 cm relative height;
    # a lower nominal path endpoint must not make this probe omit that space.
    travel_height = (max(.05, _positive(plan.get('travel_height_over_grasp_tcp_m', .05),
                                       'planned travel height')) if high_follow else None)
    planner = GraspStagePlanner(model, budget_s=budget, min_wrist_margin_rad=min_wrist_margin_rad)
    started = time.monotonic()
    planner.deadline = started+budget
    planner.cache, planner.checks, planner.minimum = {}, 0, float('inf')
    planner.minimum_report, planner.last_failure = None, None
    initial = model.data.qpos.copy()
    original_closure = model._closure_fraction
    original_waist = {name: deepcopy(getattr(model, name)) for name in
                      ('waist_reference', '_held_waist_command') if hasattr(model, name)}
    future_close = target+velocity*delay
    lift_origin = future_close+velocity*closing
    # Also check the remaining horizontal deceleration after the nominal lift
    # duration. This reaches >99.9% of the policy's asymptotic 0.7 s translation.
    lift_horizon = max(lift_duration, .3+7*.4)

    def lift_point(elapsed):
        follow = min(elapsed, .3)+.4*(1-math.exp(-max(0., elapsed-.3)/.4))
        s = min(1., elapsed/lift_duration)
        return lift_origin+velocity*follow+np.array([0., 0., .05*s*s*(3-2*s)])

    answer = dict(status='search_failed', reason=None, candidate_id=plan.get('candidate_id'),
        frame_id='AGV_link', future_close_tcp_m=future_close.tolist(),
        future_lift_tcp_m=lift_point(lift_horizon).tolist(), velocity_m_s=velocity.tolist(),
        estimated_closure_delay_s=delay, estimated_alignment_delay_s=alignment,
        base_estimated_closure_delay_s=base_delay,
        requested_high_follow_s=requested_follow, estimated_high_follow_s=high_follow,
        estimated_hand_close_s=closing, estimated_lift_duration_s=lift_duration,
        checked_lift_follow_horizon_s=lift_horizon, timing_estimate_only=True,
        timing_scope='nominal_velocity_lower_bound_without_real_tracking_or_acceleration_guarantee',
        path_role='offline_feasibility_probe_not_execution_trajectory',
        physical_grasp_verified=False, checked_samples=0, budget_s=budget,
        minimum_joint_speed_duration_s=0.)
    stage = 'handoff'
    try:
        planner.fixed = model._resolve(plan['start_positions'])
        if isinstance(getattr(model, '_held_waist_command', None), dict):
            planner.fixed.update({n: v for n, v in model._held_waist_command.items() if n not in names})
        q = path[-1].copy()
        model.set_hand_closure(0.)
        if not planner._valid(q):
            answer['reason'] = 'future_handoff_cad_or_joint_limit'
            return answer
        pose = planner._pose_only(q)
        handoff = pose[:3, 3].copy()
        answer['handoff_tcp_m'] = handoff.tolist()
        if np.linalg.norm(_rotation_error(rotation, pose[:3, :3])) > .04:
            answer['reason'] = 'future_handoff_orientation_mismatch'
            return answer
        if handoff[2] < target[2]-.003:
            answer['reason'] = 'future_handoff_below_close_height'
            return answer
        last_position, last_time = handoff, 0.
        current_closure = 0.

        def check_point(position, stamp, fraction):
            nonlocal q, last_position, last_time, current_closure
            planner._check_budget()
            planner.last_failure = None
            if fraction != current_closure:
                model.set_hand_closure(fraction)
                planner.cache.clear()
                current_closure = fraction
            next_q = planner._ik(q, position, rotation, iterations=40)
            if next_q is None:
                return 'ik_search_failed'
            if np.max(np.abs(next_q-q)) > .35:
                return 'ik_branch_jump'
            dt = stamp-last_time
            required = float(np.max(np.abs(next_q-q)/caps))
            if required > dt+1e-6:
                return 'joint_speed_limit'
            if not planner._edge(q, next_q):
                return 'cad_or_joint_limit'
            margin = {}
            if not planner._accept_wrist_margins([q, next_q], margin):
                return margin['reason']
            # Every joint edge remains subject to the original CAD sampling;
            # check its FK corridor too, instead of trusting endpoints alone.
            count = max(1, int(np.ceil(np.max(np.abs(next_q-q))/.02)))
            for s in np.linspace(0., 1., count+1):
                planner._check_budget()
                actual = planner._pose_only(q+(next_q-q)*s)
                expected = last_position+(position-last_position)*s
                if (np.linalg.norm(actual[:3, 3]-expected) > .003
                        or np.linalg.norm(_rotation_error(rotation, actual[:3, :3])) > .04):
                    return 'joint_interpolation_left_cartesian_corridor'
            q, last_position, last_time = next_q, position, stamp
            answer['checked_samples'] += 1
            answer['minimum_joint_speed_duration_s'] += required
            return None

        def samples(duration, distance, minimum=1):
            return max(minimum, int(math.ceil(duration/.5)), int(math.ceil(distance/.01)))

        # High XY alignment, followed by a downward reference that continuously
        # translates with the conveyor. This is not a static vertical check at
        # the future endpoint: all intervening moving grasp poses are queried.
        stage = 'alignment'
        overhead = target.copy()
        overhead[2] = (max(handoff[2], target[2]+travel_height)
                       if high_follow else handoff[2])
        answer['high_follow_height_agv_m'] = float(overhead[2]) if high_follow else None
        count = samples(alignment, np.linalg.norm(overhead+velocity*alignment-handoff))
        for i in range(1, count+1):
            s = i/count
            t = alignment*s
            point = handoff+(overhead-handoff)*s+velocity*t
            reason = check_point(point, t, 0.)
            if reason:
                answer['reason'] = 'future_'+stage+'_'+reason
                return answer
        if high_follow:
            stage = 'high_follow'
            count = samples(high_follow, np.linalg.norm(velocity)*high_follow)
            for i in range(1, count+1):
                t = alignment+high_follow*i/count
                reason = check_point(overhead+velocity*t, t, 0.)
                if reason:
                    answer['reason'] = 'future_'+stage+'_'+reason
                    return answer
        stage = 'descent'
        descent_duration = base_delay-alignment
        count = samples(descent_duration, np.linalg.norm(velocity*descent_duration)
                        +abs(overhead[2]-target[2]))
        for i in range(1, count+1):
            s = i/count
            t = alignment+high_follow+descent_duration*s
            point = target+velocity*t
            point[2] = overhead[2]+(target[2]-overhead[2])*s
            reason = check_point(point, t, 0.)
            if reason:
                answer['reason'] = 'future_'+stage+'_'+reason
                return answer
        stage = 'closure'
        count = samples(closing, float(np.linalg.norm(velocity))*closing, minimum=10)
        for i in range(1, count+1):
            s = i/count
            reason = check_point(future_close+velocity*closing*s, delay+closing*s, s)
            if reason:
                answer['reason'] = 'future_'+stage+'_'+reason
                return answer
        stage = 'lift'
        count = samples(lift_horizon, float(np.linalg.norm(velocity))*.7+.05, minimum=10)
        for i in range(1, count+1):
            elapsed = lift_horizon*i/count
            reason = check_point(lift_point(elapsed), delay+closing+elapsed, 1.)
            if reason:
                answer['reason'] = 'future_'+stage+'_'+reason
                return answer
        answer.update(status='checked', reason='nominal_future_cartesian_stages_checked')
        return answer
    except SearchBudgetExceeded:
        answer.update(status='search_budget', reason='future_reachability_search_budget')
        return answer
    finally:
        answer.update(stage=stage, cad_queries=planner.checks, elapsed_s=time.monotonic()-started,
            minimum_cad_distance_m=planner.minimum if math.isfinite(planner.minimum) else None,
            minimum_pair=(planner.minimum_report or {}).get('minimum_pair'))
        if planner.last_failure is not None and answer['status'] != 'checked':
            failure = deepcopy(planner.last_failure)
            answer['failure_kind'] = failure['kind']
            answer['failed_joint_names'] = failure['joint_names']
            answer['failed_joint_positions_rad'] = failure['joint_positions_rad']
            if failure['kind'] == 'cad':
                report = failure['report']
                answer['failed_cad_report'] = {key: report[key] for key in (
                    'minimum_pair', 'minimum_distance_m', 'margin_m', 'failures',
                    'hand_closure_fraction') if key in report}
        model.set_hand_closure(original_closure)
        model.data.qpos[:] = initial
        for name, value in original_waist.items():
            setattr(model, name, value)
        model.sequence.core._forward()
