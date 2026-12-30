"""Offline, collision-checked transfer of a held cube to a sorting region.

This planner reads a completed contact-simulation lift. It never advances the
episode, opens the hand, or commands hardware. A valid endpoint alone is not a
plan: every returned joint segment is checked at intermediate configurations.
"""
from __future__ import annotations

import math

import numpy as np

from .conveyor_sequence import evaluate_collision_policy, held_cube_world_collisions
from .conveyor_sim import _rotation_error, motion_speed_limits, mujoco
from .conveyor_dynamic_model import STATIC_RIGHT_PAIRS
from .joints import LEFT_JOINTS, RIGHT_JOINTS


JOINT_NAMES = ('torso_Joint', *LEFT_JOINTS)
POSITION_TOLERANCE_M = .003
ORIENTATION_TOLERANCE_RAD = math.radians(5.)
CARTESIAN_STEP_M = .015
JOINT_CHECK_STEP_RAD = .03
RELEASE_SETTLE_S = .2
SORTING_STATIC_RIGHT_PAIRS = frozenset(
    pair for pair in STATIC_RIGHT_PAIRS
    if 'right_rh56h1_collision_link' in pair
    and (('LZ_mt_Link' in pair) or ('LZ_it_Link' in pair)))


def evaluate_sorting_collision(raw, baseline, *, model, data, right_reference):
    """Apply only the established stationary-right-hand/column CAD exceptions.

    The raw proxy and narrow-phase findings remain in the report. The exception
    changes the sorting-phase decision only while every parked right-arm joint
    exactly matches the reference recorded at the start of transfer.
    """
    report = evaluate_collision_policy(raw, baseline)
    try:
        stationary = (set(right_reference) == set(RIGHT_JOINTS)
            and all(np.isfinite(float(right_reference[name])) and
                    abs(float(data.qpos[model.joint(name).qposadr[0]])-
                        float(right_reference[name])) <= 1e-9
                    for name in RIGHT_JOINTS))
    except (AttributeError, TypeError, ValueError, KeyError):
        stationary = False
    waived_self, waived_mesh = [], []
    if stationary:
        for hit in report['new_or_worsened_self_collisions']:
            if frozenset(hit.get('links', ())) in SORTING_STATIC_RIGHT_PAIRS:
                waived_self.append(hit)
        for hit in report.get('mesh_blocking_collisions', []):
            if (hit.get('kind') == 'self'
                    and frozenset((hit.get('hand'), hit.get('obstacle')))
                    in SORTING_STATIC_RIGHT_PAIRS):
                waived_mesh.append(hit)
    report['new_or_worsened_self_collisions'] = [hit for hit in
        report['new_or_worsened_self_collisions'] if hit not in waived_self]
    report['mesh_blocking_collisions'] = [hit for hit in
        report.get('mesh_blocking_collisions', []) if hit not in waived_mesh]
    report['motion_blocked'] = bool(report.get('motion_world_collisions',
        report['world_collisions']) or report['new_or_worsened_self_collisions']
        or report['mesh_blocking_collisions'])
    report['sorting_static_right_exception'] = dict(
        source='conveyor_dynamic_model.STATIC_RIGHT_PAIRS',
        stationary_right_joint_guard_passed=bool(stationary),
        exact_approved_pairs=sorted(sorted(pair) for pair in SORTING_STATIC_RIGHT_PAIRS),
        waived_proxy_self_collisions=waived_self,
        waived_mesh_collisions=waived_mesh,
        raw_findings_preserved=True,
        scope='sorting transfer only; no change to grasp-stage collision policy')
    return report


def _failure(reason, diagnostics=None):
    return dict(ok=False, reason=reason, joint_names=list(JOINT_NAMES), joint_path=[],
                times_s=[], release_cube_center_m=None, tcp_goal_m=None,
                fixed_rotation=None, diagnostics=diagnostics or {})


def _ik(model, data, site, addresses, dofs, lower, upper, seed, target, rotation):
    q = np.clip(np.asarray(seed, dtype=float).copy(), lower, upper)
    for iteration in range(120):
        data.qpos[addresses] = q
        mujoco.mj_forward(model, data)
        position_error = target-data.site_xpos[site]
        angular_error = _rotation_error(rotation, data.site_xmat[site].reshape(3, 3))
        if (np.linalg.norm(position_error) <= POSITION_TOLERANCE_M
                and np.linalg.norm(angular_error) <= math.radians(3.)):
            return q
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, site)
        jacobian = np.vstack((jp[:, dofs], .16*jr[:, dofs]))
        error = np.r_[position_error, .16*angular_error]
        damping = .012 if np.linalg.norm(error) < .05 else .03
        try:
            step = jacobian.T @ np.linalg.solve(
                jacobian@jacobian.T + damping*damping*np.eye(6), error)
        except np.linalg.LinAlgError:
            return None
        step /= max(1., float(np.max(np.abs(step)))/.18)
        old_norm = float(np.linalg.norm(error))
        improved = False
        for scale in (1., .5, .25, .125, .0625):
            trial = np.clip(q+scale*step, lower, upper)
            data.qpos[addresses] = trial
            mujoco.mj_forward(model, data)
            residual = np.r_[target-data.site_xpos[site],
                             .16*_rotation_error(rotation, data.site_xmat[site].reshape(3, 3))]
            if float(np.linalg.norm(residual)) + 1e-8 < old_norm:
                q, improved = trial, True
                break
        if not improved:
            return None
    return None


def _seeds(start, lower, upper):
    """Deterministic waist branches; the six remaining arm values stay local."""
    yield np.asarray(start, dtype=float).copy()
    for waist in (0., -.35, .35, -.7, .7, -1.1, 1.1):
        trial = np.asarray(start, dtype=float).copy()
        trial[0] = np.clip(waist, lower[0], upper[0])
        if abs(trial[0]-start[0]) > 1e-5:
            yield trial


def _cartesian_targets(start_cube, goal_cube, along, outward):
    delta = goal_cube-start_cube
    routes = [('direct', [start_cube, goal_cube])]
    along_component = along*float(delta@along)
    outward_component = outward*float(delta@outward)
    # Enter the far-side placement lane before its final along-belt motion.
    # This can keep the hand clear of the belt edge during a long transfer.
    for fraction in (.65, .8):
        middle = start_cube+outward_component+fraction*along_component
        middle[2] = goal_cube[2]
        routes.append((f'enter_lane_{fraction:g}', [start_cube, middle, goal_cube]))
    for name, component in (('along_then_outward', along_component),
                            ('outward_then_along', outward_component)):
        middle = start_cube+component
        middle[2] = goal_cube[2]
        routes.append((name, [start_cube, middle, goal_cube]))
    for name, anchors in routes:
        points = [anchors[0]]
        for first, last in zip(anchors, anchors[1:]):
            count = max(1, int(math.ceil(float(np.linalg.norm(last-first))/CARTESIAN_STEP_M)))
            points.extend(first+(last-first)*fraction/count for fraction in range(1, count+1))
        yield name, points


def plan_sorting_transfer(sequence, zone):
    """Return a fully checked 8-DOF path or an explicit failure with no path.

    The cube is treated as rigid relative to the current virtual TCP for this
    offline geometric plan. Contact retention during motion is not simulated.
    """
    completed_lift = (getattr(sequence, 'status', None) == 'finished'
                      and getattr(sequence, 'terminal_reason', None) in
                      ('lifted_contact', 'lifted_proxy'))
    transfer_handoff = (getattr(sequence, 'status', None) == 'running'
                        and getattr(sequence, 'stage', None) == 'planning_transfer'
                        and getattr(sequence, 'terminal_reason', None) is None)
    if (not (completed_lift or transfer_handoff)
            or getattr(sequence, '_captured', False) is not True
            or getattr(sequence, '_lift_completed', False) is not True):
        return _failure('lift_not_completed')
    if (not isinstance(zone, dict) or zone.get('id') not in ('yellow', 'green')
            or zone.get('frame') != 'fixed_world_at_reset'):
        return _failure('invalid_sorting_zone')
    try:
        center = np.asarray(zone['center_world_m'], dtype=float)
        zone_size = np.asarray(zone['size_m'], dtype=float)
        table_z = float(zone['surface_height_world_m'])
        min_bottom_z = float(zone['release_cube_bottom_world_m'])
        if (center.shape != (3,) or zone_size.shape != (2,)
                or not np.isfinite(center).all() or not np.isfinite(zone_size).all()
                or np.any(zone_size <= 0.)
                or not np.isfinite([table_z, min_bottom_z]).all()
                or min_bottom_z < table_z):
            return _failure('invalid_sorting_zone')
    except (KeyError, TypeError, ValueError):
        return _failure('invalid_sorting_zone')

    core, model = sequence.core, sequence.model
    original_data = sequence.data
    data = mujoco.MjData(model)
    data.qpos[:] = original_data.qpos
    data.qvel[:] = original_data.qvel
    mujoco.mj_forward(model, data)
    site = core.site
    joints = [model.joint(name).id for name in JOINT_NAMES]
    addresses = np.asarray([model.jnt_qposadr[joint] for joint in joints], dtype=int)
    dofs = np.asarray([model.jnt_dofadr[joint] for joint in joints], dtype=int)
    lower, upper = model.jnt_range[joints, 0], model.jnt_range[joints, 1]
    start_q = data.qpos[addresses].copy()
    start_tcp = data.site_xpos[site].copy()
    fixed_rotation = data.site_xmat[site].reshape(3, 3).copy()
    cube = np.asarray(core.cube, dtype=float).copy()
    cube_rotation = np.asarray(sequence._cube_rotation, dtype=float).copy()
    if (cube.shape != (3,) or cube_rotation.shape != (3, 3)
            or not np.isfinite(cube).all() or not np.isfinite(cube_rotation).all()):
        return _failure('invalid_held_cube_pose')
    object_in_tcp = fixed_rotation.T@(cube-start_tcp)
    object_rotation_in_tcp = fixed_rotation.T@cube_rotation
    half_height = float(np.sum(np.abs(cube_rotation[2, :]))*.025)
    goal_cube = np.array([center[0], center[1], max(cube[2], min_bottom_z+half_height)])
    goal_tcp = goal_cube-fixed_rotation@object_in_tcp
    if held_cube_world_collisions(cube, cube_rotation, core.boxes):
        return _failure('held_cube_start_collision')

    arm_cap, waist_cap = motion_speed_limits(sequence.config)
    speed_caps = np.r_[waist_cap, np.full(7, arm_cap)]
    along, outward = np.asarray(core.long_axis), np.asarray(core.normal)
    attempts = []
    right_reference = {name: float(original_data.qpos[model.joint(name).qposadr[0]])
                       for name in RIGHT_JOINTS}
    sequence.data, core.data = data, data
    try:
        last_rejection = None
        def assess(q, desired_tcp=None):
            nonlocal last_rejection
            if (not np.isfinite(q).all() or np.any(q < lower-1e-9)
                    or np.any(q > upper+1e-9)):
                return 'joint_limit', None
            data.qpos[addresses] = q
            mujoco.mj_forward(model, data)
            tcp = data.site_xpos[site].copy()
            rotation = data.site_xmat[site].reshape(3, 3).copy()
            angle = float(np.linalg.norm(_rotation_error(fixed_rotation, rotation)))
            if angle > ORIENTATION_TOLERANCE_RAD:
                return 'tcp_orientation', None
            if desired_tcp is not None and np.linalg.norm(tcp-desired_tcp) > .01:
                return 'cartesian_deviation', None
            collision = evaluate_sorting_collision(sequence._check_collisions(), sequence.baseline,
                model=model, data=data, right_reference=right_reference)
            exception = collision['sorting_static_right_exception']
            waived = bool(exception['waived_proxy_self_collisions']
                          or exception['waived_mesh_collisions'])
            if collision['motion_blocked']:
                last_rejection = dict(tcp_m=tcp.tolist(),
                    world=[(item.get('link'), item.get('obstacle')) for item in
                           collision.get('motion_world_collisions', [])[:3]],
                    self_pairs=[item.get('links') for item in
                                collision.get('new_or_worsened_self_collisions', [])[:3]],
                    mesh=[item.get('reason') for item in
                          collision.get('mesh_blocking_collisions', [])[:3]])
                return 'robot_collision', None
            held_center = tcp+rotation@object_in_tcp
            held_rotation = rotation@object_rotation_in_tcp
            if held_cube_world_collisions(held_center, held_rotation, core.boxes):
                return 'held_cube_collision', None
            return None, dict(tcp=tcp, cube=held_center, rotation=rotation,
                              stationary_right_cad_waived=waived)

        reason, first_state = assess(start_q)
        if reason is not None:
            return _failure('invalid_transfer_start_'+reason)

        # Endpoint IK is a cheap necessary check; route acceptance still
        # requires every Cartesian waypoint and every intervening joint sample.
        end_solutions = []
        for seed in _seeds(start_q, lower, upper):
            solution = _ik(model, data, site, addresses, dofs, lower, upper,
                           seed, goal_tcp, fixed_rotation)
            if solution is None:
                continue
            reason, _ = assess(solution, goal_tcp)
            if reason is None and not any(np.linalg.norm(solution-old) < .05 for old in end_solutions):
                end_solutions.append(solution)
        if not end_solutions:
            return _failure('release_pose_unreachable_or_colliding',
                            {'endpoint_seed_count': 8})

        for route_name, cube_targets in _cartesian_targets(cube, goal_cube, along, outward):
            for endpoint in end_solutions[:4]:
                checked_q = [start_q.copy()]
                checked_state = [first_state]
                route_reason = None
                for index, desired_cube in enumerate(cube_targets[1:], 1):
                    desired_tcp = desired_cube-fixed_rotation@object_in_tcp
                    previous = checked_q[-1]
                    progress = index/(len(cube_targets)-1)
                    guided = previous.copy()
                    guided[0] += np.clip(endpoint[0]-guided[0], -.12, .12)*progress
                    seeds = [previous, guided]
                    if index == len(cube_targets)-1:
                        seeds.append(endpoint)
                    accepted = None
                    for seed in seeds:
                        candidate = _ik(model, data, site, addresses, dofs, lower,
                                        upper, seed, desired_tcp, fixed_rotation)
                        if candidate is None:
                            continue
                        segments = max(1, int(math.ceil(float(np.max(np.abs(candidate-previous)))
                                                        /JOINT_CHECK_STEP_RAD)))
                        intermediate = []
                        prior_tcp = checked_state[-1]['tcp']
                        valid = True
                        for fraction in range(1, segments+1):
                            q = previous+(candidate-previous)*fraction/segments
                            expected = prior_tcp+(desired_tcp-prior_tcp)*fraction/segments
                            reason, state = assess(q, expected)
                            if reason is not None:
                                route_reason, valid = reason, False
                                break
                            intermediate.append((q.copy(), state))
                        if valid:
                            accepted = intermediate
                            break
                    if accepted is None:
                        route_reason = route_reason or 'ik_no_continuous_branch'
                        break
                    route_reason = None
                    for q, state in accepted:
                        checked_q.append(q)
                        checked_state.append(state)
                if route_reason is not None:
                    attempts.append(dict(route=route_name, reason=route_reason,
                                         checked_points=len(checked_q),
                                         last_rejection=last_rejection if route_reason == 'robot_collision' else None))
                    continue
                final = checked_state[-1]
                if np.linalg.norm(final['cube']-goal_cube) > POSITION_TOLERANCE_M:
                    attempts.append(dict(route=route_name, reason='release_position_error',
                                         checked_points=len(checked_q)))
                    continue
                final_cube_rotation = final['rotation']@object_rotation_in_tcp
                placement_axes = (outward, along)
                footprint_margins = [float(zone_size[index]/2
                    - abs((final['cube']-center)@axis)
                    - np.sum(np.abs(axis@final_cube_rotation)*.025))
                    for index, axis in enumerate(placement_axes)]
                if min(footprint_margins) < 0.:
                    attempts.append(dict(route=route_name,
                        reason='release_footprint_exceeds_zone',
                        footprint_margin_m=footprint_margins,
                        checked_points=len(checked_q)))
                    continue
                times = [0.]
                for left, right, left_state, right_state in zip(
                        checked_q, checked_q[1:], checked_state, checked_state[1:]):
                    joint_time = float(np.max(np.abs(right-left)/speed_caps))
                    cartesian_time = float(np.linalg.norm(right_state['tcp']-left_state['tcp'])/.06)
                    times.append(times[-1]+max(.02, joint_time, cartesian_time))
                # Hold the hand motionless above the region before opening so
                # planned TCP velocity at the release command is zero.
                checked_q.append(checked_q[-1].copy())
                times.append(times[-1]+RELEASE_SETTLE_S)
                return dict(ok=True, reason=None, joint_names=list(JOINT_NAMES),
                            joint_path=[q.tolist() for q in checked_q], times_s=times,
                            release_cube_center_m=final['cube'].tolist(),
                            tcp_goal_m=goal_tcp.tolist(), fixed_rotation=fixed_rotation.tolist(),
                            diagnostics=dict(method='offline_8dof_cartesian_ik_checked_interpolation',
                                route=route_name, endpoint_ik_solutions=len(end_solutions),
                                checked_joint_states=len(checked_q),
                                target_cube_center_m=goal_cube.tolist(),
                                minimum_release_bottom_world_m=min_bottom_z,
                                rotated_cube_half_height_m=half_height,
                                release_position_error_m=float(np.linalg.norm(final['cube']-goal_cube)),
                                release_orientation_error_deg=float(np.degrees(np.linalg.norm(
                                    _rotation_error(fixed_rotation, final['rotation'])))),
                                whole_cube_inside_zone_at_release=True,
                                footprint_margin_m=footprint_margins,
                                release_settle_s=RELEASE_SETTLE_S,
                                planned_tcp_velocity_at_release_m_s=0.,
                                held_cube_assumption='rigid_offset_from_current_simulated_tcp',
                                stationary_right_cad_exception=dict(
                                    source='conveyor_dynamic_model.STATIC_RIGHT_PAIRS',
                                    exact_pairs=sorted(sorted(pair) for pair in SORTING_STATIC_RIGHT_PAIRS),
                                    right_joint_reference=right_reference,
                                    checked_states_with_waiver=sum(
                                        state['stationary_right_cad_waived']
                                        for state in checked_state)),
                                physical_execution_verified=False))
        return _failure('no_collision_free_continuous_transfer',
                        dict(endpoint_ik_solutions=len(end_solutions), attempts=attempts))
    finally:
        sequence.data, core.data = original_data, original_data
