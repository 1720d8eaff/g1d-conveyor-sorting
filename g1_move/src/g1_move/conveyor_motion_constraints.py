"""Local avoidance for already registered structural CAD pairs.

These velocity constraints anticipate the existing collision rejection. They
never replace its nonlinear full-scene check or change its hard margin.
"""
from __future__ import annotations

import math

import numpy as np


WARNING_DISTANCE_M = .010
TARGET_DISTANCE_M = .004
DISTANCE_GAIN_S_INV = 2.
IK_REGULARIZATION = 1e-4
WAIST_PREFERENCE_WEIGHT = 1e-4


def solve_tracking_velocity(jacobian, desired_twist, lower, upper, gradients=(), minimum_rates=(),
                            *, waist_index=None, waist_preference=0.,
                            regularization=IK_REGULARIZATION,
                            waist_weight=WAIST_PREFERENCE_WEIGHT, preserve_task_for_waist=False):
    """Jointly minimize world TCP error with a weak waist-speed preference.

    Position and weighted orientation rows are supplied by the caller. Both
    regularizers use the previous IK damping scale; the waist preference can
    select redundant motion without imposing a fixed waist velocity. Box and
    CAD constraints are solved together around the unconstrained task optimum.
    Opt-in ``preserve_task_for_waist`` first solves the TCP task without a
    heading term, then changes only its nullspace under the same constraints.
    """
    jacobian, desired_twist = np.asarray(jacobian, dtype=float), np.asarray(desired_twist, dtype=float)
    if (jacobian.ndim != 2 or not jacobian.shape[1]
            or desired_twist.shape != (jacobian.shape[0],)
            or not np.isfinite(jacobian).all() or not np.isfinite(desired_twist).all()
            or not math.isfinite(regularization) or regularization <= 0
            or not math.isfinite(waist_weight) or waist_weight < 0
            or not math.isfinite(waist_preference)):
        raise ValueError('Invalid tracking velocity objective')
    n = jacobian.shape[1]
    if waist_index is not None and (not isinstance(waist_index, int) or not 0 <= waist_index < n):
        raise ValueError('Invalid waist velocity index')
    hessian = jacobian.T@jacobian + regularization*np.eye(n)
    linear = jacobian.T@desired_twist
    if waist_index is not None and not preserve_task_for_waist:
        hessian[waist_index, waist_index] += waist_weight
        linear[waist_index] += waist_weight*waist_preference
    nominal = np.linalg.solve(hessian, linear)
    velocity, report = project_bounded_velocity(nominal, hessian, lower, upper,
                                                gradients, minimum_rates)
    if velocity is not None and waist_index is not None and preserve_task_for_waist:
        velocity, secondary = _waist_in_tcp_nullspace(jacobian, velocity, lower, upper,
            gradients, minimum_rates, waist_index, waist_preference, waist_weight, regularization)
        report['waist_secondary'] = secondary
    report.update(objective=('world_tcp_twist_then_nullspace_waist' if preserve_task_for_waist
                             else 'world_tcp_twist_with_soft_waist_preference'), dof_count=n,
                  regularization=regularization, waist_preference_weight=waist_weight,
                  waist_preference_rad_s=waist_preference if waist_index is not None else None,
                  unconstrained_velocity_rad_s=nominal.tolist())
    if velocity is not None:
        residual = jacobian@velocity-desired_twist
        report.update(task_residual=residual.tolist(), task_residual_norm=float(np.linalg.norm(residual)),
                      velocity_rad_s=velocity.tolist())
        if waist_index is not None:
            report['waist_velocity_rad_s'] = float(velocity[waist_index])
    return velocity, report


def _waist_in_tcp_nullspace(jacobian, primary, lower, upper, gradients, minimum_rates,
                             waist_index, preference, weight, regularization):
    """Change only redundancy; retain the primary solution's exact J qdot.

    Joint bounds and existing CAD velocity inequalities also constrain the
    nullspace problem. Failure of this optional objective retains the feasible
    primary solution instead of spending Cartesian accuracy on heading.
    """
    _, singular, right = np.linalg.svd(jacobian, full_matrices=True)
    tolerance = max(jacobian.shape)*max(1., singular[0] if len(singular) else 0.)*1e-10
    rank = int(np.count_nonzero(singular > tolerance))
    basis = right[rank:].T
    report = dict(method='exact_tcp_nullspace_secondary', applied=False,
                  task_velocity_change_norm=0., nullspace_dofs=basis.shape[1])
    if not basis.shape[1] or weight == 0:
        return primary, dict(report, reason='no_tcp_nullspace' if not basis.shape[1] else 'zero_secondary_weight')
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    gradient = np.asarray(gradients, dtype=float).reshape(-1, len(primary))
    rates = np.asarray(minimum_rates, dtype=float).reshape(-1)
    row = basis[waist_index]
    hessian = regularization*np.eye(basis.shape[1])+weight*np.outer(row, row)
    nominal = np.linalg.solve(hessian, weight*row*(preference-primary[waist_index]))
    inequalities = np.vstack((gradient@basis, basis, -basis))
    bounds = np.r_[rates-gradient@primary, lower-primary, primary-upper]
    radius = max(1e-9, float(np.linalg.norm(upper-lower)))
    correction, solver = project_bounded_velocity(nominal, hessian,
        np.full(basis.shape[1], -radius), np.full(basis.shape[1], radius), inequalities, bounds)
    report['solver'] = solver
    if correction is None:
        return primary, dict(report, reason='secondary_constraint_search_failed_primary_retained')
    candidate = primary+basis@correction
    change = float(np.linalg.norm(jacobian@(candidate-primary)))
    if (change > 1e-8 or np.any(candidate < lower-1e-8) or np.any(candidate > upper+1e-8)
            or np.any(gradient@candidate < rates-1e-8)):
        return primary, dict(report, reason='secondary_verification_failed_primary_retained')
    return candidate, dict(report, applied=True, reason='tcp_velocity_preserved',
                            task_velocity_change_norm=change)


def project_bounded_velocity(nominal, hessian, lower, upper, gradients=(), minimum_rates=(),
                             *, tolerance=1e-8, max_iterations=200):
    """Project in the IK metric, retaining box bounds and all halfspaces.

    A feasible-start primal active-set method solves each equality-constrained
    subproblem in a nullspace basis and removes constraints with negative dual
    multipliers. This avoids slow alternating projections in an ill-conditioned
    IK metric. Unknown feasibility or convergence failure never permits motion.
    """
    nominal = np.asarray(nominal, dtype=float)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    hessian = np.asarray(hessian, dtype=float)
    n = len(nominal) if nominal.ndim == 1 else 0
    if (not n or lower.shape != (n,) or upper.shape != (n,) or hessian.shape != (n, n)
            or not all(np.isfinite(x).all() for x in (nominal, lower, upper, hessian))
            or np.any(lower > upper) or not np.allclose(hessian, hessian.T, rtol=0., atol=1e-10)
            or not math.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1):
        raise ValueError('Invalid bounded velocity projection inputs')
    np.linalg.cholesky(hessian)
    gradients = np.asarray(gradients, dtype=float).reshape(-1, n)
    minimum_rates = np.asarray(minimum_rates, dtype=float).reshape(-1)
    if len(gradients) != len(minimum_rates) or not np.isfinite(gradients).all() or not np.isfinite(minimum_rates).all():
        raise ValueError('Invalid distance-gradient constraints')
    report = dict(method='bounded_ik_metric_primal_active_set', feasible=False,
                  feasibility='unknown', optimal=False,
                  constraint_count=len(gradients), iterations=0, changed=False,
                  released_constraint_count=0)
    # A cheap exact necessary feasibility check also catches zero Jacobians.
    support = np.where(gradients >= 0., upper, lower)
    if np.any(np.sum(gradients*support, axis=1) < minimum_rates-1e-12):
        return None, {**report, 'feasibility': 'proven_infeasible',
                      'reason': 'distance_constraint_exceeds_joint_bounds'}
    rows = np.vstack((gradients, np.eye(n), -np.eye(n)))
    limits = np.r_[minimum_rates, lower, -upper]
    norms = np.linalg.norm(rows, axis=1)
    keep = norms > 1e-12
    rows, limits = rows[keep]/norms[keep, None], limits[keep]/norms[keep]
    condition = float(np.linalg.cond(hessian))
    report['metric_condition_number'] = condition
    if not math.isfinite(condition) or condition > 1e12:
        return None, {**report, 'reason': 'ill_conditioned_projection_metric'}

    # Finding a feasible start is independent of the IK metric. In the usual
    # above-target-clearance case zero velocity is already feasible. Outward
    # recovery constraints may need a short Euclidean halfspace projection.
    velocity = np.clip(np.zeros(n), lower, upper)
    for phase_iteration in range(max_iterations*5):
        violation = limits-rows@velocity
        if np.max(violation) <= tolerance:
            break
        for row, limit in zip(rows, limits):
            velocity += max(0., limit-row@velocity)*row  # Rows have unit norm.
    report['feasible_start_iterations'] = phase_iteration
    if np.max(limits-rows@velocity) > tolerance:
        return None, {**report, 'reason': 'feasible_start_not_found',
                      'maximum_normalized_violation': float(np.max(limits-rows@velocity))}
    report['feasibility'] = 'feasible'

    working = []

    def add_independent(index):
        if index in working:
            return True
        candidate = rows[[*working, index]]
        if np.linalg.matrix_rank(candidate, tol=1e-10) <= len(working):
            return False
        working.append(index)
        return True

    for index in np.flatnonzero(np.abs(rows@velocity-limits) <= tolerance):
        add_independent(int(index))
    for iteration in range(max_iterations):
        report['iterations'] = iteration+1
        gradient = hessian@(velocity-nominal)
        if working:
            _, _, right = np.linalg.svd(rows[working], full_matrices=True)
            nullspace = right[len(working):].T
        else:
            nullspace = np.eye(n)
        if nullspace.shape[1]:
            reduced = nullspace.T@hessian@nullspace
            direction = -nullspace@np.linalg.solve(reduced, nullspace.T@gradient)
        else:
            direction = np.zeros(n)
        if np.linalg.norm(direction, ord=np.inf) <= tolerance:
            multipliers = (np.linalg.lstsq(rows[working].T, gradient, rcond=None)[0]
                           if working else np.empty(0))
            if not working or np.min(multipliers) >= -tolerance:
                stationarity = gradient-(rows[working].T@multipliers if working else 0.)
                report.update(stationarity_residual=float(np.linalg.norm(stationarity, ord=np.inf)),
                              minimum_active_multiplier=float(np.min(multipliers)) if working else None,
                              active_constraint_count=len(working))
                if report['stationarity_residual'] <= tolerance:
                    report['optimal'] = True
                    break
                return None, {**report, 'reason': 'active_set_stationarity_not_verified'}
            # Releasing a negative-multiplier constraint permits further
            # objective descent; merely solving all positive historical duals
            # together can leave an incorrect working set permanently stuck.
            working.pop(int(np.argmin(multipliers)))
            report['released_constraint_count'] += 1
            continue

        slack, rates = rows@velocity-limits, rows@direction
        alpha, blocking = 1., None
        for index in range(len(rows)):
            if index in working or rates[index] >= -1e-12:
                continue
            boundary = max(0., slack[index])/(-rates[index])
            if boundary < alpha:
                alpha, blocking = boundary, index
        velocity += alpha*direction
        if (not np.isfinite(velocity).all()
                or np.max(limits-rows@velocity) > tolerance):
            return None, {**report, 'reason': 'active_set_numerical_feasibility_failure'}
        if blocking is not None and not add_independent(blocking):
            return None, {**report, 'reason': 'active_set_degenerate_blocking_constraint'}
    if not report['optimal']:
        return None, {**report, 'reason': 'active_set_iteration_limit',
                      'maximum_normalized_violation': float(max(0., np.max(limits-rows@velocity)))}
    # Exact clipping cannot silently invalidate a near-active halfspace: verify
    # the final candidate again after clipping before returning it to the caller.
    velocity = np.clip(velocity, lower, upper)
    violation = float(max(0., np.max(limits-rows@velocity)))
    report.update(maximum_normalized_violation=violation,
                  changed=bool(np.linalg.norm(velocity-nominal) > tolerance))
    if not np.isfinite(velocity).all() or violation > tolerance:
        return None, {**report, 'optimal': False, 'reason': 'final_velocity_constraints_not_verified'}
    return velocity, {**report, 'feasible': True, 'reason': 'all_velocity_constraints_satisfied'}


def registered_mesh_velocity_constraints(clearance, data, dofs):
    """Read current registered CAD gaps and their point-Jacobian gradients.

    Every registered pair is queried directly, including before a sphere proxy
    overlaps. Only the robot CAD and proprioceptive configuration are inputs.
    The supplied DOFs may include a separately chosen waist velocity.
    """
    from .conveyor_clearance import STRUCTURAL_SELF_PAIRS
    from .control_model import mujoco

    model = clearance.model
    dofs = np.asarray(dofs, dtype=int)
    if dofs.ndim != 1 or len(dofs) == 0 or np.any(dofs < 0) or np.any(dofs >= model.nv):
        raise ValueError('Invalid robot DOFs for mesh distance gradient')
    if not clearance.margin < TARGET_DISTANCE_M < WARNING_DISTANCE_M:
        raise ValueError('Active avoidance must preserve the existing hard margin')
    constraints, inspected = [], []
    for first, second in STRUCTURAL_SELF_PAIRS.values():
        evidence = clearance._structural_evidence(data, first, second)
        if evidence.get('error') or evidence.get('minimum_distance_m') is None:
            raise ValueError('Registered CAD clearance unavailable: '+str(evidence.get('error', evidence.get('reason'))))
        inspected.append(dict(links=[first, second], minimum_distance_m=evidence['minimum_distance_m']))
        for pair in evidence['geom_distances']:
            gap = float(pair['signed_distance_m'])
            if not math.isfinite(gap) or gap <= clearance.margin:
                raise ValueError('Registered CAD is at/below the unchanged hard clearance margin')
            if gap > WARNING_DISTANCE_M:
                continue
            segment = np.asarray(pair['nearest_segment_m'], dtype=float)
            if segment.shape != (6,) or not np.isfinite(segment).all():
                raise ValueError('Near CAD pair has no valid nearest points')
            first_point, second_point = segment[:3], segment[3:]
            separation = second_point-first_point
            norm = float(np.linalg.norm(separation))
            if norm <= 1e-12:
                raise ValueError('Near CAD pair has a degenerate separation normal')
            first_jac, second_jac = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            first_geom, second_geom = pair['first_geom_id'], pair['other_geom_id']
            mujoco.mj_jac(model, data, first_jac, None, first_point, int(model.geom_bodyid[first_geom]))
            mujoco.mj_jac(model, data, second_jac, None, second_point, int(model.geom_bodyid[second_geom]))
            gradient = (separation/norm) @ (second_jac-first_jac)[:, dofs]
            if not np.isfinite(gradient).all():
                raise ValueError('Non-finite CAD distance gradient')
            constraints.append(dict(links=[first, second], first_geom_id=first_geom,
                other_geom_id=second_geom, distance_m=gap, nearest_segment_m=segment.tolist(),
                gradient=gradient, minimum_rate_m_s=-DISTANCE_GAIN_S_INV*(gap-TARGET_DISTANCE_M)))
    return constraints, dict(warning_distance_m=WARNING_DISTANCE_M, target_distance_m=TARGET_DISTANCE_M,
                            hard_margin_m=clearance.margin, gain_s_inv=DISTANCE_GAIN_S_INV,
                            inspected_pairs=inspected, active_constraint_count=len(constraints))
