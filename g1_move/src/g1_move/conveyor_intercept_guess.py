"""Current-start timing guesses, never feasibility or execution trajectories.

The entry search starts before waist watching. Its old duration can therefore
be a poor future-target seed. Recompute only the kinematic coarse path here;
the normal planner still checks the measured seam, every CAD stage, the moving
suffix, and the latest observation before any arm command can start.
"""
import math
import time
from copy import deepcopy

import numpy as np

from .conveyor_grasp_planner import GraspStagePlanner, SearchBudgetExceeded
from .conveyor_intercept_timing import _estimate_coarse_path, _moving_calibration


class _KinematicTimingProbe(GraspStagePlanner):
    """Reuse IK/corridor arithmetic without claiming collision validity."""

    def _edge(self, a, b):
        self._check_budget()
        rows = np.asarray([a, b], dtype=float)
        if (not np.isfinite(rows).all() or np.any(rows < self.model.lower)
                or np.any(rows > self.model.upper)):
            raise ValueError('timing_guess_joint_limits')
        return True

    def _valid(self, q):
        # A timing probe must never enter the full search or OMPL fallback.
        raise RuntimeError('timing_probe_is_not_a_validity_checker')


def _kinematic_approach(model, positions, command_positions, candidate, options, deadline,
                        *, seed_plan=None):
    # _resolve/_command initialize held-waist bindings on first use. A timing
    # estimate must not commit those bindings, even when IK or validation fails.
    bindings = {name: deepcopy(getattr(model, name)) for name in
                ('waist_reference', '_held_waist_command') if hasattr(model, name)}
    try:
        return _kinematic_approach_impl(model, positions, command_positions, candidate,
                                       options, deadline, seed_plan=seed_plan)
    finally:
        for name, value in bindings.items():
            setattr(model, name, value)


def _kinematic_approach_impl(model, positions, command_positions, candidate, options, deadline,
                             *, seed_plan=None):
    probe = _KinematicTimingProbe(model, budget_s=1., **options)
    probe.deadline = deadline
    probe.fixed = model._resolve(positions)
    probe.fixed.update({n: v for n, v in model._command(command_positions).items()
                        if n not in probe.joint_names})
    seed = np.asarray([positions[n] for n in probe.joint_names], dtype=float)
    if seed_plan is not None:
        # The already discovered branch is a numerical hint only. The current
        # measured/command start still supplies the entire approach connection.
        _, seed = probe._numerical_plan_seed(seed_plan, [candidate])
        probe._waist_branch_constraint = probe._numerical_plan_constraint(seed_plan, seed)
    command = np.asarray([command_positions[n] for n in probe.joint_names], dtype=float)
    point, rotation = np.asarray(candidate['position_m']), np.asarray(candidate['rotation'])
    if (point.shape != (3,) or not np.isfinite(point).all()
            or rotation.shape != (3, 3) or not np.isfinite(rotation).all()):
        raise ValueError('timing_guess_invalid_candidate')
    grasp = probe._ik(seed, point, rotation)
    if grasp is None:
        raise ValueError('timing_guess_ik_unavailable')
    upward = probe._cartesian(grasp, point, point+[0., 0., probe.pregrasp_height_m], rotation)
    if upward is None:
        raise ValueError('timing_guess_cartesian_unavailable')
    connection = probe._raised_connection(command, upward[-1], point, rotation)
    if connection['status'] != 'exact':
        raise ValueError('timing_guess_connection_unavailable')
    rows = connection['coarse_path'] if probe.feedback_approach else connection['path']
    nominal = _estimate_coarse_path(probe.joint_names, rows,
        speed_profile=model.speed_profile, joint_speed_caps=model.speed_caps,
        joint_lower=model.lower, joint_upper=model.upper)
    probe._check_budget()
    # Only duration leaves this helper. No unchecked path is returned.
    return _moving_calibration(nominal, model.speed_profile)


def current_start_intercept_guess(model, positions, command_positions, candidates_at_now,
                                  velocity_m_s, *, planning_guess_s, approach_guess_s,
                                  candidate_id=None, planner_options=None, budget_s=.75,
                                  seed_plan=None):
    """Refine a timing prior at most three times, falling back on failure.

    Positions are in AGV_link at the caller's current board timestamp. The
    elapsed computation is included in each future-target estimate. Returned
    timing does not authorize a path; changed candidates/detours and camera
    corrections remain the complete planner/start recheck's responsibility.
    """
    began = time.monotonic()
    base = dict(source='current_start_kinematic_timing_only', execution_allowed=False,
                collision_checked=False, physical_arrival_verified=False,
                seed_source='entry_plan_numeric_only' if seed_plan is not None else 'measured_joints')
    iterations = []
    try:
        values = (planning_guess_s, approach_guess_s, budget_s)
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
               or not math.isfinite(v) or v <= 0. for v in values):
            raise ValueError('timing_guess_invalid_duration')
        if budget_s > 2.:
            raise ValueError('timing_guess_budget_too_large')
        velocity = np.asarray(velocity_m_s, dtype=float)
        if (velocity.shape != (3,) or not np.isfinite(velocity).all()
                or abs(velocity[2]) > 1e-9 or np.linalg.norm(velocity) > .2+1e-9):
            raise ValueError('timing_guess_invalid_velocity')
        if not candidates_at_now:
            raise ValueError('timing_guess_no_candidate')
        candidate = next((c for c in candidates_at_now if c.get('id') == candidate_id),
                         candidates_at_now[0])
        origin = np.asarray(candidate['position_m'], dtype=float)
        eta = float(approach_guess_s)
        for _ in range(3):
            if time.monotonic() >= began+budget_s:
                raise SearchBudgetExceeded('timing_guess_budget')
            elapsed = time.monotonic()-began
            point = origin+velocity*(elapsed+planning_guess_s+eta)
            timing = _kinematic_approach(model, positions, command_positions,
                {**candidate, 'position_m': point}, planner_options or {}, began+budget_s,
                **({'seed_plan': seed_plan} if seed_plan is not None else {}))
            if time.monotonic() >= began+budget_s:
                raise SearchBudgetExceeded('timing_guess_budget')
            next_eta = timing.get('estimated_handoff_s')
            if timing.get('status') != 'estimated' or next_eta is None:
                raise ValueError('timing_guess_duration_unavailable')
            iterations.append(dict(estimated_handoff_s=float(next_eta),
                                   target_position_m=point.tolist()))
            probe_elapsed = time.monotonic()-began-elapsed
            correction = np.linalg.norm(velocity)*(abs(next_eta-eta)+probe_elapsed)
            eta = float(next_eta)
            if correction < .002:
                break
        return dict(base, status='estimated', candidate_id=candidate.get('id'),
                    approach_guess_s=eta, elapsed_s=time.monotonic()-began,
                    iterations=iterations, calibration=timing['calibration'])
    except (ValueError, KeyError, TypeError, SearchBudgetExceeded, np.linalg.LinAlgError) as exc:
        return dict(base, status='unavailable', reason=str(exc), iterations=iterations,
                    elapsed_s=time.monotonic()-began)
