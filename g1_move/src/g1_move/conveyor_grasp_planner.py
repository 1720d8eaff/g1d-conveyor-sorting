"""Whole-stage candidate search in the measured predecessor robot geometry.

MTC-style backward propagation: grasp IK -> approach/departure -> connector.
OMPL supplies global search; the existing exact CAD checker supplies validity.
No devices, ROS publishers, simulation object poses or fitted TCP are used.
"""
from __future__ import annotations

import time
from copy import deepcopy
from numbers import Real
import numpy as np

from .joints import LEFT_JOINTS
from .conveyor_sim import _rotation_error, _quat_rotation
from .conveyor_predictive_grasp import wrist_yaw_path_margin


_LOCAL_LIFT_HEIGHT_M = .08
_CAD_DIAGNOSTIC_FIELDS = ('passed', 'minimum_distance_m', 'minimum_pair', 'margin_m',
                          'failures', 'hand_closure_fraction')


def _cad_diagnostics(report):
    return deepcopy({key: report[key] for key in _CAD_DIAGNOSTIC_FIELDS if key in report})


def _right_hand_column_failure(failure):
    """Require an explicit CAD pair before searching constrained waist IK."""
    if not isinstance(failure, dict) or failure.get('kind') != 'cad':
        return False
    report = failure.get('report')
    if not isinstance(report, dict):
        return False
    pairs = [row.get('links') for row in report.get('failures', []) if isinstance(row, dict)]
    if not pairs:
        pairs = [report.get('minimum_pair')]
    return any(isinstance(pair, (list, tuple)) and len(pair) == 2
               and 'right_rh56h1_collision_link' in pair
               and any(link in pair for link in ('LZ_it_Link', 'LZ_mt_Link'))
               for pair in pairs)


def _future_waist_branch_failure(validation):
    """Only explicit future wrist/torso or right-hand/column CAD changes priority."""
    report = validation.get('moving_path', validation)
    if (not isinstance(report, dict) or report.get('failure_kind') != 'cad'
            or not str(report.get('reason', '')).startswith('future_')):
        return False
    cad = report.get('failed_cad_report')
    if not isinstance(cad, dict):
        return False
    pairs = [row.get('links') for row in cad.get('failures', []) if isinstance(row, dict)]
    if not pairs:
        pairs = [cad.get('minimum_pair')]
    wrists = {'left_wrist_'+axis+'_link' for axis in ('roll', 'pitch', 'yaw')}
    return any(isinstance(pair, (list, tuple)) and len(pair) == 2
               and (('torso_link' in pair and any(link in wrists for link in pair))
                    # The held right arm still moves in the world with waist yaw.
                    or ('right_rh56h1_collision_link' in pair and 'LZ_mt_Link' in pair))
               for pair in pairs)


class SearchBudgetExceeded(TimeoutError):
    pass


def mapped_candidates(target, torso):
    """Keep same-frame licensed alternatives under the SAME taught mapping."""
    rows = target.get('planning_candidates') or [dict(
        id=(target.get('selected_candidate') or {}).get('id'),
        tcp_target_torso=target['tcp_target_torso'])]
    result = []
    for row in rows:
        tcp = row['tcp_target_torso']
        p = np.asarray(tcp['position_m'], dtype=float)
        r = _quat_rotation(tcp['quaternion_xyzw'])
        if (p.shape != (3,) or not np.isfinite(p).all()
                or tcp['frame_id'] != 'torso_link' or tcp['tcp_link'] != 'left_grasp_tcp'):
            raise ValueError('Invalid same-frame planning candidate')
        mapped = dict(id=row.get('id'), position_m=torso[:3, :3]@p+torso[:3, 3],
                      rotation=torso[:3, :3]@r)
        if 'rank' in row:
            mapped['rank'] = row['rank']
        result.append(mapped)
    return result


class GraspStagePlanner:
    """Bounded multi-seed IK + checked Cartesian stages + OMPL connector.

    Failure is a search result, never proof of physical unreachability. IK uses
    the already-used damped Jacobian update, now with branch diversification.
    """
    def __init__(self, model, *, budget_s=12., seed_count=None, min_wrist_yaw_margin_rad=0.,
                 min_wrist_margin_rad=0., pregrasp_height_m=.04, travel_height_m=.08,
                 feedback_approach=False, waist_branch_fallback=False):
        if type(waist_branch_fallback) is not bool:
            raise ValueError('Invalid waist branch fallback flag')
        self.model = model
        self.waist_branch_fallback = waist_branch_fallback
        self._waist_branch_constraint = None
        self.joint_names = list(getattr(model, 'joint_names', LEFT_JOINTS))
        self.budget_s = float(budget_s)
        self.seed_count = int(seed_count if seed_count is not None else
                              (13 if 'torso_Joint' in self.joint_names else 9))
        self.min_wrist_yaw_margin_rad = float(min_wrist_yaw_margin_rad)
        self.min_wrist_margin_rad = float(min_wrist_margin_rad)
        if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) for value in (pregrasp_height_m, travel_height_m))
                or not 0. < pregrasp_height_m <= travel_height_m):
            raise ValueError('Invalid grasp approach heights: require 0 < pregrasp <= travel')
        self.pregrasp_height_m = float(pregrasp_height_m)
        self.travel_height_m = float(travel_height_m)
        self.feedback_approach = bool(feedback_approach)
        if (not 0 < self.budget_s <= 60. or not 1 <= self.seed_count <= 25
                or not 0. <= self.min_wrist_yaw_margin_rad <= .5
                or not 0. <= self.min_wrist_margin_rad <= .5):
            raise ValueError('Invalid planning budget')

    def _wrist_margin(self, path):
        return wrist_yaw_path_margin(path, self.joint_names, self.model.lower, self.model.upper)

    def _all_wrist_margin(self, path):
        indices = [self.joint_names.index('left_wrist_'+axis+'_joint')
                   for axis in ('roll', 'pitch', 'yaw')]
        rows = np.asarray(path, dtype=float)[:, indices]
        lower, upper = np.asarray(self.model.lower)[indices], np.asarray(self.model.upper)[indices]
        # Every checked joint edge is linear, so its extrema lie at its ends.
        return float(min(np.min(rows-lower), np.min(upper-rows)))

    def _accept_wrist_margins(self, path, attempt):
        for threshold, field, margin, reason in (
                (self.min_wrist_yaw_margin_rad, 'wrist_yaw_margin_rad',
                 self._wrist_margin, 'wrist_yaw_limit_margin'),
                (self.min_wrist_margin_rad, 'wrist_margin_rad',
                 self._all_wrist_margin, 'wrist_limit_margin')):
            if threshold:
                attempt[field] = min(attempt.get(field, float('inf')), margin(path))
                if attempt[field] < threshold:
                    attempt['reason'] = reason
                    return False
        return True

    def _check_budget(self):
        if time.monotonic() >= self.deadline:
            raise SearchBudgetExceeded('whole_stage_search_budget')

    def _values(self, q):
        return {**self.fixed, **dict(zip(self.joint_names, map(float, q)))}

    def _pose(self, q):
        return self.model._fk(self.model._tcp_chain, self._values(q), jacobian=True)

    def _pose_only(self, q):
        """Use the same FK without building an unused Jacobian."""
        return self.model._fk(self.model._tcp_chain, self._values(q), jacobian=False)

    def _valid(self, q):
        self._check_budget()
        if not np.isfinite(q).all() or np.any(q < self.model.lower) or np.any(q > self.model.upper):
            self.last_failure = dict(kind='joint_limit', joint_names=list(self.joint_names),
                joint_positions_rad=[float(v) if np.isfinite(v) else None for v in q])
            return False
        key = np.asarray(q, dtype=float).tobytes()
        if key not in self.cache:
            self.model._apply(self._values(q))
            report, _, _ = self.model._cad()
            self._check_budget()
            self.cache[key] = report
            self.checks += 1
            if report['minimum_distance_m'] < self.minimum:
                self.minimum = report['minimum_distance_m']
                self.minimum_report = _cad_diagnostics(report)
        if not self.cache[key]['passed']:
            self.last_failure = dict(kind='cad', joint_names=list(self.joint_names),
                joint_positions_rad=np.asarray(q, dtype=float).tolist(),
                report=_cad_diagnostics(self.cache[key]))
        return self.cache[key]['passed']

    def _edge(self, a, b):
        count = max(1, int(np.ceil(np.max(np.abs(b-a))/.02)))
        return all(self._valid(a+(b-a)*i/count) for i in range(count+1))

    def _ik(self, seed, position, rotation, *, iterations=90):
        q = np.clip(np.asarray(seed, dtype=float), self.model.lower+1e-5, self.model.upper-1e-5)
        waist_index = None
        if self._waist_branch_constraint is not None:
            waist_index = self.joint_names.index('torso_Joint')
            # Only the grasp search adopts the selected absolute waist angle.
            # Cartesian continuation, including the initial local raise, keeps
            # its own seed angle. No model joints or future solver are locked.
            waist = (self._waist_branch_constraint if iterations == 90 else q[waist_index])
            if not self.model.lower[waist_index]+1e-5 <= waist <= self.model.upper[waist_index]-1e-5:
                return None
            q[waist_index] = waist
        best = float('inf')
        for _ in range(iterations):
            self._check_budget()
            pose, jac = self._pose(q)
            dp, dr = position-pose[:3, 3], _rotation_error(rotation, pose[:3, :3])
            if np.linalg.norm(dp) <= .0015 and np.linalg.norm(dr) <= .025:
                return q
            error = np.r_[dp, .16*dr]
            jac[3:] *= .16
            if waist_index is not None:
                jac[:, waist_index] = 0.
            update = jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-5, error)
            update *= min(1., .18/max(1e-12, np.max(np.abs(update))))
            norm = float(error@error)
            improved = False
            for scale in (1., .5, .25, .125):
                trial = np.clip(q+scale*update, self.model.lower+1e-5, self.model.upper-1e-5)
                if waist_index is not None:
                    trial[waist_index] = waist
                actual = self._pose_only(trial)
                residual = np.r_[position-actual[:3, 3], .16*_rotation_error(rotation, actual[:3, :3])]
                if residual@residual < norm-1e-12:
                    q, improved = trial, True
                    break
            if not improved or (abs(best-norm) < 1e-13):
                break
            best = norm
        return None

    def _cartesian(self, q, start, end, rotation):
        rows = [q.copy()]
        steps = max(1, int(np.ceil(np.linalg.norm(end-start)/.003)))
        for i in range(1, steps+1):
            next_q = self._ik(rows[-1], start+(end-start)*i/steps, rotation, iterations=30)
            if (next_q is None or np.max(np.abs(next_q-rows[-1])) > .10
                    or not self._edge(rows[-1], next_q)):
                return None
            # Linear joint interpolation must stay in the Cartesian corridor;
            # valid endpoints alone do not establish a straight descent.
            count = max(1, int(np.ceil(np.max(np.abs(next_q-rows[-1]))/.02)))
            for fraction in np.linspace(0., 1., count+1):
                pose = self._pose_only(rows[-1]+fraction*(next_q-rows[-1]))
                expected = start+(end-start)*(i-1+fraction)/steps
                if (np.linalg.norm(pose[:3, 3]-expected) > .003
                        or np.linalg.norm(_rotation_error(rotation, pose[:3, :3])) > .04):
                    return None
            rows.append(next_q)
        return rows

    def _compact_cartesian(self, path, rotation, start, end):
        """Keep fewer endpoints only when the entire new chord is checked.

        This avoids stopping at every 3 mm IK sample. A joint chord must still
        stay inside the original Cartesian corridor and pass the same CAD.
        """
        path = [np.asarray(q) for q in path]
        if len(path) <= 2:
            return path
        a, b = path[0], path[-1]
        start, end = np.asarray(start), np.asarray(end)
        count = max(2, int(np.ceil(np.max(np.abs(b-a))/.02)))
        corridor = True
        for s in np.linspace(0., 1., count+1):
            self._check_budget()
            pose = self._pose_only(a+(b-a)*s)
            if (np.linalg.norm(pose[:3, 3]-(start+(end-start)*s)) > .003
                    or np.linalg.norm(_rotation_error(rotation, pose[:3, :3])) > .04):
                corridor = False
                break
        if corridor and self._edge(a, b):
            return [a, b]
        middle = len(path)//2
        midpoint = start+(end-start)*(middle/(len(path)-1))
        return (self._compact_cartesian(path[:middle+1], rotation, start, midpoint)
                + self._compact_cartesian(path[middle:], rotation, midpoint, end)[1:])

    def _raised_connection(self, command, overhead, point, rotation):
        """Lift locally, traverse above the grasp, then reach the pregrasp.

        Configured heights are relative to the mapped TCP, not fingertip
        clearance. The initial local lift remains 8 cm independently of them;
        changing the terminal grasp height must not move that initial endpoint.
        """
        from .conveyor_ompl import connect
        start_pose = self._pose_only(command)
        lift = self._cartesian(command, start_pose[:3, 3],
            start_pose[:3, 3]+[0., 0., _LOCAL_LIFT_HEIGHT_M], start_pose[:3, :3])
        raised = self._cartesian(overhead, point+[0., 0., self.pregrasp_height_m],
            point+[0., 0., self.travel_height_m], rotation)
        if lift is None or raised is None:
            return dict(status='raised_cartesian_failed')
        a, b = lift[-1], raised[-1]
        if self._edge(a, b):
            connector = dict(status='exact', path=[a, b], planner='checked_joint_interpolation')
        else:
            self._check_budget()
            connector = connect(a, b, self.model.lower, self.model.upper,
                self._valid, timeout_s=min(3., self.deadline-time.monotonic()), max_joint_step=.02)
        if connector['status'] != 'exact':
            return connector
        lift = self._compact_cartesian(lift, start_pose[:3, :3],
            start_pose[:3, 3], start_pose[:3, 3]+[0., 0., _LOCAL_LIFT_HEIGHT_M])
        down = list(reversed(self._compact_cartesian(raised, rotation,
            point+[0., 0., self.pregrasp_height_m], point+[0., 0., self.travel_height_m])))
        coarse = [np.asarray(q).tolist() for q in lift+list(connector['path'])[1:]]
        down = [np.asarray(q).tolist() for q in down]
        # Keep the entire checked path for validation. In feedback mode only
        # its raised prefix is sent to the nominal joint follower, so measured
        # TCP error compensation begins before the final nominal descent.
        return dict(status='exact', path=coarse+down[1:],
            coarse_path=coarse, feedback_pregrasp_joint_path=down,
            planner='raised_cartesian_then_'+connector.get('planner', 'OMPL'),
            travel_height_over_grasp_tcp_m=self.travel_height_m,
            pregrasp_height_over_grasp_tcp_m=self.pregrasp_height_m,
            local_lift_height_m=_LOCAL_LIFT_HEIGHT_M)

    def _preferred_seed(self, preferred_plan, candidates):
        """Extract only a checked plan's numerical IK guess, never its paths."""
        if (not isinstance(preferred_plan, dict) or preferred_plan.get('status') != 'planned'
                or not isinstance(preferred_plan.get('plan_validation'), dict)
                or preferred_plan['plan_validation'].get('status') != 'checked'):
            raise ValueError('Invalid preferred checked plan')
        return self._numerical_plan_seed(preferred_plan, candidates)

    def _numerical_plan_seed(self, preferred_plan, candidates):
        """Read a planned candidate's bounded joint guess without reusing paths."""
        if (not isinstance(preferred_plan, dict) or preferred_plan.get('status') != 'planned'
                or preferred_plan.get('joint_names') != self.joint_names
                or 'candidate_id' not in preferred_plan):
            raise ValueError('Invalid numerical plan seed')
        candidate_index = next((i for i, candidate in enumerate(candidates)
                                if candidate['id'] == preferred_plan['candidate_id']), None)
        values = np.asarray(preferred_plan.get('grasp_joint_positions'), dtype=object)
        if (candidate_index is None or values.shape != (len(self.joint_names),)
                or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                       for value in values)):
            raise ValueError('Invalid preferred grasp joint positions or candidate')
        try:
            seed = np.asarray(values, dtype=float)
        except (OverflowError, ValueError) as exc:
            raise ValueError('Invalid preferred grasp joint positions') from exc
        if (not np.isfinite(seed).all() or np.any(seed < self.model.lower)
                or np.any(seed > self.model.upper)):
            raise ValueError('Preferred grasp joint positions exceed model limits')
        return candidate_index, seed

    def _numerical_plan_constraint(self, plan, seed):
        """Preserve a recorded IK strategy, never an old path or validation."""
        value = plan.get('grasp_waist_constraint_rad')
        if value is None:
            return None
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or 'torso_Joint' not in self.joint_names
                or abs(float(value)-seed[self.joint_names.index('torso_Joint')]) > 1e-6):
            raise ValueError('Invalid numerical plan waist constraint')
        return float(value)

    def plan(self, positions, command_positions, candidates, *, plan_validator=None,
             preferred_plan=None, entry_plan=None):
        """Return the first whole path accepted by the optional bounded validator.

        The validator receives a complete plan and the remaining global
        ``budget_s``. Only ``status='checked'`` accepts it; other diagnostic
        results retain their evidence and continue the existing candidate/seed
        search. Validation time is part of this planner's original budget.
        A preferred checked plan supplies only one additional candidate/IK
        guess; its current start, stages and future validation are all rerun.
        A static entry plan supplies the same numerical hint only when a full
        validator is provided. It cannot be combined with a preferred plan.
        Each attempt records its own elapsed time, including full validation;
        the initial measured/command seam is only part of the total elapsed time.
        """
        if preferred_plan is not None and entry_plan is not None:
            raise ValueError('Entry and preferred plan seeds are mutually exclusive')
        if entry_plan is not None and not callable(plan_validator):
            raise ValueError('Entry plan seed requires a full plan validator')
        if plan_validator is not None and not callable(plan_validator):
            raise ValueError('Plan validator must be callable')
        from .conveyor_ompl import connect
        started = time.monotonic()
        preferred = (None if preferred_plan is None else
                     self._preferred_seed(preferred_plan, candidates))
        if entry_plan is not None:
            preferred = self._numerical_plan_seed(entry_plan, candidates)
        preferred_constraint = (None if preferred is None else
            self._numerical_plan_constraint(entry_plan if entry_plan is not None else preferred_plan,
                                            preferred[1]))
        height_fields = dict(pregrasp_height_over_grasp_tcp_m=self.pregrasp_height_m,
                             travel_height_over_grasp_tcp_m=self.travel_height_m,
                             local_lift_height_m=_LOCAL_LIFT_HEIGHT_M,
                             feedback_approach=self.feedback_approach)
        self.deadline = started+self.budget_s
        self.fixed = self.model._resolve(positions)
        self.cache, self.checks, self.minimum = {}, 0, float('inf')
        self.minimum_report, self.last_failure = None, None
        initial = self.model.data.qpos.copy()
        closure = self.model._closure_fraction
        saved_constraint = self._waist_branch_constraint
        self._waist_branch_constraint = None
        attempts, answer = [], None
        attempt_started = None
        def finish_attempt():
            nonlocal attempt_started
            self._waist_branch_constraint = None
            if attempt_started is not None:
                attempts[-1]['elapsed_s'] = time.monotonic()-attempt_started
                attempt_started = None
        q0 = np.array([positions[n] for n in self.joint_names])
        command = np.array([command_positions[n] for n in self.joint_names])
        # Closest measured branch first; then deterministic redundant branches.
        offsets = [[0]*7, [0, .4, 0, -.4, 0, 0, 0], [0, -.4, 0, .4, 0, 0, 0],
                   [-.6, 0, .6, 0, 0, 0, 0], [.6, 0, -.6, 0, 0, 0, 0],
                   [0, 0, .7, .5, 0, 0, -.5], [0, 0, -.7, -.5, 0, 0, .5],
                   [0, 0, 0, 0, .7, 0, .7], [0, 0, 0, 0, -.7, 0, -.7]]
        wide_seed_start = None
        if 'torso_Joint' in self.joint_names:
            # Preserve all seven arm coordinates and explicitly explore both
            # waist directions, rather than adding a zero-only eighth seed.
            offsets = [offsets[0]+[0.], offsets[0]+[.25], offsets[0]+[-.25]] + [
                row+[(.15 if i % 2 == 0 else -.15)] for i, row in enumerate(offsets[1:])]
            # Numerical IK guesses only. Returned paths still start at the
            # measured/writer seam and pass every existing stage check.
            wide_seed_start = len(offsets)
            offsets += [[0.]*7+[.8], [0.]*7+[-.8]]
        seeds = [q0+np.asarray(o) for o in offsets[:self.seed_count]]
        try:
            self.model.set_hand_closure(0.)
            start_ok = self._valid(q0)
            if start_ok and hasattr(self.model, '_command_seam'):
                # A held joint can have a small measured/nominal difference.
                # Check the full writer seam, including pitch, before freezing
                # its commanded value throughout all candidate CAD queries.
                nominal = self.model._command(command_positions)
                _, actual, delta, steps = self.model._command_seam(self.fixed, nominal, command)
                from .conveyor_dynamic_model import STREAM_JOINTS
                for i in range(1, steps+1):
                    self._check_budget()
                    trial = {**self.fixed, **dict(zip(STREAM_JOINTS, actual+delta*i/steps))}
                    self.model._apply(trial)
                    checked, _, _ = self.model._cad()
                    self._check_budget()
                    self.checks += 1
                    self.minimum = min(self.minimum, checked['minimum_distance_m'])
                    if not checked['passed']:
                        start_ok = False
                        break
                self.fixed.update({n: v for n, v in nominal.items() if n not in self.joint_names})
                self.cache.clear()
            elif start_ok:
                start_ok = self._edge(q0, command)
            if not start_ok:
                return dict(status='blocked_start', attempts=attempts,
                            reason='measured_or_nominal_seam_cad', elapsed_s=time.monotonic()-started,
                            **height_fields)
            # Round robin by seed so a single hard candidate cannot consume
            # every branch attempt before another network grasp is considered.
            branches = []
            pending = [(seed_index, candidate_index) for seed_index in range(len(seeds))
                       for candidate_index in range(len(candidates))]
            preferred_seed_index = None
            if preferred is not None:
                preferred_candidate_index, preferred_seed = preferred
                preferred_seed_index = len(seeds)
                seeds.append(preferred_seed)
                pending.insert(0, (preferred_seed_index, preferred_candidate_index))
                if preferred_plan is not None and len(candidates) > 1:
                    # A changed future target can invalidate the old grasp
                    # candidate. After its numerical hint fails, try the
                    # other candidates at the measured seed before spending
                    # another full validation on that same old candidate.
                    # Entry hints and ordinary searches keep their order.
                    old_candidate_retry = (0, preferred_candidate_index)
                    if old_candidate_retry in pending:
                        pending.remove(old_candidate_retry)
                        pending.insert(len(candidates), old_candidate_retry)
            wide_prioritized = False
            waist_failures, constrained_seeds = set(), {}
            if preferred_constraint is not None:
                constrained_seeds[preferred_seed_index] = preferred_constraint
            fallback_scheduled = False
            while pending or (waist_failures and not fallback_scheduled):
                finish_attempt()
                if not pending:
                    # Preserve every original candidate/seed and successful
                    # ordering. Only after exhaustion, visit affected candidates
                    # round-robin with three bounded numerical waist branches.
                    fallback_scheduled = True
                    for angle in (.15, 0., .30):
                        index = len(seeds)
                        seeds.append(q0.copy())
                        constrained_seeds[index] = angle
                        pending.extend((index, i) for i in range(len(candidates))
                                       if i in waist_failures)
                seed_index, candidate_index = pending.pop(0)
                self._waist_branch_constraint = constrained_seeds.get(seed_index)
                seed, candidate = seeds[seed_index], candidates[candidate_index]
                # An unfinished candidate/seed search is a budget result,
                # including when the deadline falls between branches.
                self._check_budget()
                point, rotation = np.asarray(candidate['position_m']), np.asarray(candidate['rotation'])
                row = dict(candidate_id=candidate['id'], seed_index=seed_index)
                if self._waist_branch_constraint is not None:
                    row.update(waist_constraint_joint='torso_Joint',
                               waist_constraint_rad=self._waist_branch_constraint)
                attempts.append(row)
                attempt_started = time.monotonic()
                q = self._ik(seed, point, rotation)
                if q is None:
                    row['reason'] = 'ik_search_failed'
                    continue
                if any(cid == candidate['id'] and constraint == self._waist_branch_constraint
                       and np.max(np.abs(old-q)) < .03 for cid, old, constraint in branches):
                    row['reason'] = 'duplicate_branch'
                    continue
                # Constrained Cartesian continuation is a distinct path even
                # if its grasp IK is close to an unconstrained failed branch.
                branches.append((candidate['id'], q.copy(), self._waist_branch_constraint))
                self.last_failure = None
                if not self._valid(q):
                    row['reason'] = 'grasp_cad'
                    row['failure'] = deepcopy(self.last_failure)
                    if (self.waist_branch_fallback and 'torso_Joint' in self.joint_names
                            and self._waist_branch_constraint is None
                            and _right_hand_column_failure(self.last_failure)):
                        waist_failures.add(candidate_index)
                    continue
                upward = self._cartesian(q, point, point+[0., 0., self.pregrasp_height_m], rotation)
                if upward is None:
                    row['reason'] = 'descent_path'
                    continue
                if not self._accept_wrist_margins(upward, row):
                    continue
                lift = self._cartesian(q, point, point+[0., 0., .05], rotation)
                if lift is None:
                    row['reason'] = 'lift_path'
                    continue
                if not self._accept_wrist_margins(lift, row):
                    continue
                closing_ok = True
                for fraction in np.linspace(0., 1., 11):
                    self.model.set_hand_closure(float(fraction))
                    self.cache.clear()
                    if not self._valid(q):
                        closing_ok = False
                        break
                self.model.set_hand_closure(0.)
                self.cache.clear()
                if not closing_ok:
                    row['reason'] = 'hand_closure_cad'
                    continue
                # Validate closed-hand departure too; no synthetic grasp.
                self.model.set_hand_closure(1.)
                self.cache.clear()
                closed_ok = all(self._edge(a, b) for a, b in zip(lift, lift[1:]))
                self.model.set_hand_closure(0.)
                self.cache.clear()
                if not closed_ok:
                    row['reason'] = 'closed_hand_lift_cad'
                    continue
                overhead = upward[-1]
                connection = self._raised_connection(command, overhead, point, rotation)
                row['connector'] = {k: v for k, v in connection.items()
                                    if k not in ('path', 'coarse_path', 'feedback_pregrasp_joint_path')}
                if connection['status'] != 'exact':
                    row['reason'] = 'connector_'+connection['status']
                    continue
                if not self._accept_wrist_margins(connection['path'], row):
                    continue
                row['reason'] = 'complete_stages'
                self._check_budget()
                approach_path = (connection['coarse_path'] if self.feedback_approach
                                 else connection['path'])
                feedback_path = (connection['feedback_pregrasp_joint_path']
                                 if self.feedback_approach else [])
                checked_plan = dict(status='planned', candidate_id=candidate['id'],
                    target_position_m=point.tolist(), target_rotation=rotation.tolist(),
                    approach_joint_path=approach_path,
                    approach_strategy=('raise_traverse_feedback_lower' if self.feedback_approach
                                       else 'raise_traverse_lower'),
                    feedback_pregrasp_joint_path=feedback_path,
                    feedback_handoff_position_m=(point+[0., 0., self.travel_height_m]).tolist()
                        if self.feedback_approach else None,
                    pregrasp_target_position_m=(point+[0., 0., self.pregrasp_height_m]).tolist(),
                    travel_target_position_m=(point+[0., 0., self.travel_height_m]).tolist(),
                    descent_joint_path=[v.tolist() for v in reversed(upward)],
                    lift_joint_path=[v.tolist() for v in lift],
                    start_positions={n: float(positions[n]) for n in positions},
                    grasp_joint_positions=q.tolist(),
                    planner='multiseed_backward_cartesian_and_OMPL',
                    tcp_link='left_grasp_tcp', frame_id='AGV_link',
                    joint_names=list(self.joint_names), control_dofs=len(self.joint_names),
                    control_mode=getattr(self.model, 'control_mode', 'fixed'),
                    waist_held='torso_Joint' not in self.joint_names,
                    physical_grasp_verified=False, **height_fields)
                if self._waist_branch_constraint is not None:
                    checked_plan['grasp_waist_constraint_rad'] = self._waist_branch_constraint
                if plan_validator is not None:
                    self._check_budget()
                    row['reason'] = 'plan_validation_in_progress'
                    # A suffix probe changes hand posture and FK state.
                    # Restore those before exploring another branch and
                    # never reuse CAD entries across that temporary state.
                    saved_q = self.model.data.qpos.copy()
                    saved_closure = self.model._closure_fraction
                    saved_waist = {name: deepcopy(getattr(self.model, name)) for name in
                        ('waist_reference', '_held_waist_command') if hasattr(self.model, name)}
                    try:
                        remaining = self.deadline-time.monotonic()
                        if remaining <= 0.:
                            raise SearchBudgetExceeded('whole_stage_search_budget')
                        validation = plan_validator(deepcopy(checked_plan),
                            budget_s=remaining)
                    finally:
                        self.model.set_hand_closure(saved_closure)
                        self.model.data.qpos[:] = saved_q
                        for name, value in saved_waist.items():
                            setattr(self.model, name, value)
                        self.model.sequence.core._forward()
                        self.cache.clear()
                    if not isinstance(validation, dict) or not isinstance(validation.get('status'), str):
                        raise ValueError('Plan validator must return a diagnostic status')
                    row['plan_validation'] = deepcopy(validation)
                    if validation['status'] != 'checked':
                        row['reason'] = 'plan_validation_'+str(validation.get('reason') or validation['status'])
                        self._check_budget()
                        if (self._waist_branch_constraint is None
                                and not wide_prioritized and wide_seed_start is not None
                                and _future_waist_branch_failure(validation)):
                            # Try a different candidate first on the broader
                            # waist branch; retain all narrow branches behind it.
                            wide = [item for item in pending if item[0] >= wide_seed_start]
                            if wide:
                                wide.sort(key=lambda item: (item[0],
                                    (item[1]-candidate_index-1) % len(candidates)))
                                # A failed preferred guess must trigger this
                                # same promotion immediately, before retrying
                                # the measured seed's narrow branches.
                                narrow_seed_index = (0 if seed_index == preferred_seed_index
                                                     else seed_index)
                                promoted, remaining = [], set(pending)
                                for item in wide:
                                    if item in remaining:
                                        promoted.append(item)
                                        remaining.remove(item)
                                    # A wider branch can fail where this same
                                    # candidate's original narrow branch passes.
                                    narrow = (narrow_seed_index, item[1])
                                    if narrow_seed_index < wide_seed_start and narrow in remaining:
                                        promoted.append(narrow)
                                        remaining.remove(narrow)
                                pending = promoted + [item for item in pending if item in remaining]
                                wide_prioritized = True
                        continue
                    self._check_budget()
                    checked_plan['plan_validation'] = deepcopy(validation)
                    row['reason'] = 'complete_stages'
                answer = checked_plan
                break
            finish_attempt()
            return {**(answer or dict(status='search_exhausted',
                        reason='bounded_search_did_not_find_complete_path_not_unreachable_proof')),
                    **height_fields, 'attempts': attempts, 'cad_queries': self.checks,
                    'elapsed_s': time.monotonic()-started, 'budget_s': self.budget_s,
                    'sample_max_joint_step_rad': .02, 'cad_margin_m': .002}
        except SearchBudgetExceeded:
            finish_attempt()
            if attempts and ('reason' not in attempts[-1]
                             or attempts[-1]['reason'] == 'plan_validation_in_progress'):
                attempts[-1]['reason'] = 'search_budget'
            return dict(status='search_budget', reason='whole_stage_search_budget', attempts=attempts,
                        elapsed_s=time.monotonic()-started, budget_s=self.budget_s,
                        cad_queries=self.checks, physical_grasp_verified=False, **height_fields)
        finally:
            finish_attempt()
            self._waist_branch_constraint = saved_constraint
            self.model.set_hand_closure(closure)
            self.model.data.qpos[:] = initial
            self.model.sequence.core._forward()


class JointPathFollower:
    """Follow one checked approach, rechecking measured seam each cycle."""
    def __init__(self, plan, *, target_tolerance_m=.01, overhead_handoff_margin_m=None):
        if plan.get('status') != 'planned':
            raise ValueError('Cannot follow an incomplete plan')
        self.path = np.asarray(plan['approach_joint_path'], dtype=float)
        self.anchor = np.asarray(plan['target_position_m'], dtype=float)
        self.target_tolerance_m = float(target_tolerance_m)
        if not np.isfinite(self.target_tolerance_m) or self.target_tolerance_m <= 0.:
            raise ValueError('Invalid approach target tolerance')
        # Legacy seven-axis replay files remain readable; new plans explicitly
        # record their coordinate order, including the coordinated waist yaw.
        self.joint_names = list(plan.get('joint_names', LEFT_JOINTS))
        if (self.joint_names not in (list(LEFT_JOINTS), list(LEFT_JOINTS)+['torso_Joint'])
                or self.path.ndim != 2 or self.path.shape[1] != len(self.joint_names) or len(self.path) < 2
                or not np.isfinite(self.path).all() or self.anchor.shape != (3,)
                or not np.isfinite(self.anchor).all()):
            raise ValueError('Invalid checked approach path')
        self.index = 1
        self.finished = False
        self.handoff_reason = None
        self._overhead_handoff_z = None
        self._overhead_handoff_min_z = None
        self._handoff_rotation = None
        if overhead_handoff_margin_m is not None:
            point = np.asarray(plan.get('feedback_handoff_position_m'), dtype=float)
            if (plan.get('feedback_approach') is not True or point.shape != (3,)
                    or not np.isfinite(point).all() or len(self.path) < 3
                    or type(overhead_handoff_margin_m) not in (int, float)
                    or not np.isfinite(overhead_handoff_margin_m) or overhead_handoff_margin_m < 0.):
                raise ValueError('Invalid measured overhead handoff')
            self._overhead_handoff_z = float(point[2])+overhead_handoff_margin_m
            # The old upper-only test also accepted a hand well BELOW the
            # planned high traverse, causing an immediate raise/turn cycle.
            # Match DynamicGraspPolicy's 1 cm high-alignment tolerance.
            self._overhead_handoff_min_z = float(point[2])-.01
            rotation = np.asarray(plan.get('target_rotation'), dtype=float)
            if rotation.shape == (3, 3) and np.isfinite(rotation).all():
                self._handoff_rotation = rotation

    def step(self, model, positions, command, dt, target, *, moving_handoff_target_m=None,
             measured_handoff_pose=None):
        from .conveyor_path_progress import bounded_path_waypoint
        if np.linalg.norm(np.asarray(target)-self.anchor) > self.target_tolerance_m:
            raise RuntimeError(f'目标在全局接近期间移动超过 {self.target_tolerance_m*100:g} 厘米，需要重新观察规划')
        if list(getattr(model, 'joint_names', self.joint_names)) != self.joint_names:
            raise ValueError('Checked path and tracking model use different controlled joints')
        last = np.asarray([command[n] for n in self.joint_names])
        waypoint = self.path[min(self.index, len(self.path)-1)]
        # Height alone is insufficient for switching to Cartesian tracking:
        # real PD lag can leave the hand ~10 cm short of the object while the
        # torso and wrist are still rotating along the checked connector.
        # Compare with the CURRENT locked-trajectory target, not the old
        # stationary planning anchor on a moving belt.
        handoff_ready = True
        measured = None
        if self._overhead_handoff_z is not None and moving_handoff_target_m is not None:
            moving_target = np.asarray(moving_handoff_target_m, dtype=float)
            if moving_target.shape != (3,) or not np.isfinite(moving_target).all():
                raise ValueError('Invalid moving handoff target')
            measured = (measured_handoff_pose if measured_handoff_pose is not None
                        else model.observe(positions))
            measured_position = np.asarray(measured['position_m'], dtype=float)
            if measured_position.shape != (3,) or not np.isfinite(measured_position).all():
                raise ValueError('Invalid measured TCP for overhead handoff')
            handoff_ready = (np.linalg.norm((measured_position-moving_target)[:2]) <= .04
                             and measured_position[2] >= self._overhead_handoff_min_z)
            if handoff_ready and self._handoff_rotation is not None:
                rotation = np.asarray(measured['rotation'], dtype=float)
                handoff_ready = (rotation.shape == (3, 3) and np.isfinite(rotation).all()
                    and np.linalg.norm(_rotation_error(self._handoff_rotation, rotation)) <= .35)
        # Coarse path progress follows the writer, not exact measured joint
        # arrival: the real PD arm has a persistent load-dependent bias.
        # Its discrete limiter also jitters by a few 1e-4 rad at rest. Actual
        # feedback still drives CAD seams and the final visual-servo approach.
        if np.max(np.abs(last-waypoint)) <= .001:
            self.index += 1
            if self.index >= len(self.path):
                # Once the writer has completed the checked connector, holding
                # the same endpoint cannot overcome persistent real PD bias.
                # Hand off to the measured-pose high recovery, which first
                # raises at the CURRENT XY before chasing the moving target.
                self.finished = True
                self.handoff_reason = ('checked_path_finished' if handoff_ready
                                       else 'checked_path_finished_feedback_recovery')
                return None
            waypoint = self.path[self.index]
        # Only the final connector segment may hand off early. Preserve the
        # initial local raise and any intermediate global-path detour. The
        # actual arm may be several cm below its nominal joint-path endpoint.
        if self._overhead_handoff_z is not None and self.index == len(self.path)-1:
            measured_position = np.asarray((measured if measured is not None else
                model.observe(positions))['position_m'], dtype=float)
            if measured_position.shape != (3,) or not np.isfinite(measured_position).all():
                raise ValueError('Invalid measured TCP for overhead handoff')
            if handoff_ready and measured_position[2] <= self._overhead_handoff_z:
                self.finished = True
                self.handoff_reason = 'measured_overhead_height'
                return None
        # The board accelerates each joint independently. A distant endpoint
        # lets the arm run ahead of the slower waist and leave the checked
        # joint path. Advance one shared point bounded by the writer's slowest
        # coordinate. Scale its lookahead with the selected motion profile,
        # while the model and board still enforce that profile's limits.
        waypoint = bounded_path_waypoint(self.path[self.index-1], waypoint, last,
            max_lookahead_rad=.02*getattr(model, 'motion_speed_scale', 1.))
        return model.propose_joint_step(positions, waypoint, dt, command)
