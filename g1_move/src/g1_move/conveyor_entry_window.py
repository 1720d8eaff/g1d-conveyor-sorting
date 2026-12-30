"""Incremental model-only search for a moving target's future grasp entry.

Each time sample uses the existing whole-stage IK/CAD planner. A checked entry
is evidence to schedule a fresh intercept plan, never a command trajectory to
execute after waiting. The model must be owned by this search worker; it must
not be shared with a concurrent waist/arm controller.
"""
from collections import Counter
from copy import deepcopy
import math
import time

import numpy as np

from .conveyor_grasp_planner import GraspStagePlanner
from .conveyor_intercept_timing import moving_handoff_estimate


def _finite(value, name, *, positive=False, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
            or not math.isfinite(value) or positive and value <= 0.
            or maximum is not None and value > maximum):
        raise ValueError('Invalid '+name)
    return float(value)


def _attempt_summary(plan):
    """Keep search causes visible without copying joint vectors or CAD reports."""
    attempts = plan.get('attempts')
    if not isinstance(attempts, list) or not attempts:
        return {}
    rows = [row for row in attempts if isinstance(row, dict)]
    if not rows:
        return dict(attempt_count=len(attempts))

    def compact(row):
        out = {}
        for name in ('candidate_id', 'seed_index', 'reason', 'elapsed_s'):
            value = row.get(name)
            if isinstance(value, str):
                out[name] = value[:160]
            elif isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
                if math.isfinite(value):
                    out[name] = int(value) if isinstance(value, (int, np.integer)) else float(value)
        return out

    def elapsed(row):
        value = row.get('elapsed_s')
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0.

    counts = Counter(str(row.get('reason') or 'unfinished')[:160] for row in rows)
    reasons = dict(counts.most_common(16))
    if len(counts) > 16:
        reasons['other_reasons'] = sum(counts.values())-sum(reasons.values())
    last = next((row for row in reversed(rows) if isinstance(row.get('failure'), dict)
                 and row['failure']), rows[-1])
    failure = last.get('failure') or {}
    last_failure = compact(last)
    if isinstance(failure, dict):
        if isinstance(failure.get('kind'), str):
            last_failure['kind'] = failure['kind'][:80]
        report = failure.get('report') or {}
        if isinstance(report, dict):
            pair = report.get('minimum_pair')
            if isinstance(pair, (tuple, list)) and len(pair) == 2 and all(isinstance(x, str) for x in pair):
                last_failure['minimum_pair'] = [x[:160] for x in pair]
            for name in ('minimum_distance_m', 'margin_m'):
                value = report.get(name)
                if isinstance(value, (int, float, np.number)) and math.isfinite(value):
                    last_failure[name] = float(value)
    return dict(attempt_count=len(attempts), reason_counts=reasons,
                slowest_attempt=compact(max(rows, key=elapsed)), last_failure=last_failure)


class EntryWindowSearch:
    """Search a frozen AGV trajectory on a fixed absolute time grid.

    Candidate positions and ``trajectory_center_m`` belong to
    ``trajectory_origin_s``. Create a new instance when that trajectory, its
    source identity, held start, or geometry changes. ``advance`` takes the
    current board time and includes its actual computation cost before
    returning. Search-budget failures remain undecided. After a failed first
    sample, an endpoint probe seeks an anchor before earlier-grid refinement;
    a difficult nearby sample cannot consume every slice before that probe.
    After an anchor is checked, midpoint probes prioritize earlier entries;
    failed points never discard an untested interval of the original grid.
    Optional interior ordering begins only after a fully exhausted endpoint
    search and ends permanently on the first valid anchor. Its attempted-point
    set never turns a budget timeout into a completed grid sample.

    Sampling establishes the earliest *checked future sample* at the chosen
    time resolution, not a mathematical boundary or proof of unreachability.
    The caller owns observation freshness and performs a new intercept plan;
    entry time and arm approach time are separate. Opt-in refinement reserves
    that planning and approach time before returning a checked future anchor.
    """
    def __init__(self, model, positions, command_positions, candidates, *,
                 trajectory_origin_s, velocity_m_s, trajectory_center_m=None,
                 horizon_s=30., time_step_s=.5, planner_options=None,
                 prioritize_midpoints=False, anticipate_intercept=False,
                 interior_anchor_search=False,
                 planner_factory=GraspStagePlanner,
                 timing_estimator=moving_handoff_estimate, clock=time.monotonic):
        self.origin_s = _finite(trajectory_origin_s, 'trajectory origin')
        self.horizon_s = _finite(horizon_s, 'entry horizon', positive=True, maximum=120.)
        self.time_step_s = _finite(time_step_s, 'time step', positive=True,
                                   maximum=self.horizon_s)
        if type(prioritize_midpoints) is not bool:
            raise ValueError('Midpoint prioritization must be boolean')
        self.prioritize_midpoints = prioritize_midpoints
        if type(anticipate_intercept) is not bool:
            raise ValueError('Intercept anticipation must be boolean')
        self.anticipate_intercept = anticipate_intercept
        if type(interior_anchor_search) is not bool:
            raise ValueError('Interior anchor search selection must be boolean')
        self.interior_anchor_search = interior_anchor_search
        self.velocity = np.asarray(velocity_m_s, dtype=float).copy()
        if (self.velocity.shape != (3,) or not np.isfinite(self.velocity).all()
                or abs(self.velocity[2]) > 1e-9 or not 0. < np.linalg.norm(self.velocity) <= .2+1e-9):
            raise ValueError('Entry search requires nonzero horizontal AGV velocity up to 0.2 m/s')
        if not isinstance(positions, dict) or not positions or not isinstance(command_positions, dict) or not command_positions:
            raise ValueError('Measured and nominal start dictionaries are required separately')
        self.positions, self.command_positions = deepcopy(positions), deepcopy(command_positions)
        self.candidates = deepcopy(list(candidates))
        if not self.candidates:
            raise ValueError('Same-frame grasp candidates required')
        for row in self.candidates:
            row['position_m'] = np.asarray(row.get('position_m'), dtype=float).copy()
            row['rotation'] = np.asarray(row.get('rotation'), dtype=float).copy()
            if (row['position_m'].shape != (3,) or not np.isfinite(row['position_m']).all()
                    or row['rotation'].shape != (3, 3) or not np.isfinite(row['rotation']).all()
                    or not np.allclose(row['rotation'].T@row['rotation'], np.eye(3), atol=1e-6)
                    or not np.isclose(np.linalg.det(row['rotation']), 1., atol=1e-6)):
                raise ValueError('Invalid AGV grasp candidate')
        self.center = None if trajectory_center_m is None else np.asarray(trajectory_center_m, dtype=float).copy()
        if self.center is not None and (self.center.shape != (3,) or not np.isfinite(self.center).all()):
            raise ValueError('Invalid AGV trajectory center')
        self.options = dict(min_wrist_margin_rad=.05, pregrasp_height_m=.01,
                            travel_height_m=.05, feedback_approach=True)
        self.options.update(planner_options or {})
        if 'budget_s' in self.options:
            raise ValueError('Per-slice budget belongs to advance, not planner_options')
        self.model, self.planner_factory, self.timing_estimator = model, planner_factory, timing_estimator
        self.clock = clock
        # Include the horizon endpoint even if it is not an exact grid multiple.
        # Search reports cross a process boundary and are also JSON events.
        # Native floats keep downstream comparisons from producing np.bool_.
        self._offsets = np.arange(0., self.horizon_s, self.time_step_s).tolist() + [self.horizon_s]
        self._index, self._elapsed_s, self._last_board_s = 0, 0., None
        self._found = None
        self._fallback_found = None
        self._priority_index = None
        self._priority_kind = None
        self._completed_indexes = set()
        self._horizon_probe_requested = False
        self._interior_anchor_active = False
        self._interior_anchor_used = False
        self._interior_seen_indexes = set()
        self._anchor_obtained = False
        self._max_probe_cost_s = 0.
        self._discarded = 0
        self._planning_lead_s = 0.
        self._initial_compute_reserve_s = None
        self._skipped_compute = 0
        self.history = []

    def advance(self, now_s, budget_s=3., *, refine=False):
        """Run one planning slice without waiting or device access.

        The existing planner uses the remaining wall deadline; its atomic
        CAD queries and the subsequent pure timing rollout cannot be preempted.
        Report any overrun. Run this on the worker, not a control-loop thread.
        """
        now_s = _finite(now_s, 'current board time')
        budget_s = _finite(budget_s, 'slice budget', positive=True, maximum=60.)
        if not isinstance(refine, bool):
            raise ValueError('refine must be boolean')
        if self._last_board_s is not None and now_s < self._last_board_s-1e-6:
            raise ValueError('Board time moved backward between entry search slices')
        started = self.clock()
        deadline = started+budget_s
        returned_board_s = None
        # A search budget is an upper bound, not a measured solve duration.
        # Start with one future grid step instead of pruning all nearby entry
        # samples by a whole 12 s slice. Later probes use observed solve cost;
        # an undecided first probe retains the bounded horizon-anchor fallback.
        if self._initial_compute_reserve_s is None:
            self._initial_compute_reserve_s = min(self.time_step_s, budget_s)
            self._planning_lead_s = self._initial_compute_reserve_s

        def board_now():
            return now_s+max(0., self.clock()-started)

        def discard_found(reason):
            stamp = self._found['entry_board_s']
            for row in reversed(self.history):
                if row['entry_board_s'] == stamp and row['status'] == 'planned':
                    row['discard_reason'] = reason
                    break
            self._found, self._fallback_found = self._fallback_found, None
            self._discarded += 1

        def refinement_deadline():
            stamp = self._found['entry_board_s']
            if self.anticipate_intercept:
                estimates = (self._found.get('estimated_handoff_s'), self._planning_lead_s)
                if all(isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value) and value > 0. for value in estimates):
                    due = stamp-estimates[0]-estimates[1]
                    if math.isfinite(due):
                        return due
            return stamp

        def refinement_state(current_board_s):
            minimum_budget = max(.05, self._max_probe_cost_s+1e-6)
            next_stamp = None
            if self._found is not None:
                earliest = current_board_s+self._planning_lead_s
                for index in range(self._index, len(self._offsets)):
                    stamp = self.origin_s+self._offsets[index]
                    if stamp >= self._found['entry_board_s']-1e-9:
                        break
                    if index not in self._completed_indexes and stamp >= earliest-1e-9:
                        next_stamp = stamp
                        break
            cutoff = None if self._found is None else refinement_deadline()
            anticipated = self._found is not None and cutoff < self._found['entry_board_s']
            enough_time = self._found is not None and current_board_s+minimum_budget < cutoff
            possible = bool(next_stamp is not None and enough_time)
            return dict(refinement_requested=refine, refinement_possible=possible,
                refinement_min_budget_s=minimum_budget,
                next_refinement_board_s=next_stamp if possible else None,
                refinement_reason=('earlier_future_samples_remaining' if possible else
                    ('insufficient_time_before_intercept_planning' if anticipated else
                     'insufficient_time_before_checked_entry') if next_stamp is not None else
                    'no_earlier_unchecked_future_sample'),
                **(dict(intercept_planning_board_s=cutoff) if anticipated else {}))

        def result(status, reason, **extra):
            nonlocal returned_board_s
            elapsed = max(0., self.clock()-started)
            returned_board_s = now_s+elapsed
            # The copied plan can itself cross the entry timestamp. Compare
            # freshness with the same board time published in this response.
            if status == 'entry_found' and extra['entry_board_s'] < returned_board_s-1e-9:
                discard_found('candidate_passed_during_result')
                if self._found is not None:
                    # An earlier refinement may expire while its plan is
                    # copied. Keep the previously checked later anchor.
                    return found_result()
                status, reason = 'searching', 'candidate_passed_during_result'
                extra = dict(candidate_not_passed=False)
            counts = Counter(row.get('status') or 'unknown' for row in self.history)
            return dict(status=status, reason=reason, board_now_s=now_s+elapsed,
                slice_elapsed_s=elapsed, planning_elapsed_s=self._elapsed_s+elapsed,
                slice_budget_s=budget_s, slice_budget_overrun_s=max(0., elapsed-budget_s),
                search_until_board_s=self.origin_s+self.horizon_s,
                next_probe_board_s=(self.origin_s+self._offsets[self._priority_index if self._priority_index is not None else self._index]
                                   if self._priority_index is not None or self._index < len(self._offsets) else None),
                time_step_s=self.time_step_s, trajectory_origin_s=self.origin_s,
                velocity_m_s=self.velocity.tolist(), probes=len(self.history),
                probe_history=deepcopy(self.history), probe_status_counts=dict(counts),
                pending_budget_count=counts['search_budget'],
                no_solution_count=sum(count for key, count in counts.items()
                                      if key not in ('planned', 'search_budget', 'blocked_start')),
                planned_count=counts['planned'],
                approach_unestimated_count=sum(row.get('discard_reason') == 'approach_time_not_estimated'
                                               for row in self.history),
                discarded_expired_count=self._discarded,
                planning_lead_s=self._planning_lead_s,
                initial_compute_reserve_s=self._initial_compute_reserve_s,
                skipped_for_compute_count=self._skipped_compute,
                earliest_scope='earliest_checked_future_sample_within_compute_budget_not_exact_boundary',
                search_schedule=('compute_lead_then_horizon_and_interior_anchors_then_original_refinement'
                    if self._interior_anchor_used else
                    'compute_lead_then_horizon_anchor_then_midpoint_and_grid_refinement'
                    if self.prioritize_midpoints else
                    'compute_lead_then_horizon_anchor_then_bounded_grid_refinement'),
                requires_intercept_replan=True, execution_allowed=False,
                physical_grasp_verified=False,
                **(dict(interior_anchor_search_active=self._interior_anchor_active)
                   if self._interior_anchor_used or self._interior_anchor_active else {}),
                **refinement_state(now_s+elapsed), **extra)

        def complete_probe(index):
            self._completed_indexes.add(index)
            if self._priority_index == index:
                self._priority_index = None
                self._priority_kind = None
            if self._index == index:
                self._index += 1

        def prefer_horizon_after_failure(index):
            # A succession of expensive infeasible near points can consume
            # the whole future window. Check its endpoint once before spending
            # the remaining time refining earlier grid samples. Feasibility
            # is not assumed monotone: endpoint failure returns to the grid.
            endpoint = len(self._offsets)-1
            if not self._horizon_probe_requested and index != endpoint:
                self._horizon_probe_requested = True
                if endpoint not in self._completed_indexes:
                    self._priority_index = endpoint
                    self._priority_kind = 'horizon_probe'

        def prefer_midpoint(lower_index=None):
            # This is probe ordering, not a monotonic-reachability assumption.
            # Keep every untested earlier grid point; a failed midpoint may
            # have a feasible island on either side. The checked anchor is
            # retained even if a prioritized probe fails or runs out of time.
            if not self.prioritize_midpoints or self._found is None:
                return
            earliest = board_now()+self._planning_lead_s
            first = self._index if lower_index is None else lower_index
            indices = [i for i in range(first, len(self._offsets))
                if i not in self._completed_indexes
                and self.origin_s+self._offsets[i] >= earliest
                and self.origin_s+self._offsets[i] < self._found['entry_board_s']-1e-9]
            if indices:
                self._priority_index = indices[len(indices)//2]
                self._priority_kind = 'midpoint_refinement'

        def prefer_interior_anchor():
            if not self._interior_anchor_active or self._found is not None:
                return
            # Seen is an ordering set, not a reachability verdict. Even a
            # timed-out point splits the next priority sweep, but remains
            # undecided in the original grid for a later bounded retry.
            if self._priority_kind == 'interior_anchor_probe':
                self._priority_index = self._priority_kind = None
            earliest = board_now()+self._planning_lead_s
            intervals = []
            for index in range(self._index, len(self._offsets)):
                if (index in self._completed_indexes or index in self._interior_seen_indexes
                        or self.origin_s+self._offsets[index] < earliest-1e-9):
                    continue
                if not intervals or index != intervals[-1][-1]+1:
                    intervals.append([])
                intervals[-1].append(index)
            if intervals:
                # Cover the widest unexplored interval first; ties keep time
                # order. Neither side of a failed probe is ever discarded.
                interval = max(intervals, key=len)
                self._priority_index = interval[len(interval)//2]
                self._priority_kind = 'interior_anchor_probe'

        def found_result():
            return result('entry_found', 'checked_future_entry_requires_new_intercept',
                          **deepcopy(self._found))

        try:
            while self._found is not None and self._found['entry_board_s'] < board_now()-1e-9:
                discard_found('candidate_passed_after_delivery')
            if self._found is not None and not refine:
                return found_result()
            while self._index < len(self._offsets) or self._priority_index is not None:
                while self._index in self._completed_indexes:
                    self._index += 1
                prefer_interior_anchor()
                index = self._priority_index if self._priority_index is not None else self._index
                if index >= len(self._offsets):
                    break
                stamp = self.origin_s+self._offsets[index]
                remaining = deadline-self.clock()
                if self._found is not None:
                    # Keep an already checked future anchor. Refinement may
                    # use only time left in this slice, and must leave enough
                    # time to return the anchor before its next planning phase.
                    # The opt-in deadline includes planning and approach time;
                    # a still-future anchor remains valid even if this earlier
                    # deadline is already due. Return it for fresh planning.
                    if (stamp >= self._found['entry_board_s']-1e-9
                            or remaining < self._max_probe_cost_s+1e-6
                            or board_now()+self._max_probe_cost_s >= refinement_deadline()):
                        return found_result()
                if remaining <= 1e-6:
                    return found_result() if self._found is not None else result('searching', 'slice_complete')
                if stamp < board_now()-1e-9:
                    complete_probe(index)
                    self._discarded += 1
                    continue
                if (stamp < board_now()+self._planning_lead_s-1e-9
                        and index < len(self._offsets)-1):
                    # Keep the horizon endpoint as a final bounded attempt:
                    # a conservative reserve is not proof that its actual
                    # solve cannot finish in the remaining trajectory time.
                    complete_probe(index)
                    self._skipped_compute += 1
                    continue
                delta = self.velocity*(stamp-self.origin_s)
                candidates = [{**row, 'position_m': row['position_m']+delta}
                              for row in self.candidates]
                probe_started = self.clock()
                probe_board_s = board_now()
                # Atomic CAD queries may overrun, so actual completion time
                # is checked again below before any plan is returned.
                probe_budget_s = min(deadline-probe_started, stamp-probe_board_s)
                if self._found is not None and self.anticipate_intercept:
                    probe_budget_s = min(probe_budget_s, refinement_deadline()-probe_board_s)
                    if probe_budget_s <= 1e-6:
                        return found_result()
                if probe_budget_s <= 1e-6:
                    complete_probe(index)
                    self._discarded += 1
                    continue
                plan = self.planner_factory(self.model, budget_s=probe_budget_s,
                                            **self.options).plan(
                    deepcopy(self.positions), deepcopy(self.command_positions), candidates)
                record = dict(entry_board_s=stamp, status=plan.get('status'),
                    reason=plan.get('reason'), elapsed_s=max(0., self.clock()-probe_started),
                    probe_started_board_s=probe_board_s, budget_s=probe_budget_s,
                    scheduling=self._priority_kind if self._priority_index == index else 'time_grid',
                    **_attempt_summary(plan))
                self.history.append(record)
                if self.interior_anchor_search:
                    self._interior_seen_indexes.add(index)
                if record['scheduling'] == 'interior_anchor_probe':
                    self._interior_anchor_used = True
                self._planning_lead_s = max(self._planning_lead_s, record['elapsed_s'])
                self._max_probe_cost_s = max(self._max_probe_cost_s, record['elapsed_s'])
                if plan.get('status') == 'blocked_start':
                    return result('blocked_start', plan.get('reason') or 'measured_or_nominal_start_blocked')
                if plan.get('status') == 'search_budget':
                    # This sample remains undecided. A priority endpoint or
                    # the same retained sample can use the next full slice.
                    prefer_horizon_after_failure(index)
                    # A timed-out midpoint stays undecided, but must not take
                    # every later slice before another future sample is tried.
                    prefer_midpoint(index+1)
                    prefer_interior_anchor()
                    return found_result() if self._found is not None else result('pending_budget', 'candidate_search_undecided')
                if plan.get('status') != 'planned':
                    if (self.interior_anchor_search and not self._anchor_obtained
                            and index == len(self._offsets)-1
                            and plan.get('status') == 'search_exhausted'):
                        self._interior_anchor_active = True
                    complete_probe(index)
                    prefer_horizon_after_failure(index)
                    prefer_midpoint(index+1)
                    continue
                timing = self.timing_estimator(plan, speed_profile=self.model.speed_profile,
                    joint_speed_caps=self.model.speed_caps,
                    joint_lower=self.model.lower, joint_upper=self.model.upper)
                record['elapsed_s'] = max(0., self.clock()-probe_started)
                self._planning_lead_s = max(self._planning_lead_s, record['elapsed_s'])
                self._max_probe_cost_s = max(self._max_probe_cost_s, record['elapsed_s'])
                complete_probe(index)
                if stamp < board_now()-1e-9:
                    record['discard_reason'] = 'candidate_passed_during_planning'
                    self._discarded += 1
                    prefer_horizon_after_failure(index)
                    continue
                duration = timing.get('estimated_handoff_s')
                if timing.get('status') != 'estimated' or duration is None:
                    record['discard_reason'] = 'approach_time_not_estimated'
                    prefer_horizon_after_failure(index)
                    continue
                duration = _finite(duration, 'estimated approach duration', positive=True)
                if self._found is not None:
                    self._fallback_found = self._found
                self._found = dict(entry_board_s=stamp,
                    entry_center_m=None if self.center is None else (self.center+delta).tolist(),
                    entry_target_tcp_m=list(plan['target_position_m']),
                    candidate_id=plan.get('candidate_id'), candidate_not_passed=True,
                    estimated_handoff_s=duration, handoff_timing=timing,
                    launch_not_before_board_s=stamp,
                    earliest_handoff_after_entry_board_s=stamp+duration,
                    plan=plan)
                self._anchor_obtained = True
                self._interior_anchor_active = False
                prefer_midpoint()
                # Earlier samples may still be checked within this same
                # budget. The anchor is retained across all failed refinements.
            if self._found is not None:
                return found_result()
            return result('search_exhausted', 'no_checked_entry_within_horizon_not_unreachable_proof')
        finally:
            elapsed = max(0., self.clock()-started)
            self._elapsed_s += elapsed
            # A caller may reuse the returned board_now_s exactly. Do not
            # reject it because constructing the result took microseconds.
            self._last_board_s = now_s+elapsed if returned_board_s is None else returned_board_s
