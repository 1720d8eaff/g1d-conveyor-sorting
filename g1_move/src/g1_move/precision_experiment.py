"""Explicitly registered experiment ownership, disabled without a policy.

Only FrozenTestPolicy is supplied here. No HTTP route, DDS writer, robot
connection, commissioning policy, or hardware limits are created by this module.
The board owns ARM/stop/DISARM and its existing writer remains the sole sender.
"""
import copy
from collections import deque
import math
from time import perf_counter
from uuid import uuid4

from .joints import UPPER_JOINTS
from .precision_strategy import PartialExperimentStrategy, UpperPrecisionStrategy
from .support_transfer import _context, _number
from .support_hold_entry import evaluate_support_hold_entry


class ExperimentPolicy:
    """Constructor-registered policy interface; no production implementation exists.

    A future commissioning policy must independently validate a concrete reviewed
    specification and its physical/administrative scope. A JSON approval boolean
    or a user request cannot instantiate such a policy through this module.
    """
    execution_allowed = False
    kind = "unimplemented"
    entry_kind = "strict_raw_static"  # Reserved for separately reviewed admission strategies.

    def authorize(self, *, spec, writer_snapshot, board, now):
        raise ValueError("no implemented commissioning policy")


class FrozenTestPolicy(ExperimentPolicy):
    """Exact reviewed synthetic spec and writer identity for isolated tests only.

    Registration is a trusted Python-constructor operation, not authentication.
    Do not inject this test policy into a board connected to physical actuators.
    The normal board constructor and all shipped startup paths pass no policy.
    """
    kind = "isolated_test"

    def __init__(self, reviewed_spec, *, writer_instance, label):
        if not isinstance(reviewed_spec, dict):
            raise ValueError("test policy requires an exact reviewed specification")
        if not isinstance(writer_instance, str) or not writer_instance:
            raise ValueError("test policy requires an explicit writer instance")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("test policy requires an explicit isolated-test label")
        self._spec = copy.deepcopy(reviewed_spec)
        self._writer_instance = writer_instance
        self.label = label

    def authorize(self, *, spec, writer_snapshot, board, now):
        if spec != self._spec:
            raise ValueError("experiment differs from constructor-registered reviewed test spec")
        if writer_snapshot["writer_instance"] != self._writer_instance:
            raise ValueError("test policy writer instance changed")


class PrecisionExperimentOwner:
    """One bounded run; stop revokes pending work without rewriting a held pair.

    Capture and commit use board._teleop_lock. Candidate calculation is outside
    that lock so a delayed calculation cannot postpone operator cancellation.
    A terminal run requires board recovery/release before ordinary control;
    the board integration must honor ``requires_recovery`` even after active=False.
    """

    @staticmethod
    def validate_registration(policy=None, strategy=None):
        """Validate before a board constructor acquires its backend resources."""
        if policy is not None and not isinstance(policy, ExperimentPolicy):
            raise ValueError("explicit constructor-registered ExperimentPolicy required")
        strategy = PartialExperimentStrategy() if strategy is None else strategy
        if type(strategy) is not PartialExperimentStrategy and getattr(policy, "execution_allowed", False):
            from .upper_commissioning import ReviewedUpperPilot
            from .gravity_runtime import GravityRuntime
            if (type(policy) is not ReviewedUpperPilot or type(strategy) is not UpperPrecisionStrategy
                    or type(strategy.gravity_provider) is not GravityRuntime):
                raise ValueError("nondefault precision strategies are isolated-test only without the reviewed upper runtime")
        elif type(strategy) is PartialExperimentStrategy and getattr(policy, "strategy_kind", None) == "upper":
            raise ValueError("upper commissioning requires its complete-pose gravity strategy")
        return strategy

    def __init__(self, board, *, clock, feedback, policy=None, strategy=None):
        strategy = self.validate_registration(policy, strategy)
        self.board, self.clock, self.feedback, self._policy = board, clock, feedback, policy
        self._strategy = strategy
        self._active = False
        self._phase = "disabled" if policy is None else "idle"
        self._reason = "no experiment policy registered" if policy is None else "awaiting explicit experiment"
        self._controller = self._spec = self._writer_snapshot = None
        self._writer = self._run_id = self._token = self._pending = None
        self._binding = None
        self._last_raw = None
        self._interval_check = None
        self._began = self._phase_since = None
        self._requires_recovery = False
        self._used_experiments = set()
        self._owner_generation = self._commits = 0
        self._hold_sync_commits = self._compensation_updates = 0
        self._history_snapshot = self._history_binding = self._command_since = None
        self._entry = dict(qualified=False, reason="no complete raw/command history")
        self._entry_samples = deque(maxlen=1024)
        self._entry_cache_marker = None
        self._events = []
        self._revoked_tickets = set()
        self._residual_update_joints = frozenset()
        self._step_timings = deque(maxlen=32)

    @property
    def active(self):
        with self.board._teleop_lock:
            return self._active

    @property
    def policy(self):
        """Registration is constructor-only; replacing it requires a new owner."""
        return self._policy

    @property
    def requires_recovery(self):
        with self.board._teleop_lock:
            return self._requires_recovery

    def status(self, *, detail=True):
        with self.board._teleop_lock:
            if not detail:
                return dict(active=self._active, phase=self._phase, reason=self._reason,
                    run_id=self._run_id, owner_generation=self._owner_generation,
                    requires_recovery=self._requires_recovery,
                    policy_kind=self.policy.kind if self.policy is not None else "disabled",
                    physical_stop_verified=False, measured_arrival_verified=False,
                    entry={k: self._entry.get(k) for k in (
                        "qualified", "entry_kind", "reason", "raw_command_overlap_s",
                        "required_duration_s", "raw_static", "blocked_joints",
                        "diagnostic_reasons", "q_span_budget_rad")},
                    commits=self._commits, hold_sync_commits=self._hold_sync_commits,
                    compensation_updates=self._compensation_updates,
                    last_step_timing=dict(self._step_timings[-1]) if self._step_timings else None,
                    pending=self._pending is not None,
                    residual_update_joints=sorted(self._residual_update_joints),
                    events=[dict(e) for e in self._events if e.get("run_id") == self._run_id])
            return dict(active=self._active, phase=self._phase, reason=self._reason,
                        run_id=self._run_id, owner_generation=self._owner_generation,
                        requires_recovery=self._requires_recovery,
                        policy_kind=self.policy.kind if self.policy is not None else "disabled",
                        execution_allowed=bool(self.policy is not None and self.policy.execution_allowed),
                        production_policy_registered=bool(self.policy is not None and self.policy.execution_allowed),
                        physical_stop_verified=False, measured_arrival_verified=False,
                        entry=copy.deepcopy(self._entry), commits=self._commits,
                        hold_sync_commits=self._hold_sync_commits,
                        compensation_updates=self._compensation_updates,
                        last_raw_interval_check=copy.deepcopy(self._interval_check),
                        binding=copy.deepcopy(self._binding), pending=self._pending is not None,
                        residual_update_joints=sorted(self._residual_update_joints),
                        last_committed_snapshot=copy.deepcopy(self._writer_snapshot),
                        candidate=self._controller.snapshot() if self._controller is not None else None,
                        step_timing=dict(clock="time.perf_counter durations; control-clock timestamps named explicitly",
                            capacity=32, samples=[dict(row) for row in self._step_timings]),
                        events=copy.deepcopy(self._events))

    def _finish_timing(self, timing, outcome, reason=None):
        """Publish bounded diagnostics under the board lock, never a guard clock."""
        if timing is None or timing.get("_finished"):
            return
        timing["_finished"] = True
        timing["total_ms"] = (perf_counter() - timing["_started"]) * 1000.
        timing["outcome"] = outcome
        if reason is not None:
            timing["reason"] = str(reason)
        self._step_timings.append({key: value for key, value in timing.items()
                                   if not key.startswith("_")})

    def _now(self):
        return _number(self.clock(), "experiment clock")

    def _board_context(self):
        b = self.board
        if (getattr(b, "_state", None) != "ARMED" or getattr(b, "_operation", None) is not None
                or b._shutdown_requested.is_set() or b._cancel_event.is_set()):
            raise ValueError("board is not in an uninterrupted ARMED hold")
        if getattr(b, "_high_level_released", False) is not True:
            raise ValueError("high-level control release is not confirmed")
        if b._control.lease is not None or b._control.motion is not None or b._trajectory.active is not None:
            raise ValueError("jog or trajectory already owns the command writer")
        if b._control.status != "locked":
            raise ValueError("ordinary control must be locked before experiment ownership")
        writer = b._writer
        if writer is None or not writer.is_running():
            raise ValueError("command writer is unavailable")
        writer.raise_if_failed()
        snapshot = writer.get_joint_command_snapshot()
        binding = dict(epoch=b._control.epoch, board_generation=b._generation,
                       writer_instance=snapshot["writer_instance"])
        if any(type(binding[k]) is not int for k in ("epoch", "board_generation")):
            raise ValueError("invalid board control generation")
        return writer, snapshot, binding

    @staticmethod
    def _request(request, binding, run_id=None):
        fields = {"epoch", "board_generation"} | ({"run_id"} if run_id is not None else set())
        if not isinstance(request, dict) or set(request) != fields:
            raise ValueError("explicit current request identity is required")
        for name in ("epoch", "board_generation"):
            if type(request[name]) is not int or request[name] != binding[name]:
                raise ValueError("experiment request control generation changed")
        if run_id is not None and request["run_id"] != run_id:
            raise ValueError("experiment run identity changed")

    def _validate_spec(self, spec):
        if not isinstance(spec, dict) or set(spec) != self._strategy.spec_fields:
            raise ValueError("experiment requires a complete explicit specification")
        spec = copy.deepcopy(spec)
        if not isinstance(spec["experiment_id"], str) or not spec["experiment_id"].strip():
            raise ValueError("experiment_id must be a nonempty string")
        spec["context"] = _context(spec["context"])
        phases = spec["phase_timeouts_s"]
        if not isinstance(phases, dict) or set(phases) != self._strategy.phases:
            raise ValueError("every phase needs an explicit timeout")
        for name, value in phases.items():
            if _number(value, name + " timeout") <= 0:
                raise ValueError("phase timeouts must be positive")
        if _number(spec["max_total_duration_s"], "total timeout") <= 0:
            raise ValueError("total timeout must be positive")
        return spec

    def _raw(self, since_sequence=None, cache_instance=None):
        # Every active read requests the complete closed interval from the last
        # accepted raw cursor. Reading/preparing never consumes or advances it.
        if since_sequence is not None:
            value = copy.deepcopy(self.feedback(since_sequence=since_sequence, cache_instance=cache_instance))
        elif self._active:
            value = copy.deepcopy(self.feedback(
                since_sequence=self._last_raw["sample_sequence"],
                cache_instance=self._last_raw["cache_instance"]))
        else:
            value = copy.deepcopy(self.feedback())
        now = self._now()  # Feedback sampling itself may advance the real clock.
        required = {"schema_version", "source", "cache_instance", "sample_sequence", "sample_monotonic",
                    "now_monotonic", "age_s", "mode_machine", "mode_pr", "positions", "velocities",
                    "motor_flags", "valid", "raw_static", "invalid_generation"}
        if not isinstance(value, dict) or not required <= set(value):
            raise ValueError("complete raw precision feedback is unavailable; old cache cannot qualify")
        if (type(value["schema_version"]) is not int or value["schema_version"] != 1
                or value["source"] != "in_process_raw_lowstate_callback" or value["valid"] is not True):
            raise ValueError("raw precision feedback is invalid or has the wrong provenance")
        if (not isinstance(value["cache_instance"], str) or not value["cache_instance"]
                or any(type(value[k]) is not int or value[k] < 0 for k in ("sample_sequence", "invalid_generation"))):
            raise ValueError("raw feedback identity is invalid")
        if (type(value["mode_machine"]) is not int or value["mode_machine"] != 5
                or type(value["mode_pr"]) is not int or value["mode_pr"] != 0):
            raise ValueError("raw feedback mode changed")
        sample = _number(value["sample_monotonic"], "raw sample time")
        reported_now = _number(value["now_monotonic"], "raw evaluation time")
        age = _number(value["age_s"], "raw feedback age")
        maximum_age = self._spec["max_age_s"] if self._spec is not None and self._active else .1
        if (sample < 0 or not sample <= reported_now <= now or not 0 <= now-sample <= maximum_age
                or not math.isclose(age, reported_now-sample, abs_tol=1e-8, rel_tol=1e-8)):
            raise ValueError("raw feedback age or time is invalid")
        for field in ("positions", "velocities", "motor_flags"):
            if not isinstance(value[field], dict) or set(value[field]) != set(UPPER_JOINTS):
                raise ValueError("complete raw sixteen-joint " + field + " required")
        for name in UPPER_JOINTS:
            _number(value["positions"][name], name + " raw q")
            _number(value["velocities"][name], name + " raw dq")
            if type(value["motor_flags"][name]) is not int or value["motor_flags"][name] != 0:
                raise ValueError(name + " raw motor flags are not explicitly zero")
        raw_static = value["raw_static"]
        if (not isinstance(raw_static, dict) or type(raw_static.get("violation_generation")) is not int
                or raw_static["violation_generation"] < 0):
            raise ValueError("raw violation history is unavailable")
        return value, now

    def _check_raw_interval(self, raw, commands):
        """Apply independent raw-frame speed/q guards without inventing q/dq pairs."""
        interval = raw.get("raw_interval")
        self._interval_check = dict(guard_passed=False, phase=self._controller.phase,
                                   command_generation=self._writer_snapshot["generation"],
                                   interval=copy.deepcopy(interval))
        required = {"requested_since_sequence", "first_sequence", "last_sequence", "complete", "valid", "statistics_complete",
                    "sample_count", "start_monotonic", "end_monotonic", "max_abs_dq", "q_min", "q_max"}
        if not isinstance(interval, dict) or not required <= set(interval):
            raise ValueError("complete raw interval guards are unavailable")
        if (interval["complete"] is not True or interval["valid"] is not True
                or interval["statistics_complete"] is not True):
            raise ValueError("raw interval coverage or health is invalid")
        if any(type(interval[key]) is not int for key in (
                "requested_since_sequence", "first_sequence", "last_sequence", "sample_count")):
            raise ValueError("raw interval sequence/count types are invalid")
        first, last = interval["first_sequence"], interval["last_sequence"]
        if (first != self._last_raw["sample_sequence"] or interval["requested_since_sequence"] != first
                or last != raw["sample_sequence"] or last < first
                or interval["sample_count"] != last-first+1):
            raise ValueError("raw interval does not cover the complete accepted-cursor range")
        start = _number(interval["start_monotonic"], "raw interval start")
        end = _number(interval["end_monotonic"], "raw interval end")
        if (start != self._last_raw["sample_monotonic"] or end != raw["sample_monotonic"]
                or start > end):
            raise ValueError("raw interval endpoint times do not match its raw snapshots")
        for field in ("max_abs_dq", "q_min", "q_max"):
            if not isinstance(interval[field], dict) or set(interval[field]) != set(UPPER_JOINTS):
                raise ValueError("raw interval requires all sixteen axes: " + field)
        limits = self._strategy.limits(self._controller)
        entry_positions = self._strategy.entry_positions(self._controller)
        for name in UPPER_JOINTS:
            peak = _number(interval["max_abs_dq"][name], name + " interval speed peak")
            lo = _number(interval["q_min"][name], name + " interval position minimum")
            hi = _number(interval["q_max"][name], name + " interval position maximum")
            if (peak < 0 or not lo <= raw["positions"][name] <= hi
                    or not lo <= self._last_raw["positions"][name] <= hi
                    or peak < max(abs(raw["velocities"][name]), abs(self._last_raw["velocities"][name]))):
                raise ValueError(name + " raw interval extrema are inconsistent")
            lim = limits[name]
            speed_limit = (self._controller._transfer_speed_limit(name)
                           if self._controller.phase in self._strategy.transfer_phases
                           else lim["hard_speed_rad_s"])
            if peak > speed_limit:
                raise ValueError(name + " raw interval speed exceeded experiment bound")
            if lo < lim["q_lower"] or hi > lim["q_upper"]:
                raise ValueError(name + " raw interval position exceeded model bounds")
            entry = entry_positions[name]
            if max(abs(lo-entry), abs(hi-entry)) > lim["max_actual_excursion_rad"]:
                raise ValueError(name + " raw interval displacement from experiment entry exceeded budget")
            # Compare with the last committed command, never the pending q.
            # The raw-capture/CAS boundary is not an exact historical command
            # timestamp; this is a current-reference guard, not a tracking log.
            held_q = commands[name]["q"]
            if max(abs(lo-held_q), abs(hi-held_q)) > lim["max_tracking_error_rad"]:
                raise ValueError(name + " raw interval held-command tracking error exceeded budget")
        self._interval_check["guard_passed"] = True

    @staticmethod
    def _state(raw, now):
        return dict(sample_monotonic=raw["sample_monotonic"], now_monotonic=now,
                    positions=copy.deepcopy(raw["positions"]), velocities=copy.deepcopy(raw["velocities"]))

    def _observe_entry(self, snapshot, binding, raw, now):
        if self._history_snapshot != snapshot or self._history_binding != binding:
            self._history_snapshot, self._history_binding = copy.deepcopy(snapshot), dict(binding)
            self._command_since = now
            self._entry_samples.clear()
            self._entry_cache_marker = None
        if not self._strict_transfer():
            return self._observe_bounded_entry(snapshot, raw, now)
        gate = raw["raw_static"]
        fields = {"valid", "qualified", "stationary_since_monotonic", "latest_sample_monotonic",
                  "continuous_duration_s", "samples", "required_duration_s", "velocity_limit_rad_s",
                  "max_gap_s", "all16_raw_dq_verified"}
        if not fields <= set(gate):
            raise ValueError("complete raw stationary history is unavailable")
        if (gate["required_duration_s"] != 3. or gate["velocity_limit_rad_s"] != .03
                or not 0 < _number(gate["max_gap_s"], "raw maximum gap") <= .05):
            raise ValueError("raw history gate does not retain the required limits")
        qualified = False
        overlap = 0.
        if gate["valid"] is True and gate["qualified"] is True and gate["all16_raw_dq_verified"] is True:
            start = _number(gate["stationary_since_monotonic"], "raw quiet start")
            end = _number(gate["latest_sample_monotonic"], "raw quiet end")
            duration = _number(gate["continuous_duration_s"], "raw quiet duration")
            if not start <= end == raw["sample_monotonic"] <= now or duration < 3. or end-start < 3.:
                raise ValueError("raw history interval is inconsistent")
            if type(gate["samples"]) is not int or gate["samples"] < 2:
                raise ValueError("raw history has insufficient distinct samples")
            if any(abs(v) > .03 for v in raw["velocities"].values()):
                raise ValueError("raw history claims qualification while current raw speed exceeds limit")
            overlap = max(0., end-max(start, self._command_since))
            qualified = overlap >= 3.
        self._entry = dict(qualified=qualified, entry_kind='strict_raw_static',
                           command_stable_since_monotonic=self._command_since,
                           raw_command_overlap_s=overlap, required_duration_s=3.,
                           writer_generation=snapshot["generation"],
                           raw_static={key: gate.get(key) for key in (
                               "continuous_duration_s", "velocity_limit_rad_s", "current_reasons",
                               "last_reset_reasons", "reset_count")},
                           reason="qualified raw and command overlap" if qualified else "waiting for overlapping raw and unchanged-command history")
        return raw, now

    def _strict_transfer(self):
        kind = getattr(self.policy, 'entry_kind', 'strict_raw_static')
        if kind not in ('strict_raw_static', 'bounded_support_transfer'):
            raise ValueError('unknown explicit entry policy')
        return kind == 'strict_raw_static'

    def _observe_bounded_entry(self, snapshot, raw, now):
        marker = (raw['cache_instance'], raw['invalid_generation'])
        if marker != self._entry_cache_marker:
            self._entry_samples.clear()
            self._entry_cache_marker = marker
        current = (raw['sample_monotonic'], raw['sample_sequence'])
        if not self._entry_samples or current[1] > self._entry_samples[-1][1]:
            self._entry_samples.append(current)
        elif current != self._entry_samples[-1]:
            raise ValueError('entry sample identity or time regressed')
        cutoff = current[0]-3.
        while len(self._entry_samples) > 1 and self._entry_samples[1][0] <= cutoff:
            self._entry_samples.popleft()
        start, sequence = self._entry_samples[0]
        overlap = max(0., current[0]-max(start, self._command_since))
        evidence = None
        if overlap >= 3.:
            raw, now = self._raw(since_sequence=sequence, cache_instance=raw['cache_instance'])
            evidence = evaluate_support_hold_entry(raw, now_monotonic=now, **self.policy.entry_settings())
        qualified = bool(evidence and evidence['feedback_window_ok'])
        self._entry = dict(qualified=qualified, entry_kind='bounded_support_transfer',
            command_stable_since_monotonic=self._command_since, raw_command_overlap_s=overlap,
            required_duration_s=3., writer_generation=snapshot['generation'], evidence=evidence,
            blocked_joints=({name: item for name, item in evidence['joints'].items()
                             if not item['feedback_window_ok']} if evidence else {}),
            diagnostic_reasons=list(evidence['reasons']) if evidence else [],
            q_span_budget_rad=evidence['q_span_budget_rad'] if evidence else None,
            physical_stop_verified=False, identification_verified=False,
            velocity_consistency='not_used_as_static_identification',
            reason='bounded hold and unchanged-command window qualified' if qualified else
                   'waiting for bounded complete feedback and unchanged-command window')
        return raw, now

    def _reset_history(self):
        self._history_snapshot = self._history_binding = self._command_since = None
        self._entry_samples.clear()
        self._entry_cache_marker = None

    def _revoke_pending(self):
        """Revoke exactly issued work; its eventual result cannot affect a new run."""
        if self._pending is not None:
            self._finish_timing(self._pending.get("timing"), "revoked")
            self._revoked_tickets.add(self._pending["ticket_id"])
        self._pending = None
        self._owner_generation += 1
        self._token = uuid4().hex if self._active else None

    def _terminate(self, reason, phase="cancelled"):
        was_active = self._active
        self._active = False
        if self._pending is not None:
            self._finish_timing(self._pending.get("timing"), phase, reason)
        self._revoke_pending()
        self._residual_update_joints = frozenset()
        self._reset_history()
        if was_active:
            self._phase, self._reason = phase, str(reason)
            self._requires_recovery = True
            if self._controller is not None:
                self._controller.cancel(str(reason))
            try:
                stamp = self._now()
            except Exception:
                stamp = None  # Revocation must still finish when the clock itself failed.
            self._events.append(dict(event=phase, reason=str(reason), at=stamp, run_id=self._run_id))
        elif (self._requires_recovery and getattr(self.board, "_state", None) == "DISARMED"
              and self.board._writer is None and self.board._lowcmd_publisher is None
              and self.board._operation is None):
            # Observed release is the only reset. Calling cancel on a held writer
            # never grants a fresh jog lease or resets a failed experiment.
            self._requires_recovery = False
            self._phase, self._reason = "idle", "explicit control release boundary observed"
        return self.status()

    def cancel(self, reason="explicit experiment cancellation"):
        """No writer call or automatic DISARM; the board owns recovery/release."""
        with self.board._teleop_lock:
            return self._terminate(reason)

    invalidate = cancel

    def begin(self, spec, request, *, return_status=True):
        with self.board._teleop_lock:
            if self.policy is None:
                raise ValueError("precision experiment disabled: no registered policy")
            if self._active or self._requires_recovery:
                raise ValueError("existing experiment or terminal recovery still owns this session")
            spec = self._validate_spec(spec)
            if spec["experiment_id"] in self._used_experiments:
                raise ValueError("experiment identity already used; automatic retry is forbidden")
            now = self._now()
            writer, snapshot, binding = self._board_context()
            self._request(request, binding)
            if spec["context"]["epoch"] != binding["epoch"]:
                raise ValueError("model context ARM epoch changed")
            self.policy.authorize(spec=spec, writer_snapshot=snapshot, board=self.board, now=now)
            raw, now = self._raw()
            raw, now = self._observe_entry(snapshot, binding, raw, now)
            if not self._entry["qualified"]:
                raise ValueError("continuous three-second raw/command overlap is not qualified")
            generation = self._owner_generation
            strict_transfer = self._strict_transfer()
            captured_at = now
        # Model work may be slow. STOP remains able to revoke this capture,
        # and no durable claim or writer ownership exists until revalidation.
        controller = self._strategy.create(spec=spec, commands=snapshot["commands"],
            state=self._state(raw, now), strict_transfer=strict_transfer, clock=self._now)
        with self.board._teleop_lock:
            if (self._active or self._requires_recovery or self._owner_generation != generation
                    or spec["experiment_id"] in self._used_experiments):
                raise ValueError("experiment entry changed during controller preparation")
            current_writer, current_snapshot, current_binding = self._board_context()
            if current_writer is not writer or current_snapshot != snapshot or current_binding != binding:
                raise ValueError("writer or control identity changed during controller preparation")
            self._request(request, current_binding)
            latest, now = self._raw(since_sequence=raw["sample_sequence"],
                                    cache_instance=raw["cache_instance"])
            if (latest["cache_instance"] != raw["cache_instance"]
                    or latest["invalid_generation"] != raw["invalid_generation"]):
                raise ValueError("raw feedback changed or became invalid during controller preparation")
            if (strict_transfer and latest["raw_static"]["violation_generation"]
                    != raw["raw_static"]["violation_generation"]):
                raise ValueError("raw stationary history violated during controller preparation")
            if not 0 <= now-captured_at or not 0 <= now-raw["sample_monotonic"] <= spec["max_age_s"]:
                raise ValueError("controller preparation outlived its captured raw feedback")
            latest, now = self._observe_entry(current_snapshot, current_binding, latest, now)
            if not self._entry["qualified"]:
                raise ValueError("continuous three-second raw/command overlap no longer qualified")
            if controller.fault is not None:
                raise ValueError(controller.fault)
            _, _, q, dq = controller._state(self._state(latest, now))
            controller._tracking_error(controller.commands, q)
            controller._ideal(controller.commands, q, dq)
            self._strategy.validate_commit(controller, latest, now, spec["context"])
            self.policy.authorize(spec=spec, writer_snapshot=current_snapshot, board=self.board, now=now)
            now = self._now()
            if not 0 <= now-raw["sample_monotonic"] <= spec["max_age_s"]:
                raise ValueError("captured raw feedback expired during entry policy validation")
            self._strategy.validate_commit(controller, latest, now, spec["context"])
            claim_run = getattr(self.policy, "claim_run", None)
            if claim_run is not None:
                if not callable(claim_run):
                    raise ValueError("registered policy has an invalid single-run claim hook")
                # A durable commissioning claim must succeed before ownership
                # becomes active. Test policies need not implement this hook.
                claim_run(spec=copy.deepcopy(spec), board=self.board)
            self._used_experiments.add(spec["experiment_id"])
            self._residual_update_joints = frozenset()
            self._spec, self._controller = spec, controller
            self._writer, self._writer_snapshot = writer, snapshot
            self._binding = dict(binding, cache_instance=raw["cache_instance"],
                                 model_revision=spec["context"]["model_revision"],
                                 payload_revision=spec["context"]["payload_revision"])
            self._last_raw = copy.deepcopy(raw)
            self._interval_check = None
            self._run_id, self._token = uuid4().hex, uuid4().hex
            self._step_timings.clear()
            self._began = self._phase_since = now
            self._active, self._phase, self._reason = True, self._strategy.transfer_phase, self._strategy.initial_reason
            self._commits = 0
            self._hold_sync_commits = self._compensation_updates = 0
            self._events.append(dict(event="begin", at=now, run_id=self._run_id, experiment_id=spec["experiment_id"]))
            return self.status() if return_status else None

    def _check_deadlines(self, now):
        if now < self._phase_since or now-self._began > self._spec["max_total_duration_s"]:
            raise ValueError("experiment total deadline or clock violated")
        if now-self._phase_since > self._spec["phase_timeouts_s"][self._controller.phase]:
            raise ValueError("experiment phase deadline exceeded")

    def _check_commit_time(self, now, pending, raw):
        self._check_deadlines(now)
        if not 0 <= now-pending["captured_monotonic"] <= self._spec["max_dt_s"]:
            raise ValueError("pending experiment computation expired or clock regressed")
        if not 0 <= now-raw["sample_monotonic"] <= self._spec["max_age_s"]:
            raise ValueError("raw feedback expired before command commit")
        deadline = self._strategy.prediction_deadline(pending["candidate"])
        if deadline is not None and now > deadline:
            raise ValueError("captured gravity expired before command commit")

    def _capture_active(self):
        now = self._now()
        self._check_deadlines(now)
        writer, snapshot, binding = self._board_context()
        if writer is not self._writer or any(binding[k] != self._binding[k] for k in binding):
            raise ValueError("experiment owner/control/writer identity changed")
        if snapshot != self._writer_snapshot:
            raise ValueError("command writer generation or complete command changed")
        self.policy.authorize(spec=self._spec, writer_snapshot=snapshot, board=self.board, now=now)
        raw, now = self._raw()
        self._check_deadlines(now)  # Policy/feedback reads consume real wall time.
        if raw["cache_instance"] != self._binding["cache_instance"]:
            raise ValueError("raw feedback cache identity changed")
        if raw["invalid_generation"] != self._last_raw["invalid_generation"]:
            health = raw.get("health") or {}
            raise ValueError("raw invalid callback history changed during experiment: "
                "sequence=%s, reasons=%s" % (health.get("last_invalid_sequence"),
                                           health.get("last_invalid_reasons")))
        if (self._strict_transfer() and self._controller.phase in self._strategy.transfer_phases
                and raw["raw_static"]["violation_generation"] != self._last_raw["raw_static"]["violation_generation"]):
            raise ValueError("raw stationary history violated during support transfer")
        self._check_raw_interval(raw, snapshot["commands"])
        return now, snapshot, raw

    def prepare_step(self):
        """Capture under the board lock, calculate outside it, return an opaque ticket."""
        started = perf_counter()
        with self.board._teleop_lock:
            if not self._active:
                return None
            timing = dict(_started=started, run_id=self._run_id, phase=self._controller.phase,
                stage="capture", prepare_lock_wait_ms=(perf_counter()-started)*1000.,
                previous_accepted_monotonic=self._controller.last_now)
            try:
                if self._pending is not None:
                    raise ValueError("another experiment calculation is pending")
                captured_at = self._now()
                stage_started = perf_counter()
                now, snapshot, raw = self._capture_active()
                timing.update(capture_ms=(perf_counter()-stage_started)*1000.,
                              captured_monotonic=now,
                              capture_update_dt_s=now-self._controller.last_now,
                              raw_sample_monotonic=raw["sample_monotonic"])
                # Re-reading the accepted frame is not a new control update.
                # All raw/owner guards above still run; no cursor or clock resets.
                if (self._hold_sync_commits > 0
                        and raw["sample_sequence"] == self._last_raw["sample_sequence"]
                        and raw["sample_monotonic"] == self._last_raw["sample_monotonic"]):
                    dt = now - self._controller.last_now
                    if not 0 <= dt <= self._spec["max_dt_s"]:
                        raise ValueError("waiting for new raw feedback exceeded update bound: "
                            "dt_s=%.9f, max_dt_s=%.9f" % (dt, self._spec["max_dt_s"]))
                    self._finish_timing(timing, "waiting_for_feedback")
                    return None
                timing["stage"] = "clone"
                stage_started = perf_counter()
                candidate = copy.deepcopy(self._controller)
                if hasattr(candidate, "_last_step_timing"):
                    candidate._last_step_timing = None
                timing["clone_ms"] = (perf_counter()-stage_started)*1000.
                ticket_id = uuid4().hex
                timing.update(ticket_id=ticket_id, stage="predict_and_controller")
                pending = dict(ticket_id=ticket_id, token=self._token, run_id=self._run_id,
                               owner_generation=self._owner_generation, binding=copy.deepcopy(self._binding),
                               expected_snapshot=snapshot, raw=raw,
                               captured_monotonic=captured_at, candidate=None,
                               timing=timing,
                               hold_sync=self._hold_sync_commits == 0,
                               residual_update_joints=frozenset(self._residual_update_joints))
                self._pending = pending
                context = copy.deepcopy(self._spec["context"])
            except Exception as exc:
                self._finish_timing(timing, "faulted", exc)
                self._terminate(exc, "faulted")
                return None
        # Operator stop can acquire _teleop_lock during this computation.
        calculation_started = perf_counter()
        try:
            if not pending["hold_sync"]:
                self._strategy.step(candidate, commands=snapshot["commands"],
                    state=self._state(raw, now), context=context, clock=self._now,
                    residual_update_joints=pending["residual_update_joints"])
        except Exception as exc:
            candidate.cancel("candidate calculation failed: " + str(exc))
        calculation_ms = (perf_counter()-calculation_started)*1000.
        ready_started = perf_counter()
        with self.board._teleop_lock:
            if self._pending is pending and self._token == pending["token"] and self._active:
                timing.update(predict_and_controller_ms=calculation_ms,
                    result_lock_wait_ms=(perf_counter()-ready_started)*1000.,
                    stage="awaiting_commit")
                if getattr(candidate, "_last_step_timing", None) is not None:
                    timing.update(candidate._last_step_timing)
                pending["candidate"] = candidate
        return ticket_id

    def commit_step(self, ticket_id, *, return_status=True):
        waiting_started = perf_counter()
        with self.board._teleop_lock:
            if ticket_id is not None and ticket_id in self._revoked_tickets:
                return self.status() if return_status else None
            if not self._active:
                return self.status() if return_status else None  # A late result cannot reactivate or rewrite a held command.
            timing = None
            commit_started = perf_counter()
            try:
                pending = self._pending
                if (pending is None or pending["ticket_id"] != ticket_id or pending["candidate"] is None
                        or pending["token"] != self._token or pending["run_id"] != self._run_id
                        or pending["owner_generation"] != self._owner_generation
                        or pending["binding"] != self._binding
                        or pending["residual_update_joints"] != self._residual_update_joints):
                    raise ValueError("pending experiment result identity is invalid")
                timing = pending["timing"]
                timing.update(commit_lock_wait_ms=(commit_started-waiting_started)*1000.,
                              stage="commit")
                now, snapshot, raw = self._capture_active()
                self._check_commit_time(now, pending, raw)
                if (raw["invalid_generation"] != pending["raw"]["invalid_generation"]
                        or self._strict_transfer() and self._controller.phase in self._strategy.transfer_phases
                        and raw["raw_static"]["violation_generation"] != pending["raw"]["raw_static"]["violation_generation"]):
                    raise ValueError("raw feedback violated a guard while the result was pending")
                candidate = pending["candidate"]
                if candidate.fault is not None:
                    raise ValueError(candidate.fault)
                hold_sync = pending["hold_sync"]
                if hold_sync != (self._hold_sync_commits == 0):
                    raise ValueError("hold synchronization identity changed")
                if hold_sync:
                    if (self._commits != 0 or self._compensation_updates != 0
                            or self._controller.revision != 0 or candidate.revision != 0
                            or self._controller.phase != self._strategy.transfer_phase
                            or candidate.phase != self._strategy.transfer_phase
                            or candidate.commands != self._controller.commands
                            or candidate.commands != self._strategy.original_commands(candidate)
                            or candidate.commands != snapshot["commands"]):
                        raise ValueError("hold synchronization must preserve original commands")
                    if (raw["sample_monotonic"] <= self._controller.last_sample
                            or now < self._controller.last_now):
                        raise ValueError("hold synchronization requires advancing feedback")
                # Recheck the candidate against the newest state, not just the
                # captured feedback. A recovered bad callback is caught above.
                _, _, q, dq = candidate._state(self._state(raw, now))
                candidate._tracking_error(candidate.commands, q)
                candidate._ideal(candidate.commands, q, dq)
                self._strategy.validate_commit(candidate, raw, now, self._spec["context"])
                if snapshot != pending["expected_snapshot"]:
                    raise ValueError("pending complete command snapshot is stale")
                # Acquire the existing reentrant writer transaction lock before
                # the final clock check: waiting for that lock cannot silently
                # move a permitted calculation past its deadline/state age.
                with self._writer._cmd_lock:
                    # Lock order is board -> writer -> cache. Cache callbacks
                    # acquire neither board nor writer locks. Re-read both the
                    # latest state and its entire interval after waiting for
                    # the writer lock, so intervening raw spikes cannot vanish.
                    now, final_snapshot, raw = self._capture_active()
                    self._check_commit_time(now, pending, raw)
                    _, _, q, dq = candidate._state(self._state(raw, now))
                    candidate._tracking_error(candidate.commands, q)
                    candidate._ideal(candidate.commands, q, dq)
                    self._strategy.validate_commit(candidate, raw, now, self._spec["context"])
                    if final_snapshot != pending["expected_snapshot"]:
                        raise ValueError("pending command changed before final interval validation")
                    if hold_sync:
                        # Synchronize metadata to the exact validated raw sample.
                        # No compensation step or deadline reset occurs here.
                        candidate.last_sample = raw["sample_monotonic"]
                        ideal = candidate._ideal(candidate.commands, q, dq)
                        candidate.before_torque = dict(ideal)
                        candidate.after_torque = dict(ideal)
                    elif self._controller.phase == self._strategy.transfer_phase:
                        # Reclaim elapsed computation time without inventing a
                        # future sample or enlarging the accepted rate/endpoint.
                        # The original accepted controller stays unchanged until
                        # CAS; B deliberately retains its prepared calculation.
                        refresh_now = self._now()
                        self._check_commit_time(refresh_now, pending, raw)
                        self._strategy.refresh_transfer(candidate, accepted=self._controller,
                            commands=final_snapshot["commands"], state=self._state(raw, refresh_now),
                            context=self._spec["context"])
                        if getattr(candidate, "_last_refresh_timing", None) is not None:
                            timing.update(candidate._last_refresh_timing)
                    # A policy's independent expiry can pass during the last
                    # feedback read or candidate validation. Reauthorize here,
                    # then account for that check's own elapsed wall time too.
                    self.policy.authorize(spec=self._spec, writer_snapshot=final_snapshot,
                                          board=self.board, now=self._now())
                    now = self._now()
                    self._check_commit_time(now, pending, raw)
                    self._strategy.validate_commit(candidate, raw, now, self._spec["context"])
                    now = self._now()
                    self._check_commit_time(now, pending, raw)
                    previous_phase = self._controller.phase
                    previous_event_count = len(self._controller.stage_events)
                    committed = self._writer.compare_and_update_joint_commands(
                        expected_snapshot=pending["expected_snapshot"], commands=candidate.commands,
                        selected_joints=self._spec["selected_joints"])
                    # CAS really accepted this pair, even if the following clock
                    # read fails. Never report or restore the older snapshot.
                    self._controller, self._writer_snapshot = candidate, committed
                    self._last_raw = copy.deepcopy(raw)
                    self._pending = None
                    if hold_sync:
                        self._hold_sync_commits += 1
                    else:
                        self._commits += 1
                        if (previous_phase == self._strategy.transfer_phase
                                and candidate.commands != final_snapshot["commands"]):
                            self._compensation_updates += 1
                    accepted_now = self._now()
                    timing["accepted_monotonic"] = accepted_now
                    if accepted_now < now:
                        raise ValueError("experiment clock regressed across command acceptance")
                    # A post-CAS timestamp conservatively excludes the previous
                    # transaction's cost from the next command slew budget.
                    candidate.last_now = accepted_now
                    if getattr(candidate, "_last_refresh_timing", None) is not None:
                        # A slow CAS is already real. Latch that accepted pair
                        # before faulting; never roll back or report zero writes.
                        self._strategy.validate_commit(candidate, raw, accepted_now, self._spec["context"])
                    if hold_sync:
                        self._events.append(dict(event="hold_synced",
                            at=accepted_now, run_id=self._run_id))
                        # Include the unchanged CAS cost in the sync budget.
                        # A failure here still records that the CAS was accepted.
                        self._check_commit_time(accepted_now, pending, raw)
                    for event in candidate.stage_events[previous_event_count:]:
                        event["accepted_monotonic"] = accepted_now
                if candidate.phase != previous_phase:
                    self._phase_since = accepted_now
                    self._events.append(dict(event=candidate.phase, at=accepted_now, run_id=self._run_id))
                self._phase = candidate.phase
                self._reason = (
                    "original hold synchronized; compensation has not started" if hold_sync
                    else ("waiting for explicit restoration" if self._strategy.kind == "partial"
                          else "waiting for explicit tracking") if self._phase == self._strategy.ready_phase
                    else "bounded experiment update committed")
            except Exception as exc:
                if timing is not None:
                    timing["commit_ms"] = (perf_counter()-commit_started)*1000.
                self._finish_timing(timing, "faulted", exc)
                self._terminate(exc, "faulted")
            else:
                timing["commit_ms"] = (perf_counter()-commit_started)*1000.
                self._finish_timing(timing, "committed")
            return self.status() if return_status else None

    def tick(self, *, return_status=True):
        if not self.active:
            with self.board._teleop_lock:
                if self.policy is None or self._requires_recovery:
                    return self.status() if return_status else None
                try:
                    _, snapshot, binding = self._board_context()
                    raw, now = self._raw()
                    self._observe_entry(snapshot, binding, raw, now)
                except Exception as exc:
                    self._reset_history()
                    self._entry = dict(qualified=False, reason=str(exc))
                return self.status() if return_status else None
        ticket = self.prepare_step()
        return (self.commit_step(ticket, return_status=return_status) if ticket is not None
                else self.status() if return_status else None)

    def request_restore(self, request, *, return_status=True):
        if self._strategy.kind != "partial":
            raise ValueError("restoration is only available to the partial A/B strategy")
        if getattr(self.policy, 'allow_restore', True) is not True:
            raise ValueError('registered A-only profile does not authorize restoration')
        return self._request_progress(request, return_status=return_status)

    def request_tracking(self, request, *, return_status=True):
        """Explicit Upper transition, separately permitted by a live profile."""
        if self._strategy.kind != "upper":
            raise ValueError("tracking requires the upper-body strategy")
        if getattr(self.policy, "execution_allowed", False) and getattr(self.policy, "allow_tracking", False) is not True:
            raise ValueError("registered profile does not permit target recovery")
        return self._request_progress(request, return_status=return_status)

    def _request_progress(self, request, *, return_status=True):
        with self.board._teleop_lock:
            if not self._active:
                raise ValueError("no active experiment to restore")
            self._request(request, self._binding, self._run_id)
            if self._controller.phase != self._strategy.ready_phase:
                raise ValueError("explicit progression requires completed transfer and may start only once")
            try:
                now, _, _ = self._capture_active()
                candidate = copy.deepcopy(self._controller)
                result = self._strategy.start_tracking(candidate)
                if result["fault"]:
                    raise ValueError(result["fault"])
                self._check_deadlines(self._now())
                self._revoke_pending()
                self._controller = candidate
                self._phase, self._phase_since = self._strategy.tracking_phase, now
                self._events.append(dict(event=self._strategy.progress_event, at=now, run_id=self._run_id))
                self._reason = self._strategy.progress_reason
            except Exception as exc:
                self._terminate(exc, "faulted")
            return self.status() if return_status else None

    def request_residual_update(self, request, selected_joints, *, return_status=True):
        """Change only explicit residual permission; never rewrite a command pair."""
        with self.board._teleop_lock:
            if self._strategy.kind != "upper":
                raise ValueError("residual learning requires the isolated upper-body strategy")
            if getattr(self.policy, "execution_allowed", False):
                raise ValueError("commissioned upper pilot does not permit residual learning")
            if not self._active:
                raise ValueError("no active upper-body experiment")
            self._request(request, self._binding, self._run_id)
            if self._controller.phase not in (self._strategy.tracking_phase, self._strategy.holding_phase):
                raise ValueError("residual permission requires explicit tracking first")
            if not isinstance(selected_joints, (tuple, list, set, frozenset)):
                raise ValueError("explicit residual-update joint collection required")
            try:
                selected = frozenset(selected_joints)
            except TypeError as exc:
                raise ValueError("residual-update joints must be names") from exc
            if not selected <= set(self._spec["selected_joints"]):
                raise ValueError("residual permission may only include selected experiment joints")
            try:
                now, _, _ = self._capture_active()
                if selected != self._residual_update_joints:
                    self._revoke_pending()
                    self._residual_update_joints = selected
                    self._events.append(dict(event="residual_permission_changed", at=now,
                        run_id=self._run_id, selected_joints=sorted(selected)))
                    self._reason = "explicit residual permission changed; current command remains held"
            except Exception as exc:
                self._terminate(exc, "faulted")
            return self.status() if return_status else None
