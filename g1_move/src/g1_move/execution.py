"""Fail-closed, transport-independent left-arm execution.

No ROS, torch, SDK imports and no hardware I/O happen at import or construction.
The caller must supply reviewed live artifacts and a measured-state transport.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from .joints import LEFT_JOINTS, GROUPS
TERMINAL_STATES = {"succeeded", "aborted", "canceled", "rejected"}
# Legacy frontend also emits rejected on IPC timeout, which is not proof that
# the queued backend command cannot subsequently be accepted.
CONFIRMED_TERMINAL_STATES = TERMINAL_STATES - {"rejected"}
DEFAULT_CONFIG = {
    "max_state_age_sec": 0.25,
    "max_lowstate_age_sec": 0.10,
    "max_control_age_sec": 0.50,
    "max_backend_policy_age_sec": 2.0,
    "max_start_error_rad": 0.10,
    "max_plan_start_drift_rad": 0.015,
    "max_zero_time_start_error_rad": 0.005,
    "max_fixed_drift_rad": 0.01,
    "max_initial_speed_rad_sec": 0.03,
    "max_segment_speed_rad_sec": 0.35,
    "max_increment_rad": 0.12,
    "max_duration_sec": 60.0,
    "arrival_tolerance_rad": 0.015,
    "arrival_max_speed_rad_sec": 0.03,
    "arrival_stable_sec": 0.25,
    "arrival_timeout_sec": 8.0,
    "status_timeout_margin_sec": 12.0,
    "cancel_timeout_sec": 2.0,
    "poll_sec": 0.05,
}


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def safety_model_snapshot(model):
    """Stable model payload shared with the planner when creating an artifact."""
    return copy.deepcopy({k: v for k, v in model.items()
                          if k not in {"runtime", "cache"} and not k.startswith("_")})


def position_time_trajectory(trajectory):
    """Only these fields are consumed by the board's linear interpolator."""
    return {"joint_names": list(trajectory["joint_names"]), "points": [
        {"positions": list(point["positions"]), "time_from_start": point["time_from_start"]}
        for point in trajectory["points"]]}


def trajectory_signature(trajectory):
    return hashlib.sha256(_canonical(position_time_trajectory(trajectory)).encode()).hexdigest()


def control_summary(control):
    """Cancel means holding only after the board explicitly reports ARMED idle."""
    if not isinstance(control, dict):
        return {"control_state": "unknown", "disarmed": False, "physical_stop_verified": False}
    state = control.get("state")
    disarmed = state == "DISARMED" and control.get("lowcmd_active") is False
    holding = state == "ARMED" and control.get("lowcmd_active") is True and not control.get("active_goal_id")
    return {"control_state": "disarmed" if disarmed else "holding" if holding else str(state or "unknown").lower(),
            "disarmed": disarmed, "physical_stop_verified": False, "control": control}


class ExecutionManager:
    """Synchronous execution; cancel() may be called from another thread.

    A single instance admits one execution at a time. The gateway uses one shared
    instance so separate HTTP requests cannot race each other's prechecks.
    """
    def __init__(self, model, transport, record_dir=None, config=None):
        self.model = copy.deepcopy(model)
        self.joints = list(model.get("joint_names", LEFT_JOINTS))
        self.transport = transport
        self.record_dir = Path(record_dir) if record_dir else None
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update({k: v for k, v in config.items() if k in DEFAULT_CONFIG})
        for key, value in self.config.items():
            if _number(value, key) <= 0:
                raise ValueError(f"{key} must be positive")
        # Configuration may make hardware bounds stricter, never relax them.
        for key in (key for key in DEFAULT_CONFIG if key.startswith("max_") or key in {"arrival_tolerance_rad", "arrival_max_speed_rad_sec"}):
            if self.config[key] > DEFAULT_CONFIG[key]:
                raise ValueError(f"{key} cannot exceed the established safety bound")
        if self.config["arrival_stable_sec"] < DEFAULT_CONFIG["arrival_stable_sec"]:
            raise ValueError("arrival_stable_sec cannot shorten stable verification")
        self._execution_lock = threading.Lock()
        self._lock = threading.RLock()
        self._active_goal = None
        self._cancel_requested = set()
        self._last_status = {}
        self._used_plans = set()
        self._late_cancel_sent = set()
        self._cancel_errors = {}
        self._journal_error = None
        self._pending_record = None
        if self.record_dir and (self.record_dir / ".outstanding.json").exists():
            try:
                pending = json.loads((self.record_dir / ".outstanding.json").read_text())
                UUID(pending["goal_id"])
                if pending.get("schema_version") != 1:
                    raise ValueError("unsupported pending execution journal")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"unresolved execution journal cannot be verified: {exc}") from exc
            self._pending_record = pending
            self._active_goal = pending["goal_id"]
            self._used_plans.add(pending.get("plan_id"))
            if pending.get("cancel_requested") is True:
                self._cancel_requested.add(self._active_goal)
            register = getattr(self.transport, "track_goal", None)
            if register:
                register(self._active_goal)
        listener = getattr(self.transport, "set_status_listener", None)
        if listener:
            listener(self.observe_status)

    def _sync_record_directory(self):
        descriptor = os.open(self.record_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _save_pending(self, pending):
        if self.record_dir:
            target = self.record_dir / ".outstanding.json"
            if target.exists() and json.loads(target.read_text()).get("goal_id") != pending["goal_id"]:
                raise ValueError("another outstanding goal exists in the execution journal")
            temporary = target.with_suffix(".json.tmp")
            with temporary.open("w") as handle:
                handle.write(json.dumps(pending, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(target)
            self._sync_record_directory()
        self._pending_record = copy.deepcopy(pending)

    def _clear_pending(self, goal_id):
        if self.record_dir:
            target = self.record_dir / ".outstanding.json"
            if target.exists():
                if json.loads(target.read_text()).get("goal_id") != goal_id:
                    raise ValueError("refusing to clear another goal's pending journal")
                target.unlink()
                self._sync_record_directory()
        self._pending_record = None
        self._journal_error = None

    def _backend_policy(self):
        reader = getattr(self.transport, "get_backend_policy", None)
        policy = reader() if reader else None
        if not isinstance(policy, dict) or policy.get("verified") is not True:
            raise ValueError("backend endpoint policy is unverified; exact running process inspection required")
        if policy.get("endpoint_setpoint_compensation_enabled") is not False:
            raise ValueError("backend endpoint setpoint compensation must be proven disabled")
        if not policy.get("backend_instance") or not policy.get("source"):
            raise ValueError("backend policy lacks deployment/process identity")
        age = _number(policy.get("age_sec"), "backend policy age")
        if policy.get("age_source") != "local_receive" or not 0 <= age <= self.config["max_backend_policy_age_sec"]:
            raise ValueError("backend policy inspection is stale")
        return copy.deepcopy(policy)

    def _state(self, state, *, current):
        if not isinstance(state, dict) or state.get("schema_version") != 1 or state.get("provenance") != "live":
            raise ValueError("a live measured state is required")
        if state.get("source_verified") is not True:
            raise ValueError("state source is not verified; synthesized JointState is not measurement")
        if current:
            age = _number(state.get("age_sec"), "state age")
            if state.get("age_source") != "local_receive" or not 0 <= age <= self.config["max_state_age_sec"]:
                raise ValueError("state is stale or has an untrusted freshness clock")
            if not isinstance(state.get("sample_id"), (str, int)) or isinstance(state.get("sample_id"), bool):
                raise ValueError("state has no source sample identity")
        positions = state.get("joint_positions", {})
        required = self.model.get("measured_required_joints", self.joints + list(self.model.get("fixed_joint_defaults", {})))
        measured = state.get("measured_joints", [])
        if not isinstance(measured, list) or not set(required).issubset(measured):
            raise ValueError("all active and fixed collision-model joints must be measured")
        limits = self.model.get("all_joint_limits", self.model.get("joint_limits", {}))
        for name in required:
            value = _number(positions.get(name), f"measured {name}")
            if name in limits and not limits[name][0] <= value <= limits[name][1]:
                raise ValueError(f"measured {name} is outside model limits")
        if current:
            velocity = state.get("joint_velocities", {})
            measured_velocity = state.get("measured_velocity_joints", [])
            if not set(required).issubset(measured_velocity):
                raise ValueError("complete measured joint velocity is required")
            for name in required:
                _number(velocity.get(name), f"measured velocity {name}")
        return state

    def _control(self, control):
        if not isinstance(control, dict):
            raise ValueError("missing board control response")
        age = _number(control.get("age_sec"), "control age")
        lowstate_age = _number(control.get("lowstate_age"), "board LowState age")
        if control.get("age_source") != "local_receive" or not 0 <= age <= self.config["max_control_age_sec"]:
            raise ValueError("control response is stale")
        if not 0 <= lowstate_age <= self.config["max_lowstate_age_sec"]:
            raise ValueError("board LowState is stale")
        if control.get("state") != "ARMED" or control.get("lowcmd_active") is not True or control.get("high_level_released") is not True:
            raise ValueError("board must already be explicitly ARMED with active writer and released high-level control")
        if control.get("mode_machine") != 5 or control.get("mode_pr") != 0:
            raise ValueError("board LowState mode does not match G1-D mode 5/pr 0")
        if control.get("active_goal_id"):
            raise ValueError("board already has an active trajectory")
        return control

    def _trajectory(self, trajectory, measured):
        if self.joints not in list(GROUPS.values()) or trajectory.get("joint_names") != self.joints:
            raise ValueError("exact ordered supported G1-D group joints are required")
        points = trajectory.get("points")
        if not isinstance(points, list) or not 2 <= len(points) <= 30002:
            raise ValueError("trajectory requires between 2 and 30002 points")
        previous_time = None
        previous = None
        for index, point in enumerate(points):
            if not isinstance(point, dict):
                raise ValueError("trajectory point must be an object")
            stamp = _number(point.get("time_from_start"), "time_from_start")
            q = point.get("positions")
            if not isinstance(q, list) or len(q) != len(self.joints):
                raise ValueError("trajectory positions must match the selected group")
            if stamp < 0 or stamp > self.config["max_duration_sec"] or (previous_time is not None and stamp <= previous_time):
                raise ValueError("trajectory time must increase within 60 seconds")
            if previous_time is not None and round(stamp * 1e9) <= round(previous_time * 1e9):
                raise ValueError("trajectory timestamps collapse at ROS nanosecond precision")
            for column, name in enumerate(self.joints):
                value = _number(q[column], name)
                limits = self.model.get("joint_limits", {}).get(name)
                if not isinstance(limits, (list, tuple)) or len(limits) != 2:
                    raise ValueError(f"missing hard position limits for {name}")
                lower, upper = (_number(x, f"{name} limit") for x in limits)
                if lower >= upper or not lower <= value <= upper:
                    raise ValueError(f"{name} exceeds its position limits")
                speed = min(self.config["max_segment_speed_rad_sec"], _number(self.model.get("velocity_limits", {}).get(name), f"{name} velocity limit"))
                if speed <= 0:
                    raise ValueError("joint velocity bound must be positive")
                origin = measured[name] if previous is None else previous[column]
                delta = abs(value - origin)
                duration = stamp if previous_time is None else stamp - previous_time
                if previous is None and delta > self.config["max_start_error_rad"] + 1e-12:
                    raise ValueError("trajectory start is too far from measured pose")
                if duration == 0:
                    if delta > self.config["max_zero_time_start_error_rad"] + 1e-12:
                        raise ValueError("zero-time first point would jump from current pose")
                elif delta / duration > speed + 1e-12:
                    raise ValueError("trajectory segment exceeds velocity bound")
                if delta > self.config["max_increment_rad"] + 1e-12:
                    raise ValueError("trajectory segment exceeds increment bound")
            previous_time, previous = stamp, q
        if previous_time <= 0:
            raise ValueError("trajectory duration must be positive")
        return position_time_trajectory(trajectory)

    def _precheck(self, artifact, current_scene, reviewed):
        if reviewed is not True:
            raise ValueError("explicit review is required for each execution")
        if artifact.get("schema_version") != 1 or artifact.get("provenance") != "live" or artifact.get("checks", {}).get("passed") is not True:
            raise ValueError("only validated live artifacts are executable")
        try:
            UUID(artifact.get("plan_id", ""))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("plan_id must be a UUID") from exc
        for flag in ("model_verified", "station_verified", "tcp_verified"):
            if self.model.get(flag) is not True:
                raise ValueError(f"hardware blocked: {flag} is not true")
        if "collision_verified" in self.model and self.model["collision_verified"] is not True:
            raise ValueError("hardware blocked: collision model has not been verified")
        if self.model.get("execution_allowed") is False:
            raise ValueError("model explicitly forbids hardware execution")
        if artifact.get("model_id") != self.model.get("model_id") or artifact.get("model_snapshot") != safety_model_snapshot(self.model):
            raise ValueError("model configuration changed; replan required")
        if artifact.get("scene") != current_scene or current_scene.get("onsite_verified") is not True or current_scene.get("frame") != self.model.get("base_link", "torso_link"):
            raise ValueError("scene changed or has not been verified onsite")
        policy = self._backend_policy()
        policy_received_at = self.transport.now()
        source = self._state(artifact.get("source_state"), current=False)
        current = self._state(self.transport.get_state(), current=True)
        received_at = self.transport.now()
        measured = current["joint_positions"]
        for name in self.joints:
            if abs(measured[name] - source["joint_positions"][name]) > self.config["max_plan_start_drift_rad"]:
                raise ValueError("measured arm moved after planning; replan required")
        fixed = artifact.get("fixed_joints", {})
        configured_fixed = self.model.get("fixed_joint_defaults", {})
        observed_fixed = self.model.get("observed_fixed_joint_names", list(configured_fixed))
        if set(fixed) != set(configured_fixed) | set(observed_fixed):
            raise ValueError("artifact must freeze every fixed collision-model joint")
        for name, value in configured_fixed.items():
            if name not in observed_fixed and fixed[name] != value:
                raise ValueError("configured station joint changed; replan required")
        for name in observed_fixed:
            value = fixed[name]
            value = _number(value, f"fixed {name}")
            if abs(measured[name] - value) > self.config["max_fixed_drift_rad"] or abs(source["joint_positions"][name] - value) > self.config["max_fixed_drift_rad"]:
                raise ValueError("fixed joint pose changed; replan required")
        if any(abs(v) > self.config["max_initial_speed_rad_sec"] for n, v in current["joint_velocities"].items() if n in self.joints or n in observed_fixed):
            raise ValueError("robot has not settled before execution")
        trajectory = self._trajectory(artifact.get("trajectory", {}), measured)
        if artifact["checks"].get("trajectory_sha256") != trajectory_signature(trajectory):
            raise ValueError("trajectory differs from the collision-checked artifact")
        control = self._control(self.transport.get_control())
        control_received_at = self.transport.now()
        if current["age_sec"] + self.transport.now() - received_at > self.config["max_state_age_sec"]:
            raise ValueError("state aged while checking board control; acquire and review fresh state")
        if policy["age_sec"] + self.transport.now() - policy_received_at > self.config["max_backend_policy_age_sec"]:
            raise ValueError("backend policy inspection aged before publication")
        fresh_until = min(received_at + self.config["max_state_age_sec"] - current["age_sec"],
                          control_received_at + self.config["max_control_age_sec"] - control["age_sec"],
                          policy_received_at + self.config["max_backend_policy_age_sec"] - policy["age_sec"])
        return trajectory, policy, fresh_until

    def observe_status(self, status):
        """ROS callback stays active after an HTTP execution request has returned.

        Delayed acceptance after an earlier cancel needs another cancellation:
        the legacy backend ignores cancel until its submit callback accepts.
        No trajectory is ever resubmitted here.
        """
        if not isinstance(status, dict):
            return
        goal_id, state = status.get("goal_id"), status.get("state")
        with self._lock:
            if goal_id != self._active_goal or state not in TERMINAL_STATES | {"accepted", "executing"}:
                return
            previous = self._last_status.get(goal_id)
            if previous and previous.get("state") in CONFIRMED_TERMINAL_STATES:
                status, state = previous, previous["state"]
            self._last_status[goal_id] = copy.deepcopy(status)
            if state in CONFIRMED_TERMINAL_STATES:
                try:
                    self._clear_pending(goal_id)
                except (OSError, ValueError, TypeError) as exc:
                    self._journal_error = str(exc)
                    return
                self._active_goal = None
            elif state in {"accepted", "executing"} and goal_id in self._cancel_requested and goal_id not in self._late_cancel_sent:
                # Reserve before publication in case a synchronous test transport
                # calls this listener reentrantly.
                self._late_cancel_sent.add(goal_id)
                try:
                    self.transport.cancel(goal_id)
                except Exception as exc:
                    self._late_cancel_sent.discard(goal_id)
                    self._cancel_errors[goal_id] = str(exc)

    def _status(self, goal_id, timeout):
        status = self.transport.wait_status(goal_id, timeout)
        self.observe_status(status)
        with self._lock:
            return copy.deepcopy(self._last_status.get(goal_id))

    def _ownership(self):
        with self._lock:
            goal_id = self._active_goal
            return {"gateway_owned_goal_id": goal_id, "outstanding": goal_id is not None,
                    "activity_known": True,
                    "cancel_requested": goal_id in self._cancel_requested,
                    "gateway_goal_status": copy.deepcopy(self._last_status.get(goal_id)),
                    "cancel_error": self._cancel_errors.get(goal_id), "journal_error": self._journal_error}

    def control(self):
        """Read-only board query plus retained ownership, including on disconnect."""
        summary = self._query_control()
        ownership = self._ownership()
        data = dict(summary.get("control", {}))
        data.update(summary)
        data.update(ownership)
        if ownership["outstanding"]:
            # Idle is observable before the board accepts a queued publication.
            if data["control_state"] in {"holding", "disarmed"}:
                data["reported_control_state"] = data["control_state"]
                data["control_state"] = "unconfirmed"
            data["disarmed"] = False
        data.setdefault("state", "unknown")
        data.setdefault("age_sec", 0.0)
        data.setdefault("age_source", "local_receive")
        return data

    def _query_control(self):
        try:
            control = self.transport.get_control()
            age = _number(control.get("age_sec"), "control age")
            if control.get("age_source") != "local_receive" or not 0 <= age <= self.config["max_control_age_sec"]:
                raise ValueError("control reply freshness unverified")
            return control_summary(control)
        except Exception as exc:
            return {"control_state": "unknown", "disarmed": False, "physical_stop_verified": False, "control_error": str(exc)}

    def _arrival_evidence(self, state):
        evidence = {"measured_state": copy.deepcopy(state), "model_estimated_tcp": None,
                    "tcp_evidence": "kinematic model estimate only; no independent measured TCP"}
        if state is None:
            evidence["tcp_estimate_note"] = "no valid measured joint snapshot"
            return evidence
        if not self.model.get("urdf_path"):
            evidence["tcp_estimate_note"] = "model has no URDF for forward kinematics"
            return evidence
        try:
            from .model import forward_kinematics
            joints = dict(self.model.get("fixed_joint_defaults", {}))
            joints.update(state["joint_positions"])
            evidence["model_estimated_tcp"] = forward_kinematics(self.model, joints)
        except Exception as exc:
            # An unavailable FK estimate cannot hide q/dq evidence or turn an
            # unverified measured arrival into success.
            evidence["tcp_estimate_note"] = str(exc)
        return evidence

    def _arrival(self, goal_id, target, fixed):
        observed = self.model.get("observed_fixed_joint_names", list(self.model.get("fixed_joint_defaults", {})))
        fixed = {name: fixed[name] for name in observed}
        deadline = self.transport.now() + self.config["arrival_timeout_sec"]
        stable_since = None
        last_sample = None
        previous_sample_time = None
        last_error = None
        last_state = None
        count = 0
        while self.transport.now() < deadline:
            with self._lock:
                if goal_id in self._cancel_requested:
                    return {"verified": False, "reason": "canceled during arrival verification", "stable_sec": 0.0, **self._arrival_evidence(last_state)}
            try:
                state = self._state(self.transport.get_state(), current=True)
                last_state = state
                sample = state["sample_id"]
                # One repeatedly served sample cannot establish time stability.
                if sample == last_sample:
                    self.transport.sleep(self.config["poll_sec"])
                    continue
                now = self.transport.now()
                if previous_sample_time is not None and now - previous_sample_time > self.config["max_state_age_sec"]:
                    stable_since = None
                previous_sample_time, last_sample = now, sample
                count += 1
                errors = [abs(state["joint_positions"][name] - target[i]) for i, name in enumerate(self.joints)]
                last_error = max(errors)
                fixed_ok = all(abs(state["joint_positions"][n] - q) <= self.config["max_fixed_drift_rad"] for n, q in fixed.items())
                speed_ok = all(abs(state["joint_velocities"][n]) <= self.config["arrival_max_speed_rad_sec"] for n in self.joints + list(fixed))
                if last_error <= self.config["arrival_tolerance_rad"] and fixed_ok and speed_ok:
                    if stable_since is None:
                        stable_since = now
                    stable = now - stable_since
                    if stable + 1e-12 >= self.config["arrival_stable_sec"]:
                        return {"verified": True, "max_error_rad": last_error, "stable_sec": stable, "fresh_samples": count, **self._arrival_evidence(last_state)}
                else:
                    stable_since = None
            except Exception as exc:
                return {"verified": False, "reason": str(exc), "stable_sec": 0.0, "fresh_samples": count, **self._arrival_evidence(last_state)}
            self.transport.sleep(self.config["poll_sec"])
        return {"verified": False, "reason": "measured arrival did not stay within limits", "max_error_rad": last_error, "stable_sec": 0.0, "fresh_samples": count, **self._arrival_evidence(last_state)}

    def _monitor(self, artifact):
        state = self._state(self.transport.get_state(), current=True)
        observed = self.model.get("observed_fixed_joint_names", list(self.model.get("fixed_joint_defaults", {})))
        for name in observed:
            if abs(state["joint_positions"][name] - artifact["fixed_joints"][name]) > self.config["max_fixed_drift_rad"]:
                raise ValueError("measured fixed joint changed during execution")

    def _record_final(self, result):
        try:
            self._record(result)
            result["record_saved"] = self.record_dir is not None
        except (OSError, ValueError, TypeError) as exc:
            result["record_saved"] = False
            result["record_error"] = str(exc)
            if result["state"] == "succeeded":
                result["state"] = "record_unverified"

    def _record(self, result):
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            target = self.record_dir / f"{result['goal_id']}.json"
            temp = target.with_suffix(".json.tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            temp.replace(target)

    def execute(self, artifact, current_scene, reviewed=False):
        if not self._execution_lock.acquire(blocking=False):
            raise ValueError("another execution is active")
        goal_id = str(uuid4())
        attempted_send = False
        try:
            with self._lock:
                if self._active_goal is not None:
                    raise ValueError("an outstanding execution has an unconfirmed outcome; cancel and resolve it first")
            artifact, current_scene = copy.deepcopy(artifact), copy.deepcopy(current_scene)
            # Verify durable recording before measured-state acquisition, so I/O
            # cannot make an already checked start state stale before publish.
            try:
                self._record({"schema_version": 1, "goal_id": goal_id, "plan_id": artifact.get("plan_id"), "state": "precheck_only", "attempts": 0, "board_success": False, "arrival_verified": False})
            except (OSError, ValueError, TypeError) as exc:
                raise ValueError(f"execution recording unavailable: {exc}") from exc
            prepare = getattr(self.transport, "prepare_execution", None)
            if prepare: prepare(artifact, current_scene, reviewed)
            trajectory, policy, fresh_until = self._precheck(artifact, current_scene, reviewed)
            result = {"schema_version": 1, "goal_id": goal_id, "plan_id": artifact["plan_id"], "started_at": datetime.now(timezone.utc).isoformat(), "state": "executing", "board_success": False, "arrival_verified": False, "attempts": 1, "backend_policy": policy}
            with self._lock:
                if artifact["plan_id"] in self._used_plans:
                    raise ValueError("this plan was already submitted; create and review a new plan")
                try:
                    self._save_pending({"schema_version": 1, "goal_id": goal_id,
                                        "plan_id": artifact["plan_id"], "cancel_requested": False,
                                        "backend_instance": policy["backend_instance"],
                                        "created_at": datetime.now(timezone.utc).isoformat()})
                except (OSError, ValueError, TypeError) as exc:
                    raise ValueError(f"pending execution journal unavailable: {exc}") from exc
                if self.transport.now() > fresh_until:
                    self._clear_pending(goal_id)
                    raise ValueError("state or backend policy aged while recording pending execution; acquire a fresh plan")
                self._used_plans.add(artifact["plan_id"])
                self._active_goal = goal_id
                self._last_status.pop(goal_id, None)
                attempted_send = True  # A transport can fail after publication: never retry.
                # Cancellation cannot overtake publication and then be followed
                # by a delayed send of the trajectory it meant to cancel.
                self.transport.send_trajectory(goal_id, trajectory)
            deadline = self.transport.now() + trajectory["points"][-1]["time_from_start"] + self.config["status_timeout_margin_sec"]
            while self.transport.now() < deadline:
                status = self._status(goal_id, self.config["poll_sec"])
                if status and status.get("state") in TERMINAL_STATES:
                    result["board_status"] = status
                    result["state"] = status["state"]
                    result["board_success"] = status["state"] == "succeeded"
                    if status["state"] == "rejected":
                        result["cancel_result"] = self.cancel(goal_id)
                    if result["board_success"]:
                        result["arrival"] = self._arrival(goal_id, trajectory["points"][-1]["positions"], artifact["fixed_joints"])
                        result["arrival_verified"] = result["arrival"]["verified"]
                        result["state"] = "succeeded" if result["arrival_verified"] else "arrival_unverified"
                    break
                try:
                    self._monitor(artifact)
                except Exception as exc:
                    result["state"] = "monitor_aborted"
                    result["monitor_error"] = str(exc)
                    result["cancel_result"] = self.cancel(goal_id)
                    break
            else:
                result["state"] = "timeout"
                result["cancel_result"] = self.cancel(goal_id)
            with self._lock:
                if goal_id in self._cancel_requested and result["state"] in {"succeeded", "arrival_unverified"}:
                    result["state"] = "canceled"
                    result["arrival_verified"] = False
            result.update({k: v for k, v in self.control().items() if k != "state"})
            result["finished_at"] = datetime.now(timezone.utc).isoformat()
            self._record_final(result)
            return result
        except Exception as exc:
            if attempted_send:
                result = {"schema_version": 1, "goal_id": goal_id, "plan_id": artifact.get("plan_id"), "state": "transport_error", "board_success": False, "arrival_verified": False, "error": str(exc), "attempts": 1, "backend_policy": policy, "cancel_result": self.cancel(goal_id)}
                result.update({k: v for k, v in self.control().items() if k != "state"})
                self._record_final(result)
                return result
            raise
        finally:
            # Unknown outcomes remain owned after the request returns. Only a
            # matching confirmed terminal status clears ownership.
            self._execution_lock.release()

    def cancel(self, goal_id):
        with self._lock:
            if self._active_goal != goal_id:
                raise ValueError("cancel requires the gateway-owned outstanding goal_id")
            self._cancel_requested.add(goal_id)
            if self._pending_record and not self._pending_record.get("cancel_requested"):
                try:
                    self._save_pending({**self._pending_record, "cancel_requested": True})
                except (OSError, ValueError, TypeError) as exc:
                    # Recording failure must not prevent a safety cancellation.
                    self._journal_error = str(exc)
        error = None
        try:
            # Repeated safety requests are permitted; never retry the motion.
            self.transport.cancel(goal_id)
            with self._lock:
                if self._last_status.get(goal_id, {}).get("state") in {"accepted", "executing"}:
                    self._late_cancel_sent.add(goal_id)
        except Exception as exc:
            error = str(exc)
        deadline = self.transport.now() + self.config["cancel_timeout_sec"]
        status = None
        while self.transport.now() < deadline:
            status = self._status(goal_id, self.config["poll_sec"])
            if status and status.get("state") in CONFIRMED_TERMINAL_STATES:
                break
        summary = self.control()
        confirmed = bool(status and status.get("state") in CONFIRMED_TERMINAL_STATES)
        result = {**summary, "goal_id": goal_id, "state": "cancel_requested", "cancel_sent": error is None,
                  "cancel_confirmed": confirmed and status["state"] == "canceled",
                  "outcome_confirmed": confirmed, "board_status": status}
        if error:
            result["cancel_error"] = error
        return result


class HTTPTransport:
    """Planner-side client; uses only Python's standard library, never ROS."""
    def __init__(self, base_url="http://127.0.0.1:8766", timeout=5.0):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password or parsed.path not in {"", "/"}:
            raise ValueError("gateway URL must be local HTTP")
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    def _request(self, path, payload=None, timeout=None):
        request = Request(self.base_url + path, data=None if payload is None else _canonical(payload).encode(), headers={"Content-Type": "application/json"}, method="GET" if payload is None else "POST")
        start = time.monotonic()
        try:
            with urlopen(request, timeout=self.timeout if timeout is None else timeout) as response:
                data = json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ValueError(f"gateway rejected request: {detail}") from exc
        if path in {"/state", "/control"} and isinstance(data, dict):
            # Add request RTT conservatively; never subtract clocks across processes.
            data["age_sec"] = _number(data.get("age_sec"), "gateway age") + time.monotonic() - start
            data["age_source"] = "local_receive"
        return data

    def get_state(self):
        return self._request("/state")

    def get_control(self):
        return self._request("/control")

    def execute(self, artifact, current_scene, reviewed=False):
        return self._request("/execute", {"artifact": artifact, "current_scene": current_scene, "reviewed": reviewed}, timeout=100.0)

    def send_trajectory(self, goal_id, trajectory):
        raise RuntimeError("HTTPTransport is a gateway client: use execute() so gateway validates before publication")

    def wait_status(self, goal_id, timeout):
        raise RuntimeError("status waiting belongs to the gateway's ExecutionManager")

    def cancel(self, goal_id):
        return self._request("/cancel", {"goal_id": goal_id})

    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)
