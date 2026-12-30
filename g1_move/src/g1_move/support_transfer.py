"""Offline, atomic upper-body support allocation; no transport or live enable.

This changes the allocation between position-error support and feedforward.
It preserves ideal PD+FF at a fixed measured state; it does not improve tracking
by itself. A frozen proposal is not a physical stop or a safe stale-state policy.
"""
import copy
import math

from ._legacy_support_transfer import SupportTransfer
from .joints import UPPER_JOINTS


_COMMAND_FIELDS = {"q", "tau", "kp", "kd", "dq", "mode"}
_LIMIT_FIELDS = {"q_lower", "q_upper", "ff_cap_nm", "ff_rate_nm_s",
                 "q_rate_rad_s", "ideal_torque_cap_nm"}
_CONTEXT_FIELDS = {"epoch", "model_revision", "payload_revision"}


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(label + " must be a finite number, not a boolean")
    return float(value)


def _names(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(label + " must contain the exact declared joint names")


def _context(value):
    if not isinstance(value, dict) or set(value) != _CONTEXT_FIELDS:
        raise ValueError("context requires epoch, model_revision and payload_revision")
    if type(value["epoch"]) is not int or value["epoch"] < 0:
        raise ValueError("epoch must be a nonnegative integer")
    for name in ("model_revision", "payload_revision"):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(name + " must be a nonempty string")
    return copy.deepcopy(value)


class UpperSupportTransfer:
    """Compose unchanged scalar transfers with an all-or-none 16-joint commit.

    All torque/rate limits are explicit offline inputs, not hardware approvals.
    ``commands`` always contains all 16 joints; only ``selected_joints`` change.
    Each step supplies the actual last accepted command snapshot, a newer raw
    state receipt, and unchanged model/load/session identity. No sender is owned.
    """

    def __init__(self, *, commands, selected_joints, limits, context, state,
                 max_age_s=.1, max_dt_s=.1, stationary_speed_rad_s=.03):
        self.names = tuple(UPPER_JOINTS)
        if (not isinstance(selected_joints, (list, tuple)) or not selected_joints
                or any(not isinstance(n, str) for n in selected_joints)
                or len(set(selected_joints)) != len(selected_joints)
                or not set(selected_joints) <= set(self.names)):
            raise ValueError("selected_joints must be a nonempty unique upper-body subset")
        self.selected = tuple(n for n in self.names if n in selected_joints)
        self.max_age = _number(max_age_s, "max_age_s")
        self.max_dt = _number(max_dt_s, "max_dt_s")
        self.max_speed = _number(stationary_speed_rad_s, "stationary_speed_rad_s")
        if not 0 < self.max_age <= .1 or not 0 < self.max_dt <= .1 or not 0 < self.max_speed <= .03:
            raise ValueError("offline transfer bounds may not exceed legacy age/dt/speed bounds")
        self.context = _context(context)
        _names(limits, self.names, "limits")
        self.limits = {}
        for name in self.names:
            entry = limits[name]
            if not isinstance(entry, dict) or set(entry) != _LIMIT_FIELDS:
                raise ValueError(name + " requires explicit per-axis limits")
            entry = {key: _number(value, name + "." + key) for key, value in entry.items()}
            if entry["q_lower"] >= entry["q_upper"]:
                raise ValueError(name + " has invalid position limits")
            if any(entry[key] <= 0 for key in _LIMIT_FIELDS - {"q_lower", "q_upper"}):
                raise ValueError(name + " rates and torque limits must be positive")
            self.limits[name] = entry
        self.commands = self._commands(commands)
        sample, now, positions, velocities = self._state(state)
        torques = self._ideal(self.commands, positions, velocities)
        self.transfers = {}
        for name in self.selected:
            cmd, lim = self.commands[name], self.limits[name]
            self.transfers[name] = SupportTransfer(
                kp=cmd["kp"], held_q=cmd["q"], initial_tau=cmd["tau"],
                cap_nm=lim["ff_cap_nm"],
                rate_nm_s=min(lim["ff_rate_nm_s"], cmd["kp"] * lim["q_rate_rad_s"]),
                lower_q=lim["q_lower"], upper_q=lim["q_upper"],
                raw_speed_limit_rad_s=self._transfer_speed_limit(name))
        self.last_sample, self.last_now = sample, now
        self.revision = 0
        self.fault = None
        self.phase = "prepared"
        self.before_torque = dict(torques)
        self.after_torque = dict(torques)

    def _transfer_speed_limit(self, name):
        return self.max_speed

    def _commands(self, value):
        _names(value, self.names, "commands")
        result = {}
        for name in self.names:
            entry = value[name]
            if not isinstance(entry, dict) or set(entry) != _COMMAND_FIELDS:
                raise ValueError(name + " requires q/tau/kp/kd/dq/mode")
            if type(entry["mode"]) is not int or entry["mode"] != 1:
                raise ValueError(name + " mode must be integer 1")
            result[name] = {key: _number(v, name + "." + key)
                            for key, v in entry.items() if key != "mode"}
            result[name]["mode"] = 1
            cmd, lim = result[name], self.limits[name]
            if cmd["kp"] <= 0 or cmd["kd"] < 0:
                raise ValueError(name + " requires positive Kp and nonnegative Kd")
            if not lim["q_lower"] <= cmd["q"] <= lim["q_upper"]:
                raise ValueError(name + " command exceeds position limit")
            if abs(cmd["tau"]) > lim["ff_cap_nm"]:
                raise ValueError(name + " existing feedforward exceeds cap; cannot clip continuously")
        return result

    def _state(self, state):
        if not isinstance(state, dict) or set(state) != {
                "sample_monotonic", "now_monotonic", "positions", "velocities"}:
            raise ValueError("state requires raw receipt time, evaluation time, positions and velocities")
        sample = _number(state["sample_monotonic"], "sample_monotonic")
        now = _number(state["now_monotonic"], "now_monotonic")
        if sample < 0 or not 0 <= now - sample <= self.max_age:
            raise ValueError("stale or future state receipt")
        _names(state["positions"], self.names, "positions")
        _names(state["velocities"], self.names, "velocities")
        positions, velocities = {}, {}
        for name in self.names:
            positions[name] = _number(state["positions"][name], name + " position")
            velocities[name] = _number(state["velocities"][name], name + " velocity")
            lim = self.limits[name]
            if not lim["q_lower"] <= positions[name] <= lim["q_upper"]:
                raise ValueError(name + " measured position exceeds limit")
            if abs(velocities[name]) > self.max_speed:
                raise ValueError(name + " stationary transfer speed exceeded")
        return sample, now, positions, velocities

    def _ideal(self, commands, positions, velocities):
        torques = {}
        for name in self.names:
            cmd = commands[name]
            value = cmd["kp"] * (cmd["q"] - positions[name]) + cmd["kd"] * (cmd["dq"] - velocities[name]) + cmd["tau"]
            if not math.isfinite(value) or abs(value) > self.limits[name]["ideal_torque_cap_nm"]:
                raise ValueError(name + " ideal PD+FF torque exceeds limit")
            torques[name] = value
        return torques

    def snapshot(self):
        return {"joint_names": list(self.names), "selected_joints": list(self.selected),
                "commands": copy.deepcopy(self.commands), "context": copy.deepcopy(self.context),
                "command_revision": self.revision, "phase": self.phase, "fault": self.fault,
                "proposal_valid": self.fault is None,
                "ideal_torque_before_nm": dict(self.before_torque),
                "ideal_torque_after_nm": dict(self.after_torque),
                "ideal_torque_state_sample_monotonic": self.last_sample,
                "execution_allowed": False, "torque_compensation_enabled": False,
                "physical_stop_verified": False}

    def _fail(self, reason, phase="faulted"):
        self.fault, self.phase = str(reason), phase
        return self.snapshot()

    def cancel(self, reason="offline support transfer cancelled"):
        """Latch the last full proposal for inspection, without a physical action."""
        if self.fault is None:
            return self._fail(reason, "cancelled")
        return self.snapshot()

    def step(self, *, commands, state, context, target_nm, return_status=True):
        if self.fault is not None:
            return self.snapshot()
        try:
            if _context(context) != self.context:
                raise ValueError("session/model/payload revision changed")
            current = self._commands(commands)
            if current != self.commands:
                raise ValueError("command snapshot changed: q/tau/gains/mode/dq must match last accepted pair")
            sample, now, positions, velocities = self._state(state)
            if sample <= self.last_sample or now <= self.last_now:
                raise ValueError("state receipt or evaluation time did not advance")
            dt = now - self.last_now
            if dt > self.max_dt:
                raise ValueError("update interval exceeds limit")
            _names(target_nm, self.selected, "target_nm")
            targets = {n: _number(target_nm[n], n + " target torque") for n in self.selected}
            before = self._ideal(current, positions, velocities)
            # Clone all scalar states first; any later failure discards the group.
            transfers = copy.deepcopy(self.transfers)
            proposed = copy.deepcopy(current)
            complete = True
            for name in self.selected:
                result = transfers[name].step(target_nm=targets[name], dt=dt,
                                              age=now-sample, dq=velocities[name])
                if result["fault"]:
                    raise ValueError(name + ": " + result["fault"])
                proposed[name].update(q=result["q_cmd"], tau=result["tau_nm"])
                lim = self.limits[name]
                if abs(proposed[name]["q"] - current[name]["q"]) > lim["q_rate_rad_s"] * dt + 1e-12:
                    raise ValueError(name + " position slew exceeds limit")
                if abs(proposed[name]["tau"] - current[name]["tau"]) > lim["ff_rate_nm_s"] * dt + 1e-12:
                    raise ValueError(name + " torque slew exceeds limit")
                complete = complete and abs(result["tau_nm"] - targets[name]) < 1e-10
            proposed = self._commands(proposed)
            after = self._ideal(proposed, positions, velocities)
            if any(not math.isclose(before[n], after[n], rel_tol=1e-12, abs_tol=1e-12)
                   for n in self.names):
                raise ValueError("ideal PD+FF continuity invariant failed")
        except (ValueError, TypeError, OverflowError) as exc:
            return self._fail(exc)
        self.commands, self.transfers = proposed, transfers
        self.last_sample, self.last_now = sample, now
        self.before_torque, self.after_torque = before, after
        self.revision += 1
        self.phase = "transferred" if complete else "transferring"
        return self.snapshot() if return_status else None
