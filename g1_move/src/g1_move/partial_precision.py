"""Offline partial support transfer and explicit restoration of that q shift.

This does not perform full support transfer, gravity tracking or integral
control. Only the q change caused by the explicit partial transfer is restored.
All limits and partial torque increments are supplied by the offline caller.
"""
import copy
import math

from .joints import UPPER_JOINTS
from .support_transfer import UpperSupportTransfer, _LIMIT_FIELDS, _context, _names, _number


_EXTRA_FIELDS = {"hard_speed_rad_s", "max_tracking_error_rad", "command_torque_rate_nm_s",
                 "max_actual_excursion_rad"}


class PartialPrecision(UpperSupportTransfer):
    """No transport, no hardware defaults, no automatic progression or retry."""

    def __init__(self, *, commands, selected_joints, limits, context, state,
                 partial_delta_nm, max_age_s=.1, max_dt_s=.1, transfer_requires_raw_static=True):
        if type(transfer_requires_raw_static) is not bool:
            raise ValueError('transfer static guard choice must be explicit boolean')
        self.transfer_requires_raw_static = transfer_requires_raw_static
        _names(limits, UPPER_JOINTS, "partial experiment limits")
        self.experiment_limits = {}
        base_limits = {}
        for name in UPPER_JOINTS:
            entry = limits[name]
            if not isinstance(entry, dict) or set(entry) != _LIMIT_FIELDS | _EXTRA_FIELDS:
                raise ValueError(name + " requires complete explicit partial experiment limits")
            values = {key: _number(value, name + "." + key) for key, value in entry.items()}
            if any(values[key] <= 0 for key in _EXTRA_FIELDS):
                raise ValueError(name + " experiment guards must be positive")
            if values["hard_speed_rad_s"] > .25 or values["max_tracking_error_rad"] > .15:
                raise ValueError(name + " cannot relax production speed/error guards")
            self.experiment_limits[name] = values
            base_limits[name] = {key: values[key] for key in _LIMIT_FIELDS}
        super().__init__(commands=commands, selected_joints=selected_joints, limits=base_limits,
                         context=context, state=state, max_age_s=max_age_s, max_dt_s=max_dt_s)
        self.entry_positions = dict(state["positions"])
        self.original_commands = copy.deepcopy(self.commands)
        self.partial_end_commands = copy.deepcopy(self.commands)
        _names(partial_delta_nm, self.selected, "partial torque increments")
        self.partial_delta = {n: _number(partial_delta_nm[n], n + " partial torque increment")
                              for n in self.selected}
        if any(delta == 0. for delta in self.partial_delta.values()):
            raise ValueError("selected axes require nonzero explicit partial torque increments")
        self.partial_targets = {}
        for name in self.selected:
            old, new = self.commands[name], self.partial_end_commands[name]
            new["tau"] = old["tau"] + self.partial_delta[name]
            new["q"] = old["q"] - (new["tau"]-old["tau"])/old["kp"]
            self.partial_targets[name] = new["tau"]
        self.partial_end_commands = self._commands(self.partial_end_commands)
        self._tracking_error(self.commands, state["positions"])
        self._tracking_error(self.partial_end_commands, state["positions"])
        self._ideal(self.partial_end_commands, state["positions"], state["velocities"])
        self.command_induced_delta = dict.fromkeys(self.names, 0.)
        self.phase = "partial_transfer"
        self.stage_events = [self._event(self.phase)]

    def _transfer_speed_limit(self, name):
        hard = self.experiment_limits[name]['hard_speed_rad_s']
        return min(.03, hard) if self.transfer_requires_raw_static else hard

    def _commands(self, value):
        result = super()._commands(value)
        if any(c["dq"] != 0. for c in result.values()):
            raise ValueError("partial experiment requires unchanged zero dq commands on all axes")
        return result

    def _state(self, state):
        if not isinstance(state, dict) or set(state) != {
                "sample_monotonic", "now_monotonic", "positions", "velocities"}:
            raise ValueError("state requires exact receipt/evaluation times and complete q/dq")
        sample = _number(state["sample_monotonic"], "sample_monotonic")
        now = _number(state["now_monotonic"], "now_monotonic")
        if sample < 0 or not 0 <= now-sample <= self.max_age:
            raise ValueError("stale or future state")
        _names(state["positions"], self.names, "positions")
        _names(state["velocities"], self.names, "velocities")
        restoration = getattr(self, "phase", None) in ("restoring", "restored")
        positions, velocities = {}, {}
        for name in self.names:
            positions[name] = _number(state["positions"][name], name + " position")
            velocities[name] = _number(state["velocities"][name], name + " velocity")
            lim = self.experiment_limits[name]
            if not lim["q_lower"] <= positions[name] <= lim["q_upper"]:
                raise ValueError(name + " measured position exceeds bounds")
            maximum = (min(.03, lim["hard_speed_rad_s"])
                       if self.transfer_requires_raw_static and not restoration else lim["hard_speed_rad_s"])
            if abs(velocities[name]) > maximum:
                raise ValueError(name + " measured speed exceeds experiment bound")
            if hasattr(self, "entry_positions") and abs(positions[name]-self.entry_positions[name]) > lim["max_actual_excursion_rad"]:
                raise ValueError(name + " measured displacement from experiment entry exceeds budget")
        return sample, now, positions, velocities

    def _tracking_error(self, commands, positions):
        for name in self.names:
            if abs(commands[name]["q"]-positions[name]) > self.experiment_limits[name]["max_tracking_error_rad"]:
                raise ValueError(name + " tracking error exceeds experiment budget")

    def _event(self, phase):
        return dict(phase=phase, command_revision=self.revision, sample_monotonic=self.last_sample)

    def _fail(self, reason, phase="faulted"):
        if self.fault is None:
            self.stage_events.append(dict(self._event(phase), reason=str(reason)))
        return super()._fail(reason, phase)

    def snapshot(self):
        result = super().snapshot()
        result.update(partial_delta_nm=dict(self.partial_delta),
                      partial_target_tau_nm=dict(self.partial_targets),
                      partial_end_commands=copy.deepcopy(self.partial_end_commands),
                      restore_target_positions={n: self.original_commands[n]["q"] for n in self.selected},
                      maximum_restore_q_change_rad={n: abs(self.partial_end_commands[n]["q"]-self.original_commands[n]["q"])
                                                    for n in self.selected},
                      restore_ideal_delta_from_partial_endpoint_nm={
                          n: self.commands[n]["kp"]*(self.commands[n]["q"]-self.partial_end_commands[n]["q"])
                          + self.commands[n]["tau"]-self.partial_end_commands[n]["tau"] for n in self.selected},
                      command_induced_ideal_delta_nm=dict(self.command_induced_delta),
                      stage_events=copy.deepcopy(self.stage_events), integral_enabled=False,
                      full_gravity_compensation_enabled=False, entry_history_verified=False,
                      required_entry_history_s=3., measured_arrival_verified=False,
                      transfer_requires_raw_static=self.transfer_requires_raw_static,
                      restore_command_completed=self.phase == "restored", real_robot_precision_verified=False)
        return result

    def start_restore(self):
        """Explicit offline stage change. No target argument can enlarge recovery."""
        if self.fault is not None:
            return self.snapshot()
        if self.phase != "ready_to_restore":
            return self._fail("partial transfer must finish before explicit restoration")
        self.phase = "restoring"
        self.stage_events.append(self._event("restoration_explicitly_requested"))
        return self.snapshot()

    def refresh_transfer_budget(self, *, accepted, commands, state, context):
        """Refresh only a detached A candidate at the final real evaluation time.

        Reuse copies of the last accepted scalar transfers, not a second full
        controller clone. Every proposal is validated before changing this
        candidate; rejection leaves both objects and external commands intact.
        This is not a new target or a restoration request.
        """
        if (accepted is self or not isinstance(accepted, PartialPrecision)
                or accepted.fault is not None or self.fault is not None
                or accepted.phase != "partial_transfer"
                or self.phase not in ("partial_transfer", "ready_to_restore")
                or self.revision != accepted.revision+1):
            raise ValueError("refresh requires a detached prepared A candidate and its accepted predecessor")
        if (_context(context) != accepted.context or self.context != accepted.context
                or self.selected != accepted.selected or self.names != accepted.names
                or self.original_commands != accepted.original_commands
                or self.partial_targets != accepted.partial_targets
                or self.partial_delta != accepted.partial_delta
                or self.limits != accepted.limits
                or self.partial_end_commands != accepted.partial_end_commands
                or self.experiment_limits != accepted.experiment_limits
                or self.max_age != accepted.max_age or self.max_dt != accepted.max_dt
                or self.transfer_requires_raw_static != accepted.transfer_requires_raw_static):
            raise ValueError("refresh cannot change the session, selected axes, endpoint or limits")
        current = self._commands(commands)
        if current != accepted.commands:
            raise ValueError("accepted complete command changed before budget refresh")
        sample, now, positions, velocities = self._state(state)
        if sample <= accepted.last_sample or sample < self.last_sample or now < self.last_now:
            raise ValueError("refresh requires advancing real receipt/evaluation times")
        dt = now-accepted.last_now
        if not 0 < dt <= self.max_dt:
            raise ValueError("refreshed update interval exceeds experiment bound: dt_s=%.9f, max_dt_s=%.9f" % (dt, self.max_dt))
        self._tracking_error(current, positions)
        before = self._ideal(current, positions, velocities)
        transfers = {name: copy.copy(accepted.transfers[name]) for name in self.selected}
        proposed = {name: dict(command) for name, command in current.items()}
        for name in self.selected:
            transfer = transfers[name]
            if transfer.q != current[name]["q"] or transfer.tau != current[name]["tau"]:
                raise ValueError(name + " scalar transfer differs from accepted command")
            result = transfer.step(target_nm=accepted.partial_targets[name], dt=dt,
                                   age=now-sample, dq=velocities[name])
            if result["fault"]:
                raise ValueError(name + ": " + result["fault"])
            proposed[name].update(q=result["q_cmd"], tau=result["tau_nm"])
        proposed = self._commands(proposed)
        self._tracking_error(proposed, positions)
        after = self._ideal(proposed, positions, velocities)
        induced = {name: after[name]-before[name] for name in self.names}
        for name in self.names:
            old, new, lim = current[name], proposed[name], self.experiment_limits[name]
            if any(new[field] != old[field] for field in ("kp", "kd", "dq", "mode")):
                raise ValueError(name + " refresh changed gain/mode/velocity command")
            if abs(new["q"]-old["q"]) > lim["q_rate_rad_s"]*dt+1e-12:
                raise ValueError(name + " refreshed q slew exceeds experiment bound")
            if abs(new["tau"]-old["tau"]) > lim["ff_rate_nm_s"]*dt+1e-12:
                raise ValueError(name + " refreshed tau slew exceeds experiment bound")
            if abs(induced[name]) > lim["command_torque_rate_nm_s"]*dt+1e-12:
                raise ValueError(name + " refreshed ideal torque slew exceeds experiment bound")
            if not math.isclose(before[name], after[name], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(name + " refreshed A pair must preserve ideal total torque")
            if name not in self.selected:
                if new != self.original_commands[name]:
                    raise ValueError("inactive command changed during refresh: " + name)
            else:
                endpoint = self.partial_end_commands[name]
                for field in ("q", "tau"):
                    if not min(old[field], endpoint[field])-1e-12 <= new[field] <= max(old[field], endpoint[field])+1e-12:
                        raise ValueError(name + " refresh exceeded its declared partial endpoint")
        next_phase = ("ready_to_restore" if all(proposed[n] == self.partial_end_commands[n]
                                              for n in self.selected) else "partial_transfer")
        previous_phase = self.phase
        self.commands, self.transfers = proposed, transfers
        self.last_sample, self.last_now = sample, now
        self.before_torque, self.after_torque = before, after
        self.command_induced_delta = induced
        self.phase = next_phase
        if next_phase != previous_phase:
            self.stage_events.append(self._event(next_phase))
        return self.phase

    def step(self, *, commands, state, context, return_status=True):
        if self.fault is not None:
            return self.snapshot()
        try:
            if _context(context) != self.context:
                raise ValueError("session/model/payload revision changed")
            current = self._commands(commands)
            if current != self.commands:
                raise ValueError("external q/tau/gain/mode command changed")
            sample, now, positions, velocities = self._state(state)
            if sample <= self.last_sample or now <= self.last_now:
                raise ValueError("state receipt/evaluation time did not advance")
            dt = now-self.last_now
            if dt > self.max_dt:
                raise ValueError("update interval exceeds experiment bound")
            self._tracking_error(current, positions)
            before = self._ideal(current, positions, velocities)
            # The complete object, including scalar transfers, is a candidate.
            # Rejecting any axis discards every proposed axis and phase update.
            candidate = copy.deepcopy(self)
            if self.phase == "partial_transfer":
                UpperSupportTransfer.step(candidate, commands=current, state=state,
                                          context=context, target_nm=self.partial_targets,
                                          return_status=False)
                if candidate.fault:
                    raise ValueError(candidate.fault)
                # The base reports complete within numerical tolerance. Keep
                # progressing any residual until the explicit endpoint is exact,
                # so restoration never changes even that last fraction of tau.
                at_endpoint = all(candidate.commands[n] == candidate.partial_end_commands[n]
                                  for n in self.selected)
                candidate.phase = "ready_to_restore" if at_endpoint else "partial_transfer"
            else:
                proposed = copy.deepcopy(current)
                if self.phase == "restoring":
                    for name in self.selected:
                        cmd, lim = proposed[name], self.experiment_limits[name]
                        if cmd["tau"] != self.partial_end_commands[name]["tau"]:
                            raise ValueError(name + " partial feedforward changed before restoration")
                        rate = min(lim["q_rate_rad_s"], lim["command_torque_rate_nm_s"]/cmd["kp"])
                        change = self.original_commands[name]["q"]-cmd["q"]
                        cmd["q"] += max(-rate*dt, min(rate*dt, change))
                    if all(proposed[n]["q"] == self.original_commands[n]["q"] for n in self.selected):
                        candidate.phase = "restored"
                candidate.commands = candidate._commands(proposed)
                candidate.last_sample, candidate.last_now = sample, now
                candidate.revision += 1
            self._tracking_error(candidate.commands, positions)
            after = self._ideal(candidate.commands, positions, velocities)
            induced = {n: after[n]-before[n] for n in self.names}
            for name in self.names:
                lim = self.experiment_limits[name]
                if abs(candidate.commands[name]["q"]-current[name]["q"]) > lim["q_rate_rad_s"]*dt + 1e-12:
                    raise ValueError(name + " q slew exceeds experiment bound")
                if abs(candidate.commands[name]["tau"]-current[name]["tau"]) > lim["ff_rate_nm_s"]*dt + 1e-12:
                    raise ValueError(name + " tau slew exceeds experiment bound")
                if abs(induced[name]) > lim["command_torque_rate_nm_s"]*dt + 1e-12:
                    raise ValueError(name + " command-induced ideal torque slew exceeded")
                if name not in self.selected and candidate.commands[name] != self.original_commands[name]:
                    raise ValueError("inactive command changed: " + name)
            if self.phase in ("partial_transfer", "ready_to_restore") and any(
                    not math.isclose(before[n], after[n], rel_tol=1e-12, abs_tol=1e-12) for n in self.names):
                raise ValueError("partial transfer must preserve ideal total torque")
            if self.phase in ("restoring", "restored"):
                for name in self.selected:
                    cmd = candidate.commands[name]
                    q0, q1 = self.partial_end_commands[name]["q"], self.original_commands[name]["q"]
                    if not min(q0, q1)-1e-12 <= cmd["q"] <= max(q0, q1)+1e-12:
                        raise ValueError(name + " restoration exceeded transferred q interval")
                    if cmd["tau"] != self.partial_end_commands[name]["tau"]:
                        raise ValueError(name + " restoration must retain only the declared partial feedforward")
            candidate.before_torque, candidate.after_torque = before, after
            candidate.command_induced_delta = induced
            if candidate.phase != self.phase:
                candidate.stage_events.append(candidate._event(candidate.phase))
        except (ValueError, TypeError, OverflowError) as exc:
            return self._fail(exc)
        self.__dict__.update(candidate.__dict__)
        return self.snapshot() if return_status else None
