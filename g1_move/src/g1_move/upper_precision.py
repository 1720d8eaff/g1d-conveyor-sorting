"""Offline multi-joint support transfer followed by explicit nominal recovery.

Reuses the original scalar controller, with fixed initial bias by default.
Optional bounded residual learning requires explicit permission each step.
Gravity is bound to the full pose and sample/model/load/session context.
There is no transport or hardware enable. Entry history is not certified here.
"""
import copy
import math

from ._legacy_shoulder_precision import PrecisionLimits, ShoulderPrecision
from .joints import UPPER_JOINTS
from .support_transfer import UpperSupportTransfer, _LIMIT_FIELDS, _context, _names, _number


_EXTRA_LIMITS = {"model_lower", "model_upper", "residual_cap_nm", "hard_speed_rad_s",
                 "max_tracking_error_rad", "error_tolerance_rad", "settle_time_s",
                 "command_torque_rate_nm_s", "observed_torque_rate_nm_s"}
_GRAVITY_FIELDS = {"context", "sample_monotonic", "computed_monotonic", "positions",
                   "gravity_nm", "gravity_frame", "backend", "source"}


class _BoundGravity:
    """Scalar compatibility adapter after the complete packet was validated."""
    def __init__(self, q, tau):
        self.q, self.tau = q, tau

    def __call__(self, q):
        if q != self.q:
            raise ValueError("gravity prediction is not bound to this measured angle")
        return self.tau


class UpperPrecision(UpperSupportTransfer):
    """Complete 16-axis proposals; selected joints share a single transaction.

    Support transfer preserves ideal torque. Only explicit ``start_tracking``
    authorizes this offline object to advance nominal targets and change torque.
    No resulting proposal is authorized for hardware execution.
    """

    def __init__(self, *, commands, selected_joints, limits, context, state, gravity,
                 max_age_s=.1, max_dt_s=.1, max_prediction_age_s=.1, ki_by_joint=None,
                 transfer_requires_raw_static=True):
        if type(transfer_requires_raw_static) is not bool:
            raise ValueError("transfer static guard choice must be explicit boolean")
        self.transfer_requires_raw_static = transfer_requires_raw_static
        _names(limits, UPPER_JOINTS, "precision limits")
        self.precision_limits = {}
        base_limits = {}
        for name in UPPER_JOINTS:
            entry = limits[name]
            if not isinstance(entry, dict) or set(entry) != _LIMIT_FIELDS | _EXTRA_LIMITS:
                raise ValueError(name + " requires explicit complete precision limits")
            values = {}
            for key, value in entry.items():
                values[key] = (None if key == "observed_torque_rate_nm_s" and value is None
                               else _number(value, name + "." + key))
            if not values["q_lower"] <= values["model_lower"] < values["model_upper"] <= values["q_upper"]:
                raise ValueError(name + " local model domain must lie within joint bounds")
            for key in _EXTRA_LIMITS - {"model_lower", "model_upper", "observed_torque_rate_nm_s"}:
                if values[key] <= 0:
                    raise ValueError(name + "." + key + " must be positive")
            observed_rate = values["observed_torque_rate_nm_s"]
            if observed_rate is not None and observed_rate <= 0:
                raise ValueError(name + " observed torque rate must be positive or explicitly None")
            if values["hard_speed_rad_s"] > .25 or values["max_tracking_error_rad"] > .15:
                raise ValueError(name + " cannot relax existing production speed/error guards")
            self.precision_limits[name] = values
            base_limits[name] = {key: values[key] for key in _LIMIT_FIELDS}
        self.max_prediction_age = _number(max_prediction_age_s, "max_prediction_age_s")
        if not 0 < self.max_prediction_age <= .1:
            raise ValueError("prediction age must be within (0, 0.1] seconds")
        super().__init__(commands=commands, selected_joints=selected_joints, limits=base_limits,
                         context=context, state=state, max_age_s=max_age_s, max_dt_s=max_dt_s)
        self._tracking_error(self.commands, state["positions"])
        self.last_gravity = self._gravity(gravity, state)
        self.original_targets = {n: self.commands[n]["q"] for n in self.selected}
        self.controllers = {}
        gains = dict.fromkeys(self.selected, 0.) if ki_by_joint is None else ki_by_joint
        _names(gains, self.selected, "selected-joint integral gains")
        self.ki_by_joint = {n: _number(gains[n], n + " ki") for n in self.selected}
        if any(value < 0. for value in self.ki_by_joint.values()):
            raise ValueError("integral gains must be nonnegative")
        self.residual_update_gate = {n: dict(requested=False, tracking=False,
            reference_arrived=False, low_speed=False, enabled=False, changed=False)
            for n in self.selected}
        self.residual_bias = {}
        self.posture_id = "full-pose-packet-context-validated"
        for name in self.selected:
            command, lim = self.commands[name], self.precision_limits[name]
            if not lim["model_lower"] <= command["q"] <= lim["model_upper"]:
                raise ValueError(name + " initial nominal command outside declared local model domain")
            scalar_limits = PrecisionLimits(
                q_lower=lim["q_lower"], q_upper=lim["q_upper"],
                model_lower=lim["model_lower"], model_upper=lim["model_upper"],
                ff_cap_nm=lim["ff_cap_nm"], ff_rate_nm_s=lim["ff_rate_nm_s"],
                torque_cap_nm=lim["ideal_torque_cap_nm"], reference_rate_rad_s=lim["q_rate_rad_s"],
                integral_cap_nm=lim["residual_cap_nm"], integral_rate_nm_s=lim["ff_rate_nm_s"],
                integral_speed_rad_s=min(.03, lim["hard_speed_rad_s"]),
                hard_speed_rad_s=lim["hard_speed_rad_s"], max_age_s=self.max_age, max_dt_s=self.max_dt,
                error_tolerance_rad=lim["error_tolerance_rad"], settle_time_s=lim["settle_time_s"])
            controller = ShoulderPrecision(
                kp=command["kp"], kd=command["kd"], ki=0., limits=scalar_limits,
                support_curve=_BoundGravity(state["positions"][name], self.last_gravity["gravity_nm"][name]),
                posture_id=self.posture_id, initial_q_cmd=command["q"], initial_tau=command["tau"])
            result = controller.prepare(q=state["positions"][name], dq=state["velocities"][name],
                                        age=state["now_monotonic"]-state["sample_monotonic"],
                                        posture_id=self.posture_id,
                                        transfer_raw_speed_limit_rad_s=self._transfer_speed_limit(name))
            if result["fault"]:
                raise ValueError(name + ": " + result["fault"])
            self.controllers[name] = controller
            self.residual_bias[name] = result["integral_nm"]
        self.phase = "support_transfer"
        self.command_induced_delta = dict.fromkeys(self.names, 0.)
        self.observed_delta = dict.fromkeys(self.names, 0.)
        self.stage_events = [self._event("support_transfer")]
        self._last_step_timing = None
        self._last_refresh_timing = None

    def _transfer_speed_limit(self, name):
        hard = self.precision_limits[name]["hard_speed_rad_s"]
        # The bounded policy checks full encoder-span and raw-speed windows.
        # This does not change the scalar settlement or learning speed gate.
        return min(.03, hard) if self.transfer_requires_raw_static else hard

    def _commands(self, value):
        result = super()._commands(value)
        if any(cmd["dq"] != 0. for cmd in result.values()):
            raise ValueError("reused scalar controller requires zero dq command on all 16 axes")
        return result

    def _state(self, state):
        if not isinstance(state, dict) or set(state) != {
                "sample_monotonic", "now_monotonic", "positions", "velocities"}:
            raise ValueError("state requires raw receipt time, evaluation time, positions and velocities")
        sample = _number(state["sample_monotonic"], "sample_monotonic")
        now = _number(state["now_monotonic"], "now_monotonic")
        if sample < 0 or not 0 <= now-sample <= self.max_age:
            raise ValueError("stale or future state receipt")
        _names(state["positions"], self.names, "positions")
        _names(state["velocities"], self.names, "velocities")
        tracking = getattr(self, "phase", None) in ("tracking", "holding")
        positions, velocities = {}, {}
        for name in self.names:
            positions[name] = _number(state["positions"][name], name + " position")
            velocities[name] = _number(state["velocities"][name], name + " velocity")
            lim = self.precision_limits[name]
            if not lim["q_lower"] <= positions[name] <= lim["q_upper"]:
                raise ValueError(name + " measured position exceeds joint bounds")
            if not lim["model_lower"] <= positions[name] <= lim["model_upper"]:
                raise ValueError(name + " measured position outside declared local model domain")
            maximum = lim["hard_speed_rad_s"] if tracking else self._transfer_speed_limit(name)
            if abs(velocities[name]) > maximum:
                raise ValueError(name + (" tracking speed limit exceeded" if tracking else " stationary transfer speed exceeded"))
        return sample, now, positions, velocities

    def _gravity(self, packet, state):
        if not isinstance(packet, dict) or set(packet) != _GRAVITY_FIELDS:
            raise ValueError("gravity must be a complete pose/time/context-bound packet")
        if _context(packet["context"]) != self.context:
            raise ValueError("gravity model/payload/session context changed")
        if packet["gravity_frame"] != "AGV_link":
            raise ValueError("gravity frame must be explicitly AGV_link")
        for key in ("backend", "source"):
            if not isinstance(packet[key], str) or not packet[key].strip():
                raise ValueError("gravity " + key + " must be a nonempty string")
        sample = _number(packet["sample_monotonic"], "gravity sample_monotonic")
        computed = _number(packet["computed_monotonic"], "gravity computed_monotonic")
        if sample != state["sample_monotonic"]:
            raise ValueError("gravity prediction belongs to a different state sample")
        now = state["now_monotonic"]
        if not sample <= computed <= now or now-sample > self.max_prediction_age:
            raise ValueError("gravity prediction computation time is stale or invalid")
        _names(packet["positions"], self.names, "gravity positions")
        _names(packet["gravity_nm"], self.names, "gravity torques")
        result = copy.deepcopy(packet)
        for name in self.names:
            q = _number(packet["positions"][name], "gravity " + name + " position")
            if q != state["positions"][name]:
                raise ValueError("gravity full posture does not match current state: " + name)
            result["gravity_nm"][name] = _number(packet["gravity_nm"][name], "gravity " + name + " torque")
        return result

    def _event(self, phase):
        return dict(phase=phase, command_revision=self.revision, sample_monotonic=self.last_sample)

    def _tracking_error(self, commands, positions):
        for name in self.names:
            if abs(commands[name]["q"]-positions[name]) > self.precision_limits[name]["max_tracking_error_rad"]:
                raise ValueError(name + " command tracking error budget exceeded")

    def refresh_transfer_budget(self, *, accepted, commands, state, context):
        """Recompute A once from the accepted scalars at the final commit check.

        The endpoint and initial bias stay frozen. The prepared gravity packet
        keeps its original pose/time binding; this is not another prediction.
        """
        if (accepted is self or not isinstance(accepted, UpperPrecision)
                or accepted.fault is not None or self.fault is not None
                or accepted.phase != "support_transfer"
                or self.phase not in ("support_transfer", "ready_to_track")
                or self.revision != accepted.revision + 1):
            raise ValueError("refresh requires a detached prepared upper A candidate")
        if (_context(context) != self.context or self.context != accepted.context
                or self.selected != accepted.selected
                or self.precision_limits != accepted.precision_limits
                or self.original_targets != accepted.original_targets
                or self.residual_bias != accepted.residual_bias):
            raise ValueError("upper refresh cannot change context, scope, limits or initial support")
        current = self._commands(commands)
        if current != accepted.commands:
            raise ValueError("accepted complete command changed before upper refresh")
        sample, now, positions, velocities = self._state(state)
        if sample <= accepted.last_sample or sample < self.last_sample or now < self.last_now:
            raise ValueError("upper refresh requires advancing real receipt/evaluation times")
        dt = now - accepted.last_now
        if not 0 < dt <= self.max_dt:
            raise ValueError("refreshed update interval exceeds experiment bound: dt_s=%.9f, max_dt_s=%.9f" %
                             (dt, self.max_dt))
        self._tracking_error(current, positions)
        before = self._ideal(current, positions, velocities)
        controllers = {name: copy.deepcopy(accepted.controllers[name]) for name in self.selected}
        proposed = {name: dict(command) for name, command in current.items()}
        for name, controller in controllers.items():
            if controller.phase == "preparing":
                result = controller.step(q=positions[name], dq=velocities[name], age=now-sample,
                                         dt=dt, posture_id=self.posture_id)
                if result["fault"]:
                    raise ValueError(name + ": " + result["fault"])
            elif controller.phase != "ready":
                raise ValueError("upper refresh is only for frozen support transfer")
            proposed[name].update(q=controller.q_cmd, tau=controller.tau_nm)
        proposed = self._commands(proposed)
        self._tracking_error(proposed, positions)
        after = self._ideal(proposed, positions, velocities)
        induced = {name: after[name]-before[name] for name in self.names}
        observed = {name: after[name]-accepted.after_torque[name] for name in self.names}
        for name in self.names:
            old, new, lim = current[name], proposed[name], self.precision_limits[name]
            if (abs(new["q"]-old["q"]) > lim["q_rate_rad_s"]*dt+1e-12
                    or abs(new["tau"]-old["tau"]) > lim["ff_rate_nm_s"]*dt+1e-12):
                raise ValueError(name + " upper refresh exceeded q/tau slew")
            if not math.isclose(before[name], after[name], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(name + " upper refresh broke ideal torque continuity")
            if (lim["observed_torque_rate_nm_s"] is not None
                    and abs(observed[name]) > lim["observed_torque_rate_nm_s"]*dt+1e-12):
                raise ValueError(name + " refreshed observed ideal torque rate exceeded")
        self.commands, self.controllers = proposed, controllers
        self.last_sample, self.last_now = sample, now
        self.before_torque, self.after_torque = before, after
        self.command_induced_delta, self.observed_delta = induced, observed
        self.residual_update_gate = {name: dict(
            requested=self.residual_update_gate[name]["requested"], tracking=False,
            reference_arrived=abs(controller.q_cmd-controller.nominal_target) < 1e-12,
            low_speed=abs(velocities[name]) <= controller.limits.integral_speed_rad_s,
            enabled=False, changed=False) for name, controller in controllers.items()}
        self.phase = ("ready_to_track" if all(c.phase == "ready" for c in controllers.values())
                      else "support_transfer")
        self.stage_events = copy.deepcopy(accepted.stage_events)
        if self.phase != accepted.phase:
            self.stage_events.append(self._event(self.phase))
        self._last_refresh_timing = dict(final_refresh_monotonic=now,
            final_refresh_update_dt_s=dt, previous_accepted_monotonic=accepted.last_now)

    def _fail(self, reason, phase="faulted"):
        if self.fault is None:
            event = self._event(phase)
            event["reason"] = str(reason)
            self.stage_events.append(event)
        return super()._fail(reason, phase)

    def snapshot(self):
        result = super().snapshot()
        result.update(initial_residual_bias_nm=dict(self.residual_bias),
                      configured_ki=dict(self.ki_by_joint),
                      current_residual_bias_nm={n:c.integral_nm for n,c in self.controllers.items()},
                      residual_update_gate=copy.deepcopy(self.residual_update_gate),
                      residual_gate_semantics="last accepted step; caller permission is not contact evidence",
                      integral_enabled=(self.fault is None and self.phase in ("tracking", "holding")
                          and any(g["enabled"] for g in self.residual_update_gate.values())),
                      ki=(dict(self.ki_by_joint) if any(self.ki_by_joint.values()) else 0.),
                      original_nominal_targets=dict(self.original_targets),
                      nominal_targets={n: c.nominal_target for n, c in self.controllers.items()},
                      scalar_phases={n: c.phase for n, c in self.controllers.items()},
                      gravity_prediction=copy.deepcopy(self.last_gravity),
                      command_induced_ideal_delta_nm=dict(self.command_induced_delta),
                      observed_ideal_delta_nm=dict(self.observed_delta),
                      observed_ideal_rate_limits_nm_s={n: self.precision_limits[n]["observed_torque_rate_nm_s"] for n in self.names},
                      stage_events=copy.deepcopy(self.stage_events), entry_history_verified=False,
                      transfer_requires_raw_static=self.transfer_requires_raw_static,
                      transfer_raw_speed_limits_rad_s={n: self._transfer_speed_limit(n) for n in self.names},
                      required_entry_history_s=3., real_robot_precision_verified=False)
        return result

    def start_tracking(self, *, targets=None):
        """Explicit offline stage change; does not change the command pair yet."""
        if self.fault is not None:
            return self.snapshot()
        try:
            if self.phase not in ("ready_to_track", "tracking", "holding"):
                raise ValueError("all selected axes must finish support transfer before tracking")
            targets = self.original_targets if targets is None else targets
            _names(targets, self.selected, "nominal targets")
            controllers = copy.deepcopy(self.controllers)
            for name in self.selected:
                controllers[name].set_target(_number(targets[name], name + " nominal target"))
        except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
            return self._fail(exc)
        self.controllers = controllers
        self.phase = "tracking"
        self.stage_events.append(self._event("tracking_explicitly_requested"))
        return self.snapshot()

    def step(self, *, commands, state, context, gravity, residual_update_joints=(),
             return_status=True):
        """Compute one offline proposal; omitted permission freezes learned bias."""
        if self.fault is not None:
            return self.snapshot() if return_status else None
        self._last_refresh_timing = None
        try:
            if _context(context) != self.context:
                raise ValueError("session/model/payload revision changed")
            current = self._commands(commands)
            if current != self.commands:
                raise ValueError("external command snapshot changed")
            sample, now, positions, velocities = self._state(state)
            if sample <= self.last_sample or now <= self.last_now:
                raise ValueError("state receipt or evaluation time did not advance")
            dt = now-self.last_now
            self._last_step_timing = dict(evaluation_monotonic=now,
                previous_accepted_monotonic=self.last_now, update_dt_s=dt,
                max_dt_s=self.max_dt)
            if dt > self.max_dt:
                raise ValueError("update interval exceeds limit: dt_s=%.9f, max_dt_s=%.9f, "
                    "evaluation_monotonic=%.9f, previous_accepted_monotonic=%.9f" %
                    (dt, self.max_dt, now, self.last_now))
            packet = self._gravity(gravity, state)
            self._tracking_error(current, positions)
            before = self._ideal(current, positions, velocities)
            proposed = copy.deepcopy(current)
            controllers = copy.deepcopy(self.controllers)
            transfer_phase = self.phase in ("support_transfer", "ready_to_track")
            if not isinstance(residual_update_joints, (tuple, list, set, frozenset)):
                raise ValueError("explicit residual-update joint collection required")
            requested = set(residual_update_joints)
            if not requested <= set(self.selected):
                raise ValueError("residual updates require selected joints")
            gates = {}
            for name in self.selected:
                controller = controllers[name]
                controller.ki = self.ki_by_joint[name] if not transfer_phase and name in requested else 0.
                previous_residual = controller.integral_nm
                controller.curve = _BoundGravity(positions[name], packet["gravity_nm"][name])
                # Ready axes remain frozen until every selected axis is ready and
                # start_tracking is explicitly requested for the complete group.
                if not (transfer_phase and controller.phase == "ready"):
                    output = controller.step(q=positions[name], dq=velocities[name],
                                             age=now-sample, dt=dt, posture_id=self.posture_id)
                    if output["fault"]:
                        raise ValueError(name + ": " + output["fault"])
                if not transfer_phase:
                    lim = self.precision_limits[name]
                    def induced_change():
                        return (controller.kp*(controller.q_cmd-current[name]["q"])
                                + controller.tau_nm-current[name]["tau"])
                    budget = lim["command_torque_rate_nm_s"]*dt
                    if abs(induced_change()) > budget:
                        # Position recovery and changing gravity share one
                        # command torque budget. Do not integrate a residual
                        # that the shared limiter cannot actually apply.
                        if controller.integral_nm != previous_residual:
                            configured_ki = controller.ki
                            controller = copy.deepcopy(self.controllers[name])
                            controllers[name] = controller
                            controller.curve = _BoundGravity(positions[name], packet["gravity_nm"][name])
                            controller.ki = 0.
                            output = controller.step(q=positions[name], dq=velocities[name],
                                age=now-sample, dt=dt, posture_id=self.posture_id)
                            controller.ki = configured_ki
                            if output["fault"]:
                                raise ValueError(name + ": " + output["fault"])
                        change = induced_change()
                        if abs(change) > budget:
                            scale = budget/abs(change)
                            controller.q_cmd = current[name]["q"] + scale*(controller.q_cmd-current[name]["q"])
                            controller.tau_nm = current[name]["tau"] + scale*(controller.tau_nm-current[name]["tau"])
                            controller.ideal_torque_nm = (controller.kp*(controller.q_cmd-positions[name])
                                - controller.kd*velocities[name] + controller.tau_nm)
                            # An unexecuted proposal must not accrue arrival time.
                            arrived = abs(controller.q_cmd-controller.nominal_target) < 1e-12
                            settled = arrived and controller._settled(positions[name], velocities[name])
                            controller._stable_s = self.controllers[name]._stable_s+dt if settled else 0.
                            controller.phase = ("holding" if controller._stable_s+1e-12 >=
                                controller.limits.settle_time_s else "tracking")
                arrived = abs(controller.q_cmd-controller.nominal_target) < 1e-12
                low_speed = abs(velocities[name]) <= controller.limits.integral_speed_rad_s
                enabled = bool(not transfer_phase and controller.ki > 0. and arrived and low_speed)
                changed = controller.integral_nm != previous_residual
                if (changed and not enabled) or (self.ki_by_joint[name] == 0.
                        and controller.integral_nm != self.residual_bias[name]):
                    raise ValueError(name + " residual changed while learning was disabled")
                gates[name] = dict(requested=name in requested, tracking=not transfer_phase,
                    reference_arrived=arrived, low_speed=low_speed, enabled=enabled, changed=changed)
                proposed[name].update(q=controller.q_cmd, tau=controller.tau_nm)
                lim = self.precision_limits[name]
                if abs(proposed[name]["q"]-current[name]["q"]) > lim["q_rate_rad_s"]*dt + 1e-12:
                    raise ValueError(name + " position reference slew exceeded")
                if abs(proposed[name]["tau"]-current[name]["tau"]) > lim["ff_rate_nm_s"]*dt + 1e-12:
                    raise ValueError(name + " feedforward slew exceeded")
            proposed = self._commands(proposed)
            self._tracking_error(proposed, positions)
            after = self._ideal(proposed, positions, velocities)
            induced = {n: after[n]-before[n] for n in self.names}
            observed = {n: after[n]-self.after_torque[n] for n in self.names}
            for name in self.names:
                lim = self.precision_limits[name]
                if abs(induced[name]) > lim["command_torque_rate_nm_s"]*dt + 1e-12:
                    raise ValueError(name + " command-induced ideal torque slew exceeded")
                if lim["observed_torque_rate_nm_s"] is not None and abs(observed[name]) > lim["observed_torque_rate_nm_s"]*dt + 1e-12:
                    raise ValueError(name + " observed cross-sample ideal torque rate exceeded")
                if transfer_phase and not math.isclose(before[name], after[name], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(name + " support transfer ideal torque invariant failed")
        except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
            return self._fail(exc)
        old_phase = self.phase
        self.commands, self.controllers = proposed, controllers
        self.residual_update_gate = gates
        self.before_torque, self.after_torque = before, after
        self.command_induced_delta, self.observed_delta = induced, observed
        self.last_sample, self.last_now, self.last_gravity = sample, now, packet
        self.revision += 1
        if transfer_phase:
            self.phase = ("ready_to_track" if all(c.phase == "ready" for c in controllers.values())
                          else "support_transfer")
        else:
            self.phase = "holding" if all(c.phase == "holding" for c in controllers.values()) else "tracking"
        if self.phase != old_phase:
            self.stage_events.append(self._event(self.phase))
        return self.snapshot() if return_status else None
