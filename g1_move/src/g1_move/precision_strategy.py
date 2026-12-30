"""Candidate adapters for the existing experiment owner and its sole writer.

The default adapter preserves the commissioned partial A/B path. The complete
pose adapter is constructor-only and currently restricted to isolated owners.
It has no transport, policy registration, or robot startup path.
"""
import copy

from .joints import UPPER_JOINTS
from .partial_precision import PartialPrecision
from .support_transfer import _context, _names, _number
from .upper_precision import UpperPrecision


_COMMON_FIELDS = {"experiment_id", "context", "selected_joints", "limits",
                  "max_age_s", "max_dt_s", "phase_timeouts_s", "max_total_duration_s"}


class PartialExperimentStrategy:
    kind = "partial"
    spec_fields = _COMMON_FIELDS | {"partial_delta_nm"}
    transfer_phase = "partial_transfer"
    ready_phase = "ready_to_restore"
    tracking_phase = "restoring"
    holding_phase = "restored"
    transfer_phases = (transfer_phase, ready_phase)
    phases = {transfer_phase, ready_phase, tracking_phase, holding_phase}
    initial_reason = "explicit partial transfer begun"
    progress_event = "explicit_restore"
    progress_reason = "explicit bounded restoration requested"

    def create(self, spec, commands, state, strict_transfer, clock):
        return PartialPrecision(commands=commands, selected_joints=spec["selected_joints"],
            limits=spec["limits"], context=spec["context"], state=state,
            partial_delta_nm=spec["partial_delta_nm"],
            max_age_s=spec["max_age_s"], max_dt_s=spec["max_dt_s"],
            transfer_requires_raw_static=strict_transfer)

    def step(self, candidate, commands, state, context, clock, residual_update_joints):
        candidate.step(commands=commands, state=state, context=context, return_status=False)

    def limits(self, controller):
        return controller.experiment_limits

    def entry_positions(self, controller):
        return controller.entry_positions

    def original_commands(self, controller):
        return controller.original_commands

    def refresh_transfer(self, candidate, accepted, commands, state, context):
        candidate.refresh_transfer_budget(accepted=accepted, commands=commands,
                                          state=state, context=context)

    def validate_commit(self, candidate, raw, now, context):
        pass

    def prediction_deadline(self, candidate):
        return None

    def start_tracking(self, candidate):
        return candidate.start_restore()


class UpperPrecisionStrategy(PartialExperimentStrategy):
    """Complete-pose candidate; caller explicitly enables residual learning.

    ``gravity_provider`` operates on the captured raw state outside the board
    lock. It must return a prediction for that exact state, using the same local
    monotonic clock. This adapter does not bridge Python runtimes or hosts.
    """
    kind = "upper"
    spec_fields = _COMMON_FIELDS | {"ki_by_joint", "max_prediction_age_s",
                                    "max_actual_excursion_rad"}
    transfer_phase = "support_transfer"
    ready_phase = "ready_to_track"
    tracking_phase = "tracking"
    holding_phase = "holding"
    transfer_phases = (transfer_phase, ready_phase)
    phases = {transfer_phase, ready_phase, tracking_phase, holding_phase}
    initial_reason = "explicit complete-pose support transfer begun"
    progress_event = "explicit_tracking"
    progress_reason = "explicit nominal target recovery requested"

    def __init__(self, gravity_provider):
        self.gravity_provider = gravity_provider

    def _predict(self, state, context, clock):
        state = copy.deepcopy(state)
        packet = self.gravity_provider(state=copy.deepcopy(state), context=_context(context))
        # Retain the captured sample and pose; only evaluation time advances.
        state["now_monotonic"] = _number(clock(), "prediction evaluation clock")
        return state, packet

    def create(self, spec, commands, state, strict_transfer, clock):
        _names(spec["max_actual_excursion_rad"], UPPER_JOINTS, "excursion limits")
        excursions = {n: _number(spec["max_actual_excursion_rad"][n], n + " excursion")
                      for n in UPPER_JOINTS}
        if any(value <= 0. for value in excursions.values()):
            raise ValueError("excursion limits must be positive")
        state, packet = self._predict(state, spec["context"], clock)
        controller = UpperPrecision(commands=commands, selected_joints=spec["selected_joints"],
            limits=spec["limits"], context=spec["context"], state=state, gravity=packet,
            ki_by_joint=spec["ki_by_joint"], max_age_s=spec["max_age_s"],
            max_dt_s=spec["max_dt_s"], max_prediction_age_s=spec["max_prediction_age_s"],
            transfer_requires_raw_static=strict_transfer)
        controller.entry_positions = dict(state["positions"])
        controller.original_commands = copy.deepcopy(commands)
        controller.execution_limits = copy.deepcopy(controller.precision_limits)
        for n, limit in controller.execution_limits.items():
            limit["max_actual_excursion_rad"] = excursions[n]
            # Intervening raw samples must also remain in the declared domain.
            limit["q_lower"], limit["q_upper"] = limit["model_lower"], limit["model_upper"]
        return controller

    def step(self, candidate, commands, state, context, clock, residual_update_joints):
        state, packet = self._predict(state, context, clock)
        candidate.step(commands=commands, state=state, context=context, gravity=packet,
                       residual_update_joints=residual_update_joints, return_status=False)

    def limits(self, controller):
        return controller.execution_limits

    def refresh_transfer(self, candidate, accepted, commands, state, context):
        candidate.refresh_transfer_budget(accepted=accepted, commands=commands,
                                          state=state, context=context)

    def validate_commit(self, candidate, raw, now, context):
        refreshed = candidate._last_refresh_timing
        if refreshed is not None:
            dt = now - refreshed["previous_accepted_monotonic"]
            if not 0 <= dt <= candidate.max_dt:
                raise ValueError("upper final commit interval exceeds limit: dt_s=%.9f, max_dt_s=%.9f" %
                                 (dt, candidate.max_dt))
        packet = candidate.last_gravity
        if _context(packet["context"]) != _context(context):
            raise ValueError("pending gravity context changed")
        if (not packet["sample_monotonic"] <= packet["computed_monotonic"] <= now
                or not 0 <= now-packet["sample_monotonic"] <= candidate.max_prediction_age):
            raise ValueError("captured gravity expired before command commit")
        interval = raw.get("raw_interval")
        for name, gate in candidate.residual_update_gate.items():
            if gate["changed"]:
                if (interval is None or
                        interval["max_abs_dq"][name] >
                        candidate.controllers[name].limits.integral_speed_rad_s):
                    raise ValueError(name + " residual low-speed gate violated before commit")

    def prediction_deadline(self, candidate):
        return candidate.last_gravity["sample_monotonic"] + candidate.max_prediction_age

    def start_tracking(self, candidate):
        return candidate.start_tracking()
