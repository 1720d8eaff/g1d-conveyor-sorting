"""Reviewed complete-pose gravity pilot; loading never starts a movement.

Only the left shoulder roll is selected. Existing review time handling, actual
gain contract, zero-feedforward entry and durable per-ARM markers are reused.
The full model and payload remain candidates, not calibrated measurements.
"""
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from .joints import UPPER_JOINTS
from .precision_commissioning import ReviewedTransferPilot, _timestamp
from .support_transfer import _number


LEFT = "left_shoulder_roll_joint"
MODEL_REVISION = "g1d_rh56h1_upper_body_candidate_rh56h1_mount_clocking_20261019"
PAYLOAD_REVISION = "candidate_RH56H1_no_object_unverified"
PROFILE_KIND = "left_roll_complete_gravity_bounded_hold_v2"
EXACT_BUDGETS = dict(
    ff_cap_nm=4., ff_rate_nm_s=.2, q_rate_rad_s=.005, residual_cap_nm=2.,
    raw_speed_limit_rad_s=.075, max_tracking_error_rad=.15,
    max_age_s=.1, max_dt_s=.05, max_prediction_age_s=.1,
    selected_excursion_rad=math.radians(6.), inactive_excursion_rad=math.radians(1.),
    error_tolerance_rad=.01, settle_time_s=1., command_torque_rate_nm_s=.2,
    max_total_duration_s=100., entry_q_span_budget_rad=.001)
PHASE_TIMEOUTS = dict(support_transfer=24., ready_to_track=30., tracking=24., holding=20.)
FIELDS = set(EXACT_BUDGETS) | {
    "schema_version", "kind", "profile_id", "activation", "review", "expires_at",
    "model_revision", "payload_revision", "selected_joints", "ki_by_joint",
    "model_domain", "observed_torque_rate_nm_s", "phase_timeouts_s"}


class ReviewedUpperPilot(ReviewedTransferPilot):
    """Manual transfer then separately requested recovery of the nominal target.

    A 4 Nm transfer needs at most 20 seconds of reference/FF slew plus one
    second settling. Tracking also has a 24 second deadline; combined q/FF
    command-rate limiting may slow it and a deadline failure is retained.
    """
    kind = "reviewed_upper_gravity_pilot"
    strategy_kind = "upper"
    entry_kind = "bounded_support_transfer"
    allow_tracking = True
    allow_restore = False
    profile_kind = PROFILE_KIND
    profile_fields = FIELDS

    def __init__(self, config, *, use_marker, utcnow=None):
        if not isinstance(config, dict) or set(config) != FIELDS:
            raise ValueError("complete explicit upper-gravity profile required")
        cfg = copy.deepcopy(config)
        if type(cfg["schema_version"]) is not int or cfg["schema_version"] != 1 or cfg["kind"] != PROFILE_KIND:
            raise ValueError("unsupported upper-gravity profile")
        if cfg["activation"] not in ("reviewed_manual_single_run", "reviewed_manual_session"):
            raise ValueError("candidate profile is disabled; an explicitly reviewed startup file is required")
        if not isinstance(cfg["profile_id"], str) or not cfg["profile_id"].strip():
            raise ValueError("profile_id required")
        if cfg["model_revision"] != MODEL_REVISION or cfg["payload_revision"] != PAYLOAD_REVISION:
            raise ValueError("first upper-gravity pilot requires the exact candidate model and empty-hand payload")
        if (cfg["selected_joints"] != [LEFT] or cfg["ki_by_joint"] != {LEFT: 0.}
                or type(cfg["ki_by_joint"].get(LEFT)) not in (int, float)):
            raise ValueError("only left shoulder roll with zero integral gain is commissioned")
        if cfg["model_domain"] != "current_arm_window" or cfg["observed_torque_rate_nm_s"] is not None:
            raise ValueError("explicit ARM domain and no observed cross-sample torque-rate limit required")
        review = cfg["review"]
        if (not isinstance(review, dict) or set(review) != {"reference", "reviewed_at"}
                or not isinstance(review["reference"], str) or not review["reference"].strip()):
            raise ValueError("a concrete review reference and time are required")
        reviewed, expiry = _timestamp(review["reviewed_at"]), _timestamp(cfg["expires_at"])
        if not 0 < (expiry-reviewed).total_seconds() <= 12*3600:
            raise ValueError("review validity must be positive and no longer than 12 hours")
        for key, expected in EXACT_BUDGETS.items():
            if _number(cfg[key], key) != expected:
                raise ValueError("upper-gravity budget must match the reviewed profile: " + key)
        if not isinstance(cfg["phase_timeouts_s"], dict) or set(cfg["phase_timeouts_s"]) != set(PHASE_TIMEOUTS):
            raise ValueError("complete upper-gravity phase deadlines required")
        for key, expected in PHASE_TIMEOUTS.items():
            if _number(cfg["phase_timeouts_s"][key], key) != expected:
                raise ValueError("upper-gravity phase deadline must match the reviewed profile: " + key)
        self._config = cfg
        self._repeatable = cfg["activation"] == "reviewed_manual_session"
        self._use_marker = Path(use_marker).resolve()
        self._reviewed, self._expiry = reviewed, expiry
        self._utcnow = utcnow or (lambda: datetime.now(timezone.utc))
        self._time_valid()

    def entry_settings(self):
        self._time_valid()
        self._unused()
        return dict(q_span_budget_rad=self._config["entry_q_span_budget_rad"],
                    raw_speed_limits=dict.fromkeys(UPPER_JOINTS, self._config["raw_speed_limit_rad_s"]))

    def _limits(self, board):
        if set(board._control.axes) != set(UPPER_JOINTS):
            raise ValueError("complete sixteen-axis ARM bounds required")
        result = {}
        for name in UPPER_JOINTS:
            axis = board._control.axes[name]
            lower, upper = _number(axis["min"], name + " ARM min"), _number(axis["max"], name + " ARM max")
            if lower >= upper:
                raise ValueError("finite ordered ARM window required: " + name)
            kp, kd = self._gains(name)
            result[name] = dict(q_lower=lower, q_upper=upper,
                model_lower=lower, model_upper=upper, ff_cap_nm=4., ff_rate_nm_s=.2,
                q_rate_rad_s=.005, residual_cap_nm=2.,
                ideal_torque_cap_nm=kp*.15+kd*.075+(4. if name == LEFT else 0.),
                hard_speed_rad_s=.075, max_tracking_error_rad=.15,
                command_torque_rate_nm_s=.2, observed_torque_rate_nm_s=None,
                error_tolerance_rad=.01, settle_time_s=1.)
        return result

    def _expected_spec(self, board):
        cfg = self._config
        experiment_id = cfg["profile_id"]
        if self._repeatable:
            experiment_id += ":" + board._writer._writer_instance + ":" + str(board._control.epoch)
        return dict(experiment_id=experiment_id,
            context=dict(epoch=board._control.epoch, model_revision=cfg["model_revision"],
                         payload_revision=cfg["payload_revision"]),
            selected_joints=[LEFT], limits=self._limits(board), ki_by_joint={LEFT: 0.},
            max_age_s=.1, max_dt_s=.05, max_prediction_age_s=.1,
            max_actual_excursion_rad={n: EXACT_BUDGETS[
                "selected_excursion_rad" if n == LEFT else "inactive_excursion_rad"] for n in UPPER_JOINTS},
            phase_timeouts_s=dict(PHASE_TIMEOUTS), max_total_duration_s=100.)

    def authorize(self, *, spec, writer_snapshot, board, now):
        self._time_valid()
        if spec != self._expected_spec(board):
            raise ValueError("specification differs from the registered upper-gravity profile")
        commands = writer_snapshot.get("commands")
        if not isinstance(commands, dict) or set(commands) != set(UPPER_JOINTS):
            raise ValueError("complete current writer command required")
        for name, command in commands.items():
            if not isinstance(command, dict) or set(command) != {"q", "dq", "kp", "kd", "tau", "mode"}:
                raise ValueError("complete actual command required: " + name)
            for key in ("q", "dq", "kp", "kd", "tau"):
                _number(command[key], name + "." + key)
            kp, kd = self._gains(name)
            if (command["kp"] != kp or command["kd"] != kd or command["dq"] != 0.
                    or type(command["mode"]) is not int or command["mode"] != 1):
                raise ValueError("commissioned gains/velocity/mode changed: " + name)
            if (name != LEFT and command["tau"] != 0.) or name == LEFT and not -4. <= command["tau"] <= 4.:
                raise ValueError("feedforward outside single-axis gravity scope: " + name)
            lim = spec["limits"][name]
            if not lim["q_lower"] <= command["q"] <= lim["q_upper"]:
                raise ValueError("command outside explicit ARM window: " + name)

    def describe(self):
        result = dict(profile_id=self._config["profile_id"],
            description="左肩展开：完整姿态重力承重切换及独立手动目标恢复",
            strategy_kind=self.strategy_kind, entry_kind=self.entry_kind,
            repeatable=self._repeatable, allow_tracking=True, allow_restore=False,
            allow_residual_update=False, selected_joints=[LEFT], ki_by_joint={LEFT: 0.},
            stage_plan="manual_support_transfer_then_manual_tracking",
            phase_timeouts_s=dict(PHASE_TIMEOUTS), stages=list(PHASE_TIMEOUTS),
            initial_all_axis_tau_nm=0., inactive_axis_tau_nm=0.,
            required_entry_history_s=3.,
            entry_raw_speed_limits_rad_s=dict.fromkeys(UPPER_JOINTS, .075),
            transfer_raw_speed_limits_rad_s=dict.fromkeys(UPPER_JOINTS, .075),
            selected_settle_speed_limit_rad_s=.03,
            admission_semantics="bounded_encoder_hold_not_strict_raw_static",
            physical_stop_verified=False, identification_verified=False,
            initial_bias_semantics="frozen_hold_bias_not_identified_load",
            max_reference_transfer_rad=.1,
            selected_max_actual_excursion_deg=6., inactive_max_actual_excursion_deg=1.,
            observed_torque_rate_nm_s=None,
            observed_torque_rate_note="Raw pose changes affect observed ideal torque; no rate bound is claimed.",
            model_revision=self._config["model_revision"],
            payload_revision=self._config["payload_revision"], model_domain="current_arm_window",
            model_verified=False, payload_verified=False, physical_precision_verified=False,
            expires_at=self._config["expires_at"], review_reference=self._config["review"]["reference"],
            consumed=(not self._repeatable and self._use_marker.exists()),
            tracking_deadline_note="Combined q/FF slew may reduce recovery speed; deadlines are not extended.")
        result.update(EXACT_BUDGETS)
        return result


def load_upper_pilot(path):
    """Only an explicit reviewed startup file can instantiate the policy."""
    path = Path(path).resolve()
    return ReviewedUpperPilot(json.loads(path.read_text()), use_marker=Path(str(path)+".used.json"))
