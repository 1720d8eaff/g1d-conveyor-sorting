"""Synthetic limits/states only. Nothing here validates real robot precision."""
import copy

import pytest

from g1_move.joints import UPPER_JOINTS
from g1_move.upper_precision import UpperPrecision


LEFT = "left_shoulder_roll_joint"
RIGHT = "right_shoulder_roll_joint"


def gravity_packet(state, context, values=None):
    return dict(context=copy.deepcopy(context), sample_monotonic=state["sample_monotonic"],
                computed_monotonic=state["sample_monotonic"]+.001,
                positions=copy.deepcopy(state["positions"]),
                gravity_nm=({n: (1.8 if n in (LEFT, RIGHT) else 0.) for n in UPPER_JOINTS}
                            if values is None else dict(values)),
                gravity_frame="AGV_link", backend="synthetic-test-model", source="unit test, not measured")


def inputs(selected=(LEFT, RIGHT)):
    commands = {n: dict(q=.1, tau=0., kp=40., kd=1., dq=0., mode=1) for n in UPPER_JOINTS}
    limits = {n: dict(q_lower=-2., q_upper=2., ff_cap_nm=6., ff_rate_nm_s=2.,
                     q_rate_rad_s=.025, ideal_torque_cap_nm=8., model_lower=-.4, model_upper=.4,
                     residual_cap_nm=.5, hard_speed_rad_s=.2, max_tracking_error_rad=.15,
                     error_tolerance_rad=.002, settle_time_s=.04, command_torque_rate_nm_s=5.,
                     observed_torque_rate_nm_s=None) for n in UPPER_JOINTS}
    context = dict(epoch=2, model_revision="synthetic-model-v1", payload_revision="synthetic-load-v1")
    state = dict(sample_monotonic=10., now_monotonic=10.005,
                 positions={n: .05 if n in selected else .1 for n in UPPER_JOINTS},
                 velocities={n: 0. for n in UPPER_JOINTS})
    return dict(commands=commands, selected_joints=list(selected), limits=limits, context=context,
                state=state, gravity=gravity_packet(state, context))


def step_args(controller, init, positions=None, velocities=None, gravity_values=None):
    state = copy.deepcopy(init["state"])
    state["sample_monotonic"] = controller.last_sample+.02
    state["now_monotonic"] = state["sample_monotonic"]+.005
    if positions is not None: state["positions"].update(positions)
    if velocities is not None: state["velocities"].update(velocities)
    return dict(commands=controller.snapshot()["commands"], state=state,
                context=copy.deepcopy(init["context"]),
                gravity=gravity_packet(state, init["context"], gravity_values))


def ready(controller, init):
    for _ in range(250):
        result = controller.step(**step_args(controller, init))
        assert result["fault"] is None, result["fault"]
        if result["phase"] == "ready_to_track":
            return result
    pytest.fail("synthetic fixture did not finish support transfer")


def test_bounded_hold_preserves_torque_default_strict_gate_and_scalar_settlement():
    init = inputs((LEFT,))
    wrist = "left_wrist_pitch_joint"
    for limit in init["limits"].values():
        limit["hard_speed_rad_s"] = .075
    init["state"]["velocities"][wrist] = .056
    init["state"]["velocities"][LEFT] = .04
    with pytest.raises(ValueError, match="stationary transfer speed exceeded"):
        UpperPrecision(**init)
    controller = UpperPrecision(**init, transfer_requires_raw_static=False)
    assert controller._transfer_speed_limit(LEFT) == .075
    assert controller._transfer_speed_limit(wrist) == .075
    assert controller.controllers[LEFT].limits.integral_speed_rad_s == .03
    assert not controller.controllers[LEFT]._settled(.05, .04)
    before = controller.snapshot()
    result = controller.step(**step_args(controller, init, velocities={wrist: -.056}))
    assert result["fault"] is None
    assert result["ideal_torque_before_nm"] == pytest.approx(result["ideal_torque_after_nm"], abs=1e-12)
    assert result["initial_residual_bias_nm"] == before["initial_residual_bias_nm"]
    for name in UPPER_JOINTS:
        if name != LEFT:
            assert result["commands"][name] == init["commands"][name]
    failed = controller.step(**step_args(controller, init, velocities={LEFT: .075001}))
    assert "stationary transfer speed exceeded" in failed["fault"]


@pytest.mark.parametrize("limit", [0., -.01, .076, .251, float("nan"), True])
def test_scalar_explicit_transfer_speed_must_remain_within_hard_guard(limit):
    from g1_move._legacy_shoulder_precision import ShoulderPrecision
    init = inputs((LEFT,))
    for item in init["limits"].values():
        item["hard_speed_rad_s"] = .075
    prepared = UpperPrecision(**init)
    scalar = prepared.controllers[LEFT]
    fresh = ShoulderPrecision(kp=scalar.kp, kd=scalar.kd, ki=0., limits=scalar.limits,
        support_curve=scalar.curve, posture_id=scalar.posture_id,
        initial_q_cmd=.1, initial_tau=0.)
    result = fresh.prepare(q=.05, dq=0., age=0., posture_id=scalar.posture_id,
                           transfer_raw_speed_limit_rad_s=limit)
    assert result["fault"] == "invalid explicit support transfer raw speed limit"


def test_scalar_omitted_transfer_speed_retains_original_stationary_contract():
    from g1_move._legacy_shoulder_precision import ShoulderPrecision
    init = inputs((LEFT,))
    scalar = UpperPrecision(**init).controllers[LEFT]
    fresh = ShoulderPrecision(kp=scalar.kp, kd=scalar.kd, ki=0., limits=scalar.limits,
        support_curve=scalar.curve, posture_id=scalar.posture_id,
        initial_q_cmd=.1, initial_tau=0.)
    assert fresh.prepare(q=.05, dq=.04, age=0., posture_id=scalar.posture_id)["fault"] == \
        "preparation requires a stationary hold"


def test_transfer_then_explicit_tracking_changes_torque_with_frozen_residual_bias():
    init = inputs()
    controller = UpperPrecision(**init)
    first = controller.snapshot()
    assert first["phase"] == "support_transfer"
    assert first["initial_residual_bias_nm"] == pytest.approx({LEFT: .2, RIGHT: .2})
    for _ in range(250):
        result = controller.step(**step_args(controller, init))
        assert result["fault"] is None
        assert result["ideal_torque_after_nm"] == pytest.approx(result["ideal_torque_before_nm"], abs=1e-12)
        if result["phase"] == "ready_to_track": break
    assert result["phase"] == "ready_to_track"
    assert result["commands"][LEFT]["q"] == pytest.approx(.05)
    assert result["commands"][LEFT]["tau"] == pytest.approx(2.)
    held = result["commands"]
    for _ in range(10):
        result = controller.step(**step_args(controller, init))
        assert result["commands"] == held
        assert result["phase"] == "ready_to_track"
    controller.start_tracking()
    result = controller.step(**step_args(controller, init))
    assert result["phase"] == "tracking"
    assert result["commands"][LEFT]["q"] > held[LEFT]["q"]
    assert result["command_induced_ideal_delta_nm"][LEFT] > 0.
    assert result["initial_residual_bias_nm"] == first["initial_residual_bias_nm"]
    for n in UPPER_JOINTS:
        if n not in (LEFT, RIGHT): assert result["commands"][n] == init["commands"][n]
    assert [e["phase"] for e in result["stage_events"]] == ["support_transfer", "ready_to_track", "tracking_explicitly_requested"]
    assert result["ki"] == 0. and result["integral_enabled"] is False
    assert result["entry_history_verified"] is False
    assert result["execution_allowed"] is False and result["real_robot_precision_verified"] is False


def test_smaller_nominal_recovery_and_arrival_requires_measured_position():
    init = inputs((LEFT,))
    controller = UpperPrecision(**init)
    ready(controller, init)
    assert controller.start_tracking(targets={LEFT: .075})["fault"] is None
    for _ in range(80):
        result = controller.step(**step_args(controller, init))
        assert result["fault"] is None
    assert result["commands"][LEFT]["q"] == pytest.approx(.075)
    assert result["phase"] == "tracking"  # Raw measured angle still .05.
    for _ in range(5):
        result = controller.step(**step_args(controller, init, positions={LEFT: .075}))
    assert result["phase"] == "holding"


def test_large_fresh_full_pose_gravity_change_is_slewed_not_added_twice():
    init = inputs()
    controller = UpperPrecision(**init)
    before = ready(controller, init)
    controller.start_tracking()
    values = dict(init["gravity"]["gravity_nm"], **{LEFT: 2.8, RIGHT: 2.8})
    after = controller.step(**step_args(controller, init, gravity_values=values))
    assert after["fault"] is None
    assert after["commands"][LEFT]["tau"]-before["commands"][LEFT]["tau"] == pytest.approx(.04)
    assert after["initial_residual_bias_nm"] == before["initial_residual_bias_nm"]
    assert after["command_induced_ideal_delta_nm"][LEFT] == pytest.approx(.06)


def test_shared_command_torque_budget_slows_recovery_without_relaxing_limits():
    init = inputs()
    init["limits"][RIGHT]["command_torque_rate_nm_s"] = .01
    controller = UpperPrecision(**init)
    ready(controller, init)
    before = controller.start_tracking()
    values = dict(init["gravity"]["gravity_nm"], **{LEFT: 2.8, RIGHT: 2.8})
    out = controller.step(**step_args(controller, init, gravity_values=values))
    assert out["fault"] is None
    assert out["command_induced_ideal_delta_nm"][RIGHT] == pytest.approx(.01*.02)
    assert before["commands"][RIGHT]["q"] < out["commands"][RIGHT]["q"] < .1
    assert before["commands"][RIGHT]["tau"] < out["commands"][RIGHT]["tau"] < 2.04
    assert out["current_residual_bias_nm"] == before["current_residual_bias_nm"]
    assert out["scalar_phases"][RIGHT] == "tracking"


def test_cross_sample_torque_guard_is_distinct_from_command_continuity():
    for observed_guard in (None, 1.):
        init = inputs()
        init["limits"][LEFT]["observed_torque_rate_nm_s"] = observed_guard
        controller = UpperPrecision(**init)
        before = ready(controller, init)
        out = controller.step(**step_args(controller, init, positions={LEFT: .055}))
        if observed_guard is None:
            assert out["fault"] is None
            assert out["command_induced_ideal_delta_nm"][LEFT] == 0.
            assert out["observed_ideal_delta_nm"][LEFT] == pytest.approx(-.2)
        else:
            assert "observed cross-sample" in out["fault"]
            assert out["commands"] == before["commands"]


@pytest.mark.parametrize("failure", ["bare_array", "old_sample", "future_computation", "old_computation",
                                    "different_posture", "context", "wrong_frame", "empty_source", "empty_backend",
                                    "nonfinite_torque", "boolean_torque", "extra_nan", "missing_axis"])
def test_gravity_packet_binding_failures_latch_full_snapshot(failure):
    init = inputs()
    controller = UpperPrecision(**init)
    before = controller.snapshot()
    args = step_args(controller, init)
    packet = args["gravity"]
    if failure == "bare_array": args["gravity"] = [0.] * 16
    if failure == "old_sample": packet["sample_monotonic"] -= .001
    if failure == "future_computation": packet["computed_monotonic"] += 1.
    if failure == "old_computation": packet["computed_monotonic"] -= 1.
    if failure == "different_posture": packet["positions"][UPPER_JOINTS[0]] += .001
    if failure == "context": packet["context"]["payload_revision"] = "different"
    if failure == "wrong_frame": packet["gravity_frame"] = "torso_link"
    if failure == "empty_source": packet["source"] = " "
    if failure == "empty_backend": packet["backend"] = ""
    if failure == "nonfinite_torque": packet["gravity_nm"][RIGHT] = float("inf")
    if failure == "boolean_torque": packet["gravity_nm"][RIGHT] = True
    if failure == "extra_nan": packet["extra"] = float("nan")
    if failure == "missing_axis": packet["gravity_nm"].pop(RIGHT)
    out = controller.step(**args)
    assert out["fault"]
    assert out["commands"] == before["commands"]
    assert out["command_revision"] == 0


@pytest.mark.parametrize("failure", ["old_sample", "stale_state", "long_dt", "context", "external_q", "external_tau",
                                    "external_kp", "external_kd", "external_mode", "nonzero_dq_cmd",
                                    "inactive_speed", "local_domain", "tracking_error"])
def test_state_command_and_version_guards_preserve_full_snapshot(failure):
    init = inputs()
    controller = UpperPrecision(**init)
    args = step_args(controller, init)
    if failure == "old_sample": args["state"]["sample_monotonic"] = controller.last_sample
    if failure == "stale_state": args["state"]["now_monotonic"] += .2
    if failure == "long_dt": args["state"].update(sample_monotonic=11., now_monotonic=11.005)
    if failure == "context": args["context"]["model_revision"] = "changed"
    if failure.startswith("external_"):
        key = failure.split("_", 1)[1]
        args["commands"][UPPER_JOINTS[0]][key] += 1
    if failure == "nonzero_dq_cmd": args["commands"][UPPER_JOINTS[0]]["dq"] = .001
    if failure == "inactive_speed": args["state"]["velocities"][UPPER_JOINTS[0]] = .031
    if failure == "local_domain": args["state"]["positions"][LEFT] = .401
    if failure == "tracking_error": args["state"]["positions"][LEFT] = -.06
    args["gravity"] = gravity_packet(args["state"], args["context"])
    out = controller.step(**args)
    assert out["fault"]
    assert out["commands"] == init["commands"]


def test_tracking_uses_separate_declared_speed_guard_without_changing_production():
    init = inputs()
    controller = UpperPrecision(**init)
    ready(controller, init)
    controller.start_tracking()
    out = controller.step(**step_args(controller, init, velocities={LEFT: .04}))
    assert out["fault"] is None
    before = out["commands"]
    out = controller.step(**step_args(controller, init, velocities={LEFT: .201}))
    assert "tracking speed" in out["fault"]
    assert out["commands"] == before


def test_recent_gravity_computation_cannot_refresh_old_input_sample():
    init = inputs()
    controller = UpperPrecision(**init, max_prediction_age_s=.02)
    args = step_args(controller, init)
    args["state"].update(sample_monotonic=10.01, now_monotonic=10.095)
    args["gravity"] = gravity_packet(args["state"], args["context"])
    args["gravity"]["computed_monotonic"] = 10.094
    out = controller.step(**args)
    assert "gravity" in out["fault"]
    assert out["commands"] == init["commands"]


def test_inactive_axis_also_constrains_full_pose_gravity_model_domain():
    init = inputs((LEFT,))
    controller = UpperPrecision(**init)
    args = step_args(controller, init, positions={UPPER_JOINTS[0]: .401})
    out = controller.step(**args)
    assert "local model domain" in out["fault"]
    assert out["commands"] == init["commands"]


def test_start_before_transfer_complete_and_invalid_target_are_latched():
    init = inputs()
    controller = UpperPrecision(**init)
    assert controller.start_tracking()["fault"]
    controller = UpperPrecision(**init)
    before = ready(controller, init)
    out = controller.start_tracking(targets={LEFT: .08, RIGHT: .5})
    assert out["fault"]
    assert out["commands"] == before["commands"]
    assert controller.controllers[LEFT].nominal_target == pytest.approx(.05)


def test_cancel_holds_complete_pair_without_automatic_restart_and_copies_are_detached():
    init = inputs()
    controller = UpperPrecision(**init)
    ready(controller, init)
    controller.start_tracking()
    before = controller.step(**step_args(controller, init))
    out = controller.cancel()
    assert out["phase"] == "cancelled"
    assert out["commands"] == before["commands"]
    assert controller.step(**step_args(controller, init)) == out
    assert controller.start_tracking() == out
    out["gravity_prediction"]["positions"][LEFT] = 123.
    assert controller.snapshot()["gravity_prediction"]["positions"][LEFT] != 123.


@pytest.mark.parametrize("failure", ["residual_budget", "ff_cap", "nonzero_dq", "initial_error", "missing_limit",
                                    "negative_observed_rate", "too_fast", "relaxed_error", "future_gravity"])
def test_initialization_rejects_unbounded_or_incompatible_configuration(failure):
    init = inputs()
    if failure == "residual_budget": init["limits"][LEFT]["residual_cap_nm"] = .1
    if failure == "ff_cap": init["limits"][LEFT]["ff_cap_nm"] = 1.
    if failure == "nonzero_dq": init["commands"][UPPER_JOINTS[0]]["dq"] = .001
    if failure == "initial_error": init["commands"][UPPER_JOINTS[0]]["q"] = .3
    if failure == "missing_limit": init["limits"][LEFT].pop("residual_cap_nm")
    if failure == "negative_observed_rate": init["limits"][LEFT]["observed_torque_rate_nm_s"] = -1.
    if failure == "too_fast": init["limits"][LEFT]["hard_speed_rad_s"] = .251
    if failure == "relaxed_error": init["limits"][LEFT]["max_tracking_error_rad"] = .151
    if failure == "future_gravity": init["gravity"]["computed_monotonic"] += 1.
    with pytest.raises(ValueError): UpperPrecision(**init)


def test_all_sixteen_axes_can_be_selected_without_one_dimensional_model_duplication():
    init = inputs(UPPER_JOINTS)
    init["gravity"]["gravity_nm"] = {n: 1.8 + i*.001 for i, n in enumerate(UPPER_JOINTS)}
    controller = UpperPrecision(**init)
    out = controller.step(**step_args(controller, init, gravity_values=init["gravity"]["gravity_nm"]))
    assert out["fault"] is None
    assert len(out["selected_joints"]) == 16
    assert len(set(round(v, 8) for v in out["initial_residual_bias_nm"].values())) == 16


def test_explicitly_synthetic_overdamped_plant_shows_recovery_trend_only():
    """Toy load/friction are chosen exactly; this is not a G1 model or dataset."""
    init = inputs((LEFT,))
    q, dq = .05, 0.
    values = {n: 0. for n in UPPER_JOINTS}
    values[LEFT] = 1.8 + .4*q
    init["gravity"] = gravity_packet(init["state"], init["context"], values)
    controller = UpperPrecision(**init)
    for _ in range(200):
        values[LEFT] = 1.8 + .4*q
        out = controller.step(**step_args(controller, init, positions={LEFT: q}, velocities={LEFT: dq}, gravity_values=values))
        assert out["fault"] is None
        if out["phase"] == "ready_to_track": break
    assert out["phase"] == "ready_to_track"
    assert q == .05  # Transfer changed allocation, not physical state in this fixture.
    controller.start_tracking()
    initial_error = .1-q
    for _ in range(700):
        values[LEFT] = 1.8 + .4*q
        out = controller.step(**step_args(controller, init, positions={LEFT: q}, velocities={LEFT: dq}, gravity_values=values))
        assert out["fault"] is None
        # Synthetic overdamped joint, 0.18 Nm fixed load-model residual.
        dq = (out["ideal_torque_after_nm"][LEFT]-(1.8+.4*q+.18))/20.
        q += .02*dq
    assert abs(.1-q) < initial_error*.01
    assert out["initial_residual_bias_nm"][LEFT] == pytest.approx(.18)
    assert out["execution_allowed"] is False and out["real_robot_precision_verified"] is False
