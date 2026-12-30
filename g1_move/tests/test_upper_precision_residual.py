"""Offline residual learning only; no transport or physical performance claims."""
import copy

import pytest

from g1_move.upper_precision import UpperPrecision
from test_upper_precision import LEFT, RIGHT, inputs, ready, step_args


def tracking_candidate():
    init = inputs()
    controller = UpperPrecision(**init, ki_by_joint={LEFT: 5., RIGHT: 3.})
    ready(controller, init)
    controller.start_tracking()
    for _ in range(105):
        out = controller.step(**step_args(controller, init))
        assert out["fault"] is None
    assert out["commands"][LEFT]["q"] == init["commands"][LEFT]["q"]
    return init, controller


def test_default_bias_and_explicit_tracking_reference_speed_gates():
    init = inputs()
    default = UpperPrecision(**init)
    ready(default, init)
    default.start_tracking()
    for _ in range(105):
        old = default.step(**step_args(default, init), residual_update_joints={LEFT, RIGHT})
    assert old["fault"] is None and old["ki"] == 0.
    assert old["current_residual_bias_nm"] == old["initial_residual_bias_nm"]
    assert not old["integral_enabled"]

    controller = UpperPrecision(**init, ki_by_joint={LEFT: 5., RIGHT: 3.})
    original = controller.snapshot()
    out = controller.step(**step_args(controller, init), residual_update_joints={LEFT, RIGHT})
    assert out["fault"] is None and not out["integral_enabled"]
    assert out["current_residual_bias_nm"] == original["initial_residual_bias_nm"]
    assert out["residual_update_gate"][LEFT]["requested"]
    assert not out["residual_update_gate"][LEFT]["tracking"]
    ready(controller, init)
    controller.start_tracking()
    for _ in range(120):
        out = controller.step(**step_args(controller, init), residual_update_joints={LEFT})
        assert out["fault"] is None
        if not out["residual_update_gate"][LEFT]["reference_arrived"]:
            assert out["current_residual_bias_nm"][LEFT] == original["initial_residual_bias_nm"][LEFT]
    assert out["current_residual_bias_nm"][LEFT] > original["initial_residual_bias_nm"][LEFT]
    assert out["current_residual_bias_nm"][RIGHT] == original["initial_residual_bias_nm"][RIGHT]
    assert out["residual_update_gate"][LEFT]["enabled"]
    before = copy.deepcopy(out)
    out = controller.step(**step_args(controller, init))
    assert out["current_residual_bias_nm"] == before["current_residual_bias_nm"]
    assert out["commands"] == before["commands"] and not out["integral_enabled"]
    out = controller.step(**step_args(controller, init, velocities={LEFT: .031}),
                          residual_update_joints={LEFT})
    assert out["fault"] is None
    assert out["current_residual_bias_nm"] == before["current_residual_bias_nm"]
    assert not out["residual_update_gate"][LEFT]["low_speed"]
    assert not out["integral_enabled"]
    controller.cancel("offline cancellation")
    assert not controller.snapshot()["integral_enabled"]


def test_residual_caps_slew_antiwindup_unwind_and_freeze_preserve_bias():
    init, controller = tracking_candidate()
    for _ in range(100):
        previous = controller.snapshot()
        out = controller.step(**step_args(controller, init), residual_update_joints={LEFT})
        assert out["fault"] is None
        delta = out["current_residual_bias_nm"][LEFT] - previous["current_residual_bias_nm"][LEFT]
        assert 0. <= delta <= init["limits"][LEFT]["ff_rate_nm_s"]*.02 + 1e-12
        assert abs(out["current_residual_bias_nm"][LEFT]) <= init["limits"][LEFT]["residual_cap_nm"]
    assert out["current_residual_bias_nm"][LEFT] == pytest.approx(.5)
    assert out["residual_update_gate"][LEFT]["enabled"]
    assert not out["residual_update_gate"][LEFT]["changed"]

    # Exercise outward anti-windup below the residual cap, independently of it.
    init, controller = tracking_candidate()
    values = dict(init["gravity"]["gravity_nm"], **{LEFT: 5.9})
    before = controller.snapshot()
    assert before["current_residual_bias_nm"][LEFT] < init["limits"][LEFT]["residual_cap_nm"]
    out = controller.step(**step_args(controller, init, gravity_values=values),
                          residual_update_joints={LEFT})
    assert out["fault"] is None
    assert out["current_residual_bias_nm"][LEFT] == before["current_residual_bias_nm"][LEFT]
    assert out["commands"][LEFT]["tau"] <= before["commands"][LEFT]["tau"]+.04+1e-12
    before = out
    out = controller.step(**step_args(controller, init, positions={LEFT: .101},
                                     gravity_values=values), residual_update_joints={LEFT})
    assert out["fault"] is None
    assert out["current_residual_bias_nm"][LEFT] < before["current_residual_bias_nm"][LEFT]
    before = out
    out = controller.step(**step_args(controller, init, positions={LEFT: .101},
                                     gravity_values=values))
    assert out["fault"] is None and not out["integral_enabled"]
    assert out["current_residual_bias_nm"] == before["current_residual_bias_nm"]
    assert out["commands"][LEFT]["tau"] >= before["commands"][LEFT]["tau"]


def test_later_axis_rejection_does_not_commit_residuals_or_gate_metadata():
    init, controller = tracking_candidate()
    # Let both scalar candidates integrate, then reject the independently
    # configured observed-torque guard (command slew now has an allocator).
    controller.precision_limits[RIGHT]["observed_torque_rate_nm_s"] = 1e-6
    before = controller.snapshot()
    out = controller.step(**step_args(controller, init), residual_update_joints={LEFT, RIGHT})
    assert out["fault"] is not None
    assert RIGHT in out["fault"] and "observed cross-sample" in out["fault"]
    assert not out["integral_enabled"]
    for key in ("commands", "current_residual_bias_nm", "residual_update_gate",
                "command_revision", "configured_ki"):
        assert out[key] == before[key]
