"""Offline support-allocation guarantees, not real-robot precision tests."""
import copy
import math

import pytest

from g1_move.joints import UPPER_JOINTS
from g1_move.support_transfer import UpperSupportTransfer


LEFT = "left_shoulder_roll_joint"
RIGHT = "right_shoulder_roll_joint"


def inputs(selected=(LEFT, RIGHT)):
    commands = {name: dict(q=.1, tau=0., kp=40. + i, kd=1., dq=.001, mode=1)
                for i, name in enumerate(UPPER_JOINTS)}
    limits = {name: dict(q_lower=-2., q_upper=2., ff_cap_nm=3.,
                        ff_rate_nm_s=2., q_rate_rad_s=.025, ideal_torque_cap_nm=10.)
              for name in UPPER_JOINTS}
    return dict(commands=commands, selected_joints=list(selected), limits=limits,
                context=dict(epoch=7, model_revision="mount-90-v1", payload_revision="empty-hands-v1"),
                state=dict(sample_monotonic=100., now_monotonic=100.01,
                           positions={n: .09 for n in UPPER_JOINTS},
                           velocities={n: 0. for n in UPPER_JOINTS}))


def step_args(transfer, init, count=1, targets=None):
    state = copy.deepcopy(init["state"])
    state["sample_monotonic"] += .02 * count
    state["now_monotonic"] += .02 * count
    return dict(commands=transfer.snapshot()["commands"], state=state,
                context=copy.deepcopy(init["context"]),
                target_nm=targets or {LEFT: 1., RIGHT: -1.})


def test_full_snapshot_and_multi_axis_ideal_torque_invariant():
    init = inputs()
    transfer = UpperSupportTransfer(**init)
    start = transfer.snapshot()
    for count in range(1, 70):
        out = transfer.step(**step_args(transfer, init, count))
        assert out["fault"] is None
        assert out["ideal_torque_before_nm"] == pytest.approx(out["ideal_torque_after_nm"])
        for name in UPPER_JOINTS:
            old, new = start["commands"][name], out["commands"][name]
            # Algebra holds at arbitrary common q/dq, not just replayed values.
            for q, dq in ((-.2, .02), (.09, 0.), (.3, -.025)):
                before = old["kp"] * (old["q"] - q) + old["kd"] * (old["dq"] - dq) + old["tau"]
                after = new["kp"] * (new["q"] - q) + new["kd"] * (new["dq"] - dq) + new["tau"]
                assert after == pytest.approx(before, abs=1e-12)
            if name not in (LEFT, RIGHT):
                assert old == new
    assert out["phase"] == "transferred"
    assert out["joint_names"] == UPPER_JOINTS
    assert out["commands"][LEFT]["tau"] == 1.
    assert out["commands"][RIGHT]["tau"] == -1.
    assert out["execution_allowed"] is False
    assert out["torque_compensation_enabled"] is False
    assert out["physical_stop_verified"] is False


def test_per_axis_position_and_torque_slew_and_reversal():
    init = inputs()
    init["limits"][LEFT].update(q_rate_rad_s=.001, ff_rate_nm_s=2.)
    init["limits"][RIGHT].update(q_rate_rad_s=.1, ff_rate_nm_s=.1)
    transfer = UpperSupportTransfer(**init)
    first = transfer.step(**step_args(transfer, init))
    assert first["commands"][LEFT]["q"] == pytest.approx(.1 - .001 * .02)
    assert first["commands"][RIGHT]["tau"] == pytest.approx(-.1 * .02)
    out = transfer.step(**step_args(transfer, init, 2, {LEFT: 0., RIGHT: 0.}))
    for name in (LEFT, RIGHT):
        assert out["commands"][name] == pytest.approx(init["commands"][name])


def test_any_axis_position_failure_discards_all_candidate_changes():
    init = inputs()
    init["limits"][RIGHT]["q_lower"] = .1
    init["state"]["positions"][RIGHT] = .1
    transfer = UpperSupportTransfer(**init)
    before = transfer.snapshot()
    out = transfer.step(**step_args(transfer, init, targets={LEFT: 1., RIGHT: 1.}))
    assert "position" in out["fault"]
    assert out["commands"] == before["commands"]
    assert out["command_revision"] == 0
    assert transfer.transfers[LEFT].tau == 0.
    assert transfer.step(**step_args(transfer, init, 2)) == out


@pytest.mark.parametrize("field,value", [("epoch", 8), ("model_revision", "mount-v2"),
                                         ("payload_revision", "grasped-object-v1")])
def test_session_model_payload_changes_latch_complete_previous_snapshot(field, value):
    init = inputs()
    transfer = UpperSupportTransfer(**init)
    before = transfer.step(**step_args(transfer, init))
    args = step_args(transfer, init, 2)
    args["context"][field] = value
    out = transfer.step(**args)
    assert "revision" in out["fault"]
    assert out["commands"] == before["commands"]
    assert out["command_revision"] == before["command_revision"]


@pytest.mark.parametrize("field,value", [("q", .2), ("tau", .1), ("kp", 41.),
                                         ("kd", 2.), ("dq", .02), ("mode", 2), ("mode", True)])
def test_external_command_or_gain_changes_are_rejected(field, value):
    init = inputs()
    transfer = UpperSupportTransfer(**init)
    before = transfer.snapshot()
    args = step_args(transfer, init)
    args["commands"][UPPER_JOINTS[0]][field] = value  # Inactive joint also guarded.
    out = transfer.step(**args)
    assert out["fault"]
    assert out["commands"] == before["commands"]


@pytest.mark.parametrize("change", ["duplicate", "backwards", "future", "stale", "long_dt", "backwards_now"])
def test_receipt_identity_age_and_update_interval(change):
    init = inputs()
    transfer = UpperSupportTransfer(**init)
    args = step_args(transfer, init)
    if change == "duplicate": args["state"]["sample_monotonic"] = 100.
    if change == "backwards": args["state"]["sample_monotonic"] = 99.99
    if change == "future": args["state"]["sample_monotonic"] = 100.04
    if change == "stale": args["state"]["sample_monotonic"] = 99.8
    if change == "long_dt": args["state"].update(sample_monotonic=100.20, now_monotonic=100.21)
    if change == "backwards_now": args["state"].update(sample_monotonic=100.001, now_monotonic=100.005)
    out = transfer.step(**args)
    assert out["fault"]
    assert out["command_revision"] == 0


@pytest.mark.parametrize("failure", ["ff_cap", "ideal_cap", "speed", "nan", "boolean", "missing_axis", "extra_target"])
def test_limits_invalid_data_and_full_snapshot_are_all_or_none(failure):
    init = inputs()
    transfer = UpperSupportTransfer(**init)
    args = step_args(transfer, init)
    if failure == "ff_cap": args["target_nm"][RIGHT] = 3.01
    if failure == "ideal_cap": args["state"]["positions"][RIGHT] = -.5
    if failure == "speed": args["state"]["velocities"][UPPER_JOINTS[0]] = .031
    if failure == "nan": args["state"]["positions"][RIGHT] = math.nan
    if failure == "boolean": args["target_nm"][RIGHT] = True
    if failure == "missing_axis": args["commands"].pop(RIGHT)
    if failure == "extra_target": args["target_nm"][UPPER_JOINTS[0]] = 0.
    out = transfer.step(**args)
    assert out["fault"]
    assert out["commands"] == init["commands"]
    assert transfer.transfers[LEFT].tau == 0.


def test_cancel_latches_without_zeroing_support_and_snapshots_are_detached():
    init = inputs()
    transfer = UpperSupportTransfer(**init)
    before = transfer.step(**step_args(transfer, init))
    out = transfer.cancel("operator requested offline cancellation")
    assert out["phase"] == "cancelled"
    assert out["commands"] == before["commands"]
    assert out["commands"][LEFT]["tau"] > 0
    assert transfer.step(**step_args(transfer, init, 2)) == out
    out["commands"][LEFT]["q"] = 999.
    assert transfer.snapshot()["commands"] == before["commands"]


def test_selected_single_joint_and_all_sixteen_axes():
    for selected in ([LEFT], UPPER_JOINTS):
        init = inputs(selected)
        transfer = UpperSupportTransfer(**init)
        args = step_args(transfer, init, targets={name: .1 for name in selected})
        out = transfer.step(**args)
        assert out["fault"] is None
        assert sum(cmd["tau"] != 0 for cmd in out["commands"].values()) == len(selected)


@pytest.mark.parametrize("failure", ["missing_limits", "zero_kp", "initial_tau_cap", "initial_ideal_cap",
                                    "duplicate_selected", "empty_selected", "loose_age", "bad_revision"])
def test_bad_initialization_is_rejected(failure):
    init = inputs()
    if failure == "missing_limits": init["limits"].pop(RIGHT)
    if failure == "zero_kp": init["commands"][LEFT]["kp"] = 0.
    if failure == "initial_tau_cap": init["commands"][LEFT]["tau"] = 4.
    if failure == "initial_ideal_cap": init["limits"][LEFT]["ideal_torque_cap_nm"] = .01
    if failure == "duplicate_selected": init["selected_joints"] = [LEFT, LEFT]
    if failure == "empty_selected": init["selected_joints"] = []
    if failure == "loose_age": init["max_age_s"] = .11
    if failure == "bad_revision": init["context"]["epoch"] = True
    with pytest.raises(ValueError): UpperSupportTransfer(**init)
