"""Actual project dynamics and owner/CAS, with synthetic feedback and no DDS."""
from pathlib import Path

import pytest

pytest.importorskip("pinocchio")

from g1_move.dynamics import GravityCandidate
from g1_move.gravity_prediction import CompletePoseGravityProvider
from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.model import load_model
from g1_move.precision_experiment import FrozenTestPolicy, PrecisionExperimentOwner
from test_upper_precision_owner import LEFT, UpperHarness


def test_project_gravity_packet_reaches_existing_writer_and_tracks_full_waist_pose():
    h = UpperHarness()
    model = load_model(Path(__file__).resolve().parents[1], group="upper_body")
    dynamics = GravityCandidate(model)
    positions = {n: .05 if n == LEFT else .1 for n in UPPER_JOINTS}
    gravity = dict(zip(UPPER_JOINTS, dynamics.gravity_only(positions)))
    # Synthesize an initial command consistent with the model plus a known bias;
    # this is an interface check, not a measured equilibrium or calibration.
    h.writer.update_targets({MOTOR_INDICES[LEFT]: .05+(gravity[LEFT]+.1)/40.})
    h.spec["context"]["model_revision"] = model["model_id"]
    h.spec["limits"][LEFT]["q_rate_rad_s"] = .05
    h.strategy.gravity_provider = CompletePoseGravityProvider(
        dynamics, context=h.spec["context"], clock=h.clock)
    policy = FrozenTestPolicy(h.spec,
        writer_instance=h.writer.get_joint_command_snapshot()["writer_instance"],
        label="actual dynamics, synthetic feedback, threadless writer")
    h.owner = PrecisionExperimentOwner(h.board, clock=h.clock,
        feedback=h.cache.precision_snapshot, policy=policy, strategy=h.strategy)
    ready = h.to_ready()
    assert ready["candidate"]["initial_residual_bias_nm"][LEFT] == pytest.approx(.1)
    before = ready["last_committed_snapshot"]["commands"]
    h.owner.request_tracking(h.request())
    out = h.push(change=lambda msg: setattr(msg.motor_state[MOTOR_INDICES["Yaw_Joint"]], "q", .101))
    assert out["active"], out["reason"]
    packet = out["candidate"]["gravity_prediction"]
    assert packet["positions"]["Yaw_Joint"] == .101
    expected = dict(zip(UPPER_JOINTS, dynamics.gravity_only(packet["positions"])))
    assert packet["gravity_nm"] == pytest.approx(expected)
    assert packet["gravity_nm"][LEFT] != pytest.approx(gravity[LEFT], abs=1e-7)
    assert out["last_committed_snapshot"] == h.writer.get_joint_command_snapshot()
    for name in UPPER_JOINTS:
        if name != LEFT:
            assert out["last_committed_snapshot"]["commands"][name] == before[name]
    assert not h.publisher.frames
    assert not out["execution_allowed"]
