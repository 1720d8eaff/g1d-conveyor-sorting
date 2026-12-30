"""Manual A/B using the real owner and CAS, with a threadless fake board."""
import pytest
from g1_move.precision_commissioning import ReviewedRestorePilot
from g1_move.precision_experiment import PrecisionExperimentOwner
from test_precision_commissioning import pilot_setup, request, reviewed_config, NOW, LEFT
from test_precision_board_integration import push
from test_teleop_board import board


def config_ab():
    cfg = reviewed_config()
    cfg.update(kind=ReviewedRestorePilot.profile_kind, profile_id="isolated-manual-AB",
               restore_phase_timeout_s=6., restored_hold_timeout_s=20.,
               max_total_duration_s=50.)
    return cfg


def test_ab_budget_is_separate_and_candidate_cannot_run(tmp_path):
    for key in ("restore_phase_timeout_s", "restored_hold_timeout_s", "max_total_duration_s"):
        cfg = config_ab()
        cfg[key] += 1
        with pytest.raises(ValueError):
            ReviewedRestorePilot(cfg, use_marker=tmp_path/"unused", utcnow=lambda: NOW)
    cfg = config_ab()
    cfg["activation"] = "candidate_only"
    with pytest.raises(ValueError, match="disabled"):
        ReviewedRestorePilot(cfg, use_marker=tmp_path/"unused", utcnow=lambda: NOW)


def test_manual_b_revokes_old_hold_and_restores_only_transferred_reference(board, tmp_path):
    b, clock, writer, publisher, _ = pilot_setup(board, tmp_path)
    policy = ReviewedRestorePilot(config_ab(), use_marker=tmp_path/"AB.used", utcnow=lambda: NOW)
    b._precision = PrecisionExperimentOwner(b, clock=clock, feedback=b.precision_feedback, policy=policy)
    for _ in range(165):
        push(b, clock)
        b.monitor_once()
    original = writer.get_joint_command_snapshot()["commands"]
    b.precision_begin(request(b, policy))
    payload = dict(epoch=b._control.epoch, run_id=b._precision._run_id,
                   reviewed_profile_id=policy.describe()["profile_id"], physical_ready=True)
    with pytest.raises(ValueError):
        b.precision_restore(payload)
    assert b._precision.active
    for _ in range(130):
        push(b, clock)
        b.monitor_once()
    assert b._precision._phase == "ready_to_restore"
    push(b, clock)
    ticket = b._precision.prepare_step()
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError):
        b.precision_restore(dict(payload, run_id="old-run"))
    assert b._precision._pending["ticket_id"] == ticket
    assert b.precision_restore(payload)["accepted"]
    assert b._precision.commit_step(ticket)["phase"] == "restoring"
    assert writer.get_joint_command_snapshot() == before
    phase_since = b._precision._phase_since
    with pytest.raises(ValueError):
        b.precision_restore(payload)
    assert b._precision.active and b._precision._phase_since == phase_since
    previous = before["commands"][LEFT]["q"]
    previous_at = b._precision._controller.last_now
    for _ in range(130):
        push(b, clock)
        b.monitor_once()
        current = writer.get_joint_command_snapshot()["commands"]
        assert b._precision.active
        assert current[LEFT]["tau"] == .5
        assert 0 <= current[LEFT]["q"]-previous <= .005*(clock()-previous_at)+1e-12
        assert before["commands"][LEFT]["q"] <= current[LEFT]["q"] <= original[LEFT]["q"]
        assert all(current[n] == original[n] for n in original if n != LEFT)
        previous = current[LEFT]["q"]
        previous_at = b._precision._controller.last_now
    assert b._precision._phase == "restored"
    assert current[LEFT]["q"] == original[LEFT]["q"]
    held = current
    for _ in range(260):
        push(b, clock)
        b.monitor_once()
    assert b._precision.active
    assert writer.get_joint_command_snapshot()["commands"] == held
    assert not publisher.frames
