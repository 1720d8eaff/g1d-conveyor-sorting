"""Fault evidence is frozen without DDS, robot motion or a disk write in the loop."""
import importlib.util
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from g1_move.teleop_board import create_backend_class
from test_teleop_board import Base, Clock, armed, teleop_config


def diagnostics_class():
    # A missing implementation fails as a feature assertion, not collection error.
    assert importlib.util.find_spec("g1_move.teleop_diagnostics") is not None
    from g1_move.teleop_diagnostics import TeleopDiagnostics
    return TeleopDiagnostics


def sample(diagnostics, *, q=.48, command=.64, stamp=100., force=False):
    return diagnostics.sample(
        stamp=stamp, positions={"left_shoulder_roll_joint": q},
        velocities={"left_shoulder_roll_joint": .012},
        commanded_positions={"left_shoulder_roll_joint": command},
        lowstate_age=.001, backend_state="ARMED", force=force,
        shoulder_command={"q": command, "dq": 0., "kp": 40., "kd": 1., "tau": 0., "mode": 1})


def fault(diagnostics, trigger):
    return diagnostics.fault("tracking_error", "tracking guard", sample=trigger,
                             joint="left_shoulder_roll_joint", threshold_rad=.15)


def wait_saved(diagnostics):
    deadline = time.monotonic() + 2.
    while time.monotonic() < deadline:
        state = diagnostics.snapshot()
        if state and state["persistence"]["status"] not in ("pending",): return state
        time.sleep(.005)
    pytest.fail("diagnostic persistence worker did not complete")


def test_first_fault_survives_convergence_and_boundary_changes():
    diagnostics = diagnostics_class()()
    trigger = sample(diagnostics)
    fault(diagnostics, trigger)
    original = diagnostics.snapshot()
    sample(diagnostics, q=.60, stamp=101.)
    diagnostics.boundary("DISARMED", "operator released control")
    fault(diagnostics, sample(diagnostics, q=.4, stamp=102.))
    current = diagnostics.snapshot()
    assert current == original
    assert current["q_rad"] == .48 and current["commanded_q_rad"] == .64
    assert current["error_rad"] == pytest.approx(.16)
    assert current["threshold_rad"] == .15
    assert current["shoulder_command"]["kp"] == 40.
    assert current["persistence"]["status"] == "disabled"
    current["q_rad"] = 999
    assert diagnostics.snapshot()["q_rad"] == .48


def test_history_is_time_and_count_bounded_and_never_invents_unavailable_feedback():
    diagnostics = diagnostics_class()(max_samples=600)
    for index in range(2000): sample(diagnostics, stamp=100. + index*.005)
    event = fault(diagnostics, sample(diagnostics, stamp=110., force=True))
    assert event["history_sample_count"] <= 600
    assert 4.8 <= event["history_duration_s"] <= 5.
    assert event["availability"]["tau_est"] == "unavailable"
    assert event["availability"]["temperature"] == "unavailable"
    assert event["tau_est_nm"] is None and event["temperature_c"] is None


def test_new_arm_session_keeps_previous_fault_until_another_fault_occurs():
    diagnostics = diagnostics_class()()
    first = fault(diagnostics, sample(diagnostics))
    diagnostics.begin_session()
    assert diagnostics.snapshot()["id"] == first["id"]
    second = fault(diagnostics, sample(diagnostics, q=.40, stamp=103.))
    assert second["id"] != first["id"]
    assert diagnostics.snapshot()["q_rad"] == .40


def test_persistence_is_async_and_contains_original_history(tmp_path, monkeypatch):
    diagnostics_type = diagnostics_class()
    entered, release = threading.Event(), threading.Event()
    original = diagnostics_type._write_event
    def blocked_write(self, event):
        entered.set()
        assert release.wait(2.)
        return original(self, event)
    monkeypatch.setattr(diagnostics_type, "_write_event", blocked_write)
    diagnostics = diagnostics_type(directory=tmp_path)
    try:
        for index in range(5): sample(diagnostics, stamp=100.+index*.02)
        fault(diagnostics, sample(diagnostics, stamp=100.1, force=True))
        assert entered.wait(1.)
        assert diagnostics.snapshot()["persistence"]["status"] == "pending"
        # Disk I/O remains blocked while another observation is accepted.
        sample(diagnostics, q=.60, stamp=100.2)
        release.set()
        state = wait_saved(diagnostics)
        assert state["persistence"]["status"] == "saved"
        path = Path(state["persistence"]["path"])
        saved = json.loads(path.read_text())
        assert saved["last_fault"]["q_rad"] == .48
        assert saved["history"][-1]["positions"]["left_shoulder_roll_joint"] == .48
        assert len(list(tmp_path.glob("*.json"))) == 1
        assert path.stat().st_mode & 0o777 == 0o600
    finally:
        release.set()
        diagnostics.close()


def test_disk_failure_is_visible_and_never_reported_as_saved(tmp_path):
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("keep")
    diagnostics = diagnostics_class()(directory=blocked)
    try:
        fault(diagnostics, sample(diagnostics))
        state = wait_saved(diagnostics)
        assert state["persistence"]["status"] == "error"
        assert state["persistence"]["path"] is None
        assert state["persistence"]["error"]
        assert blocked.read_text() == "keep"
    finally:
        diagnostics.close()


def test_board_fault_freezes_actual_trigger_and_never_changes_q_tau_or_restores_lease():
    clock = Clock()
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    config = teleop_config()
    config["running_guards"]["max_tracking_error_rad"] = .15
    board = cls(clock=clock, start_monitor=False, config=config,
                preflight=lambda: {"lowcmd_publishers": 0, "lowcmd_subscriptions": 1,
                                   "preflight_monotonic": clock()})
    lease = armed(board)
    writer = board._writer
    writer.targets[16] = .64
    held = writer.get_targets()
    shoulder = {"q": .64, "dq": 0., "kp": 40., "kd": 1., "tau": 0., "mode": 1}
    writer.get_shoulder_command = lambda: dict(shoulder)
    board.q[16] = .48
    clock.advance(.01)
    board.monitor_once()
    state = board.snapshot()
    assert "last_fault" in state
    recorded = state["last_fault"]
    assert recorded["joint"] == "left_shoulder_roll_joint"
    assert recorded["q_rad"] == .48 and recorded["commanded_q_rad"] == .64
    assert recorded["error_rad"] == pytest.approx(.16)
    assert recorded["threshold_rad"] == .15
    assert recorded["sample_monotonic"] == pytest.approx(100.01)
    assert writer.get_targets() == held and writer.writes == []
    assert shoulder["tau"] == 0.
    board.q[16] = .60
    clock.advance(.01)
    board.monitor_once()
    board.command({"action": "stop"})
    board.disarm({"epoch": board.snapshot()["epoch"]})
    board._mode_thread.join(1.)
    after = board.snapshot()
    assert after["last_fault"] == recorded
    assert after["control_released"] and after["lease"] is None
    with pytest.raises(ValueError):
        board.command(dict(action="heartbeat", client_id="page", lease=lease["lease"],
                           epoch=lease["epoch"], seq=1))


def test_nonfinite_fault_evidence_is_json_serializable_and_marked_missing():
    diagnostics = diagnostics_class()()
    event = fault(diagnostics, sample(diagnostics, q=float("nan")))
    assert event["q_rad"] is None and event["error_rad"] is None
    json.dumps(event, allow_nan=False)


def test_repeated_guard_faults_create_one_file_and_no_extra_command_updates(tmp_path):
    clock = Clock()
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    board = cls(clock=clock, start_monitor=False, diagnostics_dir=tmp_path,
                preflight=lambda: {"lowcmd_publishers": 0, "lowcmd_subscriptions": 1,
                                   "preflight_monotonic": clock()})
    try:
        armed(board)
        writer = board._writer
        held = writer.get_targets()
        board.q[16] = .61
        for _ in range(1000):
            clock.advance(.01)
            board.monitor_once()
        state = wait_saved(board._diagnostics)
        assert state["persistence"]["status"] == "saved"
        assert len(list(tmp_path.glob("*.json"))) == 1
        assert writer.get_targets() == held and not writer.writes
        assert board.snapshot()["lease"] is None
    finally:
        board._diagnostics.close()


def test_missing_shoulder_reader_is_reported_unavailable_not_zero():
    clock = Clock()
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    board = cls(clock=clock, start_monitor=False,
                preflight=lambda: {"lowcmd_publishers": 0, "lowcmd_subscriptions": 1,
                                   "preflight_monotonic": clock()})
    armed(board)
    board.q[16] = .61
    clock.advance(.01)
    board.monitor_once()
    recorded = board.snapshot()["last_fault"]
    assert recorded["shoulder_command"] is None
    assert recorded["availability"]["shoulder_command"] == "unavailable"
    assert recorded["tau_est_nm"] is None


@pytest.mark.parametrize("fault_kind", ["loop_timeout", "command_writer"])
def test_timing_fault_preserves_monitor_interval_and_transport_health(tmp_path, fault_kind):
    clock = Clock()
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    board = cls(clock=clock, start_monitor=False, diagnostics_dir=tmp_path,
                preflight=lambda: {"lowcmd_publishers": 0, "lowcmd_subscriptions": 1,
                                   "preflight_monotonic": clock()})
    try:
        assert board.snapshot()["command_writer_health"] is None
        armed(board)
        writer = board._writer
        health = {"last_success_age_s": .16, "in_flight": True, "completed_count": 12}
        writer.get_publish_health = lambda: dict(health)
        interval = .2 if fault_kind == "loop_timeout" else .01
        if fault_kind == "command_writer": writer.error = "LowCmd 发送完成进度超时"
        before = writer.get_targets()
        clock.advance(interval)
        board.monitor_once()
        saved = wait_saved(board._diagnostics)
        event = json.loads(Path(saved["persistence"]["path"]).read_text())
        assert saved["kind"] == fault_kind
        assert event["context"]["monitor_interval_s"] == pytest.approx(interval)
        assert event["context"]["monitor_timeout_s"] == .15
        assert event["context"]["command_writer_health"] == health
        assert board.snapshot()["command_writer_health"] == health
        assert board.snapshot()["backend_state"] == "RECOVERY_REQUIRED"
        assert board.snapshot()["control_released"] is False
        assert writer.get_targets() == before and writer.writes == []
    finally:
        board._diagnostics.close()
