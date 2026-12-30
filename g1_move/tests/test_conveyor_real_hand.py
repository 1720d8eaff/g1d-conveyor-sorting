"""Necessary hand bridge checks using in-memory frames, never ROS or SSH."""
import copy
import importlib.util
from pathlib import Path

import pytest

from g1_move.conveyor_real_hand import (
    FINGER_NAMES, RealHandStream, hand_feedback_fault_diagnostics,
)

SOURCE = Path(__file__).resolve().parents[1] / "tools/conveyor_hand_stream_bridge.py"
spec = importlib.util.spec_from_file_location("hand_stream_bridge_under_test", SOURCE)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def protocol():
    now, widths, commands, events = [10.], [], [], []
    instance = bridge.HandBridgeProtocol("test", widths.append, commands.append, events.append, clock=lambda: now[0])
    return instance, now, widths, commands, events


def test_feedback_remains_available_during_preopen_and_close_ack_is_not_contact():
    p, now, widths, commands, events = protocol()
    p.receive(dict(session="test", seq=1, op="preopen", width_m=.05))
    assert widths == [.05] and commands == []
    p.feedback("angle", [100] * 6, range(1, 7), FINGER_NAMES)
    p.snapshot({})
    assert events[-1]["angle"]["values"] == [100] * 6
    p.state("WIDTH_READY")
    assert commands == ["PREOPEN"]
    p.state("PREOPEN_COMMAND_SENT")
    p.receive(dict(session="test", seq=2, op="close"))
    p.state("CLOSE_COMMAND_SENT")
    assert commands == ["PREOPEN", "CLOSE"]
    assert events[-1]["status"] == "controller_ack"
    assert events[-1]["evidence"] == "command_sent_not_motion_complete"
    assert all(event["physical_grasp_verified"] is False for event in events)


def test_session_and_sequence_replays_never_republish_commands():
    p, _, widths, commands, events = protocol()
    p.receive(dict(session="other", seq=1, op="preopen", width_m=.05))
    p.receive(dict(session="test", seq=1, op="preopen", width_m=.05))
    p.receive(dict(session="test", seq=1, op="preopen", width_m=.05))
    assert widths == [.05] and commands == []
    assert events[-1]["error"] == "nonincreasing_command_sequence"


def test_stop_cancels_pending_preopen_and_releases_exactly_once():
    p, _, widths, commands, events = protocol()
    p.receive(dict(session="test", seq=1, op="preopen", width_m=.05))
    p.receive(dict(session="test", seq=2, op="stop"))
    p.state("WIDTH_READY")  # Late width ack must never re-open a cancelled command.
    p.receive(dict(session="test", seq=3, op="close"))
    p.receive(dict(session="test", seq=4, op="stop"))
    assert commands == ["RELEASE"]
    assert any(event.get("status") == "cancelled" for event in events)


def test_missing_controller_and_timeout_do_not_retry():
    p, now, widths, commands, events = protocol()
    p.receive(dict(session="test", seq=1, op="preopen", width_m=.05), connected=False)
    assert widths == []
    p.receive(dict(session="test", seq=2, op="preopen", width_m=.05))
    now[0] += 3.
    p.tick()
    p.tick()
    p.state("WIDTH_READY")
    assert widths == [.05] and commands == []
    assert sum(event.get("status") == "timeout" for event in events) == 1


def client():
    now = [100.]
    c = RealHandStream(session="test", clock=lambda: now[0])
    c._consume(dict(type="ready", session="test", board_monotonic_s=1000.), 100.)
    return c, now


def test_client_commands_and_reads_are_nonblocking_and_stop_drops_unsent_commands():
    c, _ = client()
    # No process exists. These functions must only touch the bounded in-memory queue.
    assert c.preopen(.05) == 1
    assert c.close() == 2
    assert c.read_latest()["ready"] is False
    assert c.stop() == 3
    assert c.stop() == 3
    assert c._queue.qsize() == 1
    assert c._queue.get_nowait() == dict(session="test", seq=3, op="stop")
    with pytest.raises(RuntimeError, match="stopped"):
        c.close()
    c.close_transport()


def feedback():
    row = dict(values=[100] * 6, finger_ids=list(range(1, 7)), finger_names=FINGER_NAMES,
               received_board_monotonic_s=999.99)
    return dict(type="feedback", session="test", frame_seq=1, board_monotonic_s=1000.01,
                angle=dict(row, native_unit="0.1_degree"),
                force=dict(row, native_unit="raw_register_physical_unit_unverified"),
                publishers={kind: [dict(node_name="rh56h1_udp_driver", node_namespace="/")]
                            for kind in ("angle", "force")})


def test_feedback_age_uses_roundtrip_clock_bound_and_expires_without_new_frames():
    c, now = client()
    c._consume(feedback(), 100.)
    assert c.read_latest()["ready"] is False  # Unsynchronised clocks are not subtracted.
    c._pings["probe"] = 99.98
    c._consume(dict(type="pong", session="test", token="probe", board_monotonic_s=1000.), 100.02)
    now[0] = 100.02
    fresh = c.read_latest()
    assert fresh["ready"] and fresh["clock_sync_uncertainty_s"] == pytest.approx(.02)
    assert fresh["angle"]["age_s"] == pytest.approx(.05)
    assert fresh["force"]["native_unit"] == "raw_register_physical_unit_unverified"
    now[0] = 100.6
    assert not c.read_latest()["ready"]
    assert "angle:stale" in c.read_latest()["feedback_errors"]


def test_identity_and_frame_order_mismatch_cannot_become_fresh_feedback():
    c, _ = client()
    packet = feedback()
    packet["session"] = "old-session"
    with pytest.raises(ValueError, match="session"):
        c._consume(packet, 100.)
    packet = feedback()
    c._consume(packet, 100.)
    with pytest.raises(ValueError, match="nonincreasing"):
        c._consume(packet, 100.)
    packet["frame_seq"] = 2
    packet["angle"]["finger_ids"] = [2, 1, 3, 4, 5, 6]
    c._consume(packet, 100.)
    assert "angle:invalid" in c.read_latest()["feedback_errors"]


def test_transport_failure_does_not_retry_close_or_claim_feedback_ready():
    c, _ = client()
    c.close()
    c._fail("hand_bridge_eof")
    with pytest.raises(RuntimeError, match="eof"):
        c.close()
    assert c._queue.qsize() == 1  # No new CLOSE was inserted.
    assert not c.read_latest()["ready"]
    assert not c.read_latest()["physical_grasp_verified"]


def test_fault_diagnostics_identify_stale_angle_without_changing_stop_behavior():
    c, now = client()
    packet = feedback()
    packet["angle"]["received_board_monotonic_s"] = 999.4
    c._consume(packet, 100.)
    c._pings["probe"] = 99.98
    c._consume(dict(type="pong", session="test", token="probe",
                    board_monotonic_s=1000.), 100.02)
    now[0] = 100.02
    state = c.read_latest()
    original = copy.deepcopy(state)

    diagnostic = hand_feedback_fault_diagnostics(state)

    assert state == original
    assert state["ready"] is False
    assert diagnostic["reason"] == "angle:stale"
    assert diagnostic["feedback_errors"] == ["angle:stale"]
    assert diagnostic["transport_ready"] is True
    assert diagnostic["angle_age_s"] == pytest.approx(state["angle"]["age_s"])
    assert diagnostic["force_age_s"] == pytest.approx(state["force"]["age_s"])
    assert diagnostic["angle_age_s"] > c.max_age_s > diagnostic["force_age_s"]
    assert diagnostic["clock_sync_uncertainty_s"] == pytest.approx(.02)
    assert diagnostic["frame_seq"] == 1
    assert c.stop() == 1
    assert c.stop() == 1
    assert c._queue.qsize() == 1


def test_fault_diagnostics_keep_transport_and_bridge_error_separate_from_fresh_feedback():
    c, now = client()
    c._consume(feedback(), 100.)
    c._pings["probe"] = 99.98
    c._consume(dict(type="pong", session="test", token="probe",
                    board_monotonic_s=1000.), 100.02)
    now[0] = 100.02
    assert c.read_latest()["ready"] is True
    c._fail("hand_bridge_eof")
    state = c.read_latest()

    diagnostic = hand_feedback_fault_diagnostics(state)

    assert state["ready"] is False
    assert state["feedback_errors"] == []
    assert diagnostic["reason"] == "hand_stream_transport_unavailable;hand_stream_error:hand_bridge_eof"
    assert diagnostic["transport_ready"] is False
    assert diagnostic["bridge_error"] == "hand_bridge_eof"
    assert diagnostic["angle_age_s"] == pytest.approx(state["angle"]["age_s"])
    assert diagnostic["clock_sync_uncertainty_s"] == pytest.approx(.02)
    with pytest.raises(RuntimeError, match="hand_bridge_eof"):
        c.stop()
    assert c._queue.empty()


def test_fault_diagnostics_preserve_unexpected_publisher_identity_and_feedback_ages():
    c, now = client()
    packet = feedback()
    packet["publishers"]["force"] = [dict(node_name="unexpected_driver", node_namespace="/")]
    packet["controller"] = dict(status="connected")
    c._consume(packet, 100.)
    c._pings["probe"] = 99.98
    c._consume(dict(type="pong", session="test", token="probe",
                    board_monotonic_s=1000.), 100.02)
    now[0] = 100.02
    state = c.read_latest()
    original = copy.deepcopy(state)

    diagnostic = hand_feedback_fault_diagnostics(state)

    assert state == original
    assert state["ready"] is False
    assert diagnostic["reason"] == "force:unexpected_publisher"
    assert diagnostic["feedback_errors"] == ["force:unexpected_publisher"]
    assert diagnostic["publishers"] == packet["publishers"]
    assert diagnostic["controller"] == packet["controller"]
    assert diagnostic["force_received_board_monotonic_s"] == 999.99
    assert diagnostic["force_age_s"] == pytest.approx(state["force"]["age_s"])
    assert diagnostic["clock_sync_uncertainty_s"] == pytest.approx(.02)
    assert c.stop() == 1
    assert c._queue.qsize() == 1
