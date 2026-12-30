"""Jog-to-precision handoff using an isolated board; no publisher starts."""
import pytest
from test_teleop_board import board, intent
from test_precision_commissioning import pilot_setup, request, LEFT
from test_precision_board_integration import push


def test_precision_hold_preserves_commands_and_requires_new_window(board, tmp_path):
    b, clock, writer, pub, policy = pilot_setup(board, tmp_path)
    lease = b.command(dict(action="enable", client_id="page", epoch=b._control.epoch))
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError):
        b.command(dict(action="precision_hold", client_id="other",
                       lease=lease["lease"], epoch=lease["epoch"], seq=1))
    assert writer.get_joint_command_snapshot() == before
    intent(b, lease, 1, axis=LEFT, direction=1, speed_scale=.5)
    push(b, clock)
    b.monitor_once()
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError, match="松开"):
        intent(b, lease, 2, action="precision_hold")
    assert writer.get_joint_command_snapshot() == before
    intent(b, lease, 2, action="halt")
    b.monitor_once()
    before = writer.get_joint_command_snapshot()
    result = intent(b, lease, 3, action="precision_hold")
    assert result["backend_state"] == "ARMED" and result["holding"]
    assert result["control_released"] is False
    assert result["owner"] is None and result["lease"] is None
    assert result["status"] == "locked" and result["epoch"] > lease["epoch"]
    assert writer.get_joint_command_snapshot() == before
    assert not b.precision_status()["entry"]["qualified"]
    assert not b._precision.active and not b._precision.requires_recovery
    assert not policy.describe()["consumed"]
    with pytest.raises(ValueError):
        intent(b, lease, 4, axis=LEFT, direction=1)
    assert b._state == "ARMED"
    with pytest.raises(ValueError, match="three-second"):
        b.precision_begin(request(b, policy))
    for _ in range(149):
        push(b, clock)
        b.monitor_once()
    assert not b.precision_status()["entry"]["qualified"]
    for _ in range(16):
        push(b, clock)
        b.monitor_once()
    assert b.precision_status()["entry"]["qualified"]
    assert writer.get_joint_command_snapshot() == before
    b.precision_begin(request(b, policy))
    assert b._precision.active
    assert writer.get_joint_command_snapshot() == before
    assert not pub.frames
