"""Passive capture gating is tested with process/client doubles, never SSH/DDS."""
import importlib.util
import io
from pathlib import Path

import pytest


TOOL = Path(__file__).resolve().parents[1] / "tools/capture_shoulder_trace.py"


def load_tool():
    assert TOOL.exists(), "the passive capture entry point is not implemented"
    spec = importlib.util.spec_from_file_location("capture_shoulder_trace", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clock:
    now = 0.
    def __call__(self): return self.now
    def sleep(self, seconds): self.now += seconds


def state(mode, *, holding=None, fresh=True, age=.001, operation=None):
    return dict(mode="hardware", hardware_enabled=True, backend_state=mode,
                holding=holding, feedback_fresh=fresh, lowstate_age=age,
                operation=operation, control_released=(mode == "DISARMED"))


class Client:
    def __init__(self, states): self.states = iter(states); self.calls = []; self.current = None
    def request(self, path, payload=None):
        self.calls.append((path, payload))
        self.current = next(self.states, self.current)
        if isinstance(self.current, Exception): raise self.current
        return self.current


class Process:
    def __init__(self): self.stdin = io.StringIO()
    def poll(self): return None


def run(states, duration=1.):
    tool = load_tool(); client = Client(states); process = Process(); clock = Clock()
    result = tool.monitor_capture(client, process, duration=duration,
                                  clock=clock, pause=clock.sleep)
    return client, process, result


def test_only_arms_command_subscription_after_verified_manual_arm():
    client, process, result = run([
        state("DISARMED"), state("ENABLING", operation="arm"),
        state("ARMED", holding=True), state("ARMED", holding=True),
        state("RECOVERY_REQUIRED", holding=True), state("ARMED", holding=True)])
    assert process.stdin.getvalue() == "enable_commands\n"
    assert len(client.calls) == 5
    assert all(call == ("/state/live", None) for call in client.calls)
    assert result["exit_reason"] == "control_session_ended"
    assert result["command_subscription_enabled"] is True


@pytest.mark.parametrize("first", [
    state("RECOVERY_REQUIRED", holding=True),
    state("ARMED", holding=False), state("ARMED", holding=True, fresh=False),
    state("ARMED", holding=True, age=.2), RuntimeError("state disconnected"),
])
def test_bad_state_never_enables_or_retries(first):
    client, process, result = run([first, state("ARMED", holding=True)])
    assert process.stdin.getvalue() == ""
    assert len(client.calls) == 1
    assert result["command_subscription_enabled"] is False
    if isinstance(first, Exception):
        assert result["exit_reason"] == "capture_connection_error"
        assert result["error"] == "state disconnected"


def test_release_after_enable_ends_capture_without_auto_rearm():
    client, process, result = run([
        state("ARMED", holding=True), state("DISARMED"), state("ARMED", holding=True)])
    assert process.stdin.getvalue() == "enable_commands\n"
    assert len(client.calls) == 2
    assert result["exit_reason"] == "control_session_ended"


def test_failed_manual_arm_does_not_wait_for_a_second_arm_attempt():
    client, process, result = run([
        state("ENABLING", operation="arm"), state("DISARMED"), state("ARMED", holding=True)])
    assert process.stdin.getvalue() == ""
    assert len(client.calls) == 2
    assert result["exit_reason"] == "arm_attempt_ended"


def test_waiting_for_manual_arm_times_out_without_any_robot_command():
    client, process, result = run([state("DISARMED")], duration=.25)
    assert process.stdin.getvalue() == ""
    assert result["exit_reason"] == "duration"
    assert all(call == ("/state/live", None) for call in client.calls)


def test_state_callback_observes_ten_hz_health_and_the_recovery_trigger():
    tool = load_tool(); clock = Clock(); process = Process(); observed = []
    rows = []
    for i, mode in enumerate(("DISARMED", "ARMED", "RECOVERY_REQUIRED", "ARMED")):
        row = state(mode, holding=mode != "DISARMED")
        row.update(sample_monotonic=100.+i*.1,
                   command_writer_health={"publish_count": i*50, "last_success_age_s": .002},
                   command_writer_implementation="ContinuousCommandWriter",
                   last_fault={"kind": "monitor_timeout"} if i == 2 else None,
                   token="must-not-be-observed", lease="must-not-be-observed")
        rows.append(row)
    client = Client(rows)
    result = tool.monitor_capture(client, process, duration=1., clock=clock,
                                  pause=clock.sleep, on_state=observed.append)
    assert [s["received_monotonic"] for s in observed] == pytest.approx([0., .1, .2])
    assert [s["sample_monotonic"] for s in observed] == pytest.approx([100., 100.1, 100.2])
    assert [s["command_writer_health"]["publish_count"] for s in observed] == [0, 50, 100]
    assert observed[-1]["backend_state"] == "RECOVERY_REQUIRED"
    assert observed[-1]["last_fault"] == {"kind": "monitor_timeout"}
    assert observed[-1]["command_writer_implementation"] == "ContinuousCommandWriter"
    assert all("token" not in s and "lease" not in s for s in observed)
    assert result["exit_reason"] == "control_session_ended"
    assert len(client.calls) == 3 and all(call == ("/state/live", None) for call in client.calls)
    assert process.stdin.getvalue() == "enable_commands\n"


def test_no_state_callback_preserves_legacy_result_and_release_semantics():
    tool = load_tool(); client = Client([state("ARMED", holding=True), state("DISARMED")])
    process = Process(); clock = Clock()
    result = tool.monitor_capture(client, process, duration=1., clock=clock, pause=clock.sleep)
    assert result == dict(exit_reason="control_session_ended", error=None, duration_s=.1,
                         command_subscription_enabled=True,
                         last_observed_control_state=dict(backend_state="DISARMED", holding=None,
                             control_released=True, feedback_fresh=True, lowstate_age=.001),
                         robot_control_requests_sent=0, control_release_inferred_from_capture_exit=False)
    assert client.calls == [("/state/live", None), ("/state/live", None)]
    assert process.stdin.getvalue() == "enable_commands\n"


@pytest.mark.parametrize("duration", [0., -1., 301., float("nan"), True])
def test_duration_bounds_reject_before_process_observation(duration):
    tool = load_tool(); client = Client([state("DISARMED")]); process = Process()
    with pytest.raises(ValueError): tool.monitor_capture(client, process, duration=duration)
    assert client.calls == [] and process.stdin.getvalue() == ""


def test_remote_command_uses_existing_master_and_deferred_subscriber_only():
    tool = load_tool()
    command = tool.ssh_command(Path("/tmp/board.sock"), "unitree@192.168.123.164", 90.,
                               "/home/unitree/g1_move", "capture-test")
    assert "ProxyCommand=false" in command
    assert "BatchMode=yes" in command
    remote = command[-1]
    assert "--defer-command" in remote and "--stream-jsonl" in remote
    assert "record_shoulder_trace.py" in remote and "--all-joints" in remote
    assert "--duration 90.0" in remote


def test_closing_recorder_only_closes_its_stdin_and_waits():
    tool = load_tool()
    class Recorder:
        stdin = io.StringIO()
        def wait(self, timeout): return 0
        def terminate(self): pytest.fail("responsive recorder should exit through EOF")
    recorder = Recorder()
    result = tool.finish_recorder(recorder)
    assert result["exit_code"] == 0 and result["remote_recording_may_continue"] is False
    assert recorder.stdin.closed


def test_unresponsive_recorder_only_terminates_its_ssh_client_and_reports_uncertainty():
    tool = load_tool()
    class Recorder:
        stdin = io.StringIO()
        waits = 0
        terminated = False
        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1: raise tool.subprocess.TimeoutExpired("ssh-recorder", timeout)
            return -15
        def terminate(self): self.terminated = True
    recorder = Recorder()
    result = tool.finish_recorder(recorder)
    assert recorder.terminated and recorder.stdin.closed
    assert result["remote_recording_may_continue"] is True
