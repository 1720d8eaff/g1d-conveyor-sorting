import importlib.util
import errno
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest


TOOL = Path(__file__).resolve().parents[1] / "tools/read_conveyor_hand_state.py"


def load_tool():
    assert TOOL.exists(), "The read-only hand feedback tool has not been implemented"
    spec = importlib.util.spec_from_file_location("hand_reader", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def payload():
    row = {
        "values": [1500] * 6,
        "finger_ids": [1, 2, 3, 4, 5, 6],
        "finger_names": ["Pinky", "Ring Finger", "Middle Finger", "Index Finger", "Thumb Flexion", "Thumb Abduction"],
        "samples": 8,
        "age_s": 0.02,
        "publishers": [{"node_name": "rh56h1_udp_driver", "node_namespace": "/"}],
    }
    return {"observed_at_unix_s": 1000.0, "angle": dict(row), "force": {**row, "values": [0] * 6}}


def child_factory(body, calls):
    def popen(args, **options):
        calls.append((args, options))
        # Preserve the production timeout wrapper, but never start SSH.
        prefix = args[:args.index("ssh")] if "timeout" in Path(args[0]).name else []
        process = subprocess.Popen(prefix + [sys.executable, "-c", body], **options)
        calls[-1] += (process,)
        return process
    return popen


def invoke(data, **kwargs):
    module = load_tool()
    calls = []

    body = "import sys; sys.stdin.buffer.read(); print('ROS informational line'); print(" + repr(json.dumps(data)) + ",flush=True)"
    result = module.read_hand_state(popen=child_factory(body, calls), clock=lambda: 1000.1, **kwargs)
    return result, calls


def test_reads_real_feedback_with_explicit_identity_and_no_motion_source():
    result, calls = invoke(payload())
    assert result["ready"] is True
    assert result["angle"]["age_s"] == pytest.approx(0.12)
    assert result["force"]["values"] == [0] * 6
    assert result["physical_grasp_verified"] is False
    assert result["source"]["configured_hand_id"] == 1
    assert result["source"]["hand_unique_serial_verified"] is False
    args, options, process = calls[0]
    assert "BatchMode=yes" in args
    assert "ControlMaster=no" in args
    assert "6.0s" in args
    assert options["start_new_session"] is True
    assert "create_publisher" not in load_tool().REMOTE_SCRIPT
    assert "serial.Serial" not in load_tool().REMOTE_SCRIPT
    assert "create_subscription" in load_tool().REMOTE_SCRIPT
    process.wait(timeout=1)


@pytest.mark.parametrize("mutation,reason", [
    (lambda d: d["angle"].update(age_s=0.8), "stale"),
    (lambda d: d["force"].update(samples=0), "insufficient_samples"),
    (lambda d: d["angle"].update(values=[1500] * 5), "invalid_feedback"),
    (lambda d: d["force"].update(finger_ids=[2, 1, 3, 4, 5, 6]), "invalid_feedback"),
    (lambda d: d["angle"].update(publishers=[]), "unexpected_publisher"),
    (lambda d: d["angle"].update(publishers=d["angle"]["publishers"] * 2), "unexpected_publisher"),
    (lambda d: d.update(observed_at_unix_s=1010), "clock_skew"),
])
def test_rejects_missing_stale_or_untrusted_feedback(mutation, reason):
    data = payload()
    mutation(data)
    result, _ = invoke(data)
    assert result["ready"] is False
    assert reason in result["error"]


def test_timeout_returns_failure_without_retry():
    module = load_tool()
    calls = []

    result = module.read_hand_state(popen=child_factory("import time; time.sleep(10)", calls),
                                   timeout=1.01, sample_seconds=.01)
    assert result["ready"] is False
    assert result["error"] == "ssh_timeout"
    assert len(calls) == 1
    calls[0][2].wait(timeout=1)


def test_ssh_error_does_not_echo_stderr_secrets():
    module = load_tool()
    result = module.read_hand_state(popen=child_factory(
        "import sys; sys.stdin.buffer.read(); print('password=secret',file=sys.stderr); sys.exit(1)", []))
    assert result["error"] == "ssh_failed:1"
    assert "secret" not in json.dumps(result)


def test_host_is_not_allowed_to_become_ssh_option():
    module = load_tool()
    with pytest.raises(ValueError):
        module.read_hand_state(host="-oProxyCommand=evil")


@pytest.mark.parametrize("text", ["not JSON", '{"observed_at_unix_s": NaN}', '{"observed_at_unix_s": 1000,"angle":{"age_s":Infinity}}'])
def test_malformed_remote_output_still_serializes_as_failure_json(text):
    module = load_tool()
    result = module.read_hand_state(popen=child_factory(
        "import sys; sys.stdin.buffer.read(); print(" + repr(text) + ",flush=True)", []))
    assert result["ready"] is False
    assert result["error"] == "invalid_remote_feedback"
    json.dumps(result, allow_nan=False)


def test_flushed_feedback_returns_before_slow_cleanup_and_child_is_reaped():
    module = load_tool()
    calls = []
    body = ("import json,sys,time; sys.stdin.buffer.read(); data=" + repr(payload()) +
            "; data['observed_at_unix_s']=time.time(); print(json.dumps(data),flush=True); time.sleep(.7)")
    start = time.monotonic()
    result = module.read_hand_state(popen=child_factory(body, calls))
    assert result["ready"] is True
    assert result["force"]["age_s"] < .5
    assert time.monotonic() - start < .5
    assert calls[0][2].poll() is None
    calls[0][2].wait(timeout=1.5)


def test_actual_delay_before_complete_json_still_rejects_stale_feedback():
    module = load_tool()
    calls = []
    # Send the first half promptly: freshness must use the COMPLETE line arrival.
    body = ("import json,sys,time; sys.stdin.buffer.read(); data=" + repr(payload()) +
            "; data['observed_at_unix_s']=time.time(); line=json.dumps(data); "
            "sys.stdout.write(line[:len(line)//2]); sys.stdout.flush(); time.sleep(.6); "
            "print(line[len(line)//2:],flush=True)")
    result = module.read_hand_state(popen=child_factory(body, calls))
    assert result["ready"] is False
    assert result["board_to_laptop_elapsed_s"] >= .5
    assert "force:stale" in result["error"]


def test_json_followed_by_stuck_cleanup_has_bounded_child_lifetime():
    module = load_tool()
    calls = []
    body = ("import json,sys,time; sys.stdin.buffer.read(); data=" + repr(payload()) +
            "; data['observed_at_unix_s']=time.time(); print(json.dumps(data),flush=True); time.sleep(30)")
    result = module.read_hand_state(popen=child_factory(body, calls), timeout=1.01, sample_seconds=.01)
    assert result["ready"] is True
    assert calls[0][2].poll() is None
    calls[0][2].wait(timeout=2)
    assert calls[0][2].returncode != 0


def test_validation_time_is_included_in_freshness_not_only_json_arrival():
    module = load_tool()
    calls = []
    body = "import sys; sys.stdin.buffer.read(); print(" + repr(json.dumps(payload())) + ",flush=True)"
    times = iter([1000.01, 1000.6])
    result = module.read_hand_state(popen=child_factory(body, calls), clock=lambda: next(times))
    assert result["board_to_laptop_elapsed_s"] == pytest.approx(.01)
    assert result["observation_to_decision_elapsed_s"] == pytest.approx(.6)
    assert result["ready"] is False
    assert "force:stale" in result["error"]


def test_cli_exit_does_not_wait_for_remote_cleanup(tmp_path):
    pid_file = tmp_path / "bounded_child.pid"
    body = ("import json,sys,time; sys.stdin.buffer.read(); data=" + repr(payload()) +
            "; data['observed_at_unix_s']=time.time(); print(json.dumps(data),flush=True); time.sleep(30)")
    cli = """
import importlib.util, pathlib, subprocess
spec=importlib.util.spec_from_file_location('hand_reader', TOOL)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
original=subprocess.Popen
def fake(args, **kwargs):
    process=original(args[:args.index('ssh')]+[PYTHON,'-c',BODY], **kwargs)
    pathlib.Path(PID_FILE).write_text(str(process.pid))
    return process
module.subprocess.Popen=fake
raise SystemExit(module.main(['--timeout','1.01','--sample-seconds','.01']))
"""
    prelude = "TOOL=" + repr(str(TOOL)) + "\nPYTHON=" + repr(sys.executable) + "\nBODY=" + repr(body) + "\nPID_FILE=" + repr(str(pid_file)) + "\n"
    start = time.monotonic()
    result = subprocess.run([sys.executable, "-c", prelude + cli], capture_output=True, text=True, timeout=2)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["ready"] is True
    assert time.monotonic() - start < .5
    # Even after the CLI and its daemon reaper leave, timeout owns the deadline.
    deadline = time.monotonic() + 2
    child_status = Path('/proc') / pid_file.read_text() / 'status'
    while time.monotonic() < deadline:
        try:
            status = child_status.read_text()
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                break  # The child may disappear during open/read of /proc.
            raise
        if 'State:\tZ' in status:
            break
        time.sleep(.02)
    else:
        pytest.fail('bounded child remained running after the CLI exited')
