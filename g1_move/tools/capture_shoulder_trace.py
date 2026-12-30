#!/usr/bin/env python3
"""Record a user's manual shoulder session; never ARM, DISARM or send motor commands.

Reuses the archived passive recorder deployed separately on the board. Only
GET state endpoints are used. Command subscription is deferred until manual ARM finishes.
Closing this tool ends recording only; it neither stops nor releases control.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
STATE_LOG_FIELDS = (
    "snapshot_detail", "sample_monotonic", "backend_state", "status", "reason", "holding", "control_released",
    "feedback_fresh", "lowstate_age", "operation", "command_writer_health",
    "command_writer_implementation", "last_fault",
    "precision_profile", "precision_experiment", "precision_runtime",
)


def valid_duration(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 300:
        raise ValueError("采集时长需大于0且不超过300秒")
    return float(value)


def monitor_capture(client, process, *, duration=90., clock=time.monotonic, pause=time.sleep,
                    on_state=None):
    """Observe a single manual session, with no retries across recovery/release."""
    duration = valid_duration(duration)
    started = clock()
    enabled = arm_observed = False
    last_state = None
    reason, error = "duration", None
    try:
        while clock()-started < duration:
            if process.poll() is not None:
                reason = "recorder_exited"
                break
            state = client.request("/state/live")  # Lightweight GET; full detail is fetched once after termination.
            if not isinstance(state, dict) or state.get("mode") != "hardware" or state.get("hardware_enabled") is not True:
                reason = "invalid_board_state"
                break
            last_state = {name: state.get(name) for name in
                          ("backend_state", "holding", "control_released", "feedback_fresh", "lowstate_age")}
            if on_state is not None:
                # Whitelist observation fields; never pass a token or lease.
                # Emit before exit checks so stale/recovery/release triggers survive.
                observed = {name: state.get(name) for name in STATE_LOG_FIELDS}
                on_state(dict(observed, received_monotonic=clock()))
            mode = state.get("backend_state")
            age = state.get("lowstate_age")
            fresh = (state.get("feedback_fresh") is True and type(age) in (int, float)
                     and math.isfinite(age) and 0 <= age <= .1)
            if not fresh:
                reason = "feedback_unavailable"
                break
            if enabled and (mode != "ARMED" or state.get("holding") is not True
                            or state.get("operation") is not None):
                reason = "control_session_ended"
                break
            if mode == "ARMED":
                arm_observed = True
                if state.get("holding") is not True:
                    reason = "holding_unconfirmed"
                    break
                # The async mode worker clears operation only after ARM setup.
                if not enabled and state.get("operation") is None:
                    process.stdin.write("enable_commands\n")
                    process.stdin.flush()
                    enabled = True
            elif mode == "ENABLING" or state.get("operation") == "arm":
                arm_observed = True
            elif mode == "DISARMED" and not arm_observed:
                pass  # Wait for the user's first explicit ARM, within duration.
            else:
                reason = "arm_attempt_ended" if arm_observed else "control_unavailable"
                break
            pause(min(.1, max(0., duration-(clock()-started))))
    except KeyboardInterrupt:
        reason = "interrupted"
    except (OSError, ValueError, RuntimeError) as exc:
        reason, error = "capture_connection_error", str(exc)
    return dict(exit_reason=reason, error=error, duration_s=clock()-started,
                command_subscription_enabled=enabled, last_observed_control_state=last_state,
                robot_control_requests_sent=0,
                control_release_inferred_from_capture_exit=False)


def capture_terminal_detail(client, observed, on_state):
    experiment = observed.get("precision_experiment") or {}
    run_id = experiment.get("run_id")
    if not run_id or experiment.get("active") is not False:
        return {"status": "skipped", "reason": "no confirmed terminal experiment"}
    try:
        state = client.request("/state")
        current = state.get("precision_experiment") or {}
        if current.get("run_id") != run_id or current.get("active") is not False:
            return {"status": "skipped", "reason": "experiment changed"}
        on_state(dict({k: state.get(k) for k in STATE_LOG_FIELDS},
                      received_monotonic=time.monotonic()))
        return {"status": "saved", "run_id": run_id}
    except (OSError, ValueError, RuntimeError) as exc:
        return {"status": "failed", "detail_fetch_error": str(exc)}

def ssh_command(socket, board, duration, board_project, capture_id):
    duration = valid_duration(duration)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+", board):
        raise ValueError("板端地址需为明确的 user@host")
    if not board_project.startswith("/") or not re.fullmatch(r"[A-Za-z0-9_-]+", capture_id):
        raise ValueError("板端目录和采集编号无效")
    project = Path(board_project)
    raw = project / "run" / (capture_id + ".raw.jsonl")
    recorder = project / "tools" / "record_shoulder_trace.py"
    command = "unset PYTHONNOUSERSITE; source /home/unitree/g1_trajectory_bridge_env.sh && exec "
    command += shlex.join(["/usr/bin/python3", str(recorder), "--interface", "eth0",
                           "--duration", str(duration), "--output", str(raw),
                           "--defer-command", "--stream-jsonl", "--all-joints", "--max-hz", "100"])
    remote = "bash -lc " + shlex.quote(command)
    # No master fallback: if the verified control socket disappears, refuse a
    # new direct connection instead of prompting/reconnecting behind the user.
    return ["ssh", "-S", str(socket), "-o", "ControlMaster=no", "-o", "BatchMode=yes",
            "-o", "ProxyCommand=false", "-o", "ConnectTimeout=5", "--", board, remote]


def finish_recorder(process):
    """EOF asks only the passive recorder to close its subscriptions."""
    try:
        if process.stdin is not None: process.stdin.close()
    except (OSError, ValueError):
        pass
    forced = False
    try:
        code = process.wait(timeout=3.)
    except subprocess.TimeoutExpired:
        forced = True
        process.terminate()  # This Popen is exclusively the recorder's SSH client.
        try:
            code = process.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait(timeout=1.)
    return dict(exit_code=code, ssh_client_forced=forced,
                remote_recording_may_continue=forced or code not in (0, 2))


def private_file(path):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8", buffering=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=90., help="含等待手动接管时间，默认90秒，最多300秒")
    parser.add_argument("--output", type=Path, help="本地JSONL输出，必须为新文件")
    args = parser.parse_args(argv)
    try: duration = valid_duration(args.duration)
    except ValueError as exc: parser.error(str(exc))
    config = json.loads((ROOT / "config/hardware.json").read_text())
    socket = ROOT / ".tools/ssh/board.sock"
    capture_id = "shoulder-capture-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    command = ssh_command(socket, config["board"], duration, config["board_project"], capture_id)
    check = subprocess.run(["ssh", "-S", str(socket), "-o", "BatchMode=yes", "-O", "check",
                            "--", config["board"]], capture_output=True, text=True, timeout=5.)
    if check.returncode:
        raise SystemExit("已验证的SSH主连接不可用；未启动采集、未连接控制接口")
    sys.path.insert(0, str(ROOT / "src"))
    from g1_move.hardware_control import BoardHTTPClient
    client = BoardHTTPClient(config["forwarded_url"], ROOT / config["token_file"], timeout=.5)
    output = (args.output or ROOT / "runs" / (capture_id + ".jsonl")).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    stderr_path = output.with_suffix(".stderr.log")
    state_log_path = output.with_suffix(".state.jsonl")
    raw = str(Path(config["board_project"]) / "run" / (capture_id + ".raw.jsonl"))
    metadata = dict(kind="capture_metadata", created_at_utc=datetime.now(timezone.utc).isoformat(),
                    duration_limit_s=duration, remote_raw_path=raw, state_log_path=str(state_log_path),
                    original_recorder_source="/home/user/G1D_Grasp_Project/tools/record_shoulder_trace.py",
                    local_stream_max_hz_per_kind=100, local_stream_is_downsampled=True,
                    pairing="Reception times are not hardware synchronized.",
                    tau_est="Uncalibrated motor torque estimate; not measured pure gravity.",
                    temperature="unavailable in reused recorder", robot_control_requests_sent=0,
                    scope="Passive observation of one manually initiated control session; no automatic experiment.")
    result = dict(exit_reason="startup_failed", command_subscription_enabled=False)
    cleanup = None
    with private_file(output) as stream, private_file(stderr_path) as stderr, private_file(state_log_path) as state_stream:
        stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        state_stream.write(json.dumps(dict(kind="state_log_metadata", state_log_path=str(state_log_path),
            capture_output=str(output), observation_max_hz=10, fields=list(STATE_LOG_FIELDS),
            note="10 Hz GET/state/live; one full GET/state after terminal experiment. Clocks are distinct.",
            robot_control_requests_sent=0), ensure_ascii=False, allow_nan=False) + "\n")

        latest_observed = {}
        def observe_state(state):
            latest_observed.clear()
            latest_observed.update(state)
            # Only this parent writes this private file; recorder stdout uses stream.
            state_stream.write(json.dumps(dict(kind="control_state", **state),
                                          ensure_ascii=False, allow_nan=False) + "\n")

        process = None
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stream, stderr=stderr,
                                       text=True, start_new_session=True)
            result = monitor_capture(client, process, duration=duration, on_state=observe_state)
            result["terminal_detail"] = capture_terminal_detail(client, latest_observed, observe_state)
        finally:
            if process is not None: cleanup = finish_recorder(process)
            summary = dict(kind="capture_summary", **result,
                recorder_cleanup=cleanup, remote_raw_path=raw, state_log_path=str(state_log_path),
                notice="采集结束不表示机器人停止或控制权释放；本工具不发送控制请求。")
            encoded = json.dumps(summary, ensure_ascii=False, allow_nan=False) + "\n"
            stream.write(encoded)
            state_stream.write(encoded)
    print(json.dumps(dict(output=str(output), stderr=str(stderr_path), remote_raw_path=raw,
                          state_log_path=str(state_log_path),
                          **result, recorder_cleanup=cleanup,
                          notice="只结束采集；仍在保持的控制器不会因此释放。"), ensure_ascii=False, indent=2))
    return 0 if result["command_subscription_enabled"] and cleanup and cleanup["exit_code"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
