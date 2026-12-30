#!/usr/bin/env python3
"""Read RH56H1 feedback through the existing board ROS environment and SSH master.

This tool creates only ROS subscriptions. It does not open the serial port,
publish commands, launch a driver, or install custom messages on the laptop.
``ready`` means fresh feedback from the original driver, never physical grasp.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import selectors
import signal
import subprocess
import threading
import time


DEFAULT_SOCKET = "/tmp/g1d-real-debug-20261026.sock"
DEFAULT_HOST = "unitree@192.168.123.164"
FINGER_NAMES = ["Pinky", "Ring Finger", "Middle Finger", "Index Finger", "Thumb Flexion", "Thumb Abduction"]

# Fixed, reviewed board environment. Only a validated numerical sample duration
# is substituted into this script; credentials and user-provided shell text are
# never inserted. ROS imports stay on the board where service_interfaces exists.
REMOTE_SCRIPT = r'''set -eo pipefail
source /home/unitree/G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/tools/ros_environment.sh board >/dev/null
/usr/bin/python3 - <<'PY'
import json,os,threading,time
import rclpy
from rclpy.node import Node
from service_interfaces.msg import GetAngleAct1, GetForceAct1
rclpy.init()
node = Node('conveyor_hand_readiness_readonly')
rows = {'angle': [], 'force': []}
def receive(kind, msg):
    values = msg.angle_values if kind == 'angle' else msg.force_values
    rows[kind].append({'received': time.monotonic(), 'values': list(values),
                      'finger_ids': list(msg.finger_ids), 'finger_names': list(msg.finger_names)})
subscriptions = [
    node.create_subscription(GetAngleAct1, '/angle_data', lambda m: receive('angle', m), 10),
    node.create_subscription(GetForceAct1, '/force_data', lambda m: receive('force', m), 10),
]
try:
    deadline = time.monotonic() + __SAMPLE_SECONDS__
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    now = time.monotonic()
    result = {'observed_at_unix_s': time.time()}
    for kind, topic in [('angle', '/angle_data'), ('force', '/force_data')]:
        samples = rows[kind]
        latest = samples[-1] if samples else {}
        result[kind] = {
            'values': latest.get('values'), 'finger_ids': latest.get('finger_ids'),
            'finger_names': latest.get('finger_names'), 'samples': len(samples),
            'age_s': now - latest['received'] if samples else None,
            'max_gap_s': max([b['received'] - a['received'] for a,b in zip(samples, samples[1:])], default=None),
            'publishers': [{'node_name': p.node_name, 'node_namespace': p.node_namespace}
                           for p in node.get_publishers_info_by_topic(topic)],
        }
    print(json.dumps(result, allow_nan=False), flush=True)
finally:
    # Only this read-only process may exit if ROS cleanup stalls. The flushed
    # observation is already complete; no command or other process is touched.
    cleaned = threading.Event()
    def cleanup_watchdog():
        if not cleaned.wait(2.0):
            os._exit(124)
    threading.Thread(target=cleanup_watchdog, daemon=True).start()
    try:
        node.destroy_node()
        rclpy.shutdown()
    finally:
        cleaned.set()
PY
'''


def _base_result(host):
    return {
        "schema_version": 1,
        "ready": False,
        "physical_grasp_verified": False,
        "source": {
            "host": host,
            "transport": "ssh_existing_master_board_ros_subscriptions",
            "ros_node": "/rh56h1_udp_driver",
            "topics": ["/angle_data", "/force_data"],
            "serial_id": "usb-FTDI_FT232R_USB_UART_BG00RE8B-if00-port0",
            "baud": 115200,
            "udp_gateway": "192.168.123.222:5005",
            "configured_hand_id": 1,
            "identity_basis": "reviewed_driver_configuration_and_unique_ros_publisher",
            "hand_unique_serial_verified": False,
            "angle_register_base": 1064,
            "angle_native_unit": "0.1 degree (RH56H1 manual V1.2 section 2.5.15)",
            "force_register_base": 1070,
            "force_native_unit": "raw register; physical unit unverified",
        },
        "angle": None,
        "force": None,
        "error": None,
    }


def _reject_nonfinite_json(value):
    raise ValueError("nonfinite JSON constant: " + value)


class _ReadFailure(Exception):
    pass


def _reap(process, deadline, *, cancel):
    """Close our pipes now; reap only our process group within its own deadline."""
    for stream in (process.stdin, process.stdout):
        if stream is not None:
            stream.close()

    def signal_group(signum):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    if cancel:
        signal_group(signal.SIGTERM)

    def finish():
        try:
            process.wait(timeout=.5 if cancel else max(0., deadline - time.monotonic()) + .75)
        except subprocess.TimeoutExpired:
            signal_group(signal.SIGKILL)
            process.wait()

    # The CLI must also exit promptly. GNU timeout independently bounds this
    # child group even if this daemon reaper disappears when the CLI exits.
    threading.Thread(target=finish, name="hand-feedback-ssh-reaper", daemon=True).start()


def _read_remote(args, script, timeout, popen, clock):
    deadline = time.monotonic() + timeout
    # A separate process group prevents a failed query from touching the shared
    # SSH master. timeout remains alive if our short-lived CLI has already left.
    command = ["/usr/bin/timeout", "--signal=TERM", "--kill-after=0.5", str(float(timeout)) + "s"] + args
    process = popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, start_new_session=True)
    completed = False
    try:
        process.stdin.write(script.encode("utf-8"))
        process.stdin.close()
        buffer = b""
        total = 0
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise _ReadFailure("ssh_timeout")
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    code = process.wait(timeout=max(.01, deadline - time.monotonic()))
                    if code in (124, 137, 143):
                        raise _ReadFailure("ssh_timeout")
                    raise _ReadFailure("ssh_failed:" + str(code) if code else "invalid_remote_feedback")
                total += len(chunk)
                if total > 131072:
                    raise _ReadFailure("invalid_remote_feedback")
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    if not line.lstrip().startswith(b"{"):
                        continue  # ROS informational output, never feedback.
                    received = float(clock())
                    raw = json.loads(line, parse_constant=_reject_nonfinite_json)
                    if not isinstance(raw, dict) or "observed_at_unix_s" not in raw:
                        raise _ReadFailure("invalid_remote_feedback")
                    completed = True
                    return raw, received
    finally:
        _reap(process, deadline, cancel=not completed)


def read_hand_state(*, ssh_socket=DEFAULT_SOCKET, host=DEFAULT_HOST,
                    timeout=6.0, sample_seconds=1.0, max_age_s=0.5,
                    min_samples=3, popen=None, clock=None):
    """Return one bounded read result; failures never trigger a retry or write.

    ``age_s`` includes positive board-to-laptop wall-clock/transport elapsed
    time through the decision, without waiting for remote ROS cleanup. A board
    clock more than 0.25 s ahead is rejected. Consumers must make
    a new query for a new hand stage; a saved JSON file is historical evidence.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+", host):
        raise ValueError("host must be a plain user@hostname")
    for name, value in (("timeout", timeout), ("sample_seconds", sample_seconds), ("max_age_s", max_age_s)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be positive and finite")
    if sample_seconds > 5 or timeout < sample_seconds + 1 or not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("invalid sample duration, timeout, or minimum sample count")
    popen = popen or subprocess.Popen
    clock = clock or time.time
    result = _base_result(host)
    args = ["ssh", "-S", str(ssh_socket), "-o", "BatchMode=yes", "-o", "ControlMaster=no",
            "-o", "ConnectTimeout=3", host, "bash", "-s"]
    script = REMOTE_SCRIPT.replace("__SAMPLE_SECONDS__", repr(float(sample_seconds)))
    try:
        raw, received = _read_remote(args, script, timeout, popen, clock)
    except (_ReadFailure, subprocess.TimeoutExpired) as exc:
        result["error"] = "ssh_timeout" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        return result
    except OSError as exc:
        result["error"] = "ssh_unavailable:" + type(exc).__name__
        return result
    except (ValueError, TypeError, UnicodeError):
        result["error"] = "invalid_remote_feedback"
        return result
    try:
        observed = float(raw["observed_at_unix_s"])
        evaluated = float(clock())
        elapsed = evaluated - observed
        if not all(math.isfinite(value) for value in (observed, received, evaluated)):
            raise ValueError("invalid clock")
        result.update(observed_at_unix_s=observed, received_at_unix_s=received,
                      evaluated_at_unix_s=evaluated,
                      board_to_laptop_elapsed_s=received - observed,
                      observation_to_decision_elapsed_s=elapsed,
                      cleanup_waited_before_feedback=False)
        errors = []
        if elapsed < -0.25:
            errors.append("clock_skew")
        for kind in ("angle", "force"):
            row = dict(raw[kind])
            result[kind] = row
            age = row.get("age_s")
            values = row.get("values")
            if (row.get("finger_ids") != [1, 2, 3, 4, 5, 6]
                    or row.get("finger_names") != FINGER_NAMES
                    or not isinstance(values, list) or len(values) != 6
                    or any(type(v) is not int or not -32768 <= v <= 32767 for v in values)):
                errors.append(kind + ":invalid_feedback")
            if not isinstance(row.get("samples"), int) or row["samples"] < min_samples:
                errors.append(kind + ":insufficient_samples")
            if row.get("publishers") != [{"node_name": "rh56h1_udp_driver", "node_namespace": "/"}]:
                errors.append(kind + ":unexpected_publisher")
            if not isinstance(age, (int, float)) or not math.isfinite(age) or age < 0:
                errors.append(kind + ":invalid_age")
            else:
                row["board_receipt_age_s"] = age
                row["age_s"] = age + max(0.0, elapsed)
                if row["age_s"] > max_age_s:
                    errors.append(kind + ":stale")
        result["ready"] = not errors
        result["error"] = ";".join(errors) or None
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        result["error"] = "invalid_remote_feedback"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-socket", default=DEFAULT_SOCKET)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--timeout", type=float, default=6.0)
    parser.add_argument("--sample-seconds", type=float, default=1.0)
    parser.add_argument("--max-age", type=float, default=0.5)
    args = parser.parse_args(argv)
    try:
        result = read_hand_state(ssh_socket=args.ssh_socket, host=args.host, timeout=args.timeout,
                                 sample_seconds=args.sample_seconds, max_age_s=args.max_age)
    except ValueError as exc:
        result = _base_result(args.host)
        result["error"] = str(exc)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
