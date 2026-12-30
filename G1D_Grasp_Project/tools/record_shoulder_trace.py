#!/usr/bin/env python3
"""Record left shoulder roll commands and feedback without controlling the robot.

Each DDS callback is timestamped on reception. Command and state reception
times are not hardware-synchronized; this trace cannot identify a publisher.
"""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import select
import sys
import threading
import time


MOTOR_INDEX = 16
MOTOR_SLOTS = 35


def command_record(message, received, unix, *, all_joints=False):
    motor = message.motor_cmd[MOTOR_INDEX]
    record = dict(kind="command", received=received, unix=unix,
                q=float(motor.q), dq=float(motor.dq), kp=float(motor.kp),
                kd=float(motor.kd), tau=float(motor.tau), mode=int(motor.mode),
                mode_machine=int(message.mode_machine), mode_pr=int(message.mode_pr))
    if all_joints:
        if len(message.motor_cmd) != MOTOR_SLOTS:
            raise ValueError("expected 35 command motor slots")
        record["motors"] = [dict(q=float(m.q), dq=float(m.dq),
            kp=float(m.kp), kd=float(m.kd), tau=float(m.tau), mode=int(m.mode))
            for m in message.motor_cmd]
    return record


def state_record(message, received, unix, *, all_joints=False):
    motor = message.motor_state[MOTOR_INDEX]
    record = dict(kind="state", received=received, unix=unix,
                q=float(motor.q), dq=float(motor.dq),
                tau_est=float(motor.tau_est), motorstate=int(motor.motorstate),
                mode_machine=int(message.mode_machine), mode_pr=int(message.mode_pr))
    if hasattr(message, "tick"):
        record["tick"] = int(message.tick)
    if all_joints:
        if len(message.motor_state) != MOTOR_SLOTS:
            raise ValueError("expected 35 state motor slots")
        record["tick"] = int(message.tick)
        record["motors"] = [dict(q=float(m.q), dq=float(m.dq),
            tau_est=float(m.tau_est), motorstate=int(m.motorstate))
            for m in message.motor_state]
    return record


@contextmanager
def json_stdout(enabled):
    """Keep SDK Python and native fd 1 diagnostics out of the JSON pipe."""
    if not enabled:
        yield None
        return
    sys.stdout.flush()
    original_fd = sys.stdout.fileno()
    json_stream = os.fdopen(os.dup(original_fd), "w", buffering=1)
    try:
        os.dup2(sys.stderr.fileno(), original_fd)
        yield json_stream
    finally:
        sys.stdout.flush()
        os.dup2(json_stream.fileno(), original_fd)
        json_stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-joints", action="store_true")
    parser.add_argument("--defer-command", action="store_true",
                        help="subscribe to commands only after stdin enable_commands; EOF exits")
    parser.add_argument("--stream-jsonl", action="store_true")
    parser.add_argument("--max-hz", type=float, default=100.0,
                        help="maximum stdout sample rate per message kind, up to 100 Hz")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 0 < args.duration <= 300:
        parser.error("duration must be greater than zero and at most 300 s")
    if not math.isfinite(args.max_hz) or not 0 < args.max_hz <= 100:
        parser.error("max-hz must be greater than zero and at most 100")
    with json_stdout(args.stream_jsonl) as json_stream:
        return record(args, json_stream)


def record(args, json_stream):

    # Import the SDK only when recording on the board. Offline analysis and
    # tests do not need DDS or a ROS environment.
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

    output = args.output or Path("/tmp") / (
        "g1d_shoulder_trace_" + time.strftime("%Y%m%d_%H%M%S") + ".jsonl"
    )
    pending = Queue(maxsize=20000)
    counts = {"command": 0, "state": 0, "dropped": 0, "invalid": 0}
    subscribers = []
    latest, last_streamed, next_emit = {}, {}, {}
    latest_lock = threading.Lock()

    def receive(kind, message):
        received, unix = time.monotonic(), time.time()
        try:
            record = (command_record if kind == "command" else state_record)(
                message, received, unix, all_joints=args.all_joints
            )
            values = list(record.values())
            values.extend(v for motor in record.get("motors", []) for v in motor.values())
            if not all(math.isfinite(v) for v in values if isinstance(v, float)):
                raise ValueError("nonfinite motor data")
            with latest_lock:
                latest[kind] = record
            pending.put_nowait(record)
            counts[kind] += 1
        except Full:
            counts["dropped"] += 1
        except (AttributeError, IndexError, TypeError, ValueError):
            counts["invalid"] += 1

    with output.open("x") as stream:
        def emit(record):
            line = json.dumps(record, allow_nan=False) + "\n"
            stream.write(line)
            if json_stream is not None and record["kind"] not in {"state", "command"}:
                json_stream.write(line)
                json_stream.flush()

        def emit_latest():
            if json_stream is None:
                return
            now = time.monotonic()
            with latest_lock:
                samples = latest.copy()
            for kind, sample in samples.items():
                if (now >= next_emit.get(kind, 0.)
                        and sample["received"] != last_streamed.get(kind)):
                    json_stream.write(json.dumps(sample, allow_nan=False) + "\n")
                    json_stream.flush()
                    next_emit[kind] = now + 1. / args.max_hz
                    last_streamed[kind] = sample["received"]

        command_enabled = False

        def subscribe_commands():
            nonlocal command_enabled
            if command_enabled:
                return
            sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
            subscribers.append(sub)
            sub.Init(lambda msg: receive("command", msg), 10)
            command_enabled = True
            if args.defer_command:
                emit(dict(kind="event", event="commands_enabled", received=time.monotonic()))

        emit(dict(kind="metadata", motor_index=MOTOR_INDEX,
                  topic_names=["rt/lowcmd", "rt/lowstate"],
                  active_topic_names=(["rt/lowstate"] if args.defer_command else
                                      ["rt/lowcmd", "rt/lowstate"]),
                  command_subscription_deferred=args.defer_command,
                  all_joints=args.all_joints, stdout_max_hz=args.max_hz,
                  pairing="local reception time only; not hardware synchronized",
                  publisher_identity_verified=False, command_messages_sent=0))
        stream.flush()
        print("TRACE_LOG=" + str(output), file=sys.stderr if args.stream_jsonl else sys.stdout,
              flush=True)
        exit_reason = "duration"
        input_buffer = b""
        try:
            ChannelFactoryInitialize(0, args.interface)
            if not args.defer_command:
                subscribe_commands()
            sub = ChannelSubscriber("rt/lowstate", LowState_)
            subscribers.append(sub)
            sub.Init(lambda msg: receive("state", msg), 10)
            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline:
                emit_latest()
                if args.defer_command and select.select([sys.stdin], [], [], 0)[0]:
                    chunk = os.read(sys.stdin.fileno(), 4096)
                    if not chunk:
                        exit_reason = "stdin_eof"
                        break
                    input_buffer += chunk
                    while b"\n" in input_buffer:
                        line, input_buffer = input_buffer.split(b"\n", 1)
                        if line.strip() == b"enable_commands":
                            subscribe_commands()
                        elif line.strip() == b"stop":
                            exit_reason = "stdin_stop"
                            break
                    if exit_reason == "stdin_stop":
                        break
                    if len(input_buffer) > 4096:
                        raise ValueError("stdin control line exceeds 4096 bytes")
                try:
                    emit(pending.get(timeout=0.005))
                    for _ in range(255):
                        emit(pending.get_nowait())
                except Empty:
                    pass
                stream.flush()
        except KeyboardInterrupt:
            exit_reason = "interrupted"
        finally:
            for sub in subscribers:
                sub.Close()
            while not pending.empty():
                emit(pending.get_nowait())
            emit_latest()
            emit(dict(kind="summary", **counts, command_messages_sent=0,
                      exit_reason=exit_reason))
            stream.flush()
            if not args.stream_jsonl:
                print(json.dumps(counts), flush=True)
    return 0 if counts["command"] and counts["state"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
