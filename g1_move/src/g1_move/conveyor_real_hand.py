"""Non-blocking JSONL hand client; start before the arm tracking loop.

Commands enqueue once. Only the dedicated SSH child is closed; the shared
master, original hand driver and its force configuration are never modified.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import queue
import re
import selectors
import shlex
import subprocess
import threading
import time
import uuid

DEFAULT_SOCKET = "/tmp/g1d-real-debug-20261026.sock"
DEFAULT_HOST = "unitree@192.168.123.164"
ROS_ENVIRONMENT = "/home/unitree/G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/tools/ros_environment.sh"
BRIDGE_SOURCE = Path(__file__).resolve().parents[2] / "tools/conveyor_hand_stream_bridge.py"
FINGER_NAMES = ["Pinky", "Ring Finger", "Middle Finger", "Index Finger", "Thumb Flexion", "Thumb Abduction"]


def hand_feedback_fault_diagnostics(state):
    """Preserve the reason a hand snapshot failed its readiness check."""
    channels = {kind: state.get(kind) if isinstance(state.get(kind), dict) else {}
                for kind in ("angle", "force")}
    feedback_errors = [str(item) for item in (state.get("feedback_errors") or [])]
    transport_ready = state.get("transport_ready") is True
    bridge_error = state.get("error")
    reasons = []
    if not transport_ready:
        reasons.append("hand_stream_transport_unavailable")
    if bridge_error:
        reasons.append("hand_stream_error:" + str(bridge_error))
    reasons.extend(feedback_errors)
    if not reasons:
        reasons.append("hand_ready_false_unspecified")
    return dict(
        reason=";".join(reasons),
        transport_ready=transport_ready,
        bridge_error=str(bridge_error) if bridge_error else None,
        feedback_errors=feedback_errors,
        angle_age_s=channels["angle"].get("age_s"),
        force_age_s=channels["force"].get("age_s"),
        angle_received_board_monotonic_s=channels["angle"].get("received_board_monotonic_s"),
        force_received_board_monotonic_s=channels["force"].get("received_board_monotonic_s"),
        clock_sync_uncertainty_s=state.get("clock_sync_uncertainty_s"),
        frame_seq=state.get("frame_seq"),
        publishers=state.get("publishers"),
        controller=state.get("controller"),
        last_command_ack=state.get("last_command_ack"),
    )


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class RealHandStream:
    def __init__(self, *, ssh_socket=DEFAULT_SOCKET, host=DEFAULT_HOST, session=None, max_age_s=.5,
                 bridge_source=BRIDGE_SOURCE, clock=time.monotonic,
                 popen=subprocess.Popen, run=subprocess.run):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+", host):
            raise ValueError("host must be plain user@hostname")
        if not _finite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be finite and positive")
        self.session = session or str(uuid.uuid4())
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.session):
            raise ValueError("invalid session")
        self.ssh_socket, self.host = str(ssh_socket), host
        self.bridge_source, self.max_age_s = Path(bridge_source), float(max_age_s)
        self.clock, self._popen, self._run = clock, popen, run
        self._lock, self._queue = threading.Lock(), queue.Queue(maxsize=8)
        self._ended = threading.Event()
        self._process = None
        self._seq = 0
        self._stopped = self._ready = False
        self._latest = self._last_ack = self._error = None
        self._acks, self._pings = {}, {}
        self._clock_offset = self._clock_error = self._clock_sync_at = None

    def start(self):
        """Startup only: verify the master and start the bridge, never a driver."""
        if self._process is not None or self._ended.is_set():
            raise RuntimeError("hand stream cannot be restarted")
        self._run(["ssh", "-S", self.ssh_socket, "-O", "check", self.host],
                  check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.)
        remote = ("source " + shlex.quote(ROS_ENVIRONMENT) + " board >/dev/null && exec /usr/bin/python3 -u -c "
                  + shlex.quote(self.bridge_source.read_text(encoding="utf-8"))
                  + " --session " + shlex.quote(self.session))
        command = ["ssh", "-S", self.ssh_socket, "-o", "BatchMode=yes", "-o", "ControlMaster=no",
                   "-o", "ConnectTimeout=3", self.host, "bash -lc " + shlex.quote(remote)]
        self._process = self._popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, bufsize=0, start_new_session=True)
        os.set_blocking(self._process.stdin.fileno(), False)
        threading.Thread(target=self._read, name="hand-stream-reader", daemon=True).start()
        threading.Thread(target=self._write, name="hand-stream-writer", daemon=True).start()
        return self

    def _fail(self, error):
        with self._lock:
            self._error, self._ready = str(error), False
        self._ended.set()

    def _consume(self, packet, received):
        if not isinstance(packet, dict) or packet.get("session") != self.session:
            raise ValueError("hand_bridge_session_mismatch")
        if not _finite(packet.get("board_monotonic_s")):
            raise ValueError("invalid_board_timestamp")
        with self._lock:
            kind = packet.get("type")
            if kind == "ready":
                self._ready = True
            elif kind == "pong":
                sent = self._pings.pop(packet.get("token"), None)
                if sent is not None and received >= sent:
                    uncertainty = (received - sent) / 2.
                    if (self._clock_sync_at is None or received - self._clock_sync_at > 2.
                            or uncertainty < self._clock_error):
                        self._clock_offset = (received + sent) / 2. - packet["board_monotonic_s"]
                        self._clock_error, self._clock_sync_at = uncertainty, received
            elif kind == "feedback":
                seq = packet.get("frame_seq")
                if type(seq) is not int or seq < 1:
                    raise ValueError("invalid_feedback_sequence")
                if self._latest is not None and seq <= self._latest["frame_seq"]:
                    raise ValueError("nonincreasing_feedback_sequence")
                self._latest = copy.deepcopy(packet)
                self._latest["received_local_monotonic_s"] = received
            elif kind == "ack":
                seq = packet.get("seq")
                if type(seq) is not int or not 1 <= seq <= self._seq:
                    raise ValueError("unexpected_command_ack")
                self._last_ack = copy.deepcopy(packet)
                self._acks[seq] = copy.deepcopy(packet)
                self._acks = dict(list(self._acks.items())[-16:])
            elif kind == "protocol_error":
                self._error = packet.get("error", kind)

    def _read(self):
        try:
            while not self._ended.is_set():
                line = self._process.stdout.readline(65537)
                if not line:
                    raise OSError("hand_bridge_eof")
                if len(line) > 65536:
                    raise ValueError("oversized_hand_bridge_packet")
                if not line.lstrip().startswith(b"{"):
                    continue
                packet = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                self._consume(packet, self.clock())
        except (OSError, ValueError, TypeError) as exc:
            if not self._ended.is_set():
                self._fail(exc)

    def _send(self, packet):
        data = memoryview((json.dumps(packet, allow_nan=False, separators=(",", ":")) + "\n").encode())
        deadline = time.monotonic() + .25
        with selectors.DefaultSelector() as selector:
            selector.register(self._process.stdin, selectors.EVENT_WRITE)
            while data:
                remaining = deadline - time.monotonic()
                if self._ended.is_set() or remaining <= 0 or not selector.select(remaining):
                    raise OSError("hand_bridge_write_timeout_no_retry")
                try:
                    count = os.write(self._process.stdin.fileno(), data)
                except BlockingIOError:
                    continue
                if count <= 0:
                    raise OSError("hand_bridge_write_failed")
                data = data[count:]

    def _write(self):
        next_ping = 0.
        try:
            while not self._ended.is_set():
                now = self.clock()
                if now >= next_ping:
                    token = str(uuid.uuid4())
                    with self._lock:
                        self._pings[token] = now
                        self._pings = {key: value for key, value in self._pings.items() if now - value < 3.}
                    self._send(dict(type="ping", session=self.session, token=token))
                    next_ping = now + .5
                try:
                    packet = self._queue.get(timeout=.02)
                except queue.Empty:
                    continue
                self._send(packet)
        except (OSError, ValueError) as exc:
            if not self._ended.is_set():
                self._fail(exc)

    def command(self, op, **fields):
        if op not in ("preopen", "close", "stop"):
            raise ValueError("unknown hand command")
        if op == "preopen" and (not _finite(fields.get("width_m")) or not .025 <= fields["width_m"] <= .078):
            raise ValueError("object_width_m must be in [0.025, 0.078]")
        if fields.keys() - ({"width_m"} if op == "preopen" else set()):
            raise ValueError("unexpected hand command fields")
        with self._lock:
            if not self._ready or self._ended.is_set():
                raise RuntimeError(self._error or "hand_stream_not_ready")
            if self._stopped:
                if op == "stop":
                    return self._seq
                raise RuntimeError("hand_stream_stopped")
            if op == "stop":
                self._stopped = True
                while True:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        break
            self._seq += 1
            packet = dict(session=self.session, seq=self._seq, op=op, **fields)
            try:
                self._queue.put_nowait(packet)
            except queue.Full:
                raise RuntimeError("hand_command_queue_full_no_retry") from None
            return self._seq

    def preopen(self, width_m):
        return self.command("preopen", width_m=width_m)

    def close(self):
        return self.command("close")

    def stop(self):
        """Queue one RELEASE; disconnected hardware cannot acknowledge it."""
        return self.command("stop")

    def read_latest(self):
        now = self.clock()
        with self._lock:
            result = copy.deepcopy(self._latest) if self._latest else {}
            result.update(session=self.session, transport_ready=self._ready and not self._ended.is_set(),
                          error=self._error, last_command_ack=copy.deepcopy(self._last_ack),
                          command_acks=copy.deepcopy(self._acks), physical_grasp_verified=False,
                          clock_sync_uncertainty_s=self._clock_error,
                          stop_effect="RELEASE_once_not_motor_brake")
            offset, uncertainty, sync_at = self._clock_offset, self._clock_error, self._clock_sync_at
        errors = []
        for kind in ("angle", "force"):
            row = result.get(kind)
            if not isinstance(row, dict):
                errors.append(kind + ":missing")
                continue
            received, values = row.get("received_board_monotonic_s"), row.get("values")
            if (not _finite(received) or not isinstance(values, list) or len(values) != 6
                    or any(type(value) is not int or not -32768 <= value <= 32767 for value in values)
                    or row.get("finger_ids") != [1, 2, 3, 4, 5, 6] or row.get("finger_names") != FINGER_NAMES):
                errors.append(kind + ":invalid")
                continue
            if (result.get("publishers") or {}).get(kind) != [dict(node_name="rh56h1_udp_driver", node_namespace="/")]:
                errors.append(kind + ":unexpected_publisher")
            if offset is None or uncertainty is None or sync_at is None or now - sync_at > 3.:
                row["age_s"] = None
                errors.append(kind + ":clock_sync_unavailable")
            else:
                age = now - (received + offset)
                row["age_s"] = max(0., age + uncertainty + max(0., now - sync_at) * .001)
                if age < -uncertainty - .01 or row["age_s"] > self.max_age_s:
                    errors.append(kind + ":stale")
        result["feedback_errors"] = errors
        result["ready"] = result["transport_ready"] and not errors and not result["error"]
        return result

    def close_transport(self):
        """Return immediately; asynchronously reap this child without RELEASE."""
        self._ended.set()
        with self._lock:
            self._ready = False
        process = self._process
        if process is None:
            return

        def reap():
            try:
                if process.stdin is not None:
                    process.stdin.close()
                process.terminate()
                process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            except (OSError, ValueError):
                pass
            finally:
                if process.stdout is not None:
                    process.stdout.close()

        threading.Thread(target=reap, name="hand-stream-reaper", daemon=True).start()
