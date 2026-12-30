"""Bounded same-host gravity requests through one private child socket.

This standard-library client has no robot transport or automatic restart.
Wall-clock bounds detect lateness; they do not promise hard real-time delivery.
The child owns the dynamics runtime and shares this host's monotonic clock.
"""
import copy
import json
import os
import select
import socket
import struct
import subprocess
import tempfile
import threading
import time

from .joints import UPPER_JOINTS
from .support_transfer import _context, _names, _number


PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 65536
PACKET_SOURCE = "same-host subprocess candidate prediction; not measured torque or verified calibration"
_PACKET_FIELDS = {"context", "sample_monotonic", "computed_monotonic", "positions",
                  "gravity_nm", "gravity_frame", "backend", "source"}


def _remaining(deadline):
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0.:
        raise TimeoutError("gravity IPC absolute deadline expired")
    return remaining


def _wait_socket(sock, deadline, writing=False):
    while True:
        try:
            readable, writable, _ = select.select(
                [] if writing else [sock], [sock] if writing else [], [], _remaining(deadline))
        except InterruptedError:
            continue
        if readable or writable:
            return
        raise TimeoutError("gravity IPC absolute deadline expired")


def send_frame(sock, message, deadline):
    """Send one bounded JSON frame; ``None`` is reserved for worker idle use."""
    _remaining(deadline)
    payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if not 0 < len(payload) <= MAX_FRAME_BYTES:
        raise ValueError("gravity IPC frame exceeds 64 KiB")
    view = memoryview(struct.pack("!I", len(payload)) + payload)
    sock.setblocking(False)
    while view:
        _wait_socket(sock, deadline, writing=True)
        try:
            sent = sock.send(view)
        except (BlockingIOError, InterruptedError):
            continue
        if sent == 0:
            raise EOFError("gravity worker closed during send")
        view = view[sent:]
    _remaining(deadline)


def _recv_exact(sock, count, deadline):
    result = bytearray()
    while len(result) < count:
        _wait_socket(sock, deadline)
        try:
            chunk = sock.recv(count - len(result))
        except (BlockingIOError, InterruptedError):
            continue
        if not chunk:
            raise EOFError("gravity worker closed during receive")
        result.extend(chunk)
    return bytes(result)


def _reject_constant(value):
    raise ValueError("nonfinite JSON value: " + value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def recv_frame(sock, deadline):
    """Read one frame using a single absolute deadline across all fragments."""
    sock.setblocking(False)
    size = struct.unpack("!I", _recv_exact(sock, 4, deadline))[0]
    if not 0 < size <= MAX_FRAME_BYTES:
        raise ValueError("gravity IPC frame size must be within 1..65536 bytes")
    payload = _recv_exact(sock, size, deadline)
    message = json.loads(payload.decode("utf-8"), parse_constant=_reject_constant,
                         parse_float=lambda value: _number(float(value), "JSON number"),
                         object_pairs_hook=_unique_object)
    _remaining(deadline)
    if not isinstance(message, dict):
        raise ValueError("gravity IPC message must be a JSON object")
    return message


class GravityProcessProvider:
    """Own one child, serialized requests and a latched failure state.

    ``argv`` is the complete worker launch command; ``--fd <socket>`` is appended.
    The caller must close the provider, preferably with a context manager.
    Concurrent callers are rejected rather than queued. An admitted request
    failure breaks this instance permanently; create a new one explicitly.
    """

    def __init__(self, argv, *, context, startup_timeout_s=10.,
                 request_timeout_s=.05, max_age_s=.1):
        if (not isinstance(argv, (list, tuple)) or not argv
                or any(not isinstance(part, str) or not part for part in argv)):
            raise ValueError("argv must be a nonempty worker argument list")
        self._context = _context(context)
        self.request_timeout_s = _number(request_timeout_s, "request_timeout_s")
        self.max_age_s = _number(max_age_s, "max_age_s")
        startup_timeout_s = _number(startup_timeout_s, "startup_timeout_s")
        if startup_timeout_s <= 0. or self.request_timeout_s <= 0. or not 0. < self.max_age_s <= .1:
            raise ValueError("timeouts must be positive and max_age_s within (0, 0.1]")
        self._request_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._process = self._socket = self._stderr = None
        self._closed = self._broken = False
        self._broken_reason = self._stderr_text = None
        self._request_id = 0
        self.worker_id = self.backend = self.python = None
        self.model_metadata = {}
        self.startup_ms = self.last_roundtrip_ms = None
        started = time.monotonic()
        deadline = started + startup_timeout_s
        child_socket = None
        try:
            self._stderr = tempfile.TemporaryFile(mode="w+b")
            self._socket, child_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            self._process = subprocess.Popen(
                list(argv) + ["--fd", str(child_socket.fileno())],
                pass_fds=(child_socket.fileno(),), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=self._stderr, close_fds=True)
            child_socket.close()
            child_socket = None
            hello = recv_frame(self._socket, deadline)
            expected = {"type", "protocol", "worker_id", "pid", "model_revision",
                        "model_metadata", "backend", "python"}
            if set(hello) != expected or hello["type"] != "hello":
                raise ValueError("gravity worker hello is incomplete")
            if type(hello["protocol"]) is not int or hello["protocol"] != PROTOCOL_VERSION:
                raise ValueError("gravity worker protocol mismatch")
            if type(hello["pid"]) is not int or hello["pid"] != self._process.pid:
                raise ValueError("gravity worker PID does not match the created child")
            for name in ("worker_id", "backend", "python"):
                if not isinstance(hello[name], str) or not hello[name].strip():
                    raise ValueError("gravity worker hello requires " + name)
            if hello["model_revision"] != self._context["model_revision"]:
                raise ValueError("gravity worker model revision does not match context")
            if not isinstance(hello["model_metadata"], dict):
                raise ValueError("gravity worker model metadata must be a mapping")
            self.worker_id, self.backend, self.python = (
                hello["worker_id"], hello["backend"], hello["python"])
            self.model_metadata = copy.deepcopy(hello["model_metadata"])
            send_frame(self._socket, dict(type="init", protocol=PROTOCOL_VERSION,
                worker_id=self.worker_id, context=self._context, max_age_s=self.max_age_s), deadline)
            ready = recv_frame(self._socket, deadline)
            self._identity(ready, "ready", {"type", "protocol", "worker_id", "context"})
            _remaining(deadline)
            self.startup_ms = (time.monotonic() - started)*1000.
        except Exception as exc:
            self._break(exc)
            if child_socket is not None:
                child_socket.close()
            try:
                self.close()
            except (OSError, RuntimeError):
                pass
            raise

    def _identity(self, message, kind, fields, request_id=None):
        if set(message) != fields or message.get("type") != kind:
            raise ValueError("gravity worker " + kind + " message fields mismatch")
        if (type(message["protocol"]) is not int or message["protocol"] != PROTOCOL_VERSION
                or message["worker_id"] != self.worker_id
                or _context(message["context"]) != self._context):
            raise ValueError("gravity worker identity/context mismatch")
        if request_id is not None and (type(message["request_id"]) is not int
                                      or message["request_id"] != request_id):
            raise ValueError("gravity response request ID mismatch")

    def _raw_state(self, state, now):
        if not isinstance(state, dict) or set(state) != {
                "sample_monotonic", "now_monotonic", "positions", "velocities"}:
            raise ValueError("gravity request requires a complete raw-state snapshot")
        sample = _number(state["sample_monotonic"], "sample_monotonic")
        evaluated = _number(state["now_monotonic"], "now_monotonic")
        if sample < 0. or not sample <= evaluated <= now or now-sample > self.max_age_s:
            raise ValueError("gravity request state is stale or future-dated")
        raw = dict(sample_monotonic=sample, now_monotonic=evaluated)
        for field in ("positions", "velocities"):
            _names(state[field], UPPER_JOINTS, field)
            raw[field] = {n: _number(state[field][n], n + " " + field) for n in UPPER_JOINTS}
        return raw

    def _packet(self, packet, raw, request_started):
        if not isinstance(packet, dict) or set(packet) != _PACKET_FIELDS:
            raise ValueError("gravity packet must have exactly eight fields")
        if _context(packet["context"]) != self._context:
            raise ValueError("gravity packet context mismatch")
        sample = _number(packet["sample_monotonic"], "gravity sample_monotonic")
        computed = _number(packet["computed_monotonic"], "gravity computed_monotonic")
        if sample != raw["sample_monotonic"]:
            raise ValueError("gravity packet original sample changed")
        now = time.monotonic()
        if not sample <= request_started <= computed <= now or now-sample > self.max_age_s:
            raise ValueError("gravity packet timing is stale or invalid")
        _names(packet["positions"], UPPER_JOINTS, "gravity positions")
        _names(packet["gravity_nm"], UPPER_JOINTS, "gravity torques")
        for name in UPPER_JOINTS:
            if _number(packet["positions"][name], name + " position") != raw["positions"][name]:
                raise ValueError("gravity packet does not match captured full pose")
            _number(packet["gravity_nm"][name], name + " gravity torque")
        if (packet["gravity_frame"] != "AGV_link" or packet["backend"] != self.backend
                or packet["source"] != PACKET_SOURCE):
            raise ValueError("gravity packet frame/backend/source mismatch")
        return packet

    def predict(self, state, context):
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("gravity request already in progress; concurrent requests are not queued")
        try:
            if self._closed or self._broken:
                raise RuntimeError("gravity provider is closed or broken; automatic retry is disabled")
            started = time.monotonic()
            try:
                if _context(context) != self._context:
                    raise ValueError("gravity request model/payload/session context changed")
                raw = self._raw_state(state, started)
                deadline = min(started+self.request_timeout_s, raw["sample_monotonic"]+self.max_age_s)
                self._request_id += 1
                request_id = self._request_id
                send_frame(self._socket, dict(type="predict", protocol=PROTOCOL_VERSION,
                    worker_id=self.worker_id, request_id=request_id, context=self._context, state=raw), deadline)
                response = recv_frame(self._socket, deadline)
                fields = {"type", "protocol", "worker_id", "request_id", "context"}
                if response.get("type") == "error":
                    self._identity(response, "error", fields | {"error"}, request_id)
                    raise RuntimeError("gravity worker error: " + str(response["error"]))
                self._identity(response, "result", fields | {"packet"}, request_id)
                packet = self._packet(response["packet"], raw, started)
                if _context(context) != self._context:
                    raise ValueError("gravity request context changed during computation")
                _remaining(deadline)
                if self._closed:
                    raise RuntimeError("gravity provider closed during request")
                return packet
            except Exception as exc:
                self._break(exc)
                raise
            finally:
                self.last_roundtrip_ms = (time.monotonic()-started)*1000.
        finally:
            self._request_lock.release()

    def __call__(self, *, state, context):
        return self.predict(state, context)

    def _interrupt_io(self):
        if self._socket is not None:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._socket.close()

    def _break(self, reason):
        if not self._broken:
            self._broken, self._broken_reason = True, str(reason)
        self._interrupt_io()
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.terminate()
            except ProcessLookupError:
                pass

    def _stderr_tail(self):
        try:
            if self._stderr is not None and not self._stderr.closed:
                size = os.fstat(self._stderr.fileno()).st_size
                self._stderr_text = os.pread(self._stderr.fileno(), 4096, max(0, size-4096)).decode(
                    "utf-8", errors="replace")
        except (OSError, ValueError):
            # Another thread may close after snapshot observed the open file.
            pass
        return self._stderr_text

    def snapshot(self):
        return dict(pid=None if self._process is None else self._process.pid,
                    worker_id=self.worker_id, startup_ms=self.startup_ms,
                    last_roundtrip_ms=self.last_roundtrip_ms, broken=self._broken,
                    broken_reason=self._broken_reason, closed=self._closed,
                    returncode=None if self._process is None else self._process.poll(),
                    backend=self.backend, python=self.python,
                    model_metadata=copy.deepcopy(self.model_metadata),
                    stderr_tail=self._stderr_tail(), hard_realtime_guaranteed=False)

    def close(self):
        """Interrupt outstanding I/O, then terminate/reap only this owned child."""
        if not self._close_lock.acquire(blocking=False):
            return
        try:
            if self._closed:
                return
            self._closed = True
            self._interrupt_io()
            process = self._process
            if process is not None and process.poll() is None:
                deadline = time.monotonic()+1.
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=min(.2, max(0., deadline-time.monotonic())))
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=max(0., deadline-time.monotonic()))
                    except subprocess.TimeoutExpired as exc:
                        raise RuntimeError("gravity child did not exit within close deadline") from exc
        finally:
            self._stderr_tail()
            if self._stderr is not None:
                self._stderr.close()
            self._close_lock.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
