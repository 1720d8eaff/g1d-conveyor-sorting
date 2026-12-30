"""Bounded, read-only evidence for teleop faults; compatible with Python 3.8.

Sampling and fault capture use memory only. A separate worker owns all file I/O.
Nothing here imports a robot SDK or creates/updates an actuator command.
"""
from collections import deque
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _numbers(values):
    return {str(name): _number(value) for name, value in values.items()}


class TeleopDiagnostics:
    def __init__(self, directory=None, clock=time.monotonic, max_samples=600):
        if type(max_samples) is not int or not 1 <= max_samples <= 600:
            raise ValueError("diagnostic buffer must contain 1 to 600 samples")
        self.directory = Path(directory) if directory is not None else None
        self.clock = clock
        self._lock = threading.RLock()
        self._history = deque(maxlen=max_samples)
        self._boundaries = deque(maxlen=32)
        self._last_fault = None
        self._latched = False
        self._queue = queue.Queue(maxsize=4)
        self._closing = threading.Event()
        self._worker = None
        if self.directory is not None:
            self._worker = threading.Thread(target=self._persist_loop,
                                            name="g1-move-diagnostics", daemon=True)
            self._worker.start()

    def begin_session(self):
        """A successful explicit ARM starts a fresh capture, retaining old evidence."""
        with self._lock:
            self._latched = False
            self._history.clear()
            self._boundaries.clear()

    def boundary(self, state, reason):
        with self._lock:
            if self._boundaries and self._boundaries[-1]["state"] == state:
                return
            self._boundaries.append(dict(sample_monotonic=self.clock(), state=str(state),
                                         reason=str(reason)))

    def sample(self, *, stamp, positions, velocities, commanded_positions,
               lowstate_age, backend_state, shoulder_command=None, force=False):
        stamp = _number(stamp)
        if stamp is None:
            return None
        row = dict(sample_monotonic=stamp, positions=_numbers(positions),
                   velocities=_numbers(velocities),
                   commanded_positions=_numbers(commanded_positions),
                   lowstate_age=_number(lowstate_age), backend_state=str(backend_state),
                   shoulder_command=(_numbers(shoulder_command)
                                     if isinstance(shoulder_command, dict) else None))
        with self._lock:
            # Command endpoints can call monitor_once between periodic ticks.
            # Keep their exact trigger sample, but avoid oversampling the history.
            if self._history and stamp < self._history[-1]["sample_monotonic"]:
                self._history.clear()
            if (force or not self._history or
                    stamp-self._history[-1]["sample_monotonic"] >= .01-1e-9):
                self._history.append(row)
            while self._history and stamp-self._history[0]["sample_monotonic"] > 5.:
                self._history.popleft()
        return copy.deepcopy(row)

    def fault(self, kind, reason, *, sample=None, joint=None, threshold_rad=None,
              threshold_rad_s=None, context=None):
        with self._lock:
            if self._latched:
                return copy.deepcopy(self._last_fault)
            trigger = sample or (self._history[-1] if self._history else {})
            q = trigger.get("positions", {}).get(joint)
            target = trigger.get("commanded_positions", {}).get(joint)
            dq = trigger.get("velocities", {}).get(joint)
            error = target-q if q is not None and target is not None else None
            command = trigger.get("shoulder_command")
            history = list(self._history)
            stamp = trigger.get("sample_monotonic", self.clock())
            persistence = dict(status="pending" if self.directory is not None else "disabled",
                               path=None, error=None)
            summary = dict(
                id=uuid.uuid4().hex, kind=str(kind), reason=str(reason),
                captured_at_utc=datetime.now(timezone.utc).isoformat(),
                sample_monotonic=stamp, joint=joint, q_rad=q,
                commanded_q_rad=target, dq_rad_s=dq,
                error_rad=abs(error) if error is not None else None,
                signed_error_rad=error, threshold_rad=_number(threshold_rad),
                threshold_rad_s=_number(threshold_rad_s),
                shoulder_command=copy.deepcopy(command),
                availability=dict(tau_est="unavailable", temperature="unavailable",
                                  shoulder_command="available" if command is not None else "unavailable"),
                tau_est_nm=None, temperature_c=None,
                history_sample_count=len(history),
                history_duration_s=(history[-1]["sample_monotonic"]-history[0]["sample_monotonic"]
                                    if history else 0.),
                persistence=persistence)
            self._latched = True
            self._last_fault = summary
            if self.directory is not None:
                event = dict(schema_version=1, last_fault=copy.deepcopy(summary), history=history,
                             trigger_sample=copy.deepcopy(trigger),
                             state_boundaries=copy.deepcopy(list(self._boundaries)),
                             context=copy.deepcopy(context or {}),
                             evidence_note="Receive-time snapshots, not hardware-synchronized samples. "
                                           "Motor16 command gains and feedforward are not measured torque.")
                try:
                    self._queue.put_nowait(event)
                except queue.Full:
                    summary["persistence"] = dict(status="error", path=None,
                                                  error="diagnostic persistence queue is full")
            return copy.deepcopy(summary)

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._last_fault)

    def _write_event(self, event):
        # This method is called exclusively by the background writer.
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.directory / ("fault-" + event["last_fault"]["id"] + ".json")
        temporary = path.with_suffix(".pending")
        payload = dict(event, last_fault=copy.deepcopy(event["last_fault"]))
        payload["last_fault"]["persistence"] = dict(status="saved", path=str(path), error=None)
        fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(str(temporary), str(path))
        except Exception:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise
        return str(path)

    def _persist_loop(self):
        while not self._closing.is_set() or not self._queue.empty():
            try:
                event = self._queue.get(timeout=.05)
            except queue.Empty:
                continue
            try:
                path = self._write_event(event)
                result = dict(status="saved", path=path, error=None)
            except Exception as exc:
                result = dict(status="error", path=None, error=str(exc))
            with self._lock:
                if self._last_fault and self._last_fault["id"] == event["last_fault"]["id"]:
                    self._last_fault["persistence"] = result
            self._queue.task_done()

    def close(self):
        self._closing.set()
        if self._worker is not None:
            self._worker.join(timeout=1.)
