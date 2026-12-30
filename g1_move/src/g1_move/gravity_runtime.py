"""Explicitly prepared, same-host dynamics worker for the control service.

Preparation is a blocking administrative operation, called outside the robot
lock. Predictions never launch a worker. Invalidating a session revokes its
results immediately and reaps only its owned process in the background.
"""
import copy
import json
from pathlib import Path
import threading
import time

from .gravity_ipc import GravityProcessProvider
from .support_transfer import _context


_CONFIG_FIELDS = {"worker_python", "worker_script", "bundle", "runtime"}


def load_gravity_runtime_config(path_or_dict):
    """Read four explicit local paths; no shell expansion or executable lookup."""
    value = (copy.deepcopy(path_or_dict) if isinstance(path_or_dict, dict)
             else json.loads(Path(path_or_dict).read_text()))
    if not isinstance(value, dict) or set(value) != _CONFIG_FIELDS:
        raise ValueError("gravity runtime requires worker_python, worker_script, bundle, runtime")
    for key in _CONFIG_FIELDS:
        if key == "runtime" and value[key] is None:
            continue
        if not isinstance(value[key], str) or not Path(value[key]).is_absolute():
            raise ValueError("gravity runtime " + key + " must be an absolute path")
    return value


class GravityRuntime:
    """Own prepared providers across explicit session changes, without retries."""

    def __init__(self, config, *, provider_factory=GravityProcessProvider):
        self.config = load_gravity_runtime_config(config)
        self.argv = [self.config["worker_python"], "-B", self.config["worker_script"],
                     "--bundle", self.config["bundle"]]
        if self.config["runtime"] is not None:
            self.argv += ["--runtime", self.config["runtime"]]
        self._factory = provider_factory
        self._condition = threading.Condition()
        self._generation = 0
        self._provider = None
        self._context = None
        self._pending = set()
        self._cleanup = set()
        self._cleanup_errors = []
        self._predicting = 0
        self._closed = self._broken = False
        self._error = None
        self._metadata = {}

    def _paths(self):
        for key in ("worker_python", "worker_script"):
            if not Path(self.config[key]).is_file():
                raise ValueError("gravity runtime file is missing: " + self.config[key])
        for key in ("bundle", "runtime"):
            path = self.config[key]
            if path is not None and not Path(path).is_dir():
                raise ValueError("gravity runtime directory is missing: " + path)

    def _snapshot_locked(self):
        return dict(prepared=self._provider is not None and not self._broken and not self._closed,
                    preparing=self._generation in self._pending,
                    context=copy.deepcopy(self._context), error=self._error,
                    broken=self._broken, closed=self._closed,
                    pid=self._metadata.get("pid"), startup_ms=self._metadata.get("startup_ms"),
                    worker_id=self._metadata.get("worker_id"),
                    backend=self._metadata.get("backend"), python=self._metadata.get("python"),
                    pending_startups=len(self._pending), cleanup_pending=len(self._cleanup),
                    cleanup_errors=list(self._cleanup_errors),
                    hard_realtime_guaranteed=False)

    def snapshot(self):
        """Return cached metadata; no subprocess reads, waits or model work."""
        with self._condition:
            return self._snapshot_locked()

    def _reap_locked(self, provider):
        if provider is None or provider in self._cleanup:
            return
        self._cleanup.add(provider)

        def reap():
            try:
                provider.close()
            except Exception as exc:
                with self._condition:
                    self._cleanup_errors.append(type(exc).__name__ + ": " + str(exc))
            finally:
                with self._condition:
                    self._cleanup.discard(provider)
                    self._condition.notify_all()

        threading.Thread(target=reap, name="gravity-worker-cleanup", daemon=True).start()

    def prepare(self, context):
        """Explicitly start/load a worker outside control locks, then publish it.

        A cancelled startup may finish loading, but its provider is never made
        available and is closed. A later prepare cannot be overwritten by it.
        """
        context = _context(context)
        self._paths()
        with self._condition:
            if self._closed:
                raise RuntimeError("gravity runtime is closed")
            if self._predicting:
                raise RuntimeError("cannot prepare while a gravity prediction is in progress")
            if self._generation in self._pending:
                raise RuntimeError("gravity preparation already in progress")
            reusable = self._provider if context == self._context and not self._broken else None
            reuse_generation = self._generation
        if reusable is not None:
            metadata = reusable.snapshot()
            with self._condition:
                if (self._closed or self._generation != reuse_generation
                        or self._provider is not reusable):
                    raise RuntimeError("gravity preparation invalidated during readiness check")
                if self._predicting:
                    raise RuntimeError("cannot prepare while a gravity prediction is in progress")
                if (not metadata.get("closed") and not metadata.get("broken")
                        and metadata.get("returncode") is None):
                    return self._snapshot_locked()
        with self._condition:
            if (self._closed or self._predicting or self._generation in self._pending
                    or self._generation != reuse_generation):
                raise RuntimeError("gravity preparation cannot start in the current state")
            self._generation += 1
            generation = self._generation
            self._reap_locked(self._provider)
            self._provider = None
            self._context = context
            self._metadata = {}
            self._broken, self._error = False, None
            self._pending.add(generation)
        provider = None
        try:
            provider = self._factory(list(self.argv), context=context,
                                     startup_timeout_s=10., request_timeout_s=.05, max_age_s=.1)
            metadata = provider.snapshot()
            if (metadata.get("broken") or metadata.get("closed")
                    or metadata.get("returncode") is not None):
                raise RuntimeError("prepared gravity worker is already closed or broken")
            with self._condition:
                if self._closed or generation != self._generation:
                    raise RuntimeError("gravity preparation was invalidated")
                self._provider = provider
                self._metadata = {key: metadata.get(key) for key in
                                  ("pid", "startup_ms", "worker_id", "backend", "python")}
                provider = None
                self._pending.discard(generation)
                return self._snapshot_locked()
        except Exception as exc:
            with self._condition:
                if generation == self._generation and not self._closed:
                    self._broken = True
                    self._error = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            with self._condition:
                self._pending.discard(generation)
                self._reap_locked(provider)
                self._condition.notify_all()

    def predict(self, state, context):
        context = _context(context)
        with self._condition:
            if self._closed or self._broken or self._provider is None:
                raise RuntimeError("gravity runtime is not prepared; explicit prepare is required")
            if context != self._context:
                raise ValueError("gravity runtime prepared context does not match prediction")
            if self._predicting:
                raise RuntimeError("gravity prediction already in progress")
            provider, generation = self._provider, self._generation
            self._predicting += 1
        try:
            packet = provider(state=state, context=context)
            with self._condition:
                if self._closed or generation != self._generation or self._provider is not provider:
                    raise RuntimeError("gravity prediction was invalidated")
            return packet
        except Exception as exc:
            with self._condition:
                if generation == self._generation and self._provider is provider:
                    self._broken = True
                    self._error = type(exc).__name__ + ": " + str(exc)
                    self._provider = None
                    self._reap_locked(provider)
            raise
        finally:
            with self._condition:
                self._predicting -= 1
                self._condition.notify_all()

    def __call__(self, *, state, context):
        return self.predict(state, context)

    def invalidate(self, reason="gravity session invalidated"):
        """Revoke immediately; process shutdown never waits under caller locks."""
        with self._condition:
            self._generation += 1
            self._error = str(reason)
            self._reap_locked(self._provider)
            self._provider = None
            return self._snapshot_locked()

    def close(self, timeout_s=12.):
        """At service exit, wait outside control locks for owned startup/cleanup."""
        deadline = time.monotonic() + timeout_s
        with self._condition:
            if not self._closed:
                self._closed = True
                self._generation += 1
                self._reap_locked(self._provider)
                self._provider = None
                self._condition.notify_all()
            while self._pending or self._cleanup or self._predicting:
                remaining = deadline - time.monotonic()
                if remaining <= 0.:
                    raise TimeoutError("gravity runtime cleanup exceeded shutdown deadline")
                self._condition.wait(remaining)
            if self._cleanup_errors:
                raise RuntimeError("gravity runtime cleanup failed: " + "; ".join(self._cleanup_errors))
