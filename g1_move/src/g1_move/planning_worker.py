"""Persistent, spawned CUDA planning process; its protocol has no execution action."""
from __future__ import annotations

import atexit
import copy
from contextlib import redirect_stderr, redirect_stdout
import math
import multiprocessing
import os
from pathlib import Path
import threading
import time
import traceback


class PlanningWorkerError(RuntimeError):
    category = "planner_runtime"

    def __init__(self, message, runtime, *, error_type="RuntimeError", stage=None,
                 category="planner_runtime"):
        super().__init__(message)
        self.runtime = runtime
        self.error_type = error_type
        self.stage = stage
        self.category = category


def suspend_clock_offset():
    """Linux boottime includes suspend; monotonic time does not."""
    if not hasattr(time, "CLOCK_BOOTTIME"):
        return None
    return time.clock_gettime(time.CLOCK_BOOTTIME) - time.monotonic()


def _fatal_cuda_error(exc):
    message = str(exc).lower()
    markers = (
        "unspecified launch failure", "illegal memory access", "device-side assert",
        "context is destroyed", "context has been destroyed", "cuda error: unknown error",
        "cuda unknown error",
        "cuda error: initialization error", "cuda-capable device(s) is/are busy or unavailable",
        "all cuda-capable devices are busy or unavailable", "cuda driver error",
        "cuda 不可用", "driver shutting down",
    )
    return any(marker in message for marker in markers)


def _worker_main(connection, root, model, planner_factory, log_path):
    """All planner construction and CUDA calls stay on this process's main thread."""
    planner = None
    with open(log_path, "a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(f"planning worker started pid={os.getpid()}", flush=True)
        try:
            while True:
                try:
                    request = connection.recv()
                except EOFError:
                    break
                if request is None:
                    break
                try:
                    if planner is None:
                        if planner_factory is None:
                            from .planner import CuroboPlanner
                            planner_factory = CuroboPlanner
                        planner = planner_factory(root, model)
                    result = planner.plan(*request)
                    if not isinstance(result, dict):
                        raise TypeError("planner result must be a dictionary")
                    connection.send({"result": result})
                except Exception as exc:
                    fatal = _fatal_cuda_error(exc)
                    stage = getattr(planner, "stage", "initialize")
                    category = "planner_runtime"
                    if isinstance(exc, ValueError):
                        if stage in ("input_validation", "start_feasibility"):
                            category = "invalid_request"
                        elif stage in ("interpolation_and_retime", "sampled_validation"):
                            category = "trajectory_validation"
                    print(f"planning exception pid={os.getpid()} stage={stage} fatal={fatal}", flush=True)
                    traceback.print_exc(file=log)
                    log.flush()
                    try:
                        connection.send({"error": str(exc), "error_type": type(exc).__name__,
                                         "fatal": fatal, "stage": stage, "category": category})
                    finally:
                        if fatal:
                            # Do not synchronize, destroy graphs, empty cache, or inspect
                            # tensors in a failed CUDA context. Process exit releases it.
                            connection.close()
                            os._exit(1)
        finally:
            connection.close()
            gpu_planner = getattr(planner, "planner", None)
            if gpu_planner is not None:
                try:
                    gpu_planner.destroy()
                except Exception:
                    traceback.print_exc(file=log)


class PlanningWorker:
    """Serialize pure planning requests; recover once in a fresh CUDA process."""

    def __init__(self, root, model, *, timeout_sec=300.0, planner_factory=None):
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("planning worker timeout must be positive and finite")
        self.root = Path(root).resolve()
        self.model = copy.deepcopy(model)
        self.timeout_sec = float(timeout_sec)
        self._planner_factory = planner_factory
        self._context = multiprocessing.get_context("spawn")
        self._process = None
        self._connection = None
        self._lock = threading.RLock()
        self._closed = False
        self._suspend_offset = None
        self.log_path = self.root / "runs" / "planning_worker.log"
        atexit.register(self.close)

    def _log(self, message):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as log:
            log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} parent_pid={os.getpid()} {message}\n")

    def _start(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        parent, child = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main,
            args=(child, str(self.root), self.model, self._planner_factory, str(self.log_path)),
            name="g1-planning", daemon=True,
        )
        try:
            process.start()
        except BaseException:
            parent.close()
            child.close()
            process.close()
            raise
        child.close()
        self._connection = parent
        self._process = process
        self._suspend_offset = suspend_clock_offset()

    def _stop(self, *, graceful=False):
        process, connection = self._process, self._connection
        self._process = self._connection = None
        self._suspend_offset = None
        if process is None:
            return
        if graceful and process.is_alive():
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        connection.close()
        process.join(timeout=1.0 if graceful else 0.1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        if process.is_alive():
            process.kill()
            process.join(timeout=1.0)
        process.close()

    def _runtime(self):
        return {"worker_pid": None, "worker_pids": [], "recovery_count": 0,
                "recoveries": [], "log_path": str(self.log_path)}

    def _record_recovery(self, runtime, reason, pid, detail):
        runtime["recoveries"].append({"reason": reason, "worker_pid": pid, "detail": detail})
        runtime["recovery_count"] = len(runtime["recoveries"])
        self._log(f"recovery reason={reason} worker_pid={pid}: {detail}")

    def _check_health(self, runtime):
        from .gpu_health import gpu_recovery_status
        health = gpu_recovery_status()
        if health.get("requires_system_recovery"):
            self._stop()
            runtime.update(failure_reason="system_recovery_required", gpu_health=health)
            message = health.get("reason") or "GPU requires system recovery before planning"
            self._log(message)
            raise PlanningWorkerError(message, runtime, stage="gpu_health")

    def plan(self, goal, state, scene, fixed_joints):
        # This class has no transport, execute, or robot command interface.
        with self._lock:
            if self._closed:
                raise RuntimeError("planning worker is closed")
            runtime = self._runtime()
            self._check_health(runtime)

            retries = 0
            if self._process is not None:
                old_pid = self._process.pid
                offset = suspend_clock_offset()
                resumed = (offset is not None and self._suspend_offset is not None
                           and offset - self._suspend_offset > 0.5)
                if resumed or not self._process.is_alive():
                    reason = "system_resumed" if resumed else "worker_exit"
                    detail = "system suspend invalidated cached GPU resources" if resumed else "worker exited between requests"
                    self._record_recovery(runtime, reason, old_pid, detail)
                    runtime["worker_pids"].append(old_pid)
                    self._stop()
                    if not resumed:
                        retries = 1

            while True:
                if self._process is None:
                    try:
                        self._start()
                    except Exception as exc:
                        self._log(traceback.format_exc())
                        runtime["failure_reason"] = "worker_start"
                        raise PlanningWorkerError(str(exc), runtime, error_type=type(exc).__name__) from exc
                pid = self._process.pid
                runtime["worker_pid"] = pid
                if pid not in runtime["worker_pids"]:
                    runtime["worker_pids"].append(pid)
                try:
                    self._connection.send((goal, state, scene, fixed_joints))
                    if not self._connection.poll(self.timeout_sec):
                        failure = {"error": f"规划工作进程超时（{self.timeout_sec:g} 秒）", "error_type": "TimeoutError"}
                        reason = "worker_timeout"
                    else:
                        response = self._connection.recv()
                        if "result" in response:
                            result = response["result"]
                            result["planning_runtime"] = runtime
                            return result
                        failure = response
                        if not response.get("fatal"):
                            raise PlanningWorkerError(response["error"], runtime,
                                                      error_type=response["error_type"], stage=response.get("stage"),
                                                      category=response.get("category", "planner_runtime"))
                        reason = "cuda_fatal"
                except (BrokenPipeError, EOFError, OSError) as exc:
                    self._process.join(timeout=0.1)
                    failure = {"error": f"规划工作进程意外退出（exitcode={self._process.exitcode}）", "error_type": type(exc).__name__}
                    reason = "worker_exit"
                    self._log(traceback.format_exc())

                self._stop()
                self._log(f"failure reason={reason} worker_pid={pid}: {failure['error']}")
                runtime["last_failure"] = {"reason": reason, "message": failure["error"],
                                           "worker_pid": pid, "stage": failure.get("stage")}
                if retries >= 1:
                    runtime["failure_reason"] = reason
                    raise PlanningWorkerError(f"规划工作进程重启一次后仍失败：{failure['error']}", runtime,
                                              error_type=failure["error_type"], stage=failure.get("stage"))
                self._check_health(runtime)
                self._record_recovery(runtime, reason, pid, failure["error"])
                retries += 1

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            self._stop(graceful=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
