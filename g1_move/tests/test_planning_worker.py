"""CPU-only regression tests for real spawned planning processes."""
import json
import multiprocessing
import os
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest


class CpuPlanner:
    """Replaces only GPU computation; worker IPC and process lifetimes stay real."""

    def __init__(self, root, model):
        self.root = Path(root)
        self.calls = 0
        self.mode = model.get("_cpu_mode", "ok")
        self.stage = "idle"

    def plan(self, goal, state, scene, fixed):
        self.calls += 1
        with (self.root / "attempts.jsonl").open("a") as stream:
            stream.write(json.dumps({"pid": os.getpid(), "goal": goal}) + "\n")
        mode = goal.get("mode", self.mode)
        self.stage = goal.get("stage", "input_validation" if mode == "invalid" else "plan_pose")
        first = not (self.root / "failed_once").exists()
        if mode in ("fatal_once", "crash_once", "unknown_once") and first:
            (self.root / "failed_once").write_text("yes")
        if mode == "unknown_once" and first:
            raise RuntimeError("CUDA unknown error - this may be due to an incorrectly set up environment")
        if mode == "fatal_always" or (mode == "fatal_once" and first):
            raise RuntimeError("CUDA error: unspecified launch failure")
        if mode == "crash_always" or (mode == "crash_once" and first):
            os._exit(23)
        if mode == "invalid":
            raise ValueError("invalid test start state")
        if mode == "hang":
            time.sleep(20)
        time.sleep(goal.get("delay", 0))
        return {
            "checks": {"passed": mode != "no_solution", "category": "no_solution" if mode == "no_solution" else "ok"},
            "timing": {},
            "cpu_test": {"pid": os.getpid(), "call": self.calls,
                         "thread": threading.current_thread().name,
                         "start_method": multiprocessing.get_start_method(),
                         "payload": [state, scene, fixed]},
        }


@pytest.fixture(autouse=True)
def healthy_gpu_for_cpu_tests(monkeypatch):
    from g1_move import service
    if hasattr(service, "PlanningWorker"):
        from g1_move import gpu_health
        monkeypatch.setattr(gpu_health, "gpu_recovery_status", lambda: {
            "status": "ok", "recovery_actions": ["None"],
            "requires_system_recovery": False, "reason": "",
        })


def worker_type():
    # A missing process boundary is the initial regression, not an import error.
    from g1_move import service
    assert hasattr(service, "PlanningWorker"), "planning must run in a reusable spawned worker"
    return service.PlanningWorker


def attempts(root):
    path = root / "attempts.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_worker_reuses_spawned_main_thread_and_closes_without_cuda_in_parent(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def reject_gpu_import(name, *args, **kwargs):
        if name in ("torch", "curobo", "g1_move.planner"):
            raise AssertionError("parent must not import CUDA planner")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_gpu_import)
    worker = worker_type()(tmp_path, {}, planner_factory=CpuPlanner)
    try:
        first = worker.plan({}, {"q": 1}, {"scene": 2}, {"fixed": 3})
        second = worker.plan({}, {}, {}, {})
        child = first["cpu_test"]
        assert child["pid"] != os.getpid()
        assert child["pid"] == second["cpu_test"]["pid"]
        assert child["thread"] == "MainThread"
        assert child["start_method"] == "spawn"
        assert child["payload"] == [{"q": 1}, {"scene": 2}, {"fixed": 3}]
        assert second["cpu_test"]["call"] == 2
        assert second["planning_runtime"]["recovery_count"] == 0
        pid = child["pid"]
    finally:
        worker.close()
    assert pid not in {process.pid for process in multiprocessing.active_children()}
    worker.close()
    with pytest.raises(RuntimeError, match="closed|关闭"):
        worker.plan({}, {}, {}, {})


@pytest.mark.parametrize("mode,reason", [("fatal_once", "cuda_fatal"), ("crash_once", "worker_exit")])
def test_fatal_or_exit_recomputes_only_planning_in_a_fresh_process(tmp_path, mode, reason):
    with worker_type()(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        result = worker.plan({"mode": mode}, {}, {}, {})
        recorded = attempts(tmp_path)
        assert len(recorded) == 2
        assert recorded[0]["pid"] != recorded[1]["pid"]
        runtime = result["planning_runtime"]
        assert runtime["worker_pid"] == recorded[1]["pid"]
        assert runtime["worker_pids"] == [row["pid"] for row in recorded]
        assert runtime["recovery_count"] == 1
        assert runtime["recoveries"][0]["reason"] == reason
        if reason == "cuda_fatal":
            log = Path(runtime["log_path"]).read_text()
            assert "Traceback (most recent call last)" in log
            assert "unspecified launch failure" in log


@pytest.mark.parametrize("mode", ["fatal_always", "crash_always"])
def test_repeated_runtime_failure_stops_after_one_recovery_and_reaps_children(tmp_path, mode):
    worker = worker_type()(tmp_path, {}, planner_factory=CpuPlanner)
    try:
        with pytest.raises(RuntimeError) as caught:
            worker.plan({"mode": mode}, {}, {}, {})
        recorded = attempts(tmp_path)
        assert len(recorded) == 2
        assert len({row["pid"] for row in recorded}) == 2
        assert caught.value.runtime["recovery_count"] == 1
        assert caught.value.category == "planner_runtime"
        assert not ({row["pid"] for row in recorded} & {p.pid for p in multiprocessing.active_children()})
    finally:
        worker.close()


def test_ordinary_no_solution_does_not_restart_or_retry(tmp_path):
    with worker_type()(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        result = worker.plan({"mode": "no_solution"}, {}, {}, {})
        following = worker.plan({}, {}, {}, {})
        assert result["checks"]["passed"] is False
        assert result["checks"]["category"] == "no_solution"
        assert result["planning_runtime"]["recovery_count"] == 0
        assert result["cpu_test"]["pid"] == following["cpu_test"]["pid"]
        assert len(attempts(tmp_path)) == 2


def test_non_cuda_exception_is_logged_but_not_retried(tmp_path):
    with worker_type()(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        with pytest.raises(RuntimeError, match="invalid test start state") as caught:
            worker.plan({"mode": "invalid"}, {}, {}, {})
        following = worker.plan({}, {}, {}, {})
        assert len(attempts(tmp_path)) == 2
        assert caught.value.runtime["worker_pid"] == following["cpu_test"]["pid"]
        assert caught.value.runtime["recovery_count"] == 0


def test_timeout_is_bounded_and_reaps_both_workers(tmp_path):
    worker = worker_type()(tmp_path, {}, planner_factory=CpuPlanner, timeout_sec=1)
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="timeout|超时") as caught:
            worker.plan({"mode": "hang"}, {}, {}, {})
        assert time.monotonic() - started < 8
        assert caught.value.runtime["recovery_count"] == 1
        assert caught.value.runtime["recoveries"][0]["reason"] == "worker_timeout"
        assert not (set(caught.value.runtime["worker_pids"]) & {p.pid for p in multiprocessing.active_children()})
    finally:
        worker.close()


def test_suspend_change_rebuilds_before_using_cached_cuda_graphs(tmp_path, monkeypatch):
    Worker = worker_type()
    from g1_move import planning_worker
    offset = [10.0]
    monkeypatch.setattr(planning_worker, "suspend_clock_offset", lambda: offset[0])
    with Worker(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        before = worker.plan({}, {}, {}, {})
        offset[0] += 60
        after = worker.plan({}, {}, {}, {})
        assert before["cpu_test"]["pid"] != after["cpu_test"]["pid"]
        assert after["cpu_test"]["call"] == 1
        assert after["planning_runtime"]["recoveries"][0]["reason"] == "system_resumed"
        assert after["planning_runtime"]["recovery_count"] == 1
        assert len(attempts(tmp_path)) == 2


def test_concurrent_callers_receive_their_own_result_and_share_one_worker(tmp_path):
    with worker_type()(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker.plan, {"delay": 0.05}, {"caller": n}, {}, {}) for n in (1, 2)]
            results = [f.result() for f in futures]
        assert [r["cpu_test"]["payload"][0] for r in results] == [{"caller": 1}, {"caller": 2}]
        assert len({r["cpu_test"]["pid"] for r in results}) == 1
        assert sorted(r["cpu_test"]["call"] for r in results) == [1, 2]


def test_required_gpu_reboot_fails_before_spawning_or_retrying(tmp_path, monkeypatch):
    Worker = worker_type()
    from g1_move import gpu_health
    monkeypatch.setattr(gpu_health, "gpu_recovery_status", lambda: {
        "status": "recovery_required", "recovery_actions": ["Reboot"],
        "requires_system_recovery": True, "reason": "GPU requires system reboot",
    })
    with Worker(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        with pytest.raises(RuntimeError, match="reboot") as caught:
            worker.plan({}, {}, {}, {})
        runtime = caught.value.runtime
        assert runtime["worker_pid"] is None
        assert runtime["worker_pids"] == []
        assert runtime["recovery_count"] == 0
        assert runtime["failure_reason"] == "system_recovery_required"
        assert attempts(tmp_path) == []


def test_driver_reboot_after_fatal_error_prevents_second_spawn(tmp_path, monkeypatch):
    Worker = worker_type()
    from g1_move import gpu_health
    reports = iter([{"requires_system_recovery": False}, {
        "requires_system_recovery": True, "reason": "GPU requires system reboot",
        "recovery_actions": ["Reboot"], "status": "recovery_required",
    }])
    monkeypatch.setattr(gpu_health, "gpu_recovery_status", lambda: next(reports))
    with Worker(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        with pytest.raises(RuntimeError, match="reboot") as caught:
            worker.plan({"mode": "fatal_always"}, {}, {}, {})
        assert len(attempts(tmp_path)) == 1
        assert caught.value.runtime["recovery_count"] == 0
        assert caught.value.runtime["failure_reason"] == "system_recovery_required"


def test_cuda_unknown_error_without_colon_recovers_in_fresh_process(tmp_path):
    with worker_type()(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        result = worker.plan({"mode": "unknown_once"}, {}, {}, {})
        assert len(attempts(tmp_path)) == 2
        assert len(set(result["planning_runtime"]["worker_pids"])) == 2
        assert result["planning_runtime"]["recoveries"][0]["reason"] == "cuda_fatal"


@pytest.mark.parametrize("stage,category", [
    ("input_validation", "invalid_request"), ("start_feasibility", "invalid_request"),
    ("interpolation_and_retime", "trajectory_validation"), ("sampled_validation", "trajectory_validation"),
])
def test_value_error_category_distinguishes_input_from_runtime_failure(tmp_path, stage, category):
    with worker_type()(tmp_path, {}, planner_factory=CpuPlanner) as worker:
        with pytest.raises(RuntimeError, match="invalid test start state") as caught:
            worker.plan({"mode": "invalid", "stage": stage}, {}, {}, {})
        assert caught.value.category == category
        assert caught.value.stage == stage
        assert caught.value.runtime["recovery_count"] == 0
        assert len(attempts(tmp_path)) == 1
