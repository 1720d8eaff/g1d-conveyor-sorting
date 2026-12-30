"""Prepared runtime lifecycle races using owned fake workers, without hardware."""
import copy
import threading

import pytest

from g1_move.gravity_runtime import GravityRuntime, load_gravity_runtime_config


CONTEXT = dict(epoch=1, model_revision="candidate", payload_revision="empty")


@pytest.fixture
def config(tmp_path):
    python = tmp_path / "python"
    script = tmp_path / "gravity_worker.py"
    python.touch()
    script.touch()
    return dict(worker_python=str(python), worker_script=str(script),
                bundle=str(tmp_path), runtime=None)


class Worker:
    def __init__(self, *, context, predict_started=None, predict_release=None,
                 close_started=None, close_release=None, predict_error=None):
        self.context = copy.deepcopy(context)
        self.predict_started, self.predict_release = predict_started, predict_release
        self.close_started, self.close_release = close_started, close_release
        self.predict_error = predict_error
        self.closed = self.broken = False
        self.snapshot_calls = self.close_calls = self.predict_calls = 0

    def snapshot(self):
        self.snapshot_calls += 1
        return dict(pid=100 + self.context["epoch"], startup_ms=837.,
                    worker_id="fake", backend="fake", python="3.11",
                    closed=self.closed, broken=self.broken)

    def __call__(self, *, state, context):
        self.predict_calls += 1
        if self.predict_started:
            self.predict_started.set()
        if self.predict_release:
            assert self.predict_release.wait(3.)
        if self.predict_error:
            raise self.predict_error
        # Deliberately returns a late value after close to exercise the wrapper.
        return dict(context=context, sample=state["sample"])

    def close(self):
        self.close_calls += 1
        self.closed = True
        if self.close_started:
            self.close_started.set()
        if self.predict_release:
            self.predict_release.set()
        if self.close_release:
            assert self.close_release.wait(3.)


def launch(call):
    result = {}

    def run():
        try:
            result["value"] = call()
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def finish(thread):
    thread.join(3.)
    assert not thread.is_alive()


def test_prepare_is_explicit_reuses_healthy_context_and_snapshot_is_cached(config):
    workers, calls = [], []

    def factory(argv, **kwargs):
        calls.append((argv, kwargs))
        worker = Worker(context=kwargs["context"])
        workers.append(worker)
        return worker

    runtime = GravityRuntime(config, provider_factory=factory)
    with pytest.raises(RuntimeError, match="explicit prepare"):
        runtime(state={"sample": 1}, context=CONTEXT)
    assert not workers
    assert runtime.prepare(CONTEXT)["prepared"]
    assert runtime.prepare(CONTEXT)["startup_ms"] == 837.
    assert len(workers) == 1
    assert calls[0][0] == [config["worker_python"], "-B", config["worker_script"],
                           "--bundle", config["bundle"]]
    count = workers[0].snapshot_calls
    assert runtime.snapshot()["context"] == CONTEXT
    assert runtime.snapshot()["prepared"]
    assert workers[0].snapshot_calls == count
    with pytest.raises(ValueError, match="context"):
        runtime(state={"sample": 1}, context=dict(CONTEXT, epoch=2))
    assert runtime(state={"sample": 1}, context=CONTEXT)["sample"] == 1
    runtime.close()
    assert workers[0].closed and workers[0].close_calls == 1


def test_cancelled_startup_cannot_overwrite_new_epoch_and_old_worker_is_reaped(config):
    entered, release = threading.Event(), threading.Event()
    workers = {}

    def factory(argv, **kwargs):
        epoch = kwargs["context"]["epoch"]
        if epoch == 1:
            entered.set()
            assert release.wait(3.)
        worker = Worker(context=kwargs["context"])
        workers[epoch] = worker
        return worker

    runtime = GravityRuntime(config, provider_factory=factory)
    thread, result = launch(lambda: runtime.prepare(CONTEXT))
    assert entered.wait(1.)
    assert runtime.snapshot()["preparing"]
    assert not runtime.invalidate("STOP during startup")["prepared"]
    assert runtime.prepare(dict(CONTEXT, epoch=2))["context"]["epoch"] == 2
    release.set()
    finish(thread)
    assert isinstance(result.get("error"), RuntimeError)
    assert runtime.snapshot()["context"]["epoch"] == 2
    assert runtime.snapshot()["prepared"] and not runtime.snapshot()["broken"]
    runtime.close()
    assert workers[1].closed and workers[2].closed
    assert workers[1].close_calls == workers[2].close_calls == 1


def test_stop_revokes_predict_before_async_cleanup_and_prepare_cannot_replace_inflight(config):
    started, release = threading.Event(), threading.Event()
    closing, finish_close = threading.Event(), threading.Event()
    worker = Worker(context=CONTEXT, predict_started=started, predict_release=release,
                    close_started=closing, close_release=finish_close)
    runtime = GravityRuntime(config, provider_factory=lambda *args, **kwargs: worker)
    runtime.prepare(CONTEXT)
    thread, result = launch(lambda: runtime(state={"sample": 1}, context=CONTEXT))
    assert started.wait(1.)
    with pytest.raises(RuntimeError, match="prediction is in progress"):
        runtime.prepare(dict(CONTEXT, epoch=2))
    status = runtime.invalidate("STOP")
    assert not status["prepared"]
    assert closing.wait(1.)
    finish(thread)
    assert isinstance(result.get("error"), RuntimeError)
    assert "invalidated" in str(result["error"])
    # invalidate returned while provider.close is still waiting for this event.
    assert runtime.snapshot()["cleanup_pending"] == 1
    finish_close.set()
    runtime.close()
    assert worker.close_calls == 1


def test_startup_and_prediction_failures_latch_until_explicit_prepare(config):
    calls = []

    def factory(argv, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TimeoutError("cold startup failed")
        return Worker(context=kwargs["context"],
                      predict_error=TimeoutError("request timeout") if len(calls) == 2 else None)

    runtime = GravityRuntime(config, provider_factory=factory)
    with pytest.raises(TimeoutError, match="cold startup"):
        runtime.prepare(CONTEXT)
    assert runtime.snapshot()["broken"]
    for _ in range(2):
        with pytest.raises(RuntimeError, match="explicit prepare"):
            runtime(state={"sample": 1}, context=CONTEXT)
    assert len(calls) == 1
    runtime.prepare(CONTEXT)
    with pytest.raises(TimeoutError, match="request timeout"):
        runtime(state={"sample": 1}, context=CONTEXT)
    assert runtime.snapshot()["broken"]
    with pytest.raises(RuntimeError, match="explicit prepare"):
        runtime(state={"sample": 1}, context=CONTEXT)
    assert len(calls) == 2
    assert runtime.prepare(CONTEXT)["prepared"]
    assert len(calls) == 3
    runtime.close()


def test_same_context_prepare_does_not_reuse_provider_that_became_broken(config):
    workers = []

    def factory(argv, **kwargs):
        workers.append(Worker(context=kwargs["context"]))
        return workers[-1]

    runtime = GravityRuntime(config, provider_factory=factory)
    runtime.prepare(CONTEXT)
    workers[0].broken = True
    assert runtime.prepare(CONTEXT)["prepared"]
    assert len(workers) == 2
    runtime.close()
    assert all(worker.closed for worker in workers)


def test_close_waits_for_its_pending_startup_then_reaps_and_cannot_reopen(config):
    entered, release = threading.Event(), threading.Event()
    worker = Worker(context=CONTEXT)

    def factory(argv, **kwargs):
        entered.set()
        assert release.wait(3.)
        return worker

    runtime = GravityRuntime(config, provider_factory=factory)
    prepare_thread, prepare_result = launch(lambda: runtime.prepare(CONTEXT))
    assert entered.wait(1.)
    close_thread, close_result = launch(runtime.close)
    with runtime._condition:
        assert runtime._condition.wait_for(lambda: runtime._closed, timeout=1.)
    release.set()
    finish(prepare_thread)
    finish(close_thread)
    assert isinstance(prepare_result.get("error"), RuntimeError)
    assert "error" not in close_result
    assert worker.closed and runtime.snapshot()["closed"]
    with pytest.raises(RuntimeError, match="closed"):
        runtime.prepare(CONTEXT)


def test_config_accepts_only_explicit_paths_and_checks_resources_before_factory(config):
    with pytest.raises(ValueError, match="absolute"):
        load_gravity_runtime_config(dict(config, worker_script="worker.py"))
    with pytest.raises(ValueError, match="requires"):
        load_gravity_runtime_config(dict(config, request_timeout_s=99.))
    runtime = GravityRuntime(dict(config, worker_script=config["worker_script"] + ".missing"),
                             provider_factory=lambda *args, **kwargs: pytest.fail("factory called"))
    with pytest.raises(ValueError, match="file is missing"):
        runtime.prepare(CONTEXT)
