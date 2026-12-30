import importlib.util
from pathlib import Path
from types import SimpleNamespace
from test_teleop_board import board

def test_live_snapshot_does_not_build_controller_detail(board):
    b, _ = board
    b._precision._run_id = "current"
    b._precision._events = [{"run_id":"old", "event":"restored"},
                            {"run_id":"current", "event":"ready_to_restore"}]
    full = b.snapshot()
    def forbidden():
        raise AssertionError("live snapshot built controller detail")
    b._precision._controller = SimpleNamespace(snapshot=forbidden)
    live = b.snapshot(precision_detail=False)
    assert live["snapshot_detail"] == "live"
    for k in ("positions", "epoch", "holding", "feedback_fresh", "precision_profile"):
        assert live[k] == full[k]
    for k in ("active", "phase", "reason", "run_id", "requires_recovery",
              "commits", "hold_sync_commits", "compensation_updates"):
        assert live["precision_experiment"][k] == full["precision_experiment"][k]
    assert "candidate" not in live["precision_experiment"]
    assert "last_raw_interval_check" not in live["precision_experiment"]
    assert live["precision_experiment"]["events"] == [full["precision_experiment"]["events"][1]]
    live["precision_experiment"]["events"][0]["event"] = "changed"
    assert b._precision._events[-1]["event"] == "ready_to_restore"

def test_terminal_detail_once_and_no_cross_run_or_active_fetch():
    path = Path(__file__).parents[1] / "tools/capture_shoulder_trace.py"
    spec = importlib.util.spec_from_file_location("capture_live_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls, saved = [], []
    state = {"precision_experiment":{"run_id":"current", "active":False},
             "snapshot_detail":"full"}
    class Client:
        def request(self, path):
            calls.append(path)
            return state
    client = Client()
    observed = {"precision_experiment":{"run_id":"current", "active":False}}
    result = module.capture_terminal_detail(client, observed, saved.append)
    assert result["status"] == "saved" and calls == ["/state"] and len(saved) == 1
    observed["precision_experiment"]["run_id"] = "other"
    assert module.capture_terminal_detail(client, observed, saved.append)["status"] == "skipped"
    assert len(saved) == 1
    observed["precision_experiment"]["active"] = True
    before = len(calls)
    assert module.capture_terminal_detail(client, observed, saved.append)["status"] == "skipped"
    assert len(calls) == before
    observed["precision_experiment"]["active"] = False
    def fail(path):
        raise RuntimeError("isolated detail failure")
    client.request = fail
    result = module.capture_terminal_detail(client, observed, saved.append)
    assert result["detail_fetch_error"] == "isolated detail failure"
