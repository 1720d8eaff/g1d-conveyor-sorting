"""Check the private workload lifecycle, without a worker, DDS or robot."""
import importlib.util
from pathlib import Path
import sys
import time

from g1_move.joints import UPPER_JOINTS


def test_synthetic_workload_reads_writes_records_and_closes_its_threads():
    tools = Path(__file__).resolve().parents[1] / "tools"
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location(
            "gravity_concurrency_benchmark", tools / "benchmark_gravity_ipc_concurrency.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(tools))
    pose = dict(pose_id="synthetic", joint_positions=dict.fromkeys(UPPER_JOINTS, .1))
    load = module.SyntheticConcurrentLoad([pose])
    try:
        load.start()
        time.sleep(.12)
        load.check()
        state = load.snapshot_state()
        assert state["measured_robot_state"] is False
        assert state["execution_allowed"] is False
        assert state["positions"] == pose["joint_positions"]
    finally:
        load.close()
    report = load.snapshot()
    assert all(report["counters"][name] > 0 for name in
               ("samples", "recorded_rows", "recorded_bytes", "http_reads", "http_writes"))
    assert report["http"]["host"] == "127.0.0.1"
    assert report["existing_services_contacted"] is False
    assert report["dds_connected"] is False
    assert report["threads_alive"] == []
    assert report["errors"] == []
