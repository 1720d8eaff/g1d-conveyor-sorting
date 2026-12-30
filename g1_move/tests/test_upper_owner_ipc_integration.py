"""Real local Pinocchio process -> owner -> CAS; feedback/publisher are synthetic."""
import copy
import json
import os
from pathlib import Path
import platform
import sys
import time

import pytest

from g1_move.gravity_ipc import GravityProcessProvider
from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.model import load_model
from test_upper_precision_owner import LEFT, UpperHarness


ROOT = Path(__file__).resolve().parents[1]


class WallClock:
    """Real same-host monotonic time, including Harness.push's explicit delay."""

    def __call__(self):
        return time.monotonic()

    @property
    def now(self):
        return time.monotonic()

    @now.setter
    def now(self, target):
        remaining = target - time.monotonic()
        if remaining > 0.:
            time.sleep(remaining)


def distribution(values):
    ordered = sorted(values)

    def percentile(fraction):
        index = (len(ordered) - 1) * fraction
        lower = int(index)
        return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)]
                                 - ordered[lower]) * (index - lower)

    return dict(count=len(ordered), p50_ms=percentile(.5), p95_ms=percentile(.95),
                p99_ms=percentile(.99), max_ms=ordered[-1])


def test_real_local_gravity_process_owner_cas_and_late_stop():
    worker_python = ROOT / ".venv-dynamics/bin/python"
    if not worker_python.exists():
        pytest.skip("Existing local dynamics interpreter is unavailable")
    model = load_model(ROOT, group="upper_body")
    assert model["payload"] is None
    context = dict(epoch=7, model_revision=model["model_id"],
                   payload_revision="candidate_RH56H1_no_object_unverified")
    provider = GravityProcessProvider(
        [str(worker_python), "-B", str(ROOT / "tools/gravity_worker.py"),
         "--project-root", str(ROOT)], context=context)
    tick_ms, tick_phases, manual_ms = [], [], {}
    with provider:
        now = time.monotonic()
        initial_state = dict(sample_monotonic=now, now_monotonic=now,
            positions={n: .05 if n == LEFT else .1 for n in UPPER_JOINTS},
            velocities=dict.fromkeys(UPPER_JOINTS, 0.))
        initial_packet = provider(state=initial_state, context=context)
        initial_gravity = initial_packet["gravity_nm"][LEFT]

        h = UpperHarness(clock=WallClock())
        h.spec["context"] = context
        h.spec["ki_by_joint"] = {LEFT: 0.}
        nominal_q = .05 + (initial_gravity + .1) / 40.
        h.writer.update_targets({MOTOR_INDICES[LEFT]: nominal_q})
        h.owner.policy._spec = copy.deepcopy(h.spec)
        h.strategy.gravity_provider = provider
        original_commands = h.writer.get_joint_command_snapshot()["commands"]
        real_tick = h.owner.tick

        def timed_tick(*args, **kwargs):
            active = h.owner.active
            started = time.perf_counter()
            result = real_tick(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - started) * 1000.
            if active:
                tick_ms.append(elapsed_ms)
                tick_phases.append(result["phase"])
            return result

        h.owner.tick = timed_tick
        ready = h.to_ready()
        assert ready["candidate"]["commands"][LEFT]["q"] == pytest.approx(.05)
        assert ready["candidate"]["commands"][LEFT]["tau"] == pytest.approx(initial_gravity + .1)
        assert h.owner._controller.last_gravity["positions"] == initial_state["positions"]
        h.owner.request_tracking(h.request())
        for _ in range(5):
            out = h.push()
            assert out["active"], out["reason"]
        assert out["candidate"]["commands"][LEFT]["q"] > .05
        assert not out["candidate"]["integral_enabled"]

        waist = "torso_Joint"

        def waist_at(value):
            return lambda msg: setattr(msg.motor_state[MOTOR_INDICES[waist]], "q", value)

        captured = h.push(change=waist_at(.102), observe=False)
        started = time.perf_counter()
        ticket = h.owner.prepare_step()
        manual_ms["prepare_ms"] = (time.perf_counter() - started) * 1000.
        assert ticket is not None
        packet = copy.deepcopy(h.owner._pending["candidate"].last_gravity)
        assert packet["sample_monotonic"] == captured["sample_monotonic"]
        assert packet["positions"][waist] == .102
        assert packet["gravity_nm"][LEFT] != initial_gravity
        newer = h.push(.005, change=waist_at(.103), observe=False)
        assert newer["sample_monotonic"] > captured["sample_monotonic"]
        before_commit = h.writer.get_joint_command_snapshot()
        started = time.perf_counter()
        accepted = h.owner.commit_step(ticket)
        manual_ms["commit_ms"] = (time.perf_counter() - started) * 1000.
        assert accepted["active"], accepted["reason"]
        assert h.writer.get_joint_command_snapshot()["generation"] > before_commit["generation"]
        # A newer callback must not relabel the already computed packet.
        assert h.owner._controller.last_gravity == packet
        out = h.push(change=waist_at(.103))
        assert out["active"], out["reason"]
        refreshed_packet = copy.deepcopy(h.owner._controller.last_gravity)
        assert refreshed_packet["positions"][waist] == .103
        assert refreshed_packet["sample_monotonic"] > packet["sample_monotonic"]
        assert refreshed_packet["gravity_nm"][LEFT] != packet["gravity_nm"][LEFT]
        assert out["candidate"]["initial_residual_bias_nm"][LEFT] == pytest.approx(.1)
        assert out["candidate"]["current_residual_bias_nm"][LEFT] == pytest.approx(.1)
        for name in UPPER_JOINTS:
            if name != LEFT:
                assert h.writer.get_joint_command_snapshot()["commands"][name] == original_commands[name]
        assert h.writer.get_joint_command_snapshot()["commands"][LEFT] != original_commands[LEFT]
        assert not h.publisher.frames

        h.push(change=waist_at(.103), observe=False)
        late_ticket = h.owner.prepare_step()
        assert late_ticket is not None
        before_stop = h.writer.get_joint_command_snapshot()
        h.owner.cancel("synthetic operator STOP after IPC calculation")
        stopped = h.owner.commit_step(late_ticket)
        assert not stopped["active"] and stopped["requires_recovery"]
        assert h.writer.get_joint_command_snapshot() == before_stop
        assert not h.publisher.frames
        worker = provider.snapshot()
        assert not worker["broken"]

    assert provider.snapshot()["closed"]
    with pytest.raises(ChildProcessError):
        os.waitpid(worker["pid"], os.WNOHANG)
    report = dict(
        schema_version=1, kind="local_upper_owner_gravity_ipc_integration",
        parent_python=sys.version, parent_executable=sys.executable, machine=platform.machine(),
        worker=worker, worker_reaped=True, context=context,
        initial_left_gravity_nm=initial_gravity, initial_left_nominal_q_rad=nominal_q,
        original_packet=packet, next_packet=refreshed_packet,
        owner_tick=distribution(tick_ms), tick_phases=tick_phases,
        manual_prepare_commit_ms=manual_ms,
        checks=dict(transfer_ready=True, explicit_tracking=True,
                    original_sample_retained=True, new_full_pose_recomputed=True,
                    untouched_axes_unchanged=True, cancelled_ticket_rejected=True,
                    fake_publisher_frames=0, real_cas_used=True),
        synthetic_feedback=True, synthetic_limits=True, no_dds=True,
        robot_commands_sent=0, board_run=False, python_3_8_runtime_verified=False,
        hard_realtime_verified=False, physical_precision_verified=False,
        timing_boundary="owner.tick only, including IPC, validation, CAS and status; "
                        "excludes Harness.push sleep and synthetic callback",
    )
    report_path = ROOT / "runs/upper_owner_ipc_integration_20261020.json"
    if report_path.exists():
        report_path = report_path.with_name(report_path.stem + "_" + str(time.time_ns()) + ".json")
    with report_path.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("Local IPC owner evidence: " + str(report_path))
