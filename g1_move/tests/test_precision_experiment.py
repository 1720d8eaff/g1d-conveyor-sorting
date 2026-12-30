"""Isolated owner -> real CAS code -> fake writer; synthetic raw callbacks only."""
import copy
import math
import threading
from types import SimpleNamespace

import pytest

from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.partial_precision import PartialPrecision
from g1_move.precision_experiment import FrozenTestPolicy, PrecisionExperimentOwner
from g1_move.precision_feedback import make_precision_cache_class
from test_command_writer import make_writer
from test_partial_precision import inputs as partial_inputs
from test_precision_feedback import Clock, OriginalCacheFacade, message


LEFT = "left_shoulder_roll_joint"


class Harness:
    def __init__(self, clock=None, policy=True):
        self.clock = clock or Clock()
        self.cache = make_precision_cache_class(OriginalCacheFacade, clock=self.clock)()
        self.writer, self.publisher, _ = make_writer()
        # Keep this test transport threadless; run the real snapshot/CAS methods.
        self.writer.is_running = lambda: True
        self.writer.update_targets({i: .1 for i in MOTOR_INDICES.values()})
        self.board = SimpleNamespace(
            _teleop_lock=threading.RLock(), _state="ARMED", _operation=None, _generation=3,
            _shutdown_requested=threading.Event(), _cancel_event=threading.Event(),
            _high_level_released=True, _writer=self.writer, _lowcmd_publisher=self.publisher,
            _control=SimpleNamespace(epoch=7, lease=None, motion=None, status="locked"),
            _trajectory=SimpleNamespace(active=None))
        partial = partial_inputs((LEFT,))
        self.spec = dict(experiment_id="synthetic-trial-1",
                         context=dict(epoch=7, model_revision="synthetic-model", payload_revision="synthetic-load"),
                         selected_joints=[LEFT], limits=partial["limits"], partial_delta_nm={LEFT: .04},
                         max_age_s=.1, max_dt_s=.1,
                         phase_timeouts_s=dict(partial_transfer=2., ready_to_restore=2., restoring=2., restored=2.),
                         max_total_duration_s=8.)
        registered = FrozenTestPolicy(self.spec, writer_instance=self.writer.get_joint_command_snapshot()["writer_instance"],
                                      label="threadless fake publisher test") if policy else None
        self.owner = PrecisionExperimentOwner(self.board, clock=self.clock,
                                              feedback=self.cache.precision_snapshot, policy=registered)
        self.sequence = 0

    def push(self, dt=.02, change=None, observe=True):
        self.clock.now += dt
        self.sequence += 1
        msg = message(tick=self.sequence)
        for n, i in MOTOR_INDICES.items():
            msg.motor_state[i].q = .05 if n == LEFT else .1
        if change: change(msg)
        self.cache.callback(msg)
        return self.owner.tick() if observe else self.cache.precision_snapshot()

    def fill(self, count=155):
        for _ in range(count): out = self.push()
        return out

    def begin(self):
        return self.owner.begin(self.spec, dict(epoch=self.board._control.epoch, board_generation=self.board._generation))

    def restore(self):
        return self.owner.request_restore(dict(run_id=self.owner.status()["run_id"],
                                              epoch=self.board._control.epoch, board_generation=self.board._generation))

    def to_ready(self):
        self.fill()
        self.begin()
        for _ in range(20):
            out = self.push()
            assert out["active"], out["reason"]
            if out["phase"] == "ready_to_restore": return out
        pytest.fail("partial transfer did not reach its endpoint")


def test_disabled_by_default_and_boolean_approval_is_not_a_policy():
    h = Harness(policy=False)
    before = h.writer.get_joint_command_snapshot()
    assert h.fill()["phase"] == "disabled"
    with pytest.raises(ValueError, match="no registered policy"): h.begin()
    with pytest.raises(ValueError, match="ExperimentPolicy"):
        PrecisionExperimentOwner(h.board, clock=h.clock, feedback=h.cache.precision_snapshot, policy=True)
    assert h.writer.get_joint_command_snapshot() == before
    assert not h.publisher.frames


def test_actual_partial_candidate_commits_through_cas_then_waits_for_explicit_restore():
    h = Harness()
    ready = h.to_ready()
    assert ready["entry"]["qualified"]
    assert ready["entry"]["raw_command_overlap_s"] >= 3.
    assert ready["last_committed_snapshot"] == h.writer.get_joint_command_snapshot()
    assert ready["candidate"]["commands"][LEFT]["tau"] == .04
    assert ready["candidate"]["commands"][LEFT]["q"] == pytest.approx(.099)
    for _ in range(3):
        waiting = h.push()
        assert waiting["phase"] == "ready_to_restore"
        assert waiting["last_committed_snapshot"] == ready["last_committed_snapshot"]
    assert h.restore()["phase"] == "restoring"
    for _ in range(20):
        final = h.push()
        assert final["active"], final["reason"]
        if final["phase"] == "restored": break
    assert final["phase"] == "restored"
    assert final["candidate"]["commands"][LEFT]["q"] == .1
    assert final["candidate"]["commands"][LEFT]["tau"] == .04
    assert final["candidate"]["restore_ideal_delta_from_partial_endpoint_nm"][LEFT] == pytest.approx(.04)
    assert not final["execution_allowed"] and not final["physical_stop_verified"]
    assert not final["candidate"]["measured_arrival_verified"]
    assert not h.publisher.frames  # Only an accepted fake command, not a physical send.


def test_three_second_raw_window_needs_overlapping_unchanged_command_generation():
    h = Harness()
    h.fill()
    h.writer.update_targets({16: .11})
    h.writer.update_targets({16: .1})  # ABA: numerically restored, generation still changed.
    assert not h.push()["entry"]["qualified"]
    with pytest.raises(ValueError, match="overlap"): h.begin()
    assert h.fill()["entry"]["qualified"]
    assert h.begin()["active"]


def test_polling_one_raw_sample_does_not_create_entry_history():
    h = Harness()
    h.push()
    for _ in range(160):
        h.clock.now += .02
        h.owner.tick()
    with pytest.raises(ValueError): h.begin()
    assert h.writer.get_joint_command_snapshot()["generation"] == 1


def test_one_other_joint_raw_spike_blocks_entry_without_filtering():
    h = Harness()
    h.fill()
    h.push(change=lambda msg: setattr(msg.motor_state[28], "dq", .030001), observe=False)
    h.push()
    entry = h.owner.status(detail=False)["entry"]
    assert entry["entry_kind"] == "strict_raw_static"
    assert entry["raw_static"]["last_reset_reasons"] == ["raw_dq_exceeded_right_wrist_yaw_joint"]
    assert not entry["qualified"]
    with pytest.raises(ValueError, match="overlap"): h.begin()


@pytest.mark.parametrize("field", ["motor_flags", "raw_static", "invalid_generation", "source"])
def test_old_cache_or_missing_feedback_fields_fail_closed(field):
    h = Harness()
    h.fill()
    snapshot = h.cache.precision_snapshot()
    snapshot.pop(field)
    h.owner.feedback = lambda: snapshot
    with pytest.raises(ValueError): h.begin()
    assert h.writer.get_joint_command_snapshot()["generation"] == 1


@pytest.mark.parametrize("change", ["spec", "writer", "epoch", "board_generation", "lease", "trajectory", "operation", "not_arm", "release_unknown"])
def test_begin_checks_reviewed_spec_identity_control_and_exclusivity(change):
    h = Harness()
    h.fill()
    if change == "spec": h.spec["partial_delta_nm"][LEFT] = .05
    if change == "writer": h.writer._writer_instance = "other-writer"
    if change == "epoch": h.board._control.epoch += 1
    if change == "board_generation":
        with pytest.raises(ValueError): h.owner.begin(h.spec, dict(epoch=7, board_generation=2))
        return
    if change == "lease": h.board._control.lease = "existing-jog"
    if change == "trajectory": h.board._trajectory.active = {"goal": "running"}
    if change == "operation": h.board._operation = "disarm"
    if change == "not_arm": h.board._state = "RECOVERY_REQUIRED"
    if change == "release_unknown": h.board._high_level_released = False
    with pytest.raises(ValueError): h.begin()
    assert h.writer.get_joint_command_snapshot()["generation"] == 1


@pytest.mark.parametrize("change", ["epoch", "board_generation", "writer", "commands", "aba", "cache", "lease", "trajectory", "shutdown", "flag", "stale"])
def test_active_guard_failure_latches_and_does_not_restore_a_stale_snapshot(change):
    h = Harness()
    h.fill(); h.begin(); h.push()
    if change == "epoch": h.board._control.epoch += 1
    if change == "board_generation": h.board._generation += 1
    if change == "writer": h.writer._writer_instance = "new-writer"
    if change == "commands": h.writer.update_targets({16: .102})
    if change == "aba":
        q = h.writer.get_targets()[16]
        h.writer.update_targets({16: .102}); h.writer.update_targets({16: q})
    if change == "cache": h.cache._precision_instance = "new-cache"
    if change == "lease": h.board._control.lease = "unexpected-jog"
    if change == "trajectory": h.board._trajectory.active = {"goal": "unexpected"}
    if change == "shutdown": h.board._shutdown_requested.set()
    before = h.writer.get_joint_command_snapshot()
    if change == "flag":
        out = h.push(change=lambda msg: setattr(msg.motor_state[28], "motorstate", 1))
    elif change == "stale":
        h.clock.now += .11; out = h.owner.tick()
    else: out = h.push()
    assert not out["active"] and out["requires_recovery"]
    assert out["phase"] == "faulted"
    assert h.writer.get_joint_command_snapshot() == before
    h.push()
    assert h.writer.get_joint_command_snapshot() == before
    with pytest.raises(ValueError, match="recovery"): h.begin()


def test_stop_after_prepare_revokes_pending_even_without_writer_change():
    h = Harness()
    h.fill(); h.begin(); h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    generation = h.owner.status()["owner_generation"]
    cancelled = h.owner.cancel("operator stop")
    assert cancelled["owner_generation"] > generation
    assert cancelled["requires_recovery"]
    timings = cancelled["step_timing"]["samples"]
    assert timings[-1]["outcome"] == "cancelled"
    assert timings[-1]["reason"] == "operator stop"
    assert h.owner.commit_step(ticket)["phase"] == "cancelled"
    assert h.owner.status()["step_timing"]["samples"] == timings
    assert h.writer.get_joint_command_snapshot() == before


def test_stop_can_acquire_board_lock_during_delayed_candidate_calculation(monkeypatch):
    h = Harness()
    h.fill(); h.begin(); h.push(dt=.001)  # Complete unchanged hold synchronization first.
    h.push(observe=False)
    entered, resume = threading.Event(), threading.Event()
    original = PartialPrecision.step
    def delayed(self, **kwargs):
        entered.set()
        assert resume.wait(2.)
        return original(self, **kwargs)
    monkeypatch.setattr(PartialPrecision, "step", delayed)
    outputs, errors = [], []
    def advance():
        try: outputs.append(h.owner.tick())
        except BaseException as exc: errors.append(exc)
    thread = threading.Thread(target=advance)
    before = h.writer.get_joint_command_snapshot()
    thread.start()
    assert entered.wait(1.)
    assert h.board._teleop_lock.acquire(timeout=.2), "candidate calculation held the board stop lock"
    try:
        cancelled = h.owner.cancel("operator stop while calculation delayed")
        timing = cancelled["step_timing"]["samples"]
        assert timing[-1]["outcome"] == "cancelled"
        assert timing[-1]["stage"] == "predict_and_controller"
    finally: h.board._teleop_lock.release(); resume.set()
    thread.join(2.)
    assert not thread.is_alive() and not errors
    assert not outputs[0]["active"]
    assert outputs[0]["step_timing"]["samples"] == timing
    assert h.writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("fault", ["speed", "flag"])
def test_recovered_bad_raw_callback_between_prepare_and_commit_cannot_hide(fault):
    h = Harness()
    h.fill(); h.begin(); h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    field, value = ("dq", .031) if fault == "speed" else ("motorstate", 1)
    h.push(dt=.005, change=lambda msg: setattr(msg.motor_state[28], field, value), observe=False)
    h.push(dt=.005, observe=False)
    assert h.cache.precision_snapshot()["valid"]
    out = h.owner.commit_step(ticket)
    assert not out["active"] and out["requires_recovery"]
    assert h.writer.get_joint_command_snapshot() == before


def test_restore_retains_invalid_callback_history_but_has_explicit_motion_bound():
    h = Harness()
    h.to_ready(); h.restore()
    out = h.push(change=lambda msg: setattr(msg.motor_state[16], "dq", .031))
    assert out["active"], out["reason"]
    before = h.writer.get_joint_command_snapshot()
    h.push(dt=.005, change=lambda msg: setattr(msg.motor_state[28], "motorstate", 1), observe=False)
    h.push(dt=.005, observe=False)
    out = h.owner.tick()
    assert not out["active"] and "invalid callback" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("deadline", ["phase", "total", "pending"])
def test_explicit_time_budgets_expire_without_retry(deadline):
    h = Harness()
    if deadline == "phase": h.spec["phase_timeouts_s"]["partial_transfer"] = .01
    if deadline == "total": h.spec["max_total_duration_s"] = .01
    policy = FrozenTestPolicy(h.spec, writer_instance=h.writer.get_joint_command_snapshot()["writer_instance"], label="deadline test")
    h.owner = PrecisionExperimentOwner(h.board, clock=h.clock, feedback=h.cache.precision_snapshot, policy=policy)
    h.fill(); h.begin()
    before = h.writer.get_joint_command_snapshot()
    if deadline == "pending":
        h.push(observe=False); ticket = h.owner.prepare_step()
        for _ in range(6): h.push(observe=False)
        out = h.owner.commit_step(ticket)
    else: out = h.push()
    assert not out["active"] and out["requires_recovery"]
    assert h.writer.get_joint_command_snapshot() == before


def test_wrong_restore_request_is_rejected_without_disturbing_current_run():
    h = Harness()
    h.to_ready()
    before = h.writer.get_joint_command_snapshot()
    phase_since = h.owner._phase_since
    with pytest.raises(ValueError):
        h.owner.request_restore(dict(run_id="old-run", epoch=7, board_generation=3))
    assert h.owner.active and not h.owner.requires_recovery
    assert h.owner._phase_since == phase_since
    assert h.writer.get_joint_command_snapshot() == before
    assert before["commands"][LEFT]["tau"] == .04


def test_cancel_only_clears_recovery_after_confirmed_release_and_never_retries_old_id():
    h = Harness()
    h.fill(); h.begin(); h.push()
    h.owner.cancel("stop")
    assert h.owner.cancel("another stop")["requires_recovery"]
    h.board._state = "DISARMED"
    assert h.owner.cancel("state alone is insufficient")["requires_recovery"]
    h.board._writer = h.board._lowcmd_publisher = None
    out = h.owner.cancel("explicit release confirmed")
    assert not out["requires_recovery"] and out["phase"] == "idle"
    with pytest.raises(ValueError, match="identity already used"): h.begin()


def test_progressing_clock_during_feedback_read_is_not_falsely_future():
    class AdvancingClock(Clock):
        def __call__(self):
            self.now += .000001
            return self.now
    h = Harness(clock=AdvancingClock())
    assert h.fill()["entry"]["qualified"]
    assert h.begin()["active"]
    assert h.push()["active"]


def test_snapshot_is_detached_and_cas_rejection_never_commits_candidate(monkeypatch):
    h = Harness()
    h.fill(); h.begin()
    before = h.writer.get_joint_command_snapshot()
    def reject(**kwargs): raise ValueError("injected CAS mismatch")
    monkeypatch.setattr(h.writer, "compare_and_update_joint_commands", reject)
    out = h.push()
    assert not out["active"] and "CAS mismatch" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before
    out["candidate"]["commands"][LEFT]["tau"] = 99.
    out["last_committed_snapshot"]["commands"][LEFT]["q"] = 99.
    assert h.owner.status()["last_committed_snapshot"] == before


@pytest.mark.parametrize("budget", ["phase", "total"])
@pytest.mark.parametrize("delay_source", ["feedback", "policy", "final_validation"])
def test_deadline_crossed_inside_read_policy_or_validation_rejects_before_cas(monkeypatch, budget, delay_source):
    h = Harness()
    if budget == "phase": h.spec["phase_timeouts_s"]["partial_transfer"] = .03
    else: h.spec["max_total_duration_s"] = .03
    class DelayedPolicy(FrozenTestPolicy):
        delay = False
        def authorize(self, **kwargs):
            super().authorize(**kwargs)
            if self.delay: h.clock.now += .02
    policy = DelayedPolicy(h.spec, writer_instance=h.writer.get_joint_command_snapshot()["writer_instance"], label="late internal timing test")
    h.owner = PrecisionExperimentOwner(h.board, clock=h.clock, feedback=h.cache.precision_snapshot, policy=policy)
    h.fill(); h.begin(); h.push(observe=False)
    ticket = h.owner.prepare_step()
    assert ticket is not None
    before = h.writer.get_joint_command_snapshot()
    if delay_source == "feedback":
        def delayed_feedback(**kwargs):
            h.clock.now += .02
            return h.cache.precision_snapshot(**kwargs)
        h.owner.feedback = delayed_feedback
    elif delay_source == "policy": policy.delay = True
    else:
        original = PartialPrecision._ideal
        def delayed_validation(self, *args):
            h.clock.now += .02
            return original(self, *args)
        monkeypatch.setattr(PartialPrecision, "_ideal", delayed_validation)
    out = h.owner.commit_step(ticket)
    assert not out["active"] and "deadline" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


def test_state_age_is_rechecked_after_final_candidate_validation(monkeypatch):
    h = Harness()
    h.spec["max_age_s"] = .01
    policy = FrozenTestPolicy(h.spec, writer_instance=h.writer.get_joint_command_snapshot()["writer_instance"], label="age budget test")
    h.owner = PrecisionExperimentOwner(h.board, clock=h.clock, feedback=h.cache.precision_snapshot, policy=policy)
    h.fill(); h.begin(); h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    original = PartialPrecision._ideal
    def delayed_validation(self, *args):
        h.clock.now += .02
        return original(self, *args)
    monkeypatch.setattr(PartialPrecision, "_ideal", delayed_validation)
    out = h.owner.commit_step(ticket)
    assert not out["active"] and "feedback" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


def test_policy_registration_is_constructor_only():
    h = Harness()
    with pytest.raises(AttributeError): h.owner.policy = True


def test_bad_clock_still_revokes_run_and_returns_a_latched_status():
    h = Harness()
    h.fill(); h.begin()
    before = h.writer.get_joint_command_snapshot()
    h.clock.now = math.nan
    out = h.owner.tick()
    assert not out["active"] and out["requires_recovery"]
    assert out["events"][-1]["at"] is None
    assert h.writer.get_joint_command_snapshot() == before


def register_updated_test_spec(h):
    policy = FrozenTestPolicy(h.spec, writer_instance=h.writer.get_joint_command_snapshot()["writer_instance"],
                              label="explicit synthetic interval guard limits")
    h.owner = PrecisionExperimentOwner(h.board, clock=h.clock, feedback=h.cache.precision_snapshot, policy=policy)


def start_restoration(h, complete=False):
    h.to_ready(); h.restore(); out = h.push()
    assert out["active"], out["reason"]
    if complete:
        for _ in range(20):
            if out["phase"] == "restored": break
            out = h.push()
        assert out["phase"] == "restored"


@pytest.mark.parametrize("joint", [LEFT, UPPER_JOINTS[-1]])
@pytest.mark.parametrize("guard", ["speed", "model", "excursion", "tracking"])
@pytest.mark.parametrize("when", ["between_ticks", "while_pending"])
def test_every_raw_frame_guard_rejects_recovered_spike_on_selected_or_inactive_axis(joint, guard, when):
    h = Harness()
    if guard == "tracking":
        h.spec["limits"][joint]["max_actual_excursion_rad"] = .4  # Isolate the tracking guard.
        register_updated_test_spec(h)
    start_restoration(h)
    h.push(observe=False)
    ticket = h.owner.prepare_step() if when == "while_pending" else None
    before = h.writer.get_joint_command_snapshot()
    held_q = before["commands"][joint]["q"]
    entry_q = .05 if joint == LEFT else .1
    field, value = {
        "speed": ("dq", -.200001),
        "model": ("q", 2.000001),
        "excursion": ("q", entry_q+.050001),
        "tracking": ("q", held_q-.150001),
    }[guard]
    h.push(dt=.005, change=lambda msg: setattr(msg.motor_state[MOTOR_INDICES[joint]], field, value), observe=False)
    recovered = h.push(dt=.005, observe=False)
    assert recovered["valid"]
    assert recovered["positions"][joint] == entry_q and recovered["velocities"][joint] == 0.
    # Another reader must not consume the exceptional frame before the owner.
    other = h.cache.precision_snapshot(since_sequence=h.owner._last_raw["sample_sequence"],
                                      cache_instance=h.owner._last_raw["cache_instance"])
    assert other["raw_interval"]["complete"]
    out = h.owner.commit_step(ticket) if ticket is not None else h.owner.tick()
    assert not out["active"] and out["requires_recovery"]
    assert joint in out["reason"] and "raw interval" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before
    assert out["last_raw_interval_check"]["guard_passed"] is False


def test_restoration_uses_explicit_hard_speed_instead_of_static_point_zero_three():
    h = Harness()
    start_restoration(h)
    h.push(dt=.005, change=lambda msg: setattr(msg.motor_state[28], "dq", .19), observe=False)
    h.push(dt=.005, observe=False)
    out = h.owner.tick()
    assert out["active"], out["reason"]
    assert out["last_raw_interval_check"]["guard_passed"]
    assert out["last_raw_interval_check"]["interval"]["max_abs_dq"][UPPER_JOINTS[-1]] == .19


def test_restored_holding_phase_keeps_every_frame_speed_guard():
    h = Harness()
    start_restoration(h, complete=True)
    before = h.writer.get_joint_command_snapshot()
    h.push(dt=.005, change=lambda msg: setattr(msg.motor_state[16], "dq", .201), observe=False)
    h.push(dt=.005, observe=False)
    out = h.owner.tick()
    assert not out["active"] and "raw interval speed" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


def test_final_cache_reread_catches_spike_after_earlier_candidate_validation(monkeypatch):
    h = Harness()
    start_restoration(h)
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    original, injected = PartialPrecision._ideal, []
    def inject_between_checks(self, *args):
        if not injected:
            injected.append(True)
            h.push(dt=.001, change=lambda msg: setattr(msg.motor_state[28], "dq", .201), observe=False)
            h.push(dt=.001, observe=False)
        return original(self, *args)
    monkeypatch.setattr(PartialPrecision, "_ideal", inject_between_checks)
    out = h.owner.commit_step(ticket)
    assert injected and not out["active"] and "raw interval speed" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


def test_only_successful_cas_advances_interval_cursor():
    h = Harness()
    start_restoration(h)
    accepted = copy.deepcopy(h.owner._last_raw)
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    prepared = h.owner.status()["last_raw_interval_check"]["interval"]
    assert prepared["first_sequence"] == accepted["sample_sequence"]
    assert h.owner._last_raw["sample_sequence"] == accepted["sample_sequence"]
    h.push(dt=.005, observe=False)
    out = h.owner.commit_step(ticket)
    assert out["active"]
    interval = out["last_raw_interval_check"]["interval"]
    assert interval["first_sequence"] == accepted["sample_sequence"]
    assert interval["last_sequence"] > prepared["last_sequence"]
    assert h.owner._last_raw["sample_sequence"] == interval["last_sequence"]
    h.push(observe=False)
    next_ticket = h.owner.prepare_step()
    assert h.owner.status()["last_raw_interval_check"]["interval"]["first_sequence"] == interval["last_sequence"]
    h.owner.cancel("stop does not accept a pending cursor")
    h.owner.commit_step(next_ticket)
    assert h.owner._last_raw["sample_sequence"] == interval["last_sequence"]


@pytest.mark.parametrize("fault", ["missing", "truncated", "unhealthy", "incomplete_statistics", "bad_first",
                                   "bad_last", "bad_count", "bad_start", "missing_axis", "negative_peak"])
def test_raw_interval_coverage_schema_or_extrema_gap_fails_closed(fault):
    h = Harness()
    start_restoration(h)
    original = h.owner.feedback
    def bad_interval(**kwargs):
        raw = original(**kwargs)
        interval = raw["raw_interval"]
        if fault == "missing": raw.pop("raw_interval")
        elif fault == "truncated": interval["complete"] = False
        elif fault == "unhealthy": interval["valid"] = False
        elif fault == "incomplete_statistics": interval["statistics_complete"] = False
        elif fault == "bad_first": interval["first_sequence"] += 1
        elif fault == "bad_last": interval["last_sequence"] -= 1
        elif fault == "bad_count": interval["sample_count"] -= 1
        elif fault == "bad_start": interval["start_monotonic"] += .001
        elif fault == "missing_axis": interval["max_abs_dq"].pop(UPPER_JOINTS[-1])
        elif fault == "negative_peak": interval["max_abs_dq"][LEFT] = -1.
        return raw
    h.owner.feedback = bad_interval
    before = h.writer.get_joint_command_snapshot()
    out = h.push()
    assert not out["active"] and "raw interval" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


def test_real_bounded_raw_history_overflow_is_not_silently_truncated():
    h = Harness()
    start_restoration(h)
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    for _ in range(4100): h.push(dt=.00001, observe=False)
    assert h.cache.precision_snapshot()["valid"]
    out = h.owner.commit_step(ticket)
    assert not out["active"] and "raw interval coverage" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("delay_position", ["before_acceptance", "after_acceptance"])
def test_next_slew_budget_excludes_previous_cas_transaction_time(monkeypatch, delay_position):
    h = Harness()
    h.fill(); h.begin(); h.push(observe=False)
    ticket = h.owner.prepare_step()
    original = h.writer.compare_and_update_joint_commands
    accepted = []
    def delayed_cas(**kwargs):
        if delay_position == "before_acceptance": h.clock.now += .02
        result = original(**kwargs)
        accepted.append((h.clock.now, result["commands"][LEFT]["tau"]))
        if delay_position == "after_acceptance": h.clock.now += .02
        return result
    monkeypatch.setattr(h.writer, "compare_and_update_joint_commands", delayed_cas)
    out = h.owner.commit_step(ticket)
    assert out["active"], out["reason"]
    assert h.owner._controller.last_now == h.clock.now
    monkeypatch.setattr(h.writer, "compare_and_update_joint_commands", original)
    out = h.push(dt=.01)
    assert out["active"], out["reason"]
    accepted.append((h.clock.now, h.writer.get_joint_command_snapshot()["commands"][LEFT]["tau"]))
    dt = accepted[1][0]-accepted[0][0]
    delta = accepted[1][1]-accepted[0][1]
    assert delta == pytest.approx(.2*.01)
    assert abs(delta) <= h.spec["limits"][LEFT]["ff_rate_nm_s"]*dt+1e-12
    assert not h.publisher.frames


@pytest.mark.parametrize("expiry_source", ["final_feedback", "final_validation"])
def test_policy_expiry_after_last_capture_authorization_rejects_before_cas(monkeypatch, expiry_source):
    h = Harness()
    h.fill(); h.begin(); h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    expired = [False]
    original_authorize = h.owner.policy.authorize
    def expiring_policy(**kwargs):
        original_authorize(**kwargs)
        if expired[0]: raise ValueError("synthetic reviewed policy expired")
    monkeypatch.setattr(h.owner.policy, "authorize", expiring_policy)
    calls = [0]
    if expiry_source == "final_feedback":
        original_feedback = h.owner.feedback
        def expire_in_final_feedback(**kwargs):
            calls[0] += 1
            if calls[0] == 2: expired[0] = True
            return original_feedback(**kwargs)
        h.owner.feedback = expire_in_final_feedback
    else:
        original_ideal = PartialPrecision._ideal
        def expire_in_final_validation(self, *args):
            calls[0] += 1
            if calls[0] == 2: expired[0] = True
            return original_ideal(self, *args)
        monkeypatch.setattr(PartialPrecision, "_ideal", expire_in_final_validation)
    out = h.owner.commit_step(ticket)
    assert expired[0] and not out["active"] and out["requires_recovery"]
    assert "policy expired" in out["reason"]
    assert out["commits"] == 0
    assert h.writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("budget, reason", [("phase", "deadline"), ("total", "deadline"),
                                             ("age", "feedback expired"), ("compute", "computation expired")])
def test_final_policy_check_cost_is_included_in_commit_time_guards(monkeypatch, budget, reason):
    h = Harness()
    if budget == "phase": h.spec["phase_timeouts_s"]["partial_transfer"] = .03
    elif budget == "total": h.spec["max_total_duration_s"] = .03
    elif budget == "age": h.spec["max_age_s"] = .01
    else: h.spec["max_dt_s"] = .03
    register_updated_test_spec(h)
    h.fill(); h.begin(); h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    original_authorize = h.owner.policy.authorize
    calls = [0]
    def late_final_authorization(**kwargs):
        original_authorize(**kwargs)
        calls[0] += 1
        if calls[0] == 3: h.clock.now += .04
    monkeypatch.setattr(h.owner.policy, "authorize", late_final_authorization)
    out = h.owner.commit_step(ticket)
    assert calls[0] == 3
    assert not out["active"] and reason in out["reason"]
    assert out["commits"] == 0
    assert h.writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("clock_result", [math.nan, -1.])
def test_post_cas_clock_failure_reports_real_accepted_pair_and_latches(monkeypatch, clock_result):
    h = Harness()
    h.fill(); h.begin(); h.push(dt=.001)  # Complete unchanged hold synchronization first.
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    original = h.writer.compare_and_update_joint_commands
    def bad_clock_after_acceptance(**kwargs):
        result = original(**kwargs)
        h.clock.now = clock_result
        return result
    monkeypatch.setattr(h.writer, "compare_and_update_joint_commands", bad_clock_after_acceptance)
    out = h.owner.commit_step(ticket)
    actual = h.writer.get_joint_command_snapshot()
    assert actual != before
    assert not out["active"] and out["requires_recovery"]
    assert out["commits"] == 1 and out["last_committed_snapshot"] == actual
    assert out["candidate"]["commands"] == actual["commands"]
    assert not h.publisher.frames


def test_failed_single_run_policy_claim_does_not_start_or_change_commands(monkeypatch):
    h = Harness()
    h.fill()
    before = h.writer.get_joint_command_snapshot()
    claims = []
    def reject_claim(*, spec, board):
        claims.append((spec["experiment_id"], board is h.board, h.owner.active))
        raise ValueError("synthetic durable run claim already consumed")
    monkeypatch.setattr(h.owner.policy, "claim_run", reject_claim, raising=False)
    with pytest.raises(ValueError, match="claim already consumed"): h.begin()
    out = h.owner.status()
    assert claims == [(h.spec["experiment_id"], True, False)]
    assert not out["active"] and out["run_id"] is None and out["commits"] == 0
    assert not h.owner._used_experiments
    assert h.writer.get_joint_command_snapshot() == before


def test_single_run_policy_claim_runs_only_after_complete_entry_checks(monkeypatch):
    h = Harness()
    claims = []
    def claim(*, spec, board):
        claims.append(spec["experiment_id"])
        spec["experiment_id"] = "cannot mutate the owner specification"
    monkeypatch.setattr(h.owner.policy, "claim_run", claim, raising=False)
    h.push()
    with pytest.raises(ValueError, match="overlap"): h.begin()
    assert claims == []
    h.fill()
    out = h.begin()
    assert out["active"] and claims == [h.spec["experiment_id"]]
    assert h.owner._spec["experiment_id"] == h.spec["experiment_id"]
    assert out["commits"] == 0


def test_final_A_refresh_recovers_computation_time_without_exceeding_actual_slew(monkeypatch):
    h = Harness()
    h.fill(); h.begin(); h.push(dt=.001)  # Complete unchanged hold synchronization first.
    h.push(dt=.01, observe=False)
    accepted = h.owner._controller
    accepted_before = accepted.snapshot()
    previous_time = accepted.last_now
    original = PartialPrecision.step
    def delayed_computation(self, **kwargs):
        result = original(self, **kwargs)
        h.clock.now += .02
        return result
    monkeypatch.setattr(PartialPrecision, 'step', delayed_computation)
    ticket = h.owner.prepare_step()
    prepared_tau = h.owner._pending['candidate'].commands[LEFT]['tau']
    out = h.owner.commit_step(ticket)
    assert out['active'], out['reason']
    tau = out['last_committed_snapshot']['commands'][LEFT]['tau']
    assert prepared_tau == pytest.approx(.002)
    assert tau == pytest.approx(.006)
    assert tau <= .2*(h.clock.now-previous_time)+1e-12
    assert accepted.snapshot() == accepted_before
    assert h.owner._controller.last_now == h.clock.now


def test_refreshed_A_endpoint_event_is_stamped_only_at_actual_CAS_acceptance(monkeypatch):
    h = Harness()
    h.spec['partial_delta_nm'][LEFT] = .003
    register_updated_test_spec(h)
    h.fill(); h.begin(); h.push(dt=.001)  # Complete unchanged hold synchronization first.
    h.push(dt=.01, observe=False)
    ticket = h.owner.prepare_step()
    assert h.owner._pending['candidate'].phase == 'partial_transfer'
    h.clock.now += .01
    original = h.writer.compare_and_update_joint_commands
    def delayed_cas(**kwargs):
        h.clock.now += .005
        return original(**kwargs)
    monkeypatch.setattr(h.writer, 'compare_and_update_joint_commands', delayed_cas)
    out = h.owner.commit_step(ticket)
    assert out['phase'] == 'ready_to_restore' and out['active']
    assert out['candidate']['commands'][LEFT]['tau'] == .003
    assert out['candidate']['stage_events'][-1]['accepted_monotonic'] == h.clock.now
    assert out['events'][-1]['at'] == h.clock.now
    assert h.owner._phase_since == h.clock.now


def test_refreshed_candidate_failure_never_changes_accepted_command_or_revision(monkeypatch):
    h = Harness()
    h.fill(); h.begin(); h.push(dt=.001)  # Complete unchanged hold synchronization first.
    h.push(observe=False)
    accepted = h.owner._controller
    before = h.writer.get_joint_command_snapshot()
    revision = accepted.revision
    original = PartialPrecision.refresh_transfer_budget
    def rejected_refresh(self, **kwargs):
        original(self, **kwargs)
        raise ValueError('synthetic post-refresh rejection')
    monkeypatch.setattr(PartialPrecision, 'refresh_transfer_budget', rejected_refresh)
    ticket = h.owner.prepare_step()
    out = h.owner.commit_step(ticket)
    assert not out['active'] and out['requires_recovery']
    assert 'post-refresh rejection' in out['reason']
    assert out['commits'] == 0 and h.writer.get_joint_command_snapshot() == before
    assert accepted.revision == revision and accepted.commands == before['commands']


def test_restoration_keeps_its_original_prepared_budget_and_never_calls_A_refresh(monkeypatch):
    h = Harness()
    h.to_ready(); h.restore()
    def forbidden_refresh(self, **kwargs):
        raise AssertionError('B must not reuse the A refresh path')
    monkeypatch.setattr(PartialPrecision, 'refresh_transfer_budget', forbidden_refresh)
    out = h.push()
    assert out['active'] and out['phase'] == 'restoring'


def test_phase_deadline_is_rechecked_after_A_budget_refresh(monkeypatch):
    h = Harness()
    h.spec['phase_timeouts_s']['partial_transfer'] = .03
    register_updated_test_spec(h)
    h.fill(); h.begin(); h.push(dt=.001)  # Complete unchanged hold synchronization first.
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    original = PartialPrecision.refresh_transfer_budget
    def slow_refresh(self, **kwargs):
        result = original(self, **kwargs)
        h.clock.now += .02
        return result
    monkeypatch.setattr(PartialPrecision, 'refresh_transfer_budget', slow_refresh)
    out = h.owner.commit_step(ticket)
    assert not out['active'] and 'deadline' in out['reason']
    assert out['commits'] == 0 and h.writer.get_joint_command_snapshot() == before
