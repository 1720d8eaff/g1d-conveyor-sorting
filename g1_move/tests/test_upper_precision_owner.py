"""Complete-pose candidate through the existing owner/CAS, no robot publisher."""
import copy
import threading

import pytest

from g1_move.gravity_prediction import CompletePoseGravityProvider
from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.precision_experiment import FrozenTestPolicy, PrecisionExperimentOwner
from g1_move.precision_strategy import UpperPrecisionStrategy
from test_precision_experiment import Harness, LEFT
from test_upper_precision import inputs


class ConstantGravity:
    def gravity_only(self, positions):
        return [1.8 if n == LEFT else 0. for n in UPPER_JOINTS]


class UpperHarness(Harness):
    def __init__(self, clock=None):
        super().__init__(clock=clock)
        self.spec.pop("partial_delta_nm")
        self.spec.update(limits=inputs((LEFT,))["limits"], ki_by_joint={LEFT: 5.},
            max_prediction_age_s=.1,
            max_actual_excursion_rad=dict.fromkeys(UPPER_JOINTS, .1),
            phase_timeouts_s=dict(support_transfer=5., ready_to_track=5.,
                                  tracking=10., holding=5.), max_total_duration_s=30.)
        self.provider = CompletePoseGravityProvider(ConstantGravity(),
            context=self.spec["context"], clock=self.clock)
        self.strategy = UpperPrecisionStrategy(self.provider)
        policy = FrozenTestPolicy(self.spec,
            writer_instance=self.writer.get_joint_command_snapshot()["writer_instance"],
            label="upper candidate with fake publisher")
        self.owner = PrecisionExperimentOwner(self.board, clock=self.clock,
            feedback=self.cache.precision_snapshot, policy=policy, strategy=self.strategy)

    def request(self):
        return dict(run_id=self.owner.status()["run_id"],
                    epoch=self.board._control.epoch, board_generation=self.board._generation)

    def to_ready(self):
        self.fill()
        self.begin()
        for _ in range(150):
            out = self.push()
            assert out["active"], out["reason"]
            if out["phase"] == "ready_to_track":
                return out
        pytest.fail("complete-pose transfer did not finish")

    def to_reference(self):
        self.to_ready()
        self.owner.request_tracking(self.request())
        for _ in range(105):
            out = self.push()
            assert out["active"], out["reason"]
        assert out["candidate"]["commands"][LEFT]["q"] == .1
        return out


def test_upper_owner_transfer_tracking_and_explicit_residual_permission_share_writer():
    h = UpperHarness()
    original = h.writer.get_joint_command_snapshot()["commands"]
    ready = h.to_ready()
    assert ready["candidate"]["commands"][LEFT]["q"] == pytest.approx(.05)
    assert ready["candidate"]["commands"][LEFT]["tau"] == pytest.approx(2.)
    assert h.push()["phase"] == "ready_to_track"
    h.owner.request_tracking(h.request())
    for _ in range(105):
        out = h.push()
        assert out["active"], out["reason"]
    before = out["candidate"]["current_residual_bias_nm"][LEFT]
    assert before == pytest.approx(.2)
    assert not out["candidate"]["integral_enabled"]
    h.owner.request_residual_update(h.request(), selected_joints=[LEFT])
    out = h.push()
    assert out["active"], out["reason"]
    assert out["candidate"]["current_residual_bias_nm"][LEFT] > before
    held = h.writer.get_joint_command_snapshot()
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    h.owner.request_residual_update(h.request(), selected_joints=[])
    h.owner.commit_step(ticket)
    assert h.writer.get_joint_command_snapshot() == held
    out = h.push()
    assert out["active"], out["reason"]
    assert not out["candidate"]["integral_enabled"]
    assert out["candidate"]["current_residual_bias_nm"][LEFT] > before
    for n in UPPER_JOINTS:
        if n != LEFT:
            assert h.writer.get_joint_command_snapshot()["commands"][n] == original[n]
    assert not h.publisher.frames


@pytest.mark.parametrize("failure", ["gravity_age", "intervening_speed"])
def test_upper_commit_rejects_stale_gravity_or_lost_residual_low_speed(failure):
    h = UpperHarness()
    h.to_reference()
    h.owner.request_residual_update(h.request(), selected_joints=[LEFT])
    if failure == "gravity_age":
        h.owner._controller.max_prediction_age = .025
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    if failure == "intervening_speed":
        h.push(.01, change=lambda msg: setattr(msg.motor_state[MOTOR_INDICES[LEFT]], "dq", .04),
               observe=False)
        h.push(.01, observe=False)
    else:
        h.push(.03, observe=False)
    out = h.owner.commit_step(ticket)
    assert not out["active"] and out["requires_recovery"]
    assert ("gravity expired" if failure == "gravity_age" else "residual low-speed") in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before
    assert not h.publisher.frames


def test_stop_during_initial_gravity_calculation_revokes_begin_without_holding_board_lock():
    h = UpperHarness()
    h.fill()
    entered, resume = threading.Event(), threading.Event()
    original = h.strategy.gravity_provider

    def delayed(**kwargs):
        entered.set()
        assert resume.wait(2.)
        return original(**kwargs)

    h.strategy.gravity_provider = delayed
    errors = []

    def begin():
        try:
            h.begin()
        except Exception as exc:
            errors.append(str(exc))

    before = h.writer.get_joint_command_snapshot()
    thread = threading.Thread(target=begin)
    thread.start()
    try:
        assert entered.wait(2.)
        assert h.board._teleop_lock.acquire(timeout=.2)
        try:
            h.owner.cancel("synthetic operator stop during initial gravity")
        finally:
            h.board._teleop_lock.release()
    finally:
        resume.set()
        thread.join(2.)
    assert not thread.is_alive() and errors
    assert not h.owner.active
    assert h.writer.get_joint_command_snapshot() == before


def test_revoked_old_ticket_cannot_fault_a_new_partial_run():
    # Exercise the common owner without involving new gravity code.
    h = Harness()
    h.fill()
    h.begin()
    h.push(observe=False)
    ticket = h.owner.prepare_step()
    h.owner.cancel("operator stop")
    h.board._state = "DISARMED"
    h.board._writer = h.board._lowcmd_publisher = None
    h.owner.cancel("synthetic release observed")
    h.board._state, h.board._writer, h.board._lowcmd_publisher = "ARMED", h.writer, h.publisher
    h.spec["experiment_id"] = "synthetic-trial-2"
    h.owner.policy._spec = copy.deepcopy(h.spec)
    h.fill()
    h.begin()
    before = h.writer.get_joint_command_snapshot()
    out = h.owner.commit_step(ticket)
    assert out["active"], out["reason"]
    assert h.writer.get_joint_command_snapshot() == before
    assert not h.publisher.frames


def test_upper_timing_ring_keeps_actual_failed_interval_without_committing(monkeypatch):
    h = UpperHarness()
    h.spec["max_dt_s"] = .05
    h.owner.policy._spec = copy.deepcopy(h.spec)
    h.fill()
    h.begin()
    for _ in range(40):
        assert h.push()["active"]
    assert len(h.owner.status()["step_timing"]["samples"]) == 32
    before = h.writer.get_joint_command_snapshot()
    previous_accepted = h.owner._controller.last_now
    provider = h.strategy.gravity_provider

    def delayed(**kwargs):
        h.clock.now += .04
        return provider(**kwargs)

    monkeypatch.setattr(h.strategy, "gravity_provider", delayed)
    out = h.push(.02)
    assert not out["active"]
    assert out["reason"].startswith("update interval exceeds limit: dt_s=0.060000000")
    assert "max_dt_s=0.050000000" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before
    timing = out["step_timing"]["samples"][-1]
    assert len(out["step_timing"]["samples"]) == 32
    assert timing["outcome"] == "faulted"
    assert timing["previous_accepted_monotonic"] == previous_accepted
    assert timing["update_dt_s"] == pytest.approx(.06)
    assert timing["max_dt_s"] == .05
    assert timing["evaluation_monotonic"] == pytest.approx(previous_accepted + .06)
    for field in ("prepare_lock_wait_ms", "capture_ms", "clone_ms",
                  "predict_and_controller_ms", "result_lock_wait_ms",
                  "commit_lock_wait_ms", "commit_ms", "total_ms"):
        assert timing[field] >= 0.
    assert h.owner.status(detail=False)["last_step_timing"] == timing
    assert not h.publisher.frames


def gravity_profile_harness():
    """The measured support amount, with synthetic constant feedback/transport."""
    h = UpperHarness()
    for lim in h.spec["limits"].values():
        lim.update(ff_cap_nm=4., ff_rate_nm_s=.2, q_rate_rad_s=.005,
                   residual_cap_nm=2., settle_time_s=1., command_torque_rate_nm_s=.2)
    h.spec.update(max_dt_s=.05, ki_by_joint={LEFT: 0.},
                  phase_timeouts_s=dict(support_transfer=24., ready_to_track=30.,
                                        tracking=24., holding=20.), max_total_duration_s=100.)
    h.owner.policy._spec = copy.deepcopy(h.spec)
    measured_q = .1 - 3.084579574264361 / 40.

    def measured(msg):
        msg.motor_state[MOTOR_INDICES[LEFT]].q = measured_q

    for _ in range(155):
        h.push(change=measured)
    h.begin()
    h.push(.001, change=measured)
    return h, measured


def test_upper_A_refresh_accounts_for_commit_work_at_10ms_without_double_settlement(monkeypatch):
    h, measured = gravity_profile_harness()
    original = h.writer.compare_and_update_joint_commands

    def cas(**kwargs):
        h.clock.now += .001  # Real acceptance is later than final budget refresh.
        return original(**kwargs)

    monkeypatch.setattr(h.writer, "compare_and_update_joint_commands", cas)
    before = h.writer.get_joint_command_snapshot()["commands"]
    begin = h.owner._began
    for _ in range(2400):
        accepted = h.owner._controller
        old = accepted.commands[LEFT]
        old_time = accepted.last_now
        old_stable = accepted.controllers[LEFT]._stable_s
        h.push(.006, change=measured, observe=False)
        ticket = h.owner.prepare_step()
        h.clock.now += .003  # Three milliseconds of final-check work.
        out = h.owner.commit_step(ticket)
        assert out["active"], out["reason"]
        candidate = h.owner._controller
        command = candidate.commands[LEFT]
        actual_dt = candidate.last_now - old_time
        assert actual_dt == pytest.approx(.01)
        assert abs(command["tau"]-old["tau"]) <= .2*actual_dt+1e-12
        assert abs(command["q"]-old["q"]) <= .005*actual_dt+1e-12
        assert 40.*(command["q"]-old["q"]) + command["tau"]-old["tau"] == pytest.approx(0., abs=1e-12)
        scalar = candidate.controllers[LEFT]
        if scalar.phase == "preparing" and abs(scalar.tau_nm-scalar._transfer_target) < 1e-10:
            assert scalar._stable_s == pytest.approx(old_stable+.009)  # Not .006+.009.
        if out["phase"] == "ready_to_track":
            break
    assert out["phase"] == "ready_to_track"
    assert h.clock.now-begin < 19.  # The old 6/10 ms budget misses the unchanged 24 s deadline.
    assert out["candidate"]["commands"][LEFT]["tau"] == pytest.approx(3.084579574264361)
    for name in UPPER_JOINTS:
        if name != LEFT:
            assert out["candidate"]["commands"][name] == before[name]
    events = [e for e in out["candidate"]["stage_events"] if e["phase"] == "ready_to_track"]
    assert len(events) == 1
    assert events[0]["accepted_monotonic"] == h.clock.now
    assert out["step_timing"]["samples"][-1]["final_refresh_update_dt_s"] == pytest.approx(.009)
    assert not h.publisher.frames


def test_upper_A_refresh_uses_new_feedback_without_rebinding_gravity(monkeypatch):
    h, measured = gravity_profile_harness()
    h.push(.006, change=measured, observe=False)
    accepted = h.owner._controller
    previous = accepted.snapshot()
    ticket = h.owner.prepare_step()
    packet = copy.deepcopy(h.owner._pending["candidate"].last_gravity)
    h.push(.003, change=measured, observe=False)
    out = h.owner.commit_step(ticket)
    assert out["active"], out["reason"]
    assert out["candidate"]["gravity_prediction"] == packet
    assert out["candidate"]["ideal_torque_state_sample_monotonic"] > packet["sample_monotonic"]
    assert accepted.snapshot() == previous
    assert out["candidate"]["commands"][LEFT]["tau"] == pytest.approx(.2*.009)


@pytest.mark.parametrize("delay", [.045, -.003])
def test_upper_A_refresh_clock_or_50ms_violation_never_commits(delay):
    h, measured = gravity_profile_harness()
    h.push(.006, change=measured, observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    h.clock.now += delay
    out = h.owner.commit_step(ticket)
    assert not out["active"] and out["requires_recovery"]
    if delay > 0:
        assert "refreshed update interval exceeds experiment bound" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


def test_upper_A_final_policy_time_cannot_exceed_50ms_since_last_acceptance(monkeypatch):
    h, measured = gravity_profile_harness()
    h.push(.006, change=measured, observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    authorize = h.owner.policy.authorize
    calls = [0]

    def delayed_final_policy(**kwargs):
        authorize(**kwargs)
        calls[0] += 1
        if calls[0] == 3:
            h.clock.now += .045  # Pending age 45 ms; accepted-to-commit age 51 ms.

    monkeypatch.setattr(h.owner.policy, "authorize", delayed_final_policy)
    out = h.owner.commit_step(ticket)
    assert calls[0] == 3
    assert not out["active"] and out["requires_recovery"]
    assert "upper final commit interval exceeds limit: dt_s=0.051000000" in out["reason"]
    assert h.writer.get_joint_command_snapshot() == before


def test_upper_A_slow_CAS_fault_records_real_accepted_pair_without_rollback(monkeypatch):
    h, measured = gravity_profile_harness()
    h.push(.006, change=measured, observe=False)
    ticket = h.owner.prepare_step()
    before = h.writer.get_joint_command_snapshot()
    cas = h.writer.compare_and_update_joint_commands

    def delayed_cas(**kwargs):
        result = cas(**kwargs)
        h.clock.now += .045
        return result

    monkeypatch.setattr(h.writer, "compare_and_update_joint_commands", delayed_cas)
    out = h.owner.commit_step(ticket)
    assert not out["active"] and out["requires_recovery"]
    assert "upper final commit interval exceeds limit: dt_s=0.051000000" in out["reason"]
    assert out["commits"] == out["compensation_updates"] == 1
    accepted = h.writer.get_joint_command_snapshot()
    assert accepted != before
    assert out["last_committed_snapshot"] == accepted
    assert h.owner._controller.last_now == h.clock.now
    assert out["step_timing"]["samples"][-1]["accepted_monotonic"] == h.clock.now
