"""Fixed-step playback scheduling, using only deterministic lightweight substitutes."""
from __future__ import annotations

import copy
import queue
import threading

import pytest

from g1_move.conveyor_web import ConveyorRuntime, TICK_S
from test_conveyor_web import TinySimulation, wait_until


class StepScript:
    def __init__(self, stage="preparing", transitions=()):
        self.state = dict(stage=stage, status="running", time_s=0.,
                          approval=dict(pending=False, approved=False),
                          limits=dict(arm_speed_rad_s=.75, preparation_arm_speed_rad_s=.75,
                                      waist_speed_rad_s=.375))
        self.transitions = list(transitions)
        self.steps = []

    def snapshot(self):
        return copy.deepcopy(self.state)

    def step(self, dt):
        self.steps.append(dt)
        self.state["time_s"] += dt
        if self.transitions:
            self.state.update(self.transitions.pop(0))
        return self.snapshot()


class PlaybackHarness(ConveyorRuntime):
    """Use the production batch method without creating a worker or a renderer."""
    def __init__(self):
        self._playing = True
        self._done = threading.Event()
        self._requests = queue.Queue()
        self.published = []
        self.recorded = []
        self.exports = 0

    def _publish(self, state):
        self.published.append(copy.deepcopy(state))

    def _record(self, state):
        self.recorded.append(copy.deepcopy(state))

    def _export(self):
        self.exports += 1


@pytest.mark.parametrize("stage,steps", [
    ("natural", 5), ("preparing", 5), ("orienting", 5), ("watching", 1),
    ("tracking", 1), ("vision_lost", 1), ("closing", 1), ("captured", 1),
    ("lifting", 1), ("holding", 1),
])
def test_first_step_alone_batches_five_original_fixed_steps(stage, steps):
    runtime, sim = PlaybackHarness(), StepScript(stage)
    limits = copy.deepcopy(sim.state["limits"])
    runtime._advance_playback(sim)
    assert sim.steps == [TICK_S] * steps
    assert sim.state["time_s"] == pytest.approx(TICK_S * steps)
    assert len(runtime.published) == len(runtime.recorded) == steps
    assert all(row["limits"] == limits for row in runtime.recorded)


@pytest.mark.parametrize("status", ["awaiting_approval", "awaiting_grasp", "blocked", "finished"])
@pytest.mark.parametrize("halt_step", [1, 3])
def test_each_substep_stops_immediately_at_gate_or_terminal_state(status, halt_step):
    transitions = [{}] * (halt_step - 1) + [{"status": status}]
    runtime, sim = PlaybackHarness(), StepScript(transitions=transitions)
    runtime._advance_playback(sim)
    assert sim.steps == [TICK_S] * halt_step
    assert not runtime._playing
    assert runtime.exports == (0 if status in ("awaiting_approval", "awaiting_grasp") else 1)
    assert runtime.published[-1]["status"] == status


@pytest.mark.parametrize("gate", [
    {"status": "awaiting_approval"}, {"stage": "awaiting_approval"},
    {"status": "awaiting_grasp"}, {"stage": "planning_grasp"},
    {"approval": {"pending": True, "approved": False}},
])
def test_already_pending_approval_never_steps_even_if_playback_flag_is_set(gate):
    runtime, sim = PlaybackHarness(), StepScript()
    sim.state.update(gate)
    runtime._advance_playback(sim)
    assert sim.steps == []
    assert not runtime._playing


@pytest.mark.parametrize("next_stage", ["watching", "tracking"])
def test_first_step_batch_ends_when_leaving_accelerated_stages(next_stage):
    runtime, sim = PlaybackHarness(), StepScript(transitions=[{"stage": "orienting"}, {"stage": next_stage}])
    runtime._advance_playback(sim)
    assert len(sim.steps) == 2
    assert runtime._playing
    runtime._advance_playback(sim)
    assert len(sim.steps) == 3


def test_queued_command_gets_control_between_substeps():
    runtime, sim = PlaybackHarness(), StepScript()
    runtime._requests.put(("pause", {}, {}))
    runtime._advance_playback(sim)
    assert sim.steps == [TICK_S]


class FullTwoStepSimulation(TinySimulation):
    def __init__(self, root, config=None):
        self.approved = False
        self.approvals = 0
        self.step_history = []
        super().__init__(root, config)

    def snapshot(self):
        state = super().snapshot()
        phase = ("natural" if self.ticks == 0 else "preparing" if self.ticks < 7 else
                 "orienting" if self.ticks < 10 else "watching" if self.ticks < 12 else
                 "awaiting_approval" if not self.approved else "tracking" if self.ticks < 15 else
                 "closing" if self.ticks < 18 else "captured" if self.ticks < 20 else
                 "lifting" if self.ticks < 24 else "holding" if self.ticks < 26 else "done")
        state.update(stage=phase, status="awaiting_approval" if phase == "awaiting_approval" else
                     "finished" if phase == "done" else "running" if self.ticks else "ready",
                     approval=dict(required=True, pending=phase == "awaiting_approval", approved=self.approved),
                     vision=dict(track_confirmed=True),
                     capture=dict(captured=self.ticks >= 20, lift_height_m=.05 if phase == "done" else 0.))
        return state

    def step(self, dt):
        assert not self.snapshot()["approval"]["pending"]
        assert dt == TICK_S
        self.ticks += 1
        self.step_history.append(self.snapshot()["stage"])
        return self.snapshot()

    def approve_tracking(self):
        assert self.snapshot()["approval"]["pending"]
        self.approved = True
        self.approvals += 1
        return self.snapshot()


def test_worker_single_step_and_one_approval_cover_tracking_grasp_and_full_lift(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=FullTwoStepSimulation)
    try:
        state = runtime.command({"action": "step"})
        assert state["time_s"] == TICK_S
        assert state["playback"] == "paused"
        assert state["playback_timing"] == dict(first_step_rate=5, other_stage_rate=1,
            current_stage_rate=5, simulation_step_s=TICK_S, basis="wall_time_target",
            control_limits_unchanged=True)
        runtime.command({"action": "start"})
        wait_until(lambda: runtime.snapshot()["status"] == "awaiting_approval")
        assert runtime.snapshot()["time_s"] == .12
        assert runtime.snapshot()["playback"] == "paused"
        assert runtime.snapshot()["playback_timing"]["current_stage_rate"] == 1
        sim = FullTwoStepSimulation.created[-1]
        assert sim.approvals == 0
        runtime.command({"action": "approve_tracking"})
        wait_until(lambda: runtime.snapshot()["status"] == "finished")
        assert sim.approvals == 1
        assert {"tracking", "closing", "captured", "lifting", "holding", "done"} <= set(sim.step_history)
        assert runtime.snapshot()["capture"]["lift_height_m"] == .05
        assert runtime.snapshot()["approval"]["approved"]
        assert runtime.snapshot()["playback_timing"]["current_stage_rate"] == 1
    finally:
        runtime.close()
