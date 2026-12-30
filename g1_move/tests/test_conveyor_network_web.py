"""Network lifecycle at the web boundary, without MuJoCo, inference or hardware."""
from __future__ import annotations

import copy
import csv
import io
import json
import sys
import threading
import time
import types

import pytest

from g1_move import conveyor_web
from g1_move.conveyor_web import ConveyorRuntime, _playback_halted, _trace_row
from test_conveyor_web import TinySimulation, wait_until


class NetworkSimulation(TinySimulation):
    def __init__(self, root, config=None):
        self.owner = threading.get_ident()
        self.access_threads = []
        self.polls = 0
        self.raises = False
        self.approved = False
        self.completion = threading.Event()
        self.outcome = 'ready'
        self.result_received = False
        super().__init__(root, {'grasp_backend': 'anygrasp', **(config or {})})

    def _owner(self):
        self.access_threads.append(threading.get_ident())
        assert threading.get_ident() == self.owner

    def step(self, dt=.01):
        self._owner()
        assert not _playback_halted(self.snapshot()), 'runtime must not step a waiting model'
        return super().step(dt)

    def reset(self, config=None):
        self._owner()
        self.approved = self.result_received = False
        self.completion = threading.Event()
        self.raises = False
        return super().reset(config)

    def snapshot(self):
        state = super().snapshot()
        result = self.outcome if self.result_received else 'running' if self.ticks >= 2 else 'pending'
        planning = self.ticks >= 2 and not self.result_received
        waiting = self.ticks >= 2 and self.result_received and result == 'ready' and not self.approved
        failed = self.result_received and result in ('error', 'rejected')
        state.update(
            status='blocked' if failed else 'awaiting_grasp' if planning else 'awaiting_approval' if waiting
                   else 'finished' if self.approved and self.ticks >= 4 else 'running' if self.ticks else 'ready',
            stage='done' if failed else 'planning_grasp' if planning else 'awaiting_approval' if waiting
                  else 'tracking' if self.approved else 'preparing',
            approval=dict(required=True, pending=waiting, approved=self.approved),
            vision=dict(track_confirmed=self.ticks >= 2),
            network_grasp=dict(enabled=True, backend=self.config['grasp_backend'], status=result,
                message='候选准备' if planning else '候选结果', capture_time_s=.02 if self.ticks >= 2 else None,
                wall_elapsed_s=self.polls * .05, worker_stage='inference', inference_s=.677 if self.result_received else None,
                candidate_count=65 if self.result_received else 0,
                selected_candidate_id=0 if self.result_received and result == 'ready' else None,
                simulation_only=True, diagnostics={'large_debug_payload': [1, 2, 3]}),
        )
        return state

    def poll_external(self):
        self._owner()
        if self.snapshot()['status'] != 'awaiting_grasp':
            return False
        self.polls += 1
        if self.raises:
            raise RuntimeError('isolated worker result error')
        if self.completion.is_set():
            self.result_received = True
        return True

    def approve_tracking(self):
        self._owner()
        assert self.snapshot()['status'] == 'awaiting_approval'
        self.approved = True
        return self.snapshot()

    def close(self):
        self._owner()
        super().close()


def waiting_runtime(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=NetworkSimulation)
    runtime.command({'action': 'start'})
    wait_until(lambda: runtime.snapshot()['status'] == 'awaiting_grasp')
    return runtime, NetworkSimulation.created[-1]


def test_paused_network_polling_runs_on_owner_and_never_approves_or_advances(tmp_path):
    runtime, sim = waiting_runtime(tmp_path)
    try:
        wait_until(lambda: sim.polls >= 2)
        assert runtime.snapshot()['playback'] == 'paused'
        frozen = runtime.snapshot()['time_s']
        assert frozen == .02
        for action in ('start', 'step', 'approve_tracking'):
            with pytest.raises(ValueError):
                runtime.command({'action': action})
        runtime.command({'action': 'pause'})
        polls = sim.polls
        wait_until(lambda: sim.polls > polls)
        sim.completion.set()
        wait_until(lambda: runtime.snapshot()['status'] == 'awaiting_approval')
        time.sleep(.07)
        state = runtime.snapshot()
        assert state['time_s'] == frozen
        assert state['playback'] == 'paused'
        assert not state['approval']['approved']
        assert state['network_grasp']['selected_candidate_id'] == 0
        assert set(sim.access_threads) == {sim.owner}
        assert sim.owner != threading.get_ident()
        runtime.command({'action': 'approve_tracking'})
        wait_until(lambda: runtime.snapshot()['status'] == 'finished')
        assert runtime.snapshot()['approval']['approved']
    finally:
        runtime.close()
    assert sim.closed
    assert set(sim.access_threads) == {sim.owner}


def test_running_metadata_updates_without_trace_flood_and_ready_is_exported(tmp_path):
    runtime, sim = waiting_runtime(tmp_path)
    try:
        wait_until(lambda: sim.polls >= 2)
        rows = len(runtime.report()['episode_trace'])
        previous_poll = sim.polls
        wait_until(lambda: sim.polls >= previous_poll + 3)
        assert len(runtime.report()['episode_trace']) == rows
        assert runtime.snapshot()['network_grasp']['wall_elapsed_s'] > previous_poll * .05
        sim.completion.set()
        wait_until(lambda: runtime.snapshot()['status'] == 'awaiting_approval')
        report = runtime.report()
        row = report['episode_trace'][-1]
        assert row['time_s'] == .02
        assert row['grasp_backend'] == 'anygrasp'
        assert row['network_grasp']['status'] == 'ready'
        assert row['network_grasp']['inference_s'] == .677
        assert row['network_grasp']['selected_candidate_id'] == 0
        assert 'diagnostics' not in row['network_grasp']
        assert 'diagnostics' in report['current_state']['network_grasp']
        csv_rows = list(csv.DictReader(io.StringIO(runtime.report_csv(report).decode('utf-8-sig'))))
        assert json.loads(csv_rows[-1]['network_grasp']) == row['network_grasp']
    finally:
        runtime.close()


@pytest.mark.parametrize('outcome', ['error', 'rejected'])
def test_network_failure_stays_paused_and_exports_without_geometric_fallback(tmp_path, outcome):
    runtime, sim = waiting_runtime(tmp_path)
    try:
        sim.outcome = outcome
        sim.completion.set()
        wait_until(lambda: runtime.snapshot()['status'] == 'blocked')
        wait_until(lambda: bool(list((tmp_path / 'runs').glob('conveyor-sim-*.json'))))
        state = runtime.snapshot()
        assert state['playback'] == 'paused'
        assert state['time_s'] == .02
        assert state['config']['grasp_backend'] == 'anygrasp'
        assert state['network_grasp']['status'] == outcome
        assert not state['approval']['approved']
        with pytest.raises(ValueError):
            runtime.command({'action': 'approve_tracking'})
        assert runtime.report()['episode_trace'][-1]['network_grasp']['status'] == outcome
    finally:
        runtime.close()


def test_reset_preserves_backend_and_does_not_publish_old_pending_result(tmp_path):
    runtime, sim = waiting_runtime(tmp_path)
    try:
        old_completion = sim.completion
        runtime.command({'action': 'reset'})
        old_completion.set()
        time.sleep(.08)
        state = runtime.snapshot()
        assert state['time_s'] == 0.
        assert state['playback'] == 'paused'
        assert state['config']['grasp_backend'] == 'anygrasp'
        assert state['network_grasp']['status'] == 'pending'
        assert not state['approval']['approved']
        assert runtime.report()['episode_trace'] == []
    finally:
        runtime.close()


def test_unexpected_poll_error_stops_and_does_not_auto_retry_until_reset(tmp_path):
    runtime, sim = waiting_runtime(tmp_path)
    try:
        sim.raises = True
        wait_until(lambda: runtime.snapshot()['service_error'] is not None)
        count = sim.polls
        time.sleep(.12)
        assert sim.polls == count
        assert runtime.snapshot()['time_s'] == .02
        assert runtime.snapshot()['playback'] == 'paused'
        assert len([row for row in runtime.diagnostics()['events'] if row['code'] == 'external_poll_error']) == 1
        runtime.command({'action': 'reset'})
        assert runtime.snapshot()['service_error'] is None
        runtime.command({'action': 'start'})
        wait_until(lambda: sim.polls > count)
    finally:
        runtime.close()


@pytest.mark.parametrize('backend', ['anygrasp', 'graspnet'])
def test_network_compare_is_rejected_before_creating_models(tmp_path, backend):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=NetworkSimulation)
    try:
        runtime.command({'action': 'configure', 'config': {'grasp_backend': backend}})
        created = len(NetworkSimulation.created)
        with pytest.raises(ValueError, match='不会自动切换'):
            runtime.command({'action': 'compare'})
        assert len(NetworkSimulation.created) == created
        assert runtime._compare_thread is None
        assert runtime.snapshot()['comparison']['status'] == 'idle'
        assert runtime.snapshot()['config']['grasp_backend'] == backend
    finally:
        runtime.close()


@pytest.mark.parametrize('gate', [{'status': 'awaiting_grasp'}, {'stage': 'planning_grasp'}])
def test_network_wait_is_a_playback_halt_even_without_pending_approval(gate):
    assert _playback_halted({**gate, 'approval': {'pending': False, 'approved': False}})


def test_network_wait_trace_has_zero_waist_motion_and_bounded_metadata():
    row = _trace_row('fixed', {'stage': 'planning_grasp', 'config': {'grasp_backend': 'anygrasp'},
        'limits': {'preparation_arm_speed_rad_s': .75, 'waist_speed_rad_s': .75},
        'network_grasp': {'status': 'running', 'backend': 'anygrasp', 'selected': {'huge': []}}})
    assert row['waist_speed_limit_rad_s'] == 0.
    assert row['network_grasp'] == {'status': 'running', 'backend': 'anygrasp'}


@pytest.mark.parametrize('network', [None, {'enabled': True, 'backend': 'graspnet', 'status': 'ready'},
    {'enabled': True, 'backend': 'anygrasp', 'status': 'running'}])
def test_runtime_rejects_inconsistent_network_approval_before_calling_sequence(tmp_path, network):
    class Inconsistent(NetworkSimulation):
        def snapshot(self):
            state = super().snapshot()
            state.update(status='awaiting_approval', vision={'track_confirmed': True}, network_grasp=network)
            return state

    runtime = ConveyorRuntime(tmp_path, simulation_factory=Inconsistent)
    try:
        with pytest.raises(ValueError, match='网络抓取候选尚未就绪'):
            runtime.command({'action': 'approve_tracking'})
        assert not runtime.snapshot()['approval']['approved']
    finally:
        runtime.close()


def test_default_runtime_imports_network_sequence_without_loading_real_model(tmp_path, monkeypatch):
    fake_module = types.ModuleType('g1_move.conveyor_network_sequence')
    fake_module.NetworkConveyorSequence = TinySimulation
    monkeypatch.setitem(sys.modules, 'g1_move.conveyor_network_sequence', fake_module)
    runtime = ConveyorRuntime(tmp_path)
    try:
        assert runtime.simulation_factory is TinySimulation
        assert runtime.snapshot()['time_s'] == 0.
    finally:
        runtime.close()


def test_serve_configuration_uses_network_sequence_for_initial_and_override(monkeypatch, tmp_path):
    calls = []
    fake_module = types.ModuleType('g1_move.conveyor_network_sequence')

    def sequence(project, config):
        calls.append((project, copy.deepcopy(config)))

    fake_module.NetworkConveyorSequence = sequence
    monkeypatch.setitem(sys.modules, 'g1_move.conveyor_network_sequence', fake_module)

    class Runtime:
        closed = False

        def __init__(self, root, simulation_factory):
            simulation_factory(root)
            simulation_factory(root, {'grasp_backend': 'geometric'})

        def close(self):
            self.closed = True

    class Server:
        server_port = 0
        closed = False

        def serve_forever(self, poll_interval):
            raise KeyboardInterrupt

        def server_close(self):
            self.closed = True

    monkeypatch.setattr(conveyor_web, 'ConveyorRuntime', Runtime)
    monkeypatch.setattr(conveyor_web, 'make_server',
                        lambda runtime, port, *, hardware_context=None: Server())
    conveyor_web.serve(tmp_path, port=0, config={'grasp_backend': 'anygrasp'})
    assert calls == [(tmp_path, {'grasp_backend': 'anygrasp'}), (tmp_path, {'grasp_backend': 'geometric'})]
