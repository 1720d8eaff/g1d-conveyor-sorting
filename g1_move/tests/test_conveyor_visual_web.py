"""Visual gating and camera ownership at the local HTTP boundary."""
from __future__ import annotations

import http.client
import json
import threading

import pytest

from g1_move.conveyor_web import ConveyorRuntime, _trace_row, make_server
from test_conveyor_web import TinySimulation, wait_until


class VisualSimulation(TinySimulation):
    def __init__(self, root, config=None):
        self.spawned = self.approved = False
        self.camera_threads = []
        super().__init__(root, config)

    def snapshot(self):
        state = super().snapshot()
        confirmed = self.spawned and self.ticks >= 3
        waiting = confirmed and not self.approved
        state.update(
            status='finished' if self.approved and self.ticks >= 6 else
                   'awaiting_approval' if waiting else 'running' if self.ticks else 'ready',
            stage='awaiting_approval' if waiting else 'tracking' if self.approved else
                  'watching' if self.ticks >= 2 else 'orienting',
            vision=dict(status='confirmed' if confirmed else 'searching', detected=confirmed,
                        track_confirmed=confirmed, observation_age_s=0. if confirmed else None,
                        position_m=[.3, .2, .4] if confirmed else None,
                        velocity_m_s=[0., -.1, 0.] if confirmed else None,
                        source='rendered_rgbd'),
            perception_gate=dict(motion_allowed=self.approved,
                                 reason='awaiting_approval' if waiting else 'awaiting_visual_detection'),
            environment=dict(spawned=self.spawned, clock_s=self.ticks * .01, entry_side='left'),
            observation=dict(side='right', waist_target_rad=-.5, ready=self.ticks >= 2),
            approval=dict(required=True, approved=self.approved, pending=waiting),
        )
        return state

    def step(self, dt=.01):
        if self.snapshot()['status'] != 'awaiting_approval':
            self.ticks += 1
        return self.snapshot()

    def spawn_object(self):
        self.spawned = True
        return self.snapshot()

    def approve_tracking(self):
        if not self.snapshot()['vision']['track_confirmed']:
            raise ValueError('相机尚未确认目标')
        self.approved = True
        return self.snapshot()

    def vision_frame(self):
        self.camera_threads.append(threading.current_thread().name)
        return b'\xff\xd8robot-camera\xff\xd9'


def test_watching_keeps_running_and_spawn_never_approves_or_resumes(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=VisualSimulation)
    try:
        runtime.command({'action': 'start'})
        wait_until(lambda: runtime.snapshot()['time_s'] >= .04)
        state = runtime.command({'action': 'pause'})
        assert state['stage'] == 'watching'
        assert not state['vision']['track_confirmed']
        assert not state['perception_gate']['motion_allowed']
        frozen = state['time_s']
        with pytest.raises(ValueError, match='视觉'):
            runtime.command({'action': 'approve_tracking'})
        state = runtime.command({'action': 'spawn_object'})
        assert state['environment']['spawned']
        assert state['playback'] == 'paused'
        assert state['time_s'] == frozen
        assert not state['approval']['approved']
        assert not state['perception_gate']['motion_allowed']
        assert state['status'] == 'awaiting_approval'
        runtime.command({'action': 'approve_tracking'})
        wait_until(lambda: runtime.snapshot()['status'] == 'finished')
        assert runtime.snapshot()['approval']['approved']
    finally:
        runtime.close()


def test_runtime_rejects_approval_if_visual_confirmation_is_missing(tmp_path):
    class InconsistentVisualSimulation(VisualSimulation):
        def snapshot(self):
            state = super().snapshot()
            state['status'] = 'awaiting_approval'
            return state

    runtime = ConveyorRuntime(tmp_path, simulation_factory=InconsistentVisualSimulation)
    try:
        with pytest.raises(ValueError, match='相机尚未确认'):
            runtime.command({'action': 'approve_tracking'})
        assert not runtime.snapshot()['approval']['approved']
    finally:
        runtime.close()


def test_robot_camera_http_only_reads_worker_cache(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=VisualSimulation)
    server = make_server(runtime, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        wait_until(lambda: runtime.snapshot()['vision_render']['available'])
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=2)
        connection.request('GET', '/vision.jpg')
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader('Content-Type') == 'image/jpeg'
        assert response.read() == b'\xff\xd8robot-camera\xff\xd9'
        connection.close()
        sim = VisualSimulation.created[-1]
        assert sim.camera_threads
        assert set(sim.camera_threads) == {'conveyor-mujoco'}
        assert runtime.snapshot()['time_s'] == 0.
        runtime.camera({'azimuth': 20})
        assert runtime.snapshot()['observation']['waist_target_rad'] == -.5
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_visual_trace_keeps_sensor_gate_and_environment_separate():
    state = VisualSimulation(None).snapshot()
    state['limits'] = {'arm_speed_rad_s': .75, 'waist_speed_rad_s': .375,
                       'preparation_arm_speed_rad_s': .75,
                       'observation_waist_speed_rad_s': .2}
    row = _trace_row('coordinated', state)
    assert row['waist_speed_limit_rad_s'] == .2
    assert row['vision']['position_m'] is None
    assert row['perception_gate']['motion_allowed'] is False
    assert row['environment']['spawned'] is False
    assert row['observation']['side'] == 'right'
    assert json.loads(json.dumps(row))['vision']['source'] == 'rendered_rgbd'
