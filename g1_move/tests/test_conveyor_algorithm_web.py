"""Cached algorithm views without loading a renderer, camera or grasp model."""
from __future__ import annotations

import http.client
import json
import threading

from g1_move.conveyor_web import ConveyorRuntime, make_server
from test_conveyor_web import TinySimulation, wait_until


class PointSimulation(TinySimulation):
    def __init__(self, root, config=None):
        self.capture_threads = []
        self.available = True
        self.invalid = False
        super().__init__(root, config)

    def algorithm_view(self):
        self.capture_threads.append(threading.current_thread().name)
        return dict(available=self.available, frame='world', frame_id='observed-1', capture_time_s=0.,
                    points_world_m=[[.31, .22, float('nan') if self.invalid else .85]] if self.available else [],
                    colors_rgb=[[220, 100, 20]] if self.available else [], target_mask=[True] if self.available else [],
                    observation={'position_m': [.31, .22, .85], 'capture_time_s': 0.,
                                 'source': 'measured', 'track_confirmed': False} if self.available else None,
                    estimate=None, counts={'valid_depth_pixels': 1, 'rendered_pixels': 76800,
                                           'target_points': 1, 'display_points': 1},
                    sensor={'profile': self.config.get('sensor_profile', 'stereo_mild'), 'calibrated': False},
                    limitations=['Observed samples only; no hidden surfaces.'])

    def reset(self, config=None):
        self.available = False
        return super().reset(config)


def test_algorithm_http_reads_owner_cache_and_does_not_publish_points_in_state(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=PointSimulation)
    server = make_server(runtime, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        wait_until(lambda: runtime.snapshot()['algorithm_render']['available'])
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=2)
        for _ in range(8):
            connection.request('GET', '/api/vision/algorithm')
            response = connection.getresponse()
            assert response.status == 200
            packet = json.loads(response.read())
            assert packet['points_world_m'] == [[.31, .22, .85]]
            assert packet['cache_generation'] == 0
            assert packet['observation']['source'] == 'measured'
            assert packet['sensor']['calibrated'] is False
        connection.close()
        state = runtime.snapshot()
        assert 'points_world_m' not in json.dumps(state)
        assert state['time_s'] == 0.
        assert state['algorithm_render']['frame_id'] == 'observed-1'
        assert set(PointSimulation.created[-1].capture_threads) == {'conveyor-mujoco'}
        packet = runtime.algorithm_view()
        packet['points_world_m'][0][0] = 99
        assert runtime.algorithm_view()['points_world_m'][0][0] == .31
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_reset_clears_cloud_and_increments_generation_before_new_capture(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=PointSimulation)
    try:
        wait_until(lambda: runtime.snapshot()['algorithm_render']['available'])
        reset = runtime.command({'action': 'configure', 'config': {
            'spawn_mode': 'random_left', 'sensor_profile': 'reflection_stress'}})
        assert reset['algorithm_render']['cache_generation'] == 1
        assert not reset['algorithm_render']['available']
        assert not runtime.algorithm_view()['available']
        assert runtime.algorithm_view()['points_world_m'] == []
        wait_until(lambda: runtime.algorithm_view()['sensor'].get('profile') == 'reflection_stress')
        assert runtime.algorithm_view()['cache_generation'] == 1
        assert runtime.snapshot()['config']['spawn_mode'] == 'random_left'
        assert runtime.snapshot()['time_s'] == 0.
    finally:
        runtime.close()


def test_invalid_capture_is_removed_instead_of_retaining_old_points(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=PointSimulation)
    try:
        wait_until(lambda: runtime.snapshot()['algorithm_render']['available'])
        PointSimulation.created[-1].invalid = True
        wait_until(lambda: runtime.snapshot()['algorithm_render']['error'] is not None)
        assert not runtime.snapshot()['algorithm_render']['available']
        packet = runtime.algorithm_view()
        assert not packet['available']
        assert packet['points_world_m'] == []
        assert 'ValueError' in packet['error']
        assert runtime.snapshot()['service_error'] is None
    finally:
        runtime.close()


def test_legacy_simulation_without_sensor_never_builds_cloud_from_environment_truth(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    try:
        assert runtime.snapshot()['cube_position_m'] == [0., 0., .2]
        packet = runtime.algorithm_view()
        assert packet['points_world_m'] == []
        assert packet['observation'] is None
        assert not packet['available']
        assert not runtime.snapshot()['algorithm_render']['available']
    finally:
        runtime.close()
