"""Observable behavior of the local conveyor simulation service."""
from __future__ import annotations

import http.client
import json
import time
import csv
import pytest

from g1_move.conveyor_web import ConveyorRuntime, make_server


class TinySimulation:
    """Fast, deterministic substitute for the expensive MuJoCo asset load."""

    created = []

    def __init__(self, root, config=None):
        self.config = dict(config or {})
        self.config.setdefault("mode", "coordinated")
        self.config.setdefault("profile", "constrained")
        self.ticks = 0
        self.closed = False
        self.created.append(self)

    def reset(self, config=None):
        self.config.update(config or {})
        self.ticks = 0
        return self.snapshot()

    def step(self, dt=.01):
        assert dt == .01
        self.ticks += 1
        return self.snapshot()

    def snapshot(self):
        return {
            "config": dict(self.config), "status": "finished" if self.ticks >= 4 else "ready" if self.ticks == 0 else "running",
            "time_s": self.ticks * .01, "mode": self.config["mode"], "profile": self.config["profile"],
            "position_error_m": .1 if self.config["mode"] == "fixed" else .02,
            "orientation_error_deg": 0., "summary": {"completion_fraction": self.ticks / 4, "saturation_fraction": 0.},
            "cube_position_m": [self.ticks * .01, 0., .2], "tcp_position_m": [0., 0., .3],
            "target_position_m": [self.ticks * .01, 0., .3], "joint_positions": {"torso_Joint": 0.},
            "saturation": [], "collision": {"passed": True, "self_collisions": [], "world_collisions": []},
            "hardware_enabled": False, "physical_grasp_verified": False,
        }

    def render(self, camera=None):
        return b"\xff\xd8\xff\xd9"

    def close(self):
        self.closed = True


def wait_until(predicate, timeout=3):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    assert predicate()


class GatedSimulation(TinySimulation):
    """Exercise runtime authorization and ownership without loading GL assets."""

    def __init__(self, root, config=None):
        self.approved = False
        super().__init__(root, config)

    def reset(self, config=None):
        self.approved = False
        return super().reset(config)

    def step(self, dt=.01):
        if self.ticks == 2 and not self.approved:
            return self.snapshot()
        return super().step(dt)

    def approve_tracking(self):
        if self.ticks != 2 or self.approved:
            raise ValueError('需要完成第一步并等待批准')
        self.approved = True
        return self.snapshot()

    def snapshot(self):
        state = super().snapshot()
        waiting = self.ticks == 2 and not self.approved
        state['stage'] = 'awaiting_approval' if waiting else 'tracking' if self.approved else 'preparing'
        if waiting:
            state['status'] = 'awaiting_approval'
        state['approval'] = dict(required=True, pending=waiting, approved=self.approved)
        state['cube_visible'] = self.ticks >= 2
        state['events'] = [dict(id=1, time_s=0., tracking_time_s=0., level='info', code='reset', message='已重置', details={})]
        if self.ticks >= 2:
            state['events'].append(dict(id=2, time_s=.02, tracking_time_s=0., level='info', code='preparation_complete', message='等待批准', details={}))
        return state


def test_runtime_requires_explicit_approval_and_reset_revokes_it(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=GatedSimulation)
    try:
        with pytest.raises(ValueError):
            runtime.command({'action': 'approve_tracking'})
        runtime.command({'action': 'start'})
        wait_until(lambda: runtime.snapshot()['status'] == 'awaiting_approval')
        assert runtime.snapshot()['playback'] == 'paused'
        frozen = runtime.snapshot()['time_s']
        for action in ('start', 'step'):
            with pytest.raises(ValueError, match='批准'):
                runtime.command({'action': action})
        time.sleep(.05)
        assert runtime.snapshot()['time_s'] == frozen
        runtime.command({'action': 'approve_tracking'})
        wait_until(lambda: runtime.snapshot()['status'] == 'finished')
        assert runtime.snapshot()['approval']['approved']
        runtime.command({'action': 'reset'})
        assert not runtime.snapshot()['approval']['approved']
        with pytest.raises(ValueError):
            runtime.command({'action': 'approve_tracking'})
    finally:
        runtime.close()


def test_comparison_waits_for_separate_approval_and_cannot_approve_live_run(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=GatedSimulation)
    try:
        runtime.command({'action': 'compare'})
        wait_until(lambda: runtime.snapshot()['comparison']['status'] == 'awaiting_approval')
        results = runtime.report()['comparison']['results']
        assert len(results) == 2
        assert all(run['final_state']['time_s'] == .02 for run in results)
        time.sleep(.05)
        assert all(run['final_state']['time_s'] == .02 for run in runtime.report()['comparison']['results'])
        assert not runtime.snapshot()['approval']['approved']
        runtime.command({'action': 'approve_comparison'})
        wait_until(lambda: runtime.snapshot()['comparison']['status'] == 'complete')
        assert all(run['final_state']['approval']['approved'] for run in runtime.report()['comparison']['results'])
        assert not runtime.snapshot()['approval']['approved']
        assert runtime.snapshot()['time_s'] == 0.
        runtime.command({'action': 'compare'})
        wait_until(lambda: runtime.snapshot()['comparison']['status'] == 'awaiting_approval')
        runtime.command({'action': 'configure', 'config': {'lane_offset_m': .01}})
        with pytest.raises(ValueError, match='批准'):
            runtime.command({'action': 'approve_comparison'})
        assert runtime.snapshot()['comparison']['status'] == 'idle'
    finally:
        runtime.close()


@pytest.mark.parametrize('scale', [3, 5])
def test_comparison_preserves_speed_scale_and_exports_phase_limits(tmp_path, scale):
    class SpeedGatedSimulation(GatedSimulation):
        def snapshot(self):
            state = super().snapshot()
            selected = self.config.get('motion_speed_scale', 1)
            state['limits'] = dict(arm_speed_rad_s=.15 * selected,
                                   waist_speed_rad_s=.075 * selected,
                                   preparation_arm_speed_rad_s=.75)
            return state

    runtime = ConveyorRuntime(tmp_path, simulation_factory=SpeedGatedSimulation)
    try:
        runtime.command({'action': 'configure', 'config': {'motion_speed_scale': scale}})
        runtime.command({'action': 'compare'})
        wait_until(lambda: runtime.snapshot()['comparison']['status'] == 'awaiting_approval')
        waiting = runtime.report()['comparison']['results']
        assert {run['mode'] for run in waiting} == {'fixed', 'coordinated'}
        for run in waiting:
            assert run['config']['motion_speed_scale'] == scale
            assert isinstance(run['config']['motion_speed_scale'], int)
            assert run['final_state']['config']['motion_speed_scale'] == scale
            assert run['trace'][-1]['stage'] == 'awaiting_approval'
            assert all(row['motion_speed_scale'] == scale for row in run['trace'])
            assert all(row['arm_speed_limit_rad_s'] == .75 for row in run['trace'])
            assert all(row['waist_speed_limit_rad_s'] == 0. for row in run['trace'])

        runtime.command({'action': 'approve_comparison'})
        wait_until(lambda: runtime.snapshot()['comparison']['status'] == 'complete')
        report = runtime.report()
        for run in report['comparison']['results']:
            assert run['config']['motion_speed_scale'] == scale
            tracking = [row for row in run['trace'] if row['stage'] == 'tracking']
            assert tracking
            assert all(row['arm_speed_limit_rad_s'] == pytest.approx(.15 * scale) for row in tracking)
            assert all(row['waist_speed_limit_rad_s'] == pytest.approx(.075 * scale) for row in tracking)
        assert not runtime.snapshot()['approval']['approved']
        assert runtime.snapshot()['time_s'] == 0.

        json_file, = (tmp_path / 'runs').glob('conveyor-sim-*.json')
        saved = json.loads(json_file.read_text())
        assert all(run['config']['motion_speed_scale'] == scale for run in saved['comparison']['results'])
        csv_file = json_file.with_suffix('.csv')
        with csv_file.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert {row['mode'] for row in rows} == {'fixed', 'coordinated'}
        assert all(int(row['motion_speed_scale']) == scale for row in rows)
        for row in rows:
            preparation = row['stage'] in ('natural', 'preparing', 'awaiting_approval')
            assert float(row['arm_speed_limit_rad_s']) == pytest.approx(.75 if preparation else .15 * scale)
            assert float(row['waist_speed_limit_rad_s']) == pytest.approx(0. if preparation else .075 * scale)
    finally:
        runtime.close()


@pytest.mark.parametrize('stage', ['natural', 'preparing', 'awaiting_approval', 'tracking', None])
def test_trace_exports_actual_phase_speed_limits(stage):
    from g1_move.conveyor_web import _trace_row

    row = _trace_row('coordinated', {
        'stage': stage, 'config': {'motion_speed_scale': 3},
        'limits': {'arm_speed_rad_s': .45, 'waist_speed_rad_s': .225,
                   'preparation_arm_speed_rad_s': .75},
    })
    preparation = stage in ('natural', 'preparing', 'awaiting_approval')
    assert row['motion_speed_scale'] == 3
    assert row['arm_speed_limit_rad_s'] == (.75 if preparation else .45)
    assert row['waist_speed_limit_rad_s'] == (0. if preparation else .225)


def test_trace_without_speed_metadata_keeps_unknown_limits():
    from g1_move.conveyor_web import _trace_row

    row = _trace_row('fixed', {'stage': 'preparing'})
    assert row['motion_speed_scale'] is None
    assert row['arm_speed_limit_rad_s'] is None
    assert row['waist_speed_limit_rad_s'] is None


def test_diagnostics_deduplicate_core_events_and_include_control_events(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=GatedSimulation)
    try:
        runtime.command({'action': 'step'})
        runtime.command({'action': 'step'})
        state = runtime.snapshot()
        events = state['diagnostics']['events']
        assert len([event for event in events if event['code'] == 'reset']) == 1
        assert len([event for event in events if event['code'] == 'preparation_complete']) == 1
        assert len({event['id'] for event in events}) == len(events)
        assert state['diagnostics']['telemetry'][-1]['stage'] == 'awaiting_approval'
        assert runtime.report()['diagnostics']['events'] == events
    finally:
        runtime.close()


def test_reset_discards_a_delayed_comparison_log_event(tmp_path, monkeypatch):
    import threading
    runtime = ConveyorRuntime(tmp_path, simulation_factory=GatedSimulation)
    arrived, resume = threading.Event(), threading.Event()
    original = runtime._event

    def delayed(code, *args, **kwargs):
        if code == 'comparison_waiting_approval':
            arrived.set()
            assert resume.wait(3)
        return original(code, *args, **kwargs)

    monkeypatch.setattr(runtime, '_event', delayed)
    try:
        runtime.command({'action': 'compare'})
        assert arrived.wait(3)
        runtime.command({'action': 'reset'})
        resume.set()
        runtime._compare_thread.join(timeout=3)
        assert not runtime._compare_thread.is_alive()
        assert runtime.snapshot()['comparison']['status'] == 'idle'
        assert 'comparison_waiting_approval' not in [e['code'] for e in runtime.diagnostics()['events']]
    finally:
        resume.set()
        runtime.close()


def test_pause_step_and_reset_never_advance_stale_playback(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    try:
        runtime.command({"action": "step"})
        assert runtime.snapshot()["time_s"] == .01
        runtime.command({"action": "start"})
        wait_until(lambda: runtime.snapshot()["time_s"] >= .02)
        runtime.command({"action": "pause"})
        paused = runtime.snapshot()["time_s"]
        time.sleep(.05)
        assert runtime.snapshot()["time_s"] == paused
        runtime.command({"action": "reset"})
        time.sleep(.05)
        state = runtime.snapshot()
        assert state["time_s"] == 0
        assert state["playback"] == "paused"
    finally:
        runtime.close()


def test_compare_uses_same_setup_and_exports_both_modes(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    try:
        runtime.command({"action": "configure", "config": {"belt_speed_m_s": .07, "lane_offset_m": .01}})
        runtime.command({"action": "compare"})
        wait_until(lambda: runtime.snapshot()["comparison"]["status"] == "complete")
        report = runtime.report()
        assert [r["mode"] for r in report["comparison"]["results"]] == ["fixed", "coordinated"]
        assert all(r["config"]["belt_speed_m_s"] == .07 for r in report["comparison"]["results"])
        assert report["hardware_enabled"] is False
        assert report["physical_grasp_verified"] is False
        json_file, = (tmp_path / "runs").glob("conveyor-sim-*.json")
        csv_file = json_file.with_suffix(".csv")
        saved = json.loads(json_file.read_text())
        assert saved["comparison"]["status"] == "complete"
        assert saved["comparison"]["results"][0]["trace"][0]["cube_position_m"] == [0., 0., .2]
        with csv_file.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == sum(len(result["trace"]) for result in saved["comparison"]["results"])
        assert json.loads(rows[0]["cube_position_m"]) == [0., 0., .2]
    finally:
        runtime.close()


def test_compare_honors_preparation_and_declared_episode_budget(tmp_path):
    class LongSequence(TinySimulation):
        def snapshot(self):
            state = super().snapshot()
            state['status'] = 'finished' if self.ticks >= 2503 else 'running'
            state['max_episode_steps'] = 2503
            state['stage'] = 'done' if self.ticks >= 2503 else 'preparing'
            state['tracking_time_s'] = 0.
            state['summary'] = {'planned_duration_s': 25.03}
            return state

    runtime = ConveyorRuntime(tmp_path, simulation_factory=LongSequence)
    try:
        runtime.command({'action': 'compare'})
        wait_until(lambda: runtime.snapshot()['comparison']['status'] == 'complete', timeout=8)
        results = runtime.report()['comparison']['results']
        assert len(results) == 2
        assert all(run['final_state']['time_s'] == 25.03 for run in results)
        assert all(run['outcome'] == 'finished' for run in results)
    finally:
        runtime.close()


def test_trace_distinguishes_initial_overlap_from_motion_blocking():
    from g1_move.conveyor_web import _trace_row
    state = {'stage': 'preparing', 'tracking_time_s': 0., 'hand_state': 'open',
             'capture': {'captured': False}, 'hand': {'phase':'closing','close_fraction':.5},
             'collision': {'passed': False, 'motion_blocked': False,
                           'allowed_initial_self_overlaps': [{'links': ['a', 'b']}]}}
    row = _trace_row('coordinated', state)
    assert not row['collision_blocked']
    assert row['stage'] == 'preparing'
    assert row['tracking_time_s'] == 0.
    assert row['capture'] == {'captured': False}
    assert row['hand'] == state['hand']


def test_http_rejects_forged_host_origin_and_missing_token(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    server = make_server(runtime, port=0)
    import threading
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port

        def request(method, path, body=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request(method, path, body, headers or {})
            resp = conn.getresponse()
            result = (resp.status, resp.read())
            conn.close()
            return result

        assert request("GET", "/api/state", headers={"Host": "evil.example"})[0] == 403
        status, body = request("GET", "/api/bootstrap", headers={"Host": f"127.0.0.1:{port}"})
        assert status == 200
        token = json.loads(body)["token"]
        payload = json.dumps({"action": "step"})
        headers = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json", "X-Control-Token": token}
        assert request("POST", "/api/command", payload, headers)[0] == 403
        headers["Origin"] = f"http://127.0.0.1:{port}"
        assert request("POST", "/api/command", payload, headers)[0] == 200
        assert runtime.snapshot()["time_s"] == .01
        assert request("GET", "/", headers={"Host": f"127.0.0.1:{port}"})[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_real_stop_uses_separate_route_and_never_steps_simulation(tmp_path):
    import threading
    class Hardware:
        stopped = 0
        def stop(self):
            self.stopped += 1
            return {'accepted': True, 'control_released': False, 'release_pending': True}
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    hardware = Hardware()
    server = make_server(runtime, port=0, hardware_context=hardware)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        def request(method, path, body=None, headers=None):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            conn.request(method, path, body, headers or {})
            response = conn.getresponse()
            status, data = response.status, json.loads(response.read())
            conn.close()
            return status, data
        status, data = request('GET', '/api/control-token')
        assert status == 200
        headers = {'Content-Type': 'application/json', 'X-Control-Token': data['token']}
        assert request('POST', '/api/hardware-stop', '{}', headers)[0] == 403
        assert hardware.stopped == 0
        headers['Origin'] = f'http://127.0.0.1:{port}'
        before = runtime.snapshot()['time_s']
        status, data = request('POST', '/api/hardware-stop', '{}', headers)
        assert status == 200 and data['accepted'] and data['control_released'] is False
        assert hardware.stopped == 1
        assert runtime.snapshot()['time_s'] == before
        assert request('POST', '/api/hardware-stop', '{"action":"start"}', headers)[0] == 400
        assert hardware.stopped == 1
    finally:
        server.shutdown(); server.server_close(); runtime.close()


def test_camera_accepts_valid_change_and_clamps_to_scene_range(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    try:
        assert runtime.camera({"azimuth": 120, "distance": 10}) == {
            "azimuth": 120., "elevation": -14., "distance": 6., "lookat": [.1, 0., .63]
        }
    finally:
        runtime.close()


def test_camera_free_view_pans_and_exposes_current_view_without_advancing_simulation(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    try:
        camera = runtime.camera({"lookat": [.4, -.3, 1.1], "elevation": 70, "distance": .5})
        assert camera["lookat"] == [.4, -.3, 1.1]
        assert camera["elevation"] == 70.
        assert camera["distance"] == .5
        state = runtime.snapshot()
        assert state["camera"] == camera
        assert state["time_s"] == 0
        camera["lookat"][0] = 9
        assert runtime.snapshot()["camera"]["lookat"][0] == .4
    finally:
        runtime.close()


@pytest.mark.parametrize("bad_lookat", [None, [0, 1], [0, 1, 2, 3], [0, True, 1], [0, float("nan"), 1]])
def test_camera_malformed_pan_is_rejected_atomically(tmp_path, bad_lookat):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    try:
        before = runtime.snapshot().get("camera")
        with pytest.raises(ValueError):
            runtime.camera({"azimuth": 60, "lookat": bad_lookat})
        assert runtime.snapshot().get("camera") == before
    finally:
        runtime.close()


def test_camera_pan_bounds_keep_scene_recoverable(tmp_path):
    runtime = ConveyorRuntime(tmp_path, simulation_factory=TinySimulation)
    try:
        camera = runtime.camera({"lookat": [10, -10, 1]})
        assert camera["lookat"] == [3., -3., 1.]
    finally:
        runtime.close()
