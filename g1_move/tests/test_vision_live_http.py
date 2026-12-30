"""Loopback-only HTTP contract tests; no SDK, SSH or real live worker is used."""
from contextlib import contextmanager
import http.client
import io
import json
import threading

import numpy as np
from PIL import Image
import pytest

from g1_move.vision_web import SAFETY, create_server


class FakeLive:
    def __init__(self, session):
        self.state = 'stopped'
        self.calls = []
        self.snapshot_error = None
        self.roi_error = None
        self.roi = [0, 0, 640, 480]
        self.snapshot = session / 'snapshots' / 'complete_live_frame'
        self.snapshot.mkdir(parents=True)
        Image.fromarray(np.full((4, 6, 3), 120, dtype=np.uint8)).save(self.snapshot / 'color.png')
        Image.fromarray(np.full((4, 6), 500, dtype=np.uint16)).save(self.snapshot / 'depth_raw.png')
        (self.snapshot / 'metadata.json').write_text(json.dumps({
            'color_shape': [4, 6, 3], 'depth_shape': [4, 6],
            'camera_serial': 'synthetic-camera', 'captured_unix_s': 100.}))
        image = io.BytesIO()
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(image, format='JPEG')
        self.jpeg = image.getvalue()
        self.record_path = session / 'live_recordings' / 'record_1'
        self.record_path.mkdir(parents=True)
        (self.record_path / 'summary.json').write_text(json.dumps({'id': 'record_1', 'sample_count': 3, **SAFETY}))
        (self.record_path / 'tracks.csv').write_text('sample_id,track_id\nsample:1,1\n')
        self.recording = None
        self.geometry_revision = 1
        self.geometry_settings = {}

    def status(self):
        return {'state': self.state, 'error': None,
                'last_result': {'sample_id': 'sample:1', 'image_url': '/api/live/image?id=sample%3A1'},
                'workspace_roi': self.roi,
                'geometry_settings': self.geometry_settings, 'geometry_revision': self.geometry_revision,
                'recording': self.recording, 'recordings': [], 'metrics': {}, **SAFETY}

    def start(self):
        self.calls.append(('start',)); self.state = 'running'; return self.status()

    def stop(self):
        self.calls.append(('stop',)); self.state = 'stopped'; return self.status()

    def set_capture(self, settings, *, expected_revision):
        self.calls.append(('set_capture', settings, expected_revision))
        return self.status()

    def set_roi(self, roi, *, source_session=None):
        self.calls.append(('set_roi', roi, source_session))
        if self.roi_error: raise ValueError(self.roi_error)
        self.roi = roi
        return self.status()

    def record(self, duration_s):
        self.calls.append(('record', duration_s))
        self.recording = {'id': 'record_1', 'duration_s': duration_s, 'active': True}
        return self.recording

    def set_geometry(self, settings, *, expected_revision):
        self.calls.append(('set_geometry', settings, expected_revision))
        if expected_revision != self.geometry_revision:
            raise ValueError('几何设置已改变')
        self.geometry_settings = settings
        self.geometry_revision += 1
        return self.status()

    def stop_recording(self):
        self.calls.append(('stop_recording',))
        self.recording = {'id': 'record_1', 'active': False, 'finished': True}
        return self.recording

    def image(self, sample_id):
        self.calls.append(('image', sample_id))
        if sample_id != 'sample:1': raise ValueError('这帧已过期')
        return self.jpeg

    def recording_file(self, identifier, kind):
        self.calls.append(('recording_file', identifier, kind))
        if identifier != 'record_1' or kind not in ('json', 'csv'):
            raise ValueError('录制记录不存在或格式无效')
        return self.record_path / ('summary.json' if kind == 'json' else 'tracks.csv')

    def save_snapshot(self):
        self.calls.append(('save_snapshot',))
        if self.snapshot_error: raise ValueError(self.snapshot_error)
        return self.snapshot


@contextmanager
def running_server(tmp_path, *, configured=True):
    root = tmp_path / 'project'; session = root / 'runs' / 'http_live'; session.mkdir(parents=True)
    live = FakeLive(session)
    camera_calls = []
    def capture(path):
        camera_calls.append(path)
        return live.snapshot
    server = create_server(root, session, port=0, capture_callback=capture,
                           live_runtime=live if configured else None)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    def request(method, path, payload=None, *, headers=None, raw=None):
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        body = raw if raw is not None else json.dumps(payload) if payload is not None else None
        connection.request(method, path, body, headers or {})
        response = connection.getresponse(); content = response.read()
        content_type = response.getheader('Content-Type')
        result = json.loads(content) if content_type.startswith('application/json') else content
        code = response.status; connection.close()
        return code, content_type, result
    try:
        code, _, status = request('GET', '/api/live/status'); assert code == 200
        headers = {'Content-Type': 'application/json', 'X-CSRF-Token': status['csrf_token']}
        yield request, headers, live, camera_calls, server
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


def test_depth_configuration_route_requires_csrf_and_exact_fields(tmp_path):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        payload = {'settings': {'depth_width': 848}, 'expected_revision': 123}
        code, _, _ = request('POST', '/api/live/capture-settings', payload, headers=headers)
        assert code == 200
        assert live.calls[-1] == ('set_capture', {'depth_width': 848}, 123)
        code, _, _ = request('POST', '/api/live/capture-settings', payload,
                             headers={'Content-Type': 'application/json'})
        assert code == 403
        code, _, _ = request('POST', '/api/live/capture-settings', {**payload, 'extra': 1}, headers=headers)
        assert code == 400
        assert camera_calls == []


def test_status_start_stop_recording_and_download_contract(tmp_path):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        code, _, status = request('GET', '/api/live/status')
        assert status['csrf_token'] == headers['X-CSRF-Token']
        assert status['state'] == 'stopped' and status['camera_only'] is True
        code, _, status = request('POST', '/api/live/start', {}, headers=headers)
        assert code == 200 and status['state'] == 'running'
        assert status['execution_allowed'] is False and status['hardware_commands_sent'] == 0
        code, _, recorded = request('POST', '/api/live/record', {'duration_s': 12}, headers=headers)
        assert code == 200 and recorded['recording']['duration_s'] == 12
        code, _, finished = request('POST', '/api/live/record/stop', {}, headers=headers)
        assert code == 200 and finished['recording']['finished'] is True
        code, content_type, summary = request('GET', '/api/live/recording?id=record_1&format=json')
        assert code == 200 and content_type.startswith('application/json') and summary['sample_count'] == 3
        code, content_type, csv = request('GET', '/api/live/recording?id=record_1&format=csv')
        assert code == 200 and content_type.startswith('text/csv') and b'sample:1,1' in csv
        code, _, status = request('POST', '/api/live/stop', {}, headers=headers)
        assert code == 200 and status['state'] == 'stopped'
        assert camera_calls == []
        assert live.calls[:4] == [('start',), ('record', 12), ('stop_recording',), ('recording_file', 'record_1', 'json')]


def test_record_omitted_duration_uses_thirty_seconds(tmp_path):
    with running_server(tmp_path) as (request, headers, live, _, _):
        assert request('POST', '/api/live/record', {}, headers=headers)[0] == 200
        assert live.calls == [('record', 30)]


def test_live_image_uses_exact_sample_id_and_does_not_capture(tmp_path):
    with running_server(tmp_path) as (request, _, live, camera_calls, server):
        code, content_type, jpeg = request('GET', '/api/live/image?id=sample%3A1')
        assert code == 200 and content_type == 'image/jpeg' and jpeg == live.jpeg
        assert live.calls == [('image', 'sample:1')] and not camera_calls
        code, _, error = request('GET', '/api/live/image?id=expired')
        assert code == 400 and '过期' in error['error']


@pytest.mark.parametrize('path', ['/api/live/start', '/api/live/stop', '/api/live/record',
                                  '/api/live/record/stop', '/api/live/roi', '/api/live/geometry'])
def test_live_mutations_require_csrf_and_reject_unknown_fields(tmp_path, path):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        assert request('POST', path, {}, headers={'Content-Type': 'application/json'})[0] == 403
        assert request('POST', path, {}, headers={**headers, 'X-CSRF-Token': 'incorrect'})[0] == 403
        assert request('POST', path, {}, headers={**headers, 'Origin': 'https://untrusted.example'})[0] == 403
        assert request('POST', path, {'input_path': '/tmp/anything'}, headers=headers)[0] == 400
        assert request('POST', path, headers=headers, raw='{"duration_s":NaN}')[0] == 400
        assert live.calls == [] and camera_calls == []


@pytest.mark.parametrize('query', [
    '/api/live/image?id=sample%3A1&id=other', '/api/live/image?id=sample%3A1&path=/tmp/x',
    '/api/live/recording?id=record_1', '/api/live/recording?id=record_1&format=json&format=csv',
    '/api/live/recording?id=record_1&format=json&path=/tmp/x',
])
def test_live_artifacts_reject_malformed_queries_before_runtime(tmp_path, query):
    with running_server(tmp_path) as (request, _, live, _, _):
        assert request('GET', query)[0] == 400
        assert live.calls == []


def test_download_unknown_id_and_format_are_rejected(tmp_path):
    with running_server(tmp_path) as (request, _, live, _, _):
        assert request('GET', '/api/live/recording?id=..%2Foutside&format=json')[0] == 400
        assert request('GET', '/api/live/recording?id=record_1&format=zip')[0] == 400


@pytest.mark.parametrize('state', ['starting', 'running'])
def test_old_capture_reuses_live_frame_without_second_camera_open(tmp_path, state):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        live.state = state
        code, _, result = request('POST', '/api/capture', {}, headers=headers)
        assert code == 200 and result['snapshot']['id'] == 'complete_live_frame'
        assert live.calls == [('save_snapshot',)] and camera_calls == []


def test_missing_fresh_live_frame_does_not_fall_back_to_reopening_camera(tmp_path):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        live.state = 'running'; live.snapshot_error = '尚无新鲜完整帧'
        code, _, result = request('POST', '/api/capture', {}, headers=headers)
        assert code == 400 and '新鲜' in result['error']
        assert live.calls == [('save_snapshot',)] and camera_calls == []


def test_old_capture_uses_one_shot_callback_only_when_live_is_stopped(tmp_path):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        assert request('POST', '/api/capture', {}, headers=headers)[0] == 200
        assert len(camera_calls) == 1 and live.calls == []


def test_live_routes_share_mutation_lock_and_have_no_robot_endpoint(tmp_path):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        server.mutation_lock.acquire()
        try:
            assert request('POST', '/api/live/start', {}, headers=headers)[0] == 409
            assert request('POST', '/api/live/stop', {}, headers=headers)[0] == 409
            assert request('POST', '/api/live/record', {}, headers=headers)[0] == 409
            assert request('POST', '/api/live/roi', {'roi': [0, 0, 640, 480]}, headers=headers)[0] == 409
        finally: server.mutation_lock.release()
        assert request('POST', '/api/live/control', {}, headers=headers)[0] == 404
        assert live.calls == [] and camera_calls == []


def test_unconfigured_live_status_is_actionable_and_start_is_rejected(tmp_path):
    with running_server(tmp_path, configured=False) as (request, headers, live, camera_calls, server):
        code, _, status = request('GET', '/api/live/status')
        assert code == 200 and status['last_result'] is None and '尚未配置' in status['error']
        code, _, error = request('POST', '/api/live/start', {}, headers=headers)
        assert code == 400 and error['diagnosis']['next_actions']
        assert camera_calls == [] and live.calls == []


@pytest.mark.parametrize('state', ['stopped', 'running'])
@pytest.mark.parametrize('source_session', [None, 'camera-session-current'])
def test_live_roi_delegates_exact_rectangle_and_returns_runtime_status(tmp_path, state, source_session):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        live.state = state
        roi = [12, 30, 601, 470]
        payload = {'roi': roi}
        if source_session is not None: payload['source_session'] = source_session
        code, _, status = request('POST', '/api/live/roi', payload, headers=headers)
        assert code == 200 and status == live.status()
        assert status['workspace_roi'] == roi and status['state'] == state
        assert status['camera_only'] is True
        assert status['execution_allowed'] is False and status['hardware_commands_sent'] == 0
        # Runtime owns any necessary stream restart; HTTP must not open another camera.
        assert live.calls == [('set_roi', roi, source_session)] and camera_calls == []
        assert request('GET', '/api/live/status')[2]['workspace_roi'] == roi
        code, _, error = request('POST', '/api/live/roi',
                                 {'roi': roi, 'input_path': '/tmp/untrusted'}, headers=headers)
        assert code == 400 and 'unknown request fields' in error['error']
        assert live.calls == [('set_roi', roi, source_session)] and camera_calls == []


@pytest.mark.parametrize('message,source_session', [
    ('ROI 必须是图片内的整数范围', None),
    ('采集会话已改变，请在新画面重新框选', 'camera-session-expired'),
])
def test_live_roi_surfaces_runtime_validation_error_without_camera_fallback(tmp_path, message, source_session):
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        live.roi_error = message
        roi = [-1, 0, 640, 480] if source_session is None else [12, 30, 601, 470]
        payload = {'roi': roi}
        if source_session is not None: payload['source_session'] = source_session
        code, _, error = request('POST', '/api/live/roi', payload, headers=headers)
        assert code == 400 and live.roi_error in error['error']
        assert error['diagnosis']['next_actions']
        assert live.calls == [('set_roi', roi, source_session)] and camera_calls == []
        assert live.roi == [0, 0, 640, 480]


def test_geometry_endpoint_round_trip_and_stale_revision(tmp_path):
    from g1_move.vision_geometry import default_config
    with running_server(tmp_path) as (request, headers, live, camera_calls, server):
        settings = default_config(); settings['matching_enabled'] = True
        code, _, value = request('POST', '/api/live/geometry',
                                {'settings': settings, 'expected_revision': 1}, headers=headers)
        assert code == 200 and value['geometry_settings'] == settings
        assert value['geometry_revision'] == 2
        code, _, value = request('POST', '/api/live/geometry',
                                {'settings': settings, 'expected_revision': 1}, headers=headers)
        assert code == 400 and '改变' in value['error']
        assert not camera_calls
