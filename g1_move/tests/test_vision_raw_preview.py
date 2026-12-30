"""Fresh raw previews remain independent of slow analysis; no device is opened."""
from contextlib import contextmanager
from copy import deepcopy
import http.client
import json
from io import BytesIO
import threading
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import pytest

from g1_move import vision_live
from g1_move.vision_live import LiveVision
from g1_move.vision_web import create_server


@pytest.fixture
def live(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    session = root / 'runs' / 'raw_preview'
    session.mkdir(parents=True)
    runtime = LiveVision(root, session)
    clock = [100.]
    monkeypatch.setattr(vision_live.time, 'monotonic', lambda: clock[0])
    runtime.state = 'running'
    runtime.latest = {
        'color_bgr': np.full((12, 16, 3), [10, 80, 200], dtype=np.uint8),
        'metadata': {'source_session': 'raw-session', 'seq': 22},
    }
    runtime._source_session = 'raw-session'
    runtime._latest_key = 'raw-session:22'
    runtime._last_received = 99.9
    runtime.last_result = {
        'sample_id': 'raw-session:10', 'source_session': 'raw-session',
        'localizations': [{'center_camera_m': [0.1, 0.2, 0.3],
                           'center_torso_m': [0.4, 0.5, 0.6],
                           'filtered_camera_m': [0.1, 0.2, 0.3]}],
    }
    runtime._last_result_received = 98.
    runtime.images['raw-session:10'] = b'historical-analysis-jpeg'
    return runtime, clock


def test_fresh_raw_preview_does_not_revive_stale_analysis(live):
    runtime, _ = live
    original = deepcopy(runtime.last_result)
    status = runtime.status()
    preview = status['preview']
    assert preview['status'] == 'fresh'
    assert preview['sample_id'] == 'raw-session:22'
    assert preview['source_session'] == 'raw-session'
    assert preview['receive_age_s'] == pytest.approx(0.1)
    assert preview['current_observation_valid'] is True
    result = status['last_result']
    assert result['sample_id'] == 'raw-session:10'
    assert result['freshness']['state'] == 'stale'
    assert result['freshness']['receive_age_s'] == 2.
    assert result['freshness']['current_observation_valid'] is False
    assert result['localizations'][0]['center_camera_m'] is None
    assert result['localizations'][0]['center_torso_m'] is None
    assert result['localizations'][0]['filtered_camera_m'] is None
    decoded = np.asarray(Image.open(BytesIO(runtime.preview_image())))
    assert decoded.shape == (12, 16, 3)
    assert np.max(np.abs(decoded.astype(int) - [200, 80, 10])) <= 3
    assert runtime.last_result == original
    assert runtime._last_result_received == 98.
    assert runtime.image('raw-session:10') == b'historical-analysis-jpeg'


@pytest.mark.parametrize('state,received,expected', [
    ('running', 98.9, 'stale'),
    ('stopped', 99.9, 'unavailable'),
    ('starting', 99.9, 'unavailable'),
    ('error', 99.9, 'unavailable'),
    ('running', 100.1, 'unavailable'),
    ('running', None, 'unavailable'),
])
def test_raw_preview_rejects_stale_or_unavailable_stream(live, state, received, expected):
    runtime, _ = live
    runtime.state = state
    runtime._last_received = received
    preview = runtime.status()['preview']
    assert preview['status'] == expected
    assert preview['current_observation_valid'] is False
    with pytest.raises(ValueError):
        runtime.preview_image()


def test_no_raw_frame_is_unavailable_even_with_recent_receipt(live):
    runtime, _ = live
    runtime.latest = None
    runtime._latest_key = None
    preview = runtime.status()['preview']
    assert preview['status'] == 'unavailable'
    assert preview['sample_id'] is None
    assert preview['current_observation_valid'] is False
    with pytest.raises(ValueError):
        runtime.preview_image()


@pytest.mark.parametrize('interrupt', ['stale', 'stop', 'new_session'])
def test_preview_rechecks_copied_frame_after_jpeg_encoding(live, monkeypatch, interrupt):
    runtime, clock = live
    save = Image.Image.save

    def interrupted_save(image, *args, **kwargs):
        save(image, *args, **kwargs)
        if interrupt == 'stale':
            clock[0] = 101.1
            # A new receipt must never refresh the copied older frame.
            runtime._last_received = 101.1
        elif interrupt == 'stop':
            runtime.state = 'stopped'
        else:
            runtime._generation += 1
            runtime._source_session = 'another-session'

    monkeypatch.setattr(Image.Image, 'save', interrupted_save)
    with pytest.raises(ValueError):
        runtime.preview_image()


@contextmanager
def raw_server(runtime):
    server = create_server(runtime.root, runtime.session_root, port=0, live_runtime=runtime)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def get(path):
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        try:
            connection.request('GET', path)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    try:
        yield get
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_fixed_preview_endpoint_is_no_store_and_preserves_sample_image(live):
    runtime, _ = live
    with raw_server(runtime) as get:
        code, headers, jpeg = get('/api/live/preview.jpg')
        assert code == 200
        assert headers['Content-Type'] == 'image/jpeg'
        assert headers['Cache-Control'] == 'no-store'
        assert Image.open(BytesIO(jpeg)).size == (16, 12)
        for query in ('?id=raw-session:22', '?url=http://example.invalid', '?path=/tmp/x'):
            code, headers, _ = get('/api/live/preview.jpg' + query)
            assert code == 400
            assert headers['Cache-Control'] == 'no-store'
        runtime.state = 'stopped'
        code, headers, _ = get('/api/live/preview.jpg')
        assert code == 400
        assert headers['Cache-Control'] == 'no-store'
        code, _, jpeg = get('/api/live/image?id=raw-session%3A10')
        assert code == 200 and jpeg == b'historical-analysis-jpeg'
    assert runtime.worker is None and runtime.stream is None


@pytest.fixture
def rgbd_live(live):
    runtime, clock = live
    runtime.latest['depth_raw'] = np.arange(192, dtype=np.uint16).reshape(12, 16)
    runtime.latest['metadata'].update(camera_serial='camera-test',
        board_received_monotonic_s=50., color_frame_number=101,
        depth_frame_number=99, timestamp_semantics='board_receipt_not_exposure')
    return runtime, clock


def test_rgbd_export_uses_lossless_stored_members_and_preserves_frame_identity(rgbd_live):
    from g1_move.conveyor_dynamic_vision import decode_frame
    runtime, clock = rgbd_live
    original = deepcopy(runtime.latest)
    payload = runtime.rgbd_frame()
    with ZipFile(BytesIO(payload)) as archive:
        assert set(archive.namelist()) == {'color_bgr.npy', 'depth_raw.npy', 'metadata.npy'}
        assert all(member.compress_type == ZIP_STORED for member in archive.infolist())
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].item())
    decoded = decode_frame(payload, now=clock[0], clock_id=metadata['host_clock_id'])
    np.testing.assert_array_equal(decoded['color_bgr'], original['color_bgr'])
    np.testing.assert_array_equal(decoded['depth_raw'], original['depth_raw'])
    assert decoded['color_bgr'].dtype == np.uint8
    assert decoded['depth_raw'].dtype == np.uint16
    assert {key: metadata[key] for key in original['metadata']} == original['metadata']
    assert metadata['host_received_monotonic_s'] == 99.9
    assert metadata['host_clock_id']
    assert runtime.latest['metadata'] == original['metadata']
    assert runtime.worker is None and runtime.stream is None


def test_rgbd_export_keeps_one_copied_frame_when_new_receipt_arrives(rgbd_live, monkeypatch):
    runtime, _ = rgbd_live
    original = deepcopy(runtime.latest)
    writer = np.savez

    def next_frame_during_export(*args, **kwargs):
        runtime.latest['color_bgr'][:] = 255
        runtime.latest['depth_raw'][:] = 65535
        runtime.latest['metadata']['seq'] = 23
        runtime._latest_key = 'raw-session:23'
        runtime._last_received = 100.
        return writer(*args, **kwargs)

    monkeypatch.setattr(vision_live.np, 'savez', next_frame_during_export)
    monkeypatch.setattr(vision_live.np, 'savez_compressed', next_frame_during_export)
    payload = runtime.rgbd_frame()
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['color_bgr'], original['color_bgr'])
        np.testing.assert_array_equal(archive['depth_raw'], original['depth_raw'])
        metadata = json.loads(archive['metadata'].item())
    assert metadata['seq'] == 22
    assert metadata['host_received_monotonic_s'] == 99.9
    assert runtime.latest['metadata']['seq'] == 23


@pytest.mark.parametrize('interrupt', ['stale', 'stop', 'new_session'])
def test_rgbd_export_rechecks_original_receipt_and_session_after_encoding(rgbd_live, monkeypatch, interrupt):
    runtime, clock = rgbd_live
    writer = np.savez

    def interrupted_write(*args, **kwargs):
        writer(*args, **kwargs)
        if interrupt == 'stale':
            clock[0] = 101.1
            runtime._last_received = 101.1
        elif interrupt == 'stop':
            runtime.state = 'stopped'
        else:
            runtime._generation += 1
            runtime._source_session = 'another-session'

    monkeypatch.setattr(vision_live.np, 'savez', interrupted_write)
    monkeypatch.setattr(vision_live.np, 'savez_compressed', interrupted_write)
    with pytest.raises(ValueError, match='失效'):
        runtime.rgbd_frame()
