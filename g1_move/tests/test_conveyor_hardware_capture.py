"""Hardware observation failures stay read-only and never open another camera."""
import http.client
from io import BytesIO
import time

import numpy as np
import json
from threading import Event, Thread

import pytest

from g1_move.conveyor_hardware_adapter import RealHardwareAdapter
from g1_move.vision_web import create_server
from test_vision_web import fixture as vision_fixture


@pytest.mark.parametrize('phase', ['observe', 'select'])
def test_structured_missing_visual_candidate_remains_waiting(tmp_path, monkeypatch, phase):
    class Child:
        returncode = 1
        def __init__(self, *args, **kwargs):
            kwargs['stdout'].write(json.dumps({'status': 'blocked', 'reason': '本帧无可用候选'})+'\n')
        def poll(self): return self.returncode
    monkeypatch.setattr('g1_move.conveyor_hardware_adapter.subprocess.Popen', Child)
    adapter = RealHardwareAdapter(tmp_path, None)
    result = adapter._process(['/offline/fake'], tmp_path, phase, Event(),
                              nonzero_statuses=('waiting', 'blocked'))
    assert result == {'status': 'blocked', 'reason': '本帧无可用候选'}
    with pytest.raises(RuntimeError, match='本帧无可用候选'):
        adapter._process(['/offline/fake'], tmp_path, 'executing_grasp', Event())


def capture_fixture(tmp_path, *, metadata_session='a', metadata_seq=5, after_session='a', after_seq=6):
    from g1_move.conveyor_dynamic_vision import boot_clock_id
    adapter = RealHardwareAdapter(tmp_path, None)
    folder = tmp_path/'runs'/'current-grasp'/'observation_0001'/'capture'
    folder.parent.mkdir(parents=True)
    metadata = dict(source_session=metadata_session, seq=metadata_seq, camera_serial='camera',
        host_clock_id=boot_clock_id(), host_received_monotonic_s=time.monotonic(),
        board_received_monotonic_s=100., color_shape=[3, 4, 3], depth_shape=[3, 4],
        depth_scale_m_per_unit=.001, color_intrinsics=dict(fx=2., fy=2., ppx=1., ppy=1.))
    stream = BytesIO()
    np.savez_compressed(stream, metadata=json.dumps(metadata),
        color_bgr=np.full((3, 4, 3), [10, 20, 30], dtype=np.uint8),
        depth_raw=np.full((3, 4), 500, dtype=np.uint16))
    def status(session, seq):
        return {'state': 'running', 'csrf_token': 'test-only', 'preview': {
            'source_session': session, 'sample_id': f'{session}:{seq}',
            'receive_age_s': .05, 'current_observation_valid': True}}
    answers = [status('a', 4), status(after_session, after_seq)]
    calls = []
    def camera(path, *args):
        calls.append(path)
        return answers.pop(0)
    def rgbd():
        calls.append('/api/live/rgbd.npz')
        return stream.getvalue()
    adapter._camera, adapter._read_rgbd = camera, rgbd
    return adapter, folder, calls


def test_capture_reads_current_stream_without_camera_service_disk_directory(tmp_path):
    adapter, folder, calls = capture_fixture(tmp_path)
    assert adapter._capture(Event(), output_root=folder) == folder
    assert calls == ['/api/live/status', '/api/live/rgbd.npz', '/api/live/status']
    from PIL import Image
    with Image.open(folder/'color.png') as image:
        assert list(image.getpixel((0, 0))) == [30, 20, 10]
    with Image.open(folder/'depth_raw.png') as image:
        assert image.getpixel((0, 0)) == 500
    metadata=json.loads((folder/'metadata.json').read_text())
    assert metadata['source_session']=='a' and metadata['seq']==5


def test_capture_age_uses_time_before_http_not_later_response_receipt(tmp_path, monkeypatch):
    adapter, folder, _ = capture_fixture(tmp_path)
    original = adapter._camera
    clock = [1000.0]
    monkeypatch.setattr('g1_move.conveyor_hardware_adapter.time.time', lambda: clock[0])
    def camera(path, *args):
        clock[0] += 3.0  # Simulate a slow response without any actual waiting.
        return original(path, *args)
    adapter._camera = camera
    assert adapter._capture(Event(), output_root=folder) == folder
    assert adapter._captured_at == pytest.approx(999.95)


@pytest.mark.parametrize('changes', [
    {'metadata_session': 'old'}, {'after_session': 'new'},
    {'metadata_seq': 3}, {'metadata_seq': 7}, {'after_seq': 2},
])
def test_capture_rejects_mixed_session_or_snapshot_outside_live_frame_interval(tmp_path, changes):
    adapter, folder, _ = capture_fixture(tmp_path, **changes)
    assert adapter._capture(Event(), output_root=folder) is None
    if changes.get('metadata_session') == 'old' or changes.get('metadata_seq') == 3:
        assert not folder.exists()


def test_transient_camera_failure_is_waiting_not_robot_failure(tmp_path):
    adapter = RealHardwareAdapter(tmp_path, None)
    def unavailable(*args): raise OSError('camera HTTP temporarily unavailable')
    adapter._camera = unavailable
    assert adapter._capture(Event()) is None


@pytest.mark.parametrize('running', [True, False])
def test_live_snapshot_never_uses_independent_camera_fallback(tmp_path, running):
    root, session, source = vision_fixture(tmp_path)
    calls = []
    class Live:
        def save_snapshot(self, *, require_running=False):
            calls.append(require_running)
            if not running: raise ValueError('stream stopped during snapshot')
            return source
    def forbidden_capture(_):
        pytest.fail('live-only snapshot must never open an independent camera')
    server = create_server(root, session, port=0, capture_callback=forbidden_capture, live_runtime=Live())
    thread = Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        connection.request('GET', '/api/status')
        token = json.loads(connection.getresponse().read())['csrf_token']
        headers = {'Content-Type': 'application/json', 'X-CSRF-Token': token}
        connection.request('POST', '/api/live/snapshot', '{}', headers)
        response = connection.getresponse(); body = json.loads(response.read())
        assert response.status == (200 if running else 400)
        assert calls == [True]
        if running: assert body['snapshot']['id'] == source.name
        connection.close()
    finally:
        server.shutdown(); server.server_close(); thread.join()


@pytest.mark.parametrize('change', ['old_host_boot', 'stale_receipt'])
def test_capture_rejects_invalid_stream_receipt_before_saving(tmp_path, change):
    adapter, folder, _ = capture_fixture(tmp_path)
    original=adapter._read_rgbd
    def rgbd():
        with np.load(BytesIO(original()), allow_pickle=False) as source:
            metadata=json.loads(str(source['metadata'].item()))
            if change=='old_host_boot': metadata['host_clock_id']='wrong-boot'
            else: metadata['host_received_monotonic_s']=time.monotonic()-2.
            payload=BytesIO()
            np.savez_compressed(payload, metadata=json.dumps(metadata),
                color_bgr=source['color_bgr'], depth_raw=source['depth_raw'])
        return payload.getvalue()
    adapter._read_rgbd=rgbd
    assert adapter._capture(Event(),output_root=folder) is None
    assert not folder.exists()
    assert adapter._capture_failure['failure_stage']=='rgbd_read'


def test_capture_rejects_symlink_and_outside_output_paths(tmp_path):
    adapter, folder, _=capture_fixture(tmp_path)
    outside=tmp_path/'elsewhere';outside.mkdir()
    link=folder.parent/'linked';link.symlink_to(outside,target_is_directory=True)
    assert adapter._capture(Event(),output_root=link/'capture') is None
    assert not (outside/'capture').exists()
    assert adapter._capture_failure['failure_stage']=='snapshot_save'


def test_capture_failure_reason_is_visible_without_claiming_target_detection_failure(tmp_path):
    adapter=RealHardwareAdapter(tmp_path,None)
    adapter._camera=lambda *args: (_ for _ in ()).throw(OSError('local RGB-D connection refused'))
    result=adapter._observe(tmp_path/'runs'/'observation_0001',Event())
    assert result['status']=='waiting'
    assert result['reason_code']=='camera_capture_failed'
    assert result['failure_stage']=='camera_status'
    assert 'local RGB-D connection refused' in result['diagnostic_error']
    assert 'connection refused' in result['reason']


def test_capture_does_not_return_frame_if_stream_stops_during_local_save(tmp_path, monkeypatch):
    from PIL import Image
    adapter, folder, _=capture_fixture(tmp_path)
    original_camera=adapter._camera
    stopped=[False]
    def camera(path,*args):
        value=original_camera(path,*args)
        if stopped[0]: value['state']='stopped'
        return value
    adapter._camera=camera
    original_save=Image.Image.save
    def save(image,*args,**kwargs):
        result=original_save(image,*args,**kwargs)
        stopped[0]=True
        return result
    monkeypatch.setattr(Image.Image,'save',save)
    assert adapter._capture(Event(),output_root=folder) is None
    assert adapter._capture_failure['failure_stage']=='camera_consistency'
