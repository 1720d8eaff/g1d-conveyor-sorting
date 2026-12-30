import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
from PIL import Image
import pytest

from g1_move.vision_web import VisionSession, create_server
from g1_move import vision_web


def fixture(tmp_path, monkeypatch=None):
    if monkeypatch is not None:
        # Existing transport tests use a tiny explicitly confirmed synthetic view.
        monkeypatch.setattr(vision_web, 'WORKSPACE_CAMERA', ('camera-a', 4, 3), raising=False)
        monkeypatch.setattr(vision_web, 'WORKSPACE_ROI', (0, 0, 4, 3), raising=False)
    root = tmp_path / 'project with spaces'
    session = root / 'runs' / 'vision_session'
    source = session / 'snapshots' / 'd435_one'
    source.mkdir(parents=True)
    (root / 'config').mkdir()
    (root / 'config' / 'grasp_calibration.json').write_text(json.dumps({
        'T_torso_camera': np.eye(4).tolist(), 'camera_serial': 'camera-a',
        'camera_status': 'inherited_unverified', 'T_grasp_tcp': None}))
    (root / 'config' / 'perception_scene.json').write_text('{}')
    python = root / '.venv-perception' / 'bin' / 'python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    Image.fromarray(np.full((3, 4, 3), 128, dtype=np.uint8)).save(source / 'color.png')
    Image.fromarray(np.full((3, 4), 500, dtype=np.uint16)).save(source / 'depth_raw.png')
    (source / 'metadata.json').write_text(json.dumps({
        'camera_serial': 'camera-a', 'captured_unix_s': 100.,
        'color_shape': [3, 4, 3], 'depth_shape': [3, 4],
        'depth_scale_m_per_unit': .001,
        'color_intrinsics': {'fx': 2., 'fy': 2., 'ppx': 1., 'ppy': 1., 'coeffs': [0] * 5}}))
    return root, session, source


def prepared_runner(command, **kwargs):
    from g1_move.perception_io import save_cloud, load_observation, read_calibration
    # This stand-in deliberately avoids Open3D; only the transport contract is tested.
    output = Path(command[command.index('--output') + 1]); output.mkdir()
    source = Path(command[command.index('--input') + 1])
    roi = list(map(int, command[-4:])) if '--roi' in command else None
    observation = load_observation(source, roi=roi)
    calibration = read_calibration(command[command.index('--calibration') + 1])
    cloud = save_cloud(output / 'scene_camera.npz', observation['points_camera'], observation['colors'],
                       metadata=observation['metadata'])
    box = {'name': 'object_001', 'position': [0, 0, .5], 'size': [.1, .1, .1],
           'quaternion_xyzw': [0, 0, 0, 1]}
    obj = {'id': 'object_001', 'center': [0, 0, .5], 'size': [.1, .1, .1],
           'box': box, 'cloud_file': cloud, 'point_count': len(observation['points_camera'])}
    report = {'source': str(source), 'calibration': calibration, 'observation': observation['metadata'],
              'scene': {'frame': 'torso_link', 'boxes': [box]}, 'objects': [obj],
              'support_plane': None, 'blockers': ['table_registration_incomplete',
                  'offline_recording', 'synchronized_robot_state_missing',
                  'hand_collision_geometry_unverified', 'camera_calibration_unverified']}
    (output / 'scene_report.json').write_text(json.dumps(report))
    (output / 'manifest.json').write_text(json.dumps({'source': str(source),
        'scene_report': str(output / 'scene_report.json'), 'scene_cloud': cloud, 'objects': [obj]}))
    return subprocess.CompletedProcess(command, 0)


def test_snapshot_inventory_only_complete_regular_dirs_and_image_dimensions(tmp_path):
    root, session, source = fixture(tmp_path)
    (session / 'snapshots' / 'incomplete').mkdir()
    (session / 'snapshots' / 'linked').symlink_to(source, target_is_directory=True)
    runtime = VisionSession(root, session)
    status = runtime.status()
    assert len(status['snapshots']) == 1
    snapshot = status['snapshots'][0]
    assert (snapshot['width'], snapshot['height'], snapshot['serial']) == (4, 3, 'camera-a')
    assert snapshot['captured_at'].startswith('1970-01-01')
    assert status['execution_allowed'] is False and status['camera_only'] is True
    assert runtime.image_path(snapshot['id']) == source / 'color.png'
    with pytest.raises(ValueError): runtime.image_path('../d435_one')


def test_symlinked_snapshot_member_or_session_is_rejected(tmp_path):
    root, session, source = fixture(tmp_path)
    original = source / 'depth_raw.png'; outside = tmp_path / 'depth.png'
    original.rename(outside); original.symlink_to(outside)
    assert VisionSession(root, session).status()['snapshots'] == []
    alias = root / 'runs' / 'alias'; alias.symlink_to(session, target_is_directory=True)
    with pytest.raises(ValueError): VisionSession(root, alias)


def test_process_keeps_readiness_separate_and_uses_isolated_fixed_command(tmp_path, monkeypatch):
    root, session, source = fixture(tmp_path, monkeypatch)
    calls = []
    def runner(command, **kwargs):
        calls.append((command, kwargs)); return prepared_runner(command, **kwargs)
    monkeypatch.setattr(subprocess, 'run', runner)
    runtime = VisionSession(root, session)
    snapshot_id = runtime.status()['snapshots'][0]['id']
    first = runtime.process(snapshot_id, [0, 0, 2, 2])
    second = runtime.process(snapshot_id, None)
    assert first['id'] != second['id']
    assert first['report']['visual_blockers'] == ['table_registration_incomplete']
    assert 'offline_recording' in first['report']['readiness_blockers']
    assert first['report']['extrinsics_verified'] is False
    assert len(first['geometry']['points']) == 4
    position = first['localizations'][0]
    assert position['id'] == first['geometry']['clusters'][0]['id']
    assert position['position_verified'] is False
    assert position['center_camera_m'] == pytest.approx([-.125, -.125, .5])
    assert position['center_torso_m'] == position['center_camera_m']
    assert position['pixel_center'] == [.5, .5]
    assert position['pixel_bounds'] == [0, 0, 2, 2]
    assert first['geometry']['frame'] == 'torso_link'
    assert first['execution_allowed'] is False and first['hardware_commands_sent'] == 0
    command, kw = calls[0]
    assert command[0] == str(root / '.venv-perception/bin/python')
    assert command[1:3] == ['-m', 'g1_move.grasp_cli'] and 'prepare' in command
    assert kw['timeout'] <= 60 and not kw.get('shell', False)
    assert kw['env']['CUDA_VISIBLE_DEVICES'] == ''
    assert VisionSession(root, session).status()['latest_result_id'] == second['id']


@pytest.mark.parametrize('roi', [[5, 0, 10, 2], [0, 0, 1.5, 2], [0, 0, 0, 2], '1 2 3 4'])
def test_invalid_roi_never_starts_worker(tmp_path, monkeypatch, roi):
    root, session, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: pytest.fail('worker invoked'))
    runtime = VisionSession(root, session)
    with pytest.raises(ValueError): runtime.process(runtime.status()['default_snapshot_id'], roi)


def test_timeout_returns_failed_result_with_persisted_log(tmp_path, monkeypatch):
    root, session, _ = fixture(tmp_path, monkeypatch)
    def timeout(command, **kwargs):
        kwargs['stdout'].write('first stage started\n'); kwargs['stdout'].flush()
        raise subprocess.TimeoutExpired(command, kwargs['timeout'])
    monkeypatch.setattr(subprocess, 'run', timeout)
    runtime = VisionSession(root, session)
    result = runtime.process(runtime.status()['default_snapshot_id'])
    assert result['status'] == 'failed'
    assert result['report']['error_code'] == 'processing_timeout'
    assert result['report']['diagnosis']['next_actions']
    assert list(session.glob('results/*/process.log'))[0].read_text().startswith('first stage')
    assert runtime.status()['results'][0]['id'] == result['id']


def test_compare_rejects_serial_and_extrinsic_mismatch(tmp_path, monkeypatch):
    root, session, source = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(subprocess, 'run', prepared_runner)
    runtime = VisionSession(root, session)
    snapshot_id = runtime.status()['default_snapshot_id']
    a = runtime.process(snapshot_id); b = runtime.process(snapshot_id)
    assert runtime.compare(a['id'], b['id'])['comparison_scope'] == 'observed_geometry_only'
    report_path = session / 'results' / b['id'] / 'prepared' / 'scene_report.json'
    report = json.loads(report_path.read_text())
    report['observation']['camera_serial'] = 'camera-b'
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='serial'): runtime.compare(a['id'], b['id'])
    report['observation']['camera_serial'] = 'camera-a'
    report['calibration']['T_torso_camera'][0][3] = .1
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='extrinsic'): runtime.compare(a['id'], b['id'])


def test_geometry_point_budgets(tmp_path, monkeypatch):
    root, session, _ = fixture(tmp_path, monkeypatch)
    def large(command, **kwargs):
        result = prepared_runner(command, **kwargs)
        from g1_move.perception_io import save_cloud
        output = Path(command[command.index('--output') + 1])
        save_cloud(output / 'scene_camera.npz', np.tile([0, 0, .5], (20000, 1)), np.ones((20000, 3)))
        return result
    monkeypatch.setattr(subprocess, 'run', large)
    runtime = VisionSession(root, session)
    result = runtime.process(runtime.status()['default_snapshot_id'])
    assert len(result['geometry']['points']) <= 12000
    assert sum(len(x['points']) for x in result['geometry']['clusters']) <= 4000


def test_capture_is_injected_and_cannot_return_outside_session(tmp_path):
    root, session, source = fixture(tmp_path)
    runtime = VisionSession(root, session)
    with pytest.raises(ValueError, match='capture'): runtime.capture()
    runtime = VisionSession(root, session, capture_callback=lambda folder: source)
    assert runtime.capture()['serial'] == 'camera-a'
    runtime = VisionSession(root, session, capture_callback=lambda folder: tmp_path)
    with pytest.raises(ValueError): runtime.capture()


def test_session_parent_traversal_is_rejected(tmp_path):
    root, session, _ = fixture(tmp_path)
    with pytest.raises(ValueError): VisionSession(root, session / '..' / session.name)


def test_http_guards_and_unknown_robot_endpoint(tmp_path):
    root, session, _ = fixture(tmp_path)
    server = create_server(root, session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    def request(method, path, data=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        conn.request(method, path, json.dumps(data) if data is not None else None, headers or {})
        response = conn.getresponse(); content = response.read(); code = response.status; conn.close()
        return code, json.loads(content) if content else None
    try:
        status, body = request('GET', '/api/status'); assert status == 200
        token = body['csrf_token']
        assert request('POST', '/api/process', {}, {'Content-Type': 'application/json'})[0] == 403
        headers = {'Content-Type': 'application/json', 'X-CSRF-Token': token}
        assert request('POST', '/api/control', {}, headers)[0] == 404
        assert request('POST', '/api/process', {}, {**headers, 'Origin': 'https://evil.example'})[0] == 403
        assert request('GET', '/api/status', headers={'Host': 'evil.example'})[0] == 403
        server.mutation_lock.acquire()
        try: assert request('POST', '/api/capture', {}, headers)[0] == 409
        finally: server.mutation_lock.release()
        code, body = request('POST', '/api/capture', {}, headers)
        assert code == 400 and body['code'] == 'capture_unavailable'
        assert body['execution_allowed'] is False and body['hardware_commands_sent'] == 0
    finally:
        server.shutdown(); server.server_close(); thread.join()


def workspace_fixture(tmp_path):
    root, session, source = fixture(tmp_path)
    Image.fromarray(np.full((480, 640, 3), 128, dtype=np.uint8)).save(source / 'color.png')
    depth = np.zeros((480, 640), dtype=np.uint16)
    depth[300:302, 100:102] = 500
    Image.fromarray(depth).save(source / 'depth_raw.png')
    metadata = json.loads((source / 'metadata.json').read_text())
    metadata.update(camera_serial='000000000001', color_shape=[480, 640, 3], depth_shape=[480, 640])
    (source / 'metadata.json').write_text(json.dumps(metadata))
    calibration_path = root / 'config/grasp_calibration.json'
    calibration = json.loads(calibration_path.read_text()); calibration['camera_serial'] = metadata['camera_serial']
    calibration_path.write_text(json.dumps(calibration))
    return root, session, source


@pytest.mark.parametrize('explicit_null', [False, True])
def test_workspace_default_and_null_are_never_full_frame(tmp_path, monkeypatch, explicit_null):
    root, session, _ = workspace_fixture(tmp_path)
    calls = []
    def runner(command, **kwargs):
        calls.append(command); return prepared_runner(command, **kwargs)
    monkeypatch.setattr(subprocess, 'run', runner)
    runtime = VisionSession(root, session)
    snapshot = runtime.status()['snapshots'][0]
    assert snapshot['workspace_roi'] == [40, 255, 620, 475]
    assert snapshot['workspace_label'] == '绿色传送带附近'
    result = runtime.process(snapshot['id'], None) if explicit_null else runtime.process(snapshot['id'])
    assert result['status'] == 'completed'
    assert result['roi'] == [40, 255, 620, 475]
    assert result['requested_roi'] is None
    assert calls[0][-5:] == ['--roi', '40', '255', '620', '475']


@pytest.mark.parametrize('requested,actual', [
    ([0, 0, 640, 480], [40, 255, 620, 475]),
    ([90, 240, 120, 310], [90, 255, 120, 310]),
    ([-20, -30, 800, 700], [40, 255, 620, 475]),
])
def test_workspace_clips_requests_and_preserves_requested_roi(tmp_path, monkeypatch, requested, actual):
    root, session, _ = workspace_fixture(tmp_path)
    monkeypatch.setattr(subprocess, 'run', prepared_runner)
    runtime = VisionSession(root, session)
    result = runtime.process(runtime.status()['default_snapshot_id'], requested)
    assert result['status'] == 'completed'
    assert result['roi'] == actual and result['requested_roi'] == requested
    assert result['report']['observation']['pixel_roi'] == actual


def test_workspace_rejects_background_before_worker(tmp_path, monkeypatch):
    root, session, _ = workspace_fixture(tmp_path)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: pytest.fail('worker invoked'))
    runtime = VisionSession(root, session)
    with pytest.raises(ValueError) as exc:
        runtime.process(runtime.status()['default_snapshot_id'], [0, 0, 640, 200])
    assert exc.value.code == 'invalid_roi'
    assert list((session / 'results').iterdir()) == []


@pytest.mark.parametrize('mismatch', ['serial', 'size'])
def test_workspace_unknown_identity_requires_manual_confirmation(tmp_path, monkeypatch, mismatch):
    root, session, source = workspace_fixture(tmp_path) if mismatch == 'serial' else fixture(tmp_path)
    metadata = json.loads((source / 'metadata.json').read_text())
    metadata['camera_serial'] = 'unknown-camera' if mismatch == 'serial' else '000000000001'
    (source / 'metadata.json').write_text(json.dumps(metadata))
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: pytest.fail('worker invoked'))
    runtime = VisionSession(root, session)
    snapshot = runtime.status()['snapshots'][0]
    assert snapshot['workspace_roi'] is None
    with pytest.raises(ValueError) as exc: runtime.process(snapshot['id'])
    assert exc.value.code == 'workspace_unverified'
    assert '人工确认' in str(exc.value)


def test_historical_full_frame_result_is_not_rewritten(tmp_path):
    root, session, _ = workspace_fixture(tmp_path)
    directory = session / 'results' / 'historical'; directory.mkdir(parents=True)
    historical = {'id': 'historical', 'source_id': 'd435_one', 'roi': None,
                  'status': 'completed', 'created_at': '2026-10-23T00:00:00Z'}
    path = directory / 'result.json'; path.write_text(json.dumps(historical))
    before = path.read_bytes()
    assert VisionSession(root, session).status()['results'] == [historical]
    assert path.read_bytes() == before
