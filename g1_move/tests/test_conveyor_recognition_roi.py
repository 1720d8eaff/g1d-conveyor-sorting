"""Real ROI filtering and persistence; no camera, board, or motion access."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_real_anygrasp import observe_target_frame, prepare_real_anygrasp
from test_conveyor_real_anygrasp import snapshot
from PIL import Image


@pytest.mark.parametrize('live_fast', [False, True])
def test_saved_roi_filters_extra_yellow_object_before_target_selection(tmp_path, monkeypatch, live_fast):
    from g1_move import conveyor_recognition_roi as roi
    path = tmp_path/'recognition.json'
    monkeypatch.setattr(roi, 'DEFAULT_PATH', path)
    source = snapshot(tmp_path/'source')
    with Image.open(source/'color.png') as image:
        rgb = np.asarray(image).copy()
    with Image.open(source/'depth_raw.png') as image:
        depth = np.asarray(image).astype(np.uint16)
    rgb[215:261, 420:466] = [255, 255, 0]
    depth[215:261, 420:466] = 650
    Image.fromarray(rgb).save(source/'color.png')
    Image.fromarray(depth).save(source/'depth_raw.png')
    frame = dict(color_bgr=rgb[:, :, ::-1].copy(), depth_raw=depth,
                 metadata=json.loads((source/'metadata.json').read_text()))
    assert observe_target_frame(frame, live_fast=True)['status'] == 'waiting'
    roi.save_settings(dict(roi=[200, 170, 370, 320], image_size=[640, 480], camera_serial='test-camera'))
    measured = observe_target_frame(frame, live_fast=True)
    assert measured['status'] == 'ready', measured
    assert measured['pixel_bounds'] == [278, 215, 324, 261]
    assert measured['color_component_count'] == 1
    prepared = prepare_real_anygrasp(source, tmp_path/'prepared', camera_to_torso=np.eye(4), live_fast=live_fast)
    assert prepared['status'] == 'ready', prepared
    assert prepared['recognition_roi']['roi'] == [200, 170, 370, 320]
    # Saving an empty part of the belt cannot silently reacquire a yellow object outside it.
    roi.save_settings(dict(roi=[90, 170, 200, 320], image_size=[640, 480], camera_serial='test-camera'))
    assert observe_target_frame(frame, live_fast=True)['status'] == 'waiting'
    frame['metadata']['camera_serial'] = 'another-camera'
    mismatch = observe_target_frame(frame, live_fast=True)
    assert mismatch['status'] == 'waiting' and mismatch['reason_code'] == 'recognition_roi_source_mismatch'
    assert 'target_camera_m' not in mismatch


def test_roi_save_validation_and_motion_interlock(tmp_path):
    from g1_move.conveyor_hardware_context import HardwareContext
    from g1_move import conveyor_recognition_roi as roi
    path = tmp_path/'conveyor_recognition_roi.json'
    context = HardwareContext(None, None, None, hardware_config_path=tmp_path/'hardware.json')
    class Observation:
        resets = 0
        def snapshot(self):
            return dict(current=True, source_session='session', camera_serial='D435', width=640, height=480)
        def reset(self): self.resets += 1
    observation = Observation()
    payload = dict(roi=[20, 50, 500, 400], image_size=[640, 480], camera_serial='D435', source_session='session')
    accepted = context.set_recognition_roi(payload, observation=observation)
    assert accepted['accepted'] and accepted['hardware_commands_sent'] == 0
    assert roi.read_settings(path)['roi'] == [20, 50, 500, 400]
    assert observation.resets == 1
    context.workflow = SimpleNamespace(snapshot=lambda: dict(busy=True))
    assert not context.set_recognition_roi(dict(payload, roi=None), observation=observation)['accepted']
    assert roi.read_settings(path)['roi'] == [20, 50, 500, 400]
    context.workflow = None
    for invalid in ([5, 5, 5, 5], [0, 0, 641, 480], [True, 0, 200, 200]):
        with pytest.raises(ValueError):
            context.set_recognition_roi(dict(payload, roi=invalid), observation=observation)
    with pytest.raises(ValueError):
        context.set_recognition_roi(dict(payload, source_session='old'), observation=observation)
    context.set_recognition_roi(dict(payload, roi=None), observation=observation)
    assert roi.read_settings(path)['roi'] is None
    assert roi.read_settings(path)['revision'] == 2


def test_roi_change_discards_motion_history_and_old_image_cache(tmp_path):
    from test_conveyor_motion_preview import Fixture
    from g1_move.conveyor_hardware_observation import HardwareObservation
    from test_conveyor_target_display import packet
    f = Fixture(tmp_path)
    try:
        assert f.trained()['visual_speed_cm_s'] is not None
        changed = f.feed(9, observed_identity={'recognition_roi': {'revision': 2}})
        assert changed['visual_speed_cm_s'] is None
        assert changed['recognition_roi_revision'] == 2
    finally:
        f.close()
    class Vision:
        def start(self): return self
        def read_latest(self): return packet()
        def close(self): pass
    view = HardwareObservation(vision_factory=Vision)
    view.snapshot()
    view.reset()
    with pytest.raises(ValueError, match='过期'):
        view.image('camera-a:12')
    view.close()


def test_roi_http_requires_same_page_token_and_persists_without_motion(tmp_path):
    import http.client
    import threading
    from g1_move.conveyor_hardware_context import HardwareContext
    from g1_move.conveyor_web import make_server
    class Observation:
        def snapshot(self):
            return dict(current=True, source_session='session', camera_serial='D435', width=640, height=480)
        def reset(self): pass
        def close(self): pass
    class NoSimulation:
        def snapshot(self): pytest.fail('ROI must not use simulation state')
    context = HardwareContext(None, None, None, hardware_config_path=tmp_path/'hardware.json')
    server = make_server(NoSimulation(), port=0, hardware_context=context, hardware_observation=Observation())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(method, path, payload=None, headers=None):
        client = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=2)
        client.request(method, path, None if payload is None else json.dumps(payload), headers or {})
        response = client.getresponse()
        result = response.status, json.loads(response.read())
        client.close()
        return result
    try:
        payload = dict(roi=[200, 170, 370, 320], image_size=[640, 480], camera_serial='D435', source_session='session')
        assert request('POST', '/api/hardware-recognition-roi', payload)[0] == 403
        token = request('GET', '/api/control-token')[1]['token']
        code, saved = request('POST', '/api/hardware-recognition-roi', payload, {
            'X-Control-Token': token, 'Content-Type': 'application/json',
            'Origin': f'http://127.0.0.1:{server.server_port}'})
        assert code == 200 and saved['accepted'] and saved['hardware_commands_sent'] == 0
        assert request('GET', '/api/hardware-recognition-roi')[1]['roi'] == [200, 170, 370, 320]
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)
