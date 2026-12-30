"""Only offline integration seams; no robot/camera/SSH calls."""
import json
from io import BytesIO
from threading import Event

import numpy as np
import pytest

from test_conveyor_hardware_adapter import grasp_adapter_fixture
from test_vision_raw_preview import live, raw_server


@pytest.mark.parametrize('preaction_mode', ['with_waist', 'without_waist'])
@pytest.mark.parametrize('grasp_control_mode', ['coordinated', 'fixed'])
def test_second_step_routes_once_to_continuous_controller(tmp_path, preaction_mode, grasp_control_mode):
    adapter, calls = grasp_adapter_fixture(tmp_path, [(1, .4, 'camera')], [])
    adapter.execution_mode = 'continuous_tracking'
    adapter.prepared['preaction_mode'] = preaction_mode
    original = adapter._process
    launches = []
    def process(argv, run, name, cancel, **kwargs):
        if name != 'continuous_grasp':
            return original(argv, run, name, cancel, **kwargs)
        launches.append(argv)
        kwargs['progress_callback'](dict(stage='closing', message='following during closure',
            telemetry=dict(frame_id='torso_link', sample_id='camera:2')))
        return dict(completed=True, physical_grasp_verified=False)
    adapter._process = process
    updates = []
    result = adapter.grasp(Event(), lambda update=None, **fields: updates.append(update or fields),
                           grasp_control_mode=grasp_control_mode)
    assert result['completed'] and not result['physical_grasp_verified']
    assert len(launches) == 1 and launches[0][-1] == '--execute'
    assert 'run_conveyor_dynamic_grasp.py' in launches[0][1]
    assert launches[0][launches[0].index('--control-mode')+1] == grasp_control_mode
    request_path = next(tmp_path.glob('runs/hardware_baseline_20261026/web_grasp_*/workflow_request.json'))
    request = json.loads(request_path.read_text())
    assert request['grasp_control_mode'] == grasp_control_mode and request['preaction_mode'] == preaction_mode
    assert request['grasp_mapping'] == 'taught_reference_se3'
    assert request['tracking_speed_profile'] == 'simulation_aligned'
    assert request['arm_speed_rad_s'] == request['waist_speed_rad_s'] == .75
    assert any(v.get('stage') == 'closing' for v in updates)
    assert not any(name in ('planning_grasp', 'executing_grasp', 'stop') for name, _ in calls)


def test_rgbd_http_exports_native_same_frame_without_refreshing_timestamp(live):
    runtime, _ = live
    runtime.latest['depth_raw'] = np.full((12, 16), 650, np.uint16)
    runtime.latest['metadata']['board_received_monotonic_s'] = 25.
    with raw_server(runtime) as get:
        status, headers, payload = get('/api/live/rgbd.npz')
    assert status == 200
    with np.load(BytesIO(payload), allow_pickle=False) as arrays:
        assert arrays['color_bgr'].dtype == np.uint8
        assert arrays['depth_raw'].dtype == np.uint16
        meta = json.loads(arrays['metadata'].item())
    assert meta['seq'] == 22 and meta['source_session'] == 'raw-session'
    assert meta['board_received_monotonic_s'] == 25.
    assert meta['host_received_monotonic_s'] == 99.9 and meta['host_clock_id']


def test_rgbd_export_rechecks_stop_after_encoding(live, monkeypatch):
    runtime, _ = live
    runtime.latest['depth_raw'] = np.full((12, 16), 650, np.uint16)
    encode = np.savez
    def stop_during_encoding(*args, **kwargs):
        encode(*args, **kwargs)
        runtime.state = 'stopped'
    monkeypatch.setattr(np, 'savez', stop_during_encoding)
    with pytest.raises(ValueError, match='失效'):
        runtime.rgbd_frame()
