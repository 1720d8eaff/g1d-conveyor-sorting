"""Offline camera units, crop and response contract; no model or socket."""
import numpy as np
import pytest
from tools.replay_anygrasp_snapshot import build_request, validate_response, require_local_endpoint


def test_crop_returns_camera_metres_and_rgb_without_second_extrinsic():
    xyz = np.zeros((20, 20, 3), dtype=np.float32)
    xyz[..., 0], xyz[..., 1], xyz[..., 2] = .1, .2, .5
    bgr = np.zeros((20, 20, 3), dtype=np.uint8)
    bgr[..., 2] = 255
    points, colors = build_request({'xyz': xyz, 'bgr': bgr}, [0, 0, 20, 20])
    assert len(points) >= 50
    np.testing.assert_allclose(points, np.tile([.1,.2,.5], (len(points),1)))
    np.testing.assert_allclose(colors, np.tile([1.,0.,0.], (len(points),1)))
    assert points.dtype == colors.dtype == np.float32


def test_empty_target_depth_is_rejected():
    with pytest.raises(ValueError, match='50'):
        build_request({'xyz':np.zeros((20,20,3)), 'bgr':np.zeros((20,20,3),dtype=np.uint8)},[0,0,20,20])


def test_valid_pose_and_no_grasp_response():
    validate_response({'success': True, 'score': .5, 'pose': np.eye(4).tolist(), 'tilt_deg':35.})
    validate_response({'success': False, 'msg':'No suitable slanted grasp'})


def test_invalid_rotation_and_nonfinite_score_rejected():
    pose=np.eye(4);pose[0,0]=2
    with pytest.raises(ValueError):validate_response({'success':True,'score':.5,'pose':pose.tolist(),'tilt_deg':35.})
    with pytest.raises(ValueError):validate_response({'success':True,'score':float('nan'),'pose':np.eye(4).tolist(),'tilt_deg':35.})


def test_replay_endpoint_is_local_only():
    assert require_local_endpoint('tcp://127.0.0.1:15555') == 'tcp://127.0.0.1:15555'
    with pytest.raises(ValueError):require_local_endpoint('tcp://192.168.123.164:5555')


def test_malformed_received_reply_is_not_reported_as_transport_failure(monkeypatch, tmp_path):
    import json,sys
    from types import SimpleNamespace
    from tools import replay_anygrasp_snapshot as replay
    xyz=np.zeros((20,20,3),dtype=np.float32);xyz[...,2]=.5
    monkeypatch.setattr(replay,'load_snapshot',lambda *a,**kw: {'xyz':xyz,'bgr':np.zeros((20,20,3),dtype=np.uint8)})
    socket=SimpleNamespace(setsockopt=lambda *a:None, connect=lambda *a:None,
                           send_pyobj=lambda *a:None,recv_pyobj=lambda:{'success':'invalid'},close=lambda:None)
    context=SimpleNamespace(socket=lambda *a:socket,term=lambda:None)
    monkeypatch.setitem(sys.modules,'zmq',SimpleNamespace(Context=lambda:context,REQ=1,LINGER=2,RCVTIMEO=3,SNDTIMEO=4))
    output=tmp_path/'output'
    assert replay.main(['--snapshot',str(tmp_path),'--bbox','0','0','20','20','--output',str(output)])==2
    report=json.loads((output/'report.json').read_text())
    assert report['service_response_received'] is True
    assert report['response_validated'] is False
    assert 'ValueError' in report['error']
