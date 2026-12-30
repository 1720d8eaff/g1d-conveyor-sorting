from copy import deepcopy
import json
from threading import Event

import numpy as np
import pytest

from g1_move.conveyor_entry_frame import resolve_confirmation_torso


def confirmed_frame():
    request = dict(source_session='camera-session', camera_serial='serial', seq=12)
    saved = np.eye(4)
    saved[:3, 3] = [.1, .2, .5]
    row = {**request, 'board_received_monotonic_s': 1.4,
        'T_base_torso_at_frame': saved.tolist(),
        'camera_pose_evidence': dict(method='measured_receipt',
            frame_receipt_monotonic_s=1.4, receipt_mismatch_s=0.,
            time_semantics='board_receipt_not_exposure', board_clock_id='boot')}
    track = dict(source_session=request['source_session'], camera_serial=request['camera_serial'],
                 confirmation_frame_id='AGV_link', samples=[row])
    return track, request, saved


def test_network_pose_uses_its_matching_frame_instead_of_latest_or_current_torso():
    track, request, expected = confirmed_frame()
    later = deepcopy(track['samples'][0])
    later['seq'] = 13
    later['T_base_torso_at_frame'][0][3] = .9
    track['samples'].append(later)
    current = np.eye(4)
    current[:2, :2] = [[0., -1.], [1., 0.]]
    actual = resolve_confirmation_torso(track, request, current, True)
    np.testing.assert_array_equal(actual, expected)
    actual[0, 3] = 10.
    assert track['samples'][0]['T_base_torso_at_frame'][0][3] == .1


def test_static_does_not_require_confirmation_or_change_current_torso():
    current = np.eye(4)
    current[:3, 3] = [.4, .2, .1]
    np.testing.assert_array_equal(resolve_confirmation_torso(None, None, current, False), current)


@pytest.mark.parametrize('field,value', [('source_session','other'), ('camera_serial','other'),
                                         ('seq',99), ('seq',True)])
def test_moving_rejects_wrong_frame_identity_without_using_current_pose(field, value):
    track, request, _ = confirmed_frame()
    request[field] = value
    with pytest.raises(ValueError):
        resolve_confirmation_torso(track, request, np.eye(4), True)


def test_duplicate_capture_frame_is_not_accepted():
    track, request, _ = confirmed_frame()
    track['samples'].append(deepcopy(track['samples'][0]))
    with pytest.raises(ValueError, match='unique'):
        resolve_confirmation_torso(track, request, np.eye(4), True)


@pytest.mark.parametrize('missing', ['T_base_torso_at_frame', 'camera_pose_evidence'])
def test_legacy_artifact_without_capture_binding_has_no_moving_fallback(missing):
    track, request, _ = confirmed_frame()
    del track['samples'][0][missing]
    with pytest.raises(ValueError):
        resolve_confirmation_torso(track, request, np.eye(4), True)


def test_pose_evidence_for_another_receipt_is_rejected():
    track, request, _ = confirmed_frame()
    track['samples'][0]['camera_pose_evidence']['frame_receipt_monotonic_s'] = 1.2
    with pytest.raises(ValueError, match='evidence'):
        resolve_confirmation_torso(track, request, np.eye(4), True)


def test_saved_matrix_must_be_a_rigid_transform():
    track, request, _ = confirmed_frame()
    track['samples'][0]['T_base_torso_at_frame'][0][0] = 2.
    with pytest.raises(ValueError, match='valid saved torso'):
        resolve_confirmation_torso(track, request, np.eye(4), True)


def confirmation_case(tmp_path, *, rotating=True, history='ready'):
    from g1_move.conveyor_hardware_adapter import RealHardwareAdapter
    from g1_move.joints import UPPER_JOINTS, WAIST_JOINTS
    root = tmp_path/'g1_move'
    (root/'config').mkdir(parents=True)
    (root/'config/hardware.json').write_text(json.dumps(dict(
        lift_reference_m=.15, lift_reference_source=dict(boot_id='boot'))))
    urdf = tmp_path/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    urdf.parent.mkdir(parents=True)
    urdf.write_text('<robot name="fixture"><joint name="torso_Joint" type="revolute">'
        '<parent link="AGV_link"/><child link="torso_link"/><origin xyz="0 0 .5"/>'
        '<axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="1" velocity="1"/></joint></robot>')
    times = (1., 1.2, 1.4)
    headings = (0., .2, .4) if rotating else (.9, .9, .9)
    calls = []
    class Board:
        def request(self, path):
            assert path == '/state/live'
            calls.append(path)
            positions = dict.fromkeys(UPPER_JOINTS, 0.)
            positions['torso_Joint'] = .9  # Receipt-time pose, deliberately not capture pose.
            rows = [dict(received_monotonic_s=t if history != 'old' else t+10.,
                         positions={**dict.fromkeys(WAIST_JOINTS, 0.), 'torso_Joint': yaw})
                    for t, yaw in zip(times, headings)]
            return dict(board_clock_id='boot', positions=positions,
                        waist_feedback_history_available=history != 'missing',
                        waist_feedback_history=rows)
    adapter = RealHardwareAdapter(root, Board(), inference=object())
    samples, expected = [], []
    for seq, (stamp, yaw) in enumerate(zip(times, headings), 1):
        rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                             [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        center = np.array([.4, .1+.02*(stamp-1.), .8])
        folder = root/f'frame_{seq}'
        folder.mkdir()
        (folder/'metadata.json').write_text(json.dumps(dict(board_received_monotonic_s=stamp)))
        request = folder/'request.json'
        request.write_text(json.dumps(dict(source_session='same', camera_serial='camera', seq=seq,
            snapshot_path=str(folder), T_torso_camera=np.eye(4).tolist(),
            observed_object_center_camera_m=(rotation.T@(center-[0., 0., .5])).tolist())))
        samples.append(dict(status='ready', request_path=str(request)))
        expected.append(center)
    remaining = iter(samples[1:])
    adapter._observe = lambda *_: next(remaining)
    run = root/'observation'
    run.mkdir()
    return adapter, samples, expected, calls, run


def test_moving_confirmation_pairs_each_frame_with_its_waist_history(tmp_path):
    adapter, samples, expected, calls, run = confirmation_case(tmp_path)
    latest = adapter._confirm_predictive_target(samples[0], run, Event(), lambda **_: None,
        dict(mode='manual', manual_speed_cm_s=2., manual_direction='robot_left'))
    assert latest == samples[2]
    artifact = json.loads((run/'predictive_track.json').read_text())
    assert calls == ['/state/live']*3
    np.testing.assert_allclose([row['center_agv_m'] for row in artifact['samples']], expected, atol=1e-12)
    assert artifact['confirmation']['visual_speed_cm_s'] == pytest.approx(2.)
    with open(samples[2]['request_path']) as stream:
        request = json.load(stream)
    capture = resolve_confirmation_torso(artifact, request, np.eye(4), True)
    assert np.arctan2(capture[1, 0], capture[0, 0]) == pytest.approx(.4)


@pytest.mark.parametrize('history', ['missing', 'old'])
def test_unpaired_moving_frame_stays_unconfirmed_without_falling_back(tmp_path, history):
    adapter, samples, _, calls, run = confirmation_case(tmp_path, history=history)
    progress = []
    latest = adapter._confirm_predictive_target(samples[0], run, Event(),
        lambda **row: progress.append(row),
        dict(mode='manual', manual_speed_cm_s=2., manual_direction='robot_left'))
    assert latest is None and calls == ['/state/live']
    assert not (run/'predictive_track.json').exists()
    assert progress[-1]['telemetry']['frame_pose_reason']


def test_static_confirmation_retains_one_held_pose_read_without_history(tmp_path):
    adapter, samples, expected, calls, run = confirmation_case(tmp_path, rotating=False, history='missing')
    latest = adapter._confirm_predictive_target(samples[0], run, Event(), lambda **_: None,
        dict(mode='manual', manual_speed_cm_s=0., manual_direction='robot_left'))
    assert latest == samples[2] and calls == ['/state/live']
    artifact = json.loads((run/'predictive_track.json').read_text())
    np.testing.assert_allclose([row['center_agv_m'] for row in artifact['samples']], expected, atol=1e-12)
    assert all('T_base_torso_at_frame' not in row for row in artifact['samples'])
