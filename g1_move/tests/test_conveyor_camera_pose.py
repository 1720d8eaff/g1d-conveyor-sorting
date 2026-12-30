"""Moving the camera must not invent target motion in the fixed world."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_camera_pose import FramePoseUnavailable, camera_pose_for_frame, waist_at_frame
from g1_move.conveyor_dynamic_grasp import MovingGraspTarget


def pose(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4)
    matrix[:2, :2] = [[c, -s], [s, c]]
    matrix[:3, 3] = [.02, .01, .8]
    return matrix


def live(*rows):
    return dict(waist_feedback_history_available=True, positions={},
        waist_feedback_history=[dict(received_monotonic_s=stamp,
            positions=dict(torso_Joint=yaw, Yaw_Joint=.02)) for stamp, yaw in rows])


def test_camera_uses_frame_receipt_pose_not_latest_waist():
    model = SimpleNamespace(_torso_chain=[], _resolve=lambda positions: positions,
                            _fk=lambda _chain, positions: pose(positions['torso_Joint']))
    snapshot = live((1., .1), (1.02, .12), (1.04, .14))
    snapshot['positions'] = dict(torso_Joint=.14, Yaw_Joint=.02)
    camera, torso, evidence = camera_pose_for_frame(model, snapshot, 1.01, np.eye(4))
    np.testing.assert_allclose(camera, pose(.11))
    np.testing.assert_allclose(torso, camera)
    assert evidence['method'] == 'interpolated_measured_receipts'


def test_camera_fk_keeps_resolved_column_height_absent_from_lowstate():
    def fk(_chain, positions):
        result = pose(positions['torso_Joint'])
        result[2, 3] += positions.get('LZ_mt_Joint', 0.)+positions.get('LZ_it_Joint', 0.)
        return result
    model = SimpleNamespace(_torso_chain=[], _fk=fk,
        _resolve=lambda positions: {**positions, 'LZ_mt_Joint': .075, 'LZ_it_Joint': .075})
    camera, _, _ = camera_pose_for_frame(model, live((1., .1)), 1., np.eye(4))
    assert camera[2, 3] == pytest.approx(.95)


def test_sampling_mismatch_is_bounded_and_old_history_is_not_extrapolated():
    q, evidence = waist_at_frame(live((1., .1)), 1.015)
    assert q['torso_Joint'] == .1 and evidence['receipt_mismatch_s'] == pytest.approx(.015)
    with pytest.raises(FramePoseUnavailable):
        waist_at_frame(live((1., .1)), 1.1)
    with pytest.raises(FramePoseUnavailable):
        waist_at_frame(live((1., .1), (2., .2)), 1.5)
    with pytest.raises(FramePoseUnavailable, match='unavailable'):
        waist_at_frame({}, 1.)


def test_out_of_order_or_invalid_history_is_rejected():
    with pytest.raises(ValueError, match='Invalid measured'):
        waist_at_frame(live((1., .1), (.99, .2)), 1.)
    with pytest.raises(ValueError, match='Invalid measured'):
        waist_at_frame(live((1., float('nan'))), 1.)


@pytest.mark.parametrize('velocity', [0., .02])
def test_rotating_camera_preserves_stationary_or_moving_world_target(velocity):
    mount = np.eye(4)
    mount[:3, 3] = [.1, -.03, .2]
    initial_camera = pose(0.) @ mount
    center = np.array([.45, .15, 1.])
    camera_center = (np.linalg.inv(initial_camera) @ np.r_[center, 1.])[:3]
    tracker = MovingGraspTarget('session', 'serial', initial_camera, camera_center,
                               center+[0., 0., .01], moving_camera=True)
    for seq in range(16):
        stamp = 1.+seq*.1
        torso = pose(seq*.0075)  # Real waist speed cap: 0.075 rad/s.
        camera = torso @ mount
        world = center+np.array([velocity*(stamp-1.), 0., 0.])
        observed = (np.linalg.inv(camera) @ np.r_[world, 1.])[:3]
        tracker.observe(dict(status='ready', target_camera_m=observed),
            dict(source_session='session', camera_serial='serial', seq=seq,
                 board_received_monotonic_s=stamp), T_base_camera=camera, T_base_torso=torso)
    estimate = tracker.predict(2.5)
    assert estimate['ready']
    np.testing.assert_allclose(estimate['center_m'], world, atol=1e-10)
    np.testing.assert_allclose(estimate['velocity_m_s'], [velocity, 0., 0.], atol=1e-10)
    np.testing.assert_allclose(estimate['tcp_m']-estimate['center_m'], [0., 0., .01], atol=1e-10)


def test_coordinated_observation_cannot_silently_reuse_initial_camera_pose():
    tracker = MovingGraspTarget('s', 'c', np.eye(4), [0., 0., 1.], [0., 0., 1.], moving_camera=True)
    with pytest.raises(ValueError, match='requires the measured pose'):
        tracker.observe(dict(status='ready', target_camera_m=[0., 0., 1.]),
            dict(source_session='s', camera_serial='c', seq=1, board_received_monotonic_s=1.))
