"""Offline timing/reference checks for recorded precision evidence."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest

from g1_move.conveyor_precision_diagnostics import analyze_precision_shadow


class Model:
    _torso_chain = object()

    def _resolve(self, positions):
        return dict(positions)

    def _fk(self, chain, positions):
        angle = positions['torso_Joint']
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s, 0., 0.], [s, c, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def locked():
    return dict(source_session='session', camera_serial='camera', latest_seq=10,
                source_board_s=100., center_agv_m=[.3, .4, .8],
                velocity_agv_m_s=[0., -.015, 0.])


def geometry(seq, center):
    return dict(status='available', source_session='session', camera_serial='camera', seq=seq,
                frame_id='color_optical_frame', diagnostic_only=True,
                full_footprint_within_observed_hull=True, geometric_center_camera_m=center)


def anchor_event():
    return dict(event='planning_vision_update', seq=10, source_board_s=100.,
                T_agv_camera=np.eye(4).tolist(), cube_geometry_shadow=geometry(10, [.3, .41, .775]))


def frame(seq, stamp, *, yaw=0., received_host_s=200., visual_offset_m=0.):
    world = np.array([.3, .4-.015*(stamp-100.)+visual_offset_m, .8])
    transform = Model()._fk(None, {'torso_Joint': yaw})
    center = transform[:3, :3].T@world
    geom = transform[:3, :3].T@(world+np.array([0., .01, -.025]))
    identity = dict(source_session='session', camera_serial='camera', seq=seq)
    packet = dict(metadata=dict(identity, board_received_monotonic_s=stamp), error=None,
                  received_local_monotonic_s=received_host_s,
                  precision_shadow=dict(sampled_host_monotonic_s=received_host_s+.01),
                  measurement=dict(identity, status='ready', sample_id=f'session:{seq}',
                      target_camera_m=center.tolist(), supported_object_count=1,
                      region_observation=dict(cube_geometry_shadow=geometry(seq, geom.tolist()))))
    positions = dict(torso_Joint=yaw, Yaw_Joint=0.)
    live = dict(sample_monotonic=stamp+.01, positions=positions,
                waist_feedback_history_available=True,
                waist_feedback_history=[dict(received_monotonic_s=stamp, positions=positions)])
    return packet, live


def analyze(frames, events=None):
    return analyze_precision_shadow(frames, stats=dict(total=1), locked=locked(),
        events=events or [], model=Model(), mount=np.eye(4))


def close_event():
    return dict(event='close_sent', close_precommand_board_sample_s=102.,
                close_command_invoked_host_monotonic_s=205.,
                close_command_returned_host_monotonic_s=205.3)


def test_fixed_geometry_offset_is_not_reported_as_motion_drift_even_after_waist_turn():
    frames = [frame(11, 101.), frame(12, 101.5, yaw=math.pi/2)]
    originals = deepcopy(frames)
    report = analyze(frames, [anchor_event(), close_event()])
    assert report['geometry_anchor_available'] is True
    for row in report['observations']:
        assert row['raw_along_residual_m'] == pytest.approx(0., abs=1e-12)
        assert row['geometric_minus_visible_m'] == pytest.approx([0., .01, -.025])
        assert row['geometric_anchor_along_residual_m'] == pytest.approx(0., abs=1e-12)
        assert row['applied_to_motion'] is False
    assert report['last_observation_age_at_close_s'] == pytest.approx(.5)
    assert report['observation_covers_close'] is True
    assert report['physical_contact_position_available'] is False
    assert frames == originals
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('anchor_change', ['missing', 'wrong_seq', 'wrong_stamp', 'wrong_camera'])
def test_missing_exact_geometry_anchor_cannot_be_replaced_with_visible_centroid(anchor_change):
    event = anchor_event()
    if anchor_change == 'wrong_seq':
        event['seq'] = 9
    elif anchor_change == 'wrong_stamp':
        event['source_board_s'] = 99.99
    elif anchor_change == 'wrong_camera':
        event['cube_geometry_shadow']['camera_serial'] = 'other'
    report = analyze([frame(11, 101.)], [] if anchor_change == 'missing' else [event])
    assert report['geometry_anchor_available'] is False
    row = report['observations'][0]
    assert row['geometry_status'] == 'available'
    assert 'geometric_anchor_along_residual_m' not in row


def test_post_close_or_late_received_images_cannot_rewrite_the_preclose_diagnostic():
    report = analyze([frame(11, 101.), frame(12, 101.5, received_host_s=206.),
                      frame(13, 102.1, visual_offset_m=.005)], [close_event()])
    assert report['last_observation_paired_before_close']['seq'] == 11
    assert report['last_observation_age_at_close_s'] == 1.
    assert report['observation_covers_close'] is False
    assert report['observations'][-1]['paired_and_received_before_close'] is False


@pytest.mark.parametrize('late', ['received_during_close_call', 'sampled_during_close_call', 'missing_invocation'])
def test_close_return_time_cannot_make_a_late_observation_look_preclose(late):
    packet, live = frame(11, 101.9, received_host_s=204.)
    close = close_event()
    if late == 'received_during_close_call':
        packet['received_local_monotonic_s'] = 205.1
    elif late == 'sampled_during_close_call':
        packet['precision_shadow']['sampled_host_monotonic_s'] = 205.1
    else:
        close.pop('close_command_invoked_host_monotonic_s')
    report = analyze([(packet, live)], [close])
    assert report['observations'][0]['accepted'] is True
    assert report['last_observation_paired_before_close'] is None
    assert report['observation_covers_close'] is False


def test_ambiguous_target_and_wrong_geometry_identity_do_not_become_good_measurements():
    first = frame(11, 101.)
    first[0]['measurement']['supported_object_count'] = 2
    second = frame(12, 101.5)
    second[0]['measurement']['region_observation']['cube_geometry_shadow']['seq'] = 1
    report = analyze([first, second], [anchor_event(), close_event()])
    assert report['observations'][0]['accepted'] is False
    assert report['observations'][1]['geometry_status'] == 'geometry_frame_identity_mismatch'
    assert 'geometric_center_agv_m' not in report['observations'][1]
    assert report['physical_grasp_verified'] is False


def test_no_close_and_empty_observations_are_explicitly_unavailable():
    report = analyze([])
    assert report['status'] == 'no_paired_frames'
    assert report['last_observation_age_at_close_s'] is None
    assert report['observation_covers_close'] is False
    assert report['physical_grasp_verified'] is False
