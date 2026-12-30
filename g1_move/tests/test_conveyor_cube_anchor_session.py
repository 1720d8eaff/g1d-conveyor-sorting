"""Exact-frame diagnostics must not silently use the static execution pose."""
from copy import deepcopy

import pytest

from g1_move import conveyor_cube_anchor_session as session


def records():
    identity = dict(source_session='camera-session', camera_serial='camera', seq=7)
    paired = [[1., 0., 0., .1], [0., 1., 0., .2],
              [0., 0., 1., .3], [0., 0., 0., 1.]]
    evidence = dict(identity, same_frame_bound=True,
                    frame_receipt_monotonic_s=12., time_semantics='board_receipt_not_exposure')
    sample = dict(identity, board_received_monotonic_s=12.,
        diagnostic_frame_pose=dict(status='available', T_base_torso_at_frame=paired,
                                   camera_pose_evidence=evidence))
    track = dict(source_session='camera-session', camera_serial='camera', samples=[sample])
    return identity.copy(), identity.copy(), track


def test_paired_transform_is_separate_from_active_held_transform(monkeypatch):
    target, request, track = records()
    original = deepcopy(track)
    active = [[1., 0., 0., 0.], [0., 1., 0., 0.],
              [0., 0., 1., 0.], [0., 0., 0., 1.]]
    captured = []
    def builder(*args, **kwargs):
        captured.append(kwargs)
        return dict(status='available', applied_to_motion=False)
    monkeypatch.setattr(session, 'build_cube_anchor_preview', builder)
    result = session.confirmed_cube_anchor_preview(target, request, track,
        candidates=[{'id': 1}], T_agv_torso=active)
    assert result['applied_to_motion'] is False
    assert captured[0]['T_agv_torso'] == track['samples'][0]['diagnostic_frame_pose']['T_base_torso_at_frame']
    assert captured[0]['candidate_T_agv_torso'] == active
    assert captured[0]['T_agv_torso'] != active
    assert track == original


@pytest.mark.parametrize('fault', ['missing', 'neighbour', 'duplicate', 'clock', 'session', 'unbound'])
def test_missing_or_ambiguous_binding_never_calls_preview_builder(monkeypatch, fault):
    target, request, track = records()
    sample = track['samples'][0]
    if fault == 'missing':
        del sample['diagnostic_frame_pose']
    elif fault == 'neighbour':
        sample['seq'] = 8
    elif fault == 'duplicate':
        track['samples'].append(deepcopy(sample))
    elif fault == 'clock':
        sample['board_received_monotonic_s'] += .1
    elif fault == 'session':
        track['source_session'] = 'another-session'
    else:
        sample['diagnostic_frame_pose']['camera_pose_evidence']['same_frame_bound'] = False
    def unexpected(*args, **kwargs):
        pytest.fail('unbound frame reached the preview builder')
    monkeypatch.setattr(session, 'build_cube_anchor_preview', unexpected)
    result = session.confirmed_cube_anchor_preview(target, request, track,
        candidates=[], T_agv_torso=None)
    assert result['status'] == 'unavailable'
    assert result['execution_allowed'] is False
    assert result['applied_to_motion'] is False
