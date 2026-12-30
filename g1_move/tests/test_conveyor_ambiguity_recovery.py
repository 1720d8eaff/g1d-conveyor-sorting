"""Device-free identity and bounded-budget checks for pre-start recovery."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from g1_move.conveyor_ambiguity_recovery import (
    AmbiguityRecoveryAnchor, PrestartTargetAmbiguity, RetryBudget,
)
from g1_move.conveyor_predictive_grasp import ThreeFrameTrack


ROI = {'enabled': True, 'bounds': [0.1, 0.2, 0.9, 0.8]}


def track_fixture():
    track = ThreeFrameTrack('camera-session', 'camera-serial', 1.5,
                            manual_direction='robot_right', horizontal_only=True)
    for seq, timestamp in enumerate([100., 100.2, 100.4], 1):
        assert track.observe(track.session, track.camera_serial, seq, timestamp,
                             [.4, .5-.015*(timestamp-100.), .79])
    assert track.ready
    return track


def anchor_fixture(track=None):
    return AmbiguityRecoveryAnchor.from_track(track or track_fixture(),
        'board-boot', 4, ROI, .0495)


def observation(anchor, *, timestamp=102., seq=5, offset=(0., 0., 0.)):
    metadata = dict(source_session=anchor.source_session, camera_serial=anchor.camera_serial,
                    seq=seq, sample_id=f'{anchor.source_session}:{seq}',
                    board_received_monotonic_s=timestamp)
    center = (np.array(anchor.center_agv_m)
              +np.array(anchor.identity_velocity_agv_m_s)*(timestamp-anchor.source_timestamp_s)
              +np.array(offset))
    return metadata, center


def validate(anchor, *, timestamp=102., seq=5, offset=(0., 0., 0.), age=.1, **kwargs):
    metadata, center = observation(anchor, timestamp=timestamp, seq=seq, offset=offset)
    return anchor.validate_observation(metadata, center, timestamp+age,
        kwargs.get('board_clock_id', 'board-boot'), kwargs.get('recognition_roi', ROI),
        kwargs.get('object_width_m', .0495))


def test_anchor_is_independent_of_track_invalidation_and_cannot_move():
    track = track_fixture()
    roi = {'bounds': [1, 2, 3, 4]}
    anchor = AmbiguityRecoveryAnchor.from_track(track, 'board-boot', 4, roi, .0495)
    before = anchor.snapshot()
    track.samples[-1][2][:] = 9.
    track.invalidate('multiple_supported_objects')
    roi['bounds'][0] = 99
    assert anchor.snapshot() == before
    with pytest.raises(FrozenInstanceError):
        anchor.source_timestamp_s = 103.
    before['center_agv_m'][0] = 99.
    assert anchor.center_agv_m[0] == .4


def test_identity_prediction_is_at_frame_time_and_never_authorizes_motion():
    anchor = anchor_fixture()
    result = validate(anchor, timestamp=107., age=.65, offset=(.002, -.003, .001))
    assert result['association_consistent']
    assert result['residual_agv_m'] == pytest.approx([.002, -.003, .001])
    assert result['along_residual_m'] == pytest.approx(.003)
    assert result['execution_allowed'] is False
    assert result['physical_identity_verified'] is False
    assert result['old_velocity_used_for_association_only'] is True
    assert 'velocity_m_s' not in result


@pytest.mark.parametrize('offset', [(0., -.02501, 0.), (0., .02501, 0.),
                                    (.02501, 0., 0.), (-.02501, 0., 0.),
                                    (0., 0., .01201), (0., 0., -.01201)])
@pytest.mark.parametrize('timestamp', [101., 111.])
def test_fixed_corridor_does_not_expand_during_a_gap(offset, timestamp):
    with pytest.raises(ValueError, match='association corridor'):
        validate(anchor_fixture(), timestamp=timestamp, offset=offset)


def test_exact_corridor_boundary_and_repeated_frames_do_not_advance_anchor():
    anchor = anchor_fixture()
    before = anchor.snapshot()
    validate(anchor, offset=(.025, -.025, .012))
    validate(anchor, timestamp=106., seq=8)
    assert anchor.snapshot() == before
    with pytest.raises(ValueError, match='anchor expired'):
        validate(anchor, timestamp=112.31, seq=9, age=.1)


@pytest.mark.parametrize('key,value,match', [
    ('source_session', 'different', 'camera session'),
    ('camera_serial', 'different', 'camera serial'),
    ('sample_id', 'different:5', 'sample identity'),
    ('seq', 4, 'sequence'), ('seq', True, 'sequence'),
    ('board_received_monotonic_s', 100.4, 'timestamp'),
    ('board_received_monotonic_s', float('nan'), 'timestamp'),
])
def test_identity_and_nonadvancing_evidence_fail_closed(key, value, match):
    anchor = anchor_fixture()
    metadata, center = observation(anchor)
    metadata[key] = value
    with pytest.raises(ValueError, match=match):
        anchor.validate_observation(metadata, center, 102.1, 'board-boot', ROI, .0495)


@pytest.mark.parametrize('kwargs,match', [
    ({'board_clock_id': 'new-boot'}, 'board clock'),
    ({'recognition_roi': {'enabled': False}}, 'recognition ROI'),
    ({'object_width_m': .05}, 'object width'),
    ({'age': .7001}, 'stale'), ({'age': -.001}, 'future'),
    ({'age': float('nan')}, 'board time'),
])
def test_changed_scene_and_old_or_future_observation_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        validate(anchor_fixture(), **kwargs)


def test_canonical_roi_and_stale_boundary():
    anchor = anchor_fixture()
    validate(anchor, recognition_roi={'bounds': ROI['bounds'], 'enabled': True}, age=.7)
    with pytest.raises(ValueError, match='recognition ROI'):
        validate(anchor, recognition_roi={'enabled': True, 'bounds': [float('nan')]})


@pytest.mark.parametrize('fault', ['unready', 'invalidated', 'old_sequence', 'nan_center',
                                  'no_board', 'nan_width', 'unsupported_width'])
def test_anchor_requires_valid_unique_evidence(fault):
    track = track_fixture()
    kwargs = dict(board_clock_id='board-boot', ambiguous_seq=4,
                  recognition_roi=ROI, object_width_m=.0495)
    if fault == 'unready': track.confirmed = False
    elif fault == 'invalidated': track.speed_selection_invalidated = True
    elif fault == 'old_sequence': kwargs['ambiguous_seq'] = 3
    elif fault == 'nan_center': track.samples[-1][2][0] = np.nan
    elif fault == 'no_board': kwargs['board_clock_id'] = ''
    elif fault == 'nan_width': kwargs['object_width_m'] = float('nan')
    elif fault == 'unsupported_width': kwargs['object_width_m'] = .5
    with pytest.raises(ValueError):
        AmbiguityRecoveryAnchor.from_track(track, **kwargs)


def test_stationary_reference_uses_planar_distance_without_inventing_direction():
    track = ThreeFrameTrack('camera-session', 'camera-serial', 0., horizontal_only=True)
    for seq, timestamp in enumerate([100., 100.2, 100.4], 1):
        track.observe(track.session, track.camera_serial, seq, timestamp, [.4, .5, .79])
    anchor = anchor_fixture(track)
    validate(anchor, offset=(.01, .01, 0.))
    with pytest.raises(ValueError, match='association corridor'):
        validate(anchor, offset=(.02, .02, 0.))


def test_exception_carries_same_immutable_anchor():
    anchor = anchor_fixture()
    error = PrestartTargetAmbiguity(anchor)
    assert error.anchor is anchor and error.reason == 'multiple_supported_objects'
    assert isinstance(error, RuntimeError)
    with pytest.raises(ValueError):
        PrestartTargetAmbiguity(None)


def test_shared_budget_resumes_parent_count_and_never_resets_after_recovery():
    budget = RetryBudget(used=7)
    assert budget.remaining == 3 and budget.delay_s == .5
    assert [budget.claim(), budget.claim(), budget.claim()] == [8, 9, 10]
    with pytest.raises(RuntimeError, match='budget exhausted'):
        budget.claim()
    assert budget.used == 10 and budget.remaining == 0


@pytest.mark.parametrize('kwargs', [{'used': -1}, {'used': 11}, {'used': True},
    {'limit': 11}, {'limit': True}, {'used': 3, 'limit': 2},
    {'delay_s': 0.}, {'delay_s': float('nan')}])
def test_invalid_shared_budget_rejected(kwargs):
    with pytest.raises(ValueError):
        RetryBudget(**kwargs)
