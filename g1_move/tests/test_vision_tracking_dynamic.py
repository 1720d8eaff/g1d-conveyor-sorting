"""Behavioral tests using independent motion inputs, never robot hardware."""
import numpy as np
import pytest

from g1_move.vision_tracking import VisionTracker

pytest.importorskip('norfair')


def detection(x, y=0.):
    return dict(id='frame_local_detection', center_camera_m=[x, y, .6],
                position_method='observed_cluster_centroid')


def current(rows):
    return next(row for row in rows if row['state'] == 'observed')


def moving_tracker(speed=.15, dt=.2, count=20, **config):
    tracker = VisionTracker(**config)
    for index in range(count):
        row = current(tracker.update([detection(speed*dt*index)], dt*index, index))
    return tracker, row, dt*(count-1)


@pytest.mark.parametrize('speed', [.04, .15, .20])
def test_low_fps_motion_keeps_identity_and_learns_velocity(speed):
    tracker = VisionTracker()
    ids = []
    for index in range(20):
        row = current(tracker.update([detection(speed*index/1.7)], index/1.7, index))
        ids.append(row['track_id'])
    assert len(set(ids)) == 1
    assert row['kinematics']['confirmed']
    assert row['kinematics']['velocity_camera_m_s'] == pytest.approx([speed, 0, 0], abs=.002)


def test_confirmed_velocity_predicts_to_use_time_without_mutating_filter():
    tracker, row, now = moving_tracker()
    obj = tracker._tracker.tracked_objects[0]
    before = [value.copy() for value in (obj.filter.x, obj.filter.P, obj.filter.F, obj.filter.Q)]
    for horizon in [.05, .15, .30]:
        result = tracker.predict(row['track_id'], now+horizon)
        assert result['state'] == 'available'
        assert result['measurement_source'] == 'prediction'
        assert not result['execution_allowed']
        assert result['position_camera_m'] == pytest.approx([.15*(now+horizon), 0, .6], abs=.002)
        covariance = np.asarray(result['position_covariance_m2'])
        assert np.linalg.eigvalsh(covariance).min() >= -1e-12
    for original, actual in zip(before, (obj.filter.x, obj.filter.P, obj.filter.F, obj.filter.Q)):
        np.testing.assert_array_equal(original, actual)
    assert tracker._last_timestamp == now


def test_innovation_outlier_does_not_poison_established_motion():
    tracker, row, now = moving_tracker()
    identifier = row['track_id']
    rows = tracker.update([detection(.15*(now+.2)+.12)], now+.2, 'outlier')
    previous = next(item for item in rows if item['track_id'] == identifier)
    assert previous['state'] == 'missing'
    assert previous['center_camera_m'] is None
    new = current(rows)
    assert new['track_id'] != identifier
    assert not new['kinematics']['confirmed']
    assert tracker.predict(new['track_id'], now+.25)['reason'] == 'motion_not_confirmed'
    for index in range(1, 5):
        timestamp = now+.2+index*.2
        restored = current(tracker.update([detection(.15*timestamp)], timestamp, f'restored_{index}'))
        assert restored['track_id'] == identifier
        assert restored['kinematics']['confirmed'] is (index >= 3)
        assert restored['center_camera_m'] == pytest.approx([.15*timestamp, 0, .6])


def test_large_covariance_never_overrides_bounded_motion_gate():
    tracker = VisionTracker(initial_velocity_std_m_s=10.)
    first = current(tracker.update([detection(0.)], 0., 'a'))
    second = current(tracker.update([detection(1.)], .8, 'b'))
    assert first['track_id'] != second['track_id']
    assert not second['kinematics']['confirmed']


def test_short_coast_is_labelled_prediction_not_measurement_and_reconfirmation_is_required():
    tracker, row, now = moving_tracker()
    identifier = row['track_id']
    missing = tracker.update([], now+.1, 'missing')[0]
    assert missing['center_camera_m'] is None and missing['filtered_camera_m'] is None
    assert missing['kinematics']['state'] == 'unavailable'
    prediction = tracker.predict(identifier, now+.15)
    assert prediction['state'] == 'available'
    assert prediction['measurement_source'] == 'prediction'
    for index in range(1, 4):
        timestamp = now+.1+index*.1
        restored = current(tracker.update([detection(.15*timestamp)], timestamp, f'restored_{index}'))
        assert restored['track_id'] == identifier
        assert restored['kinematics']['confirmed'] is (index == 3)


def test_prediction_rejects_old_time_long_horizon_and_large_uncertainty():
    tracker, row, now = moving_tracker(max_prediction_radius_m=.001)
    identifier = row['track_id']
    assert tracker.predict(identifier, now-.1)['reason'] == 'target_precedes_filter_time'
    assert tracker.predict(identifier, now+.36)['reason'] == 'prediction_horizon_exceeded'
    assert tracker.predict(identifier, now+.1)['reason'] == 'prediction_uncertainty_exceeded'
    for timestamp in [float('nan'), float('inf'), True, None]:
        assert tracker.predict(identifier, timestamp)['reason'] == 'invalid_target_timestamp'


def test_identity_lifetime_is_seconds_even_with_many_missing_frames():
    tracker, row, now = moving_tracker(speed=0., max_missing_s=.8)
    identifier = row['track_id']
    for index in range(1, 71):
        rows = tracker.update([], now+index*.01, f'missing_{index}')
        assert rows[0]['track_id'] == identifier
        assert rows[0]['tracking_reason'] == 'not_observed'
    restored = current(tracker.update([detection(0.)], now+.71, 'restored'))
    assert restored['track_id'] == identifier
    expired = tracker.update([detection(0.)], now+1.6, 'late')
    assert current(expired)['track_id'] != identifier


def test_camera_relative_velocity_does_not_claim_compensated_world_motion():
    # The same measurements could be produced by a moving camera seeing a
    # stationary object. Without camera poses these cases are unidentifiable.
    tracker, row, _ = moving_tracker(speed=-.1)
    assert row['kinematics']['reference_frame'] == 'camera'
    assert row['kinematics']['world_velocity_available'] is False
    assert tracker.metadata()['world_velocity_available'] is False
    assert not row['execution_allowed']


def test_empty_frames_cannot_increase_prediction_confidence():
    tracker, row, now = moving_tracker()
    identifier = row['track_id']
    direct = tracker.predict(identifier, now+.3)
    for index in range(1, 30):
        tracker.update([], now+index*.01, f'empty_{index}')
    partitioned = tracker.predict(identifier, now+.3)
    assert partitioned['state'] == direct['state'] == 'available'
    np.testing.assert_allclose(partitioned['position_camera_m'], direct['position_camera_m'], atol=1e-12)
    np.testing.assert_allclose(partitioned['position_covariance_m2'], direct['position_covariance_m2'], atol=1e-12)
    assert partitioned['model_position_radius_99_m'] == pytest.approx(direct['model_position_radius_99_m'])
