"""Short reflection outages preserve model predictions, never measurements."""
import numpy as np
import pytest

from g1_move.vision_tracking import VisionTracker
from g1_move.vision_live import current_result_view

pytest.importorskip('norfair')


def observation(position):
    return {'id': 'cube', 'center_camera_m': list(position),
            'position_method': 'observed_cluster_centroid'}


def learned(speed=.15):
    tracker = VisionTracker(reflection_coast_enabled=True)
    rng = np.random.default_rng(25)
    t = 0.
    for index in range(24):
        t += float(rng.uniform(.15, .23))
        p = np.array([speed*t, 0., .65])+rng.normal(0., .001, 3)
        rows = tracker.update([observation(p)], t, f'visible_{index}')
        row = next(r for r in rows if r['state'] == 'observed')
    return tracker, row['track_id'], t


@pytest.mark.parametrize('speed', [.04, .15, .20])
def test_two_second_reflection_preserves_identity_until_prediction_expires(speed):
    tracker, identifier, last = learned(speed)
    for i in range(1, 21):
        t = last+i*.1
        rows = tracker.update([], t, f'reflection_{i}')
        row = next(r for r in rows if r['track_id'] == identifier)
        assert row['state'] == 'missing' and row['center_camera_m'] is None
        prediction = tracker.predict(identifier, t)
        assert prediction['state'] == 'available', prediction
        assert prediction['measurement_source'] == 'prediction'
        assert not prediction['execution_allowed']
        assert np.linalg.norm(np.array(prediction['position_camera_m'])-[speed*t, 0, .65]) < .01
        if i == 20:
            assert prediction['model_position_radius_99_m'] <= .025
    # The next frame is after the 2 s contract: it must not silently resume the old ID.
    later = tracker.update([observation([speed*(last+2.1), 0, .65])], last+2.1, 'too_late')
    assert next(r for r in later if r['state'] == 'observed')['track_id'] != identifier


def test_valid_reappearance_within_two_seconds_requires_new_confirmation():
    tracker, identifier, last = learned()
    tracker.update([], last+1.5, 'missing')
    for i in range(3):
        t = last+1.6+i*.1
        rows = tracker.update([observation([.15*t, 0, .65])], t, f'return_{i}')
        row = next(r for r in rows if r['state'] == 'observed')
        assert row['track_id'] == identifier
        assert row['kinematics']['confirmed'] is (i == 2)
    # A long prediction needs a newly measured stable interval after reacquisition.
    assert tracker.predict(identifier, t+1.)['state'] == 'unavailable'


def test_false_depth_cannot_pull_established_reflection_prediction():
    tracker, identifier, last = learned()
    t = last+1.
    rows = tracker.update([observation([.15*t, .12, .65])], t, 'reflection_false_depth')
    old = next(r for r in rows if r['track_id'] == identifier)
    assert old['state'] == 'missing'
    prediction = tracker.predict(identifier, t)
    assert prediction['state'] == 'available'
    assert abs(prediction['position_camera_m'][1]) < .01
    fake = next(r for r in rows if r['state'] == 'observed')
    assert fake['track_id'] != identifier and not fake['kinematics']['confirmed']


def test_empty_updates_do_not_improve_two_second_confidence():
    tracker, identifier, last = learned()
    direct = tracker.predict(identifier, last+2.)
    for i in range(1, 200):
        tracker.update([], last+i*.01, f'empty_{i}')
    split = tracker.predict(identifier, last+2.)
    assert direct['state'] == split['state'] == 'available'
    np.testing.assert_allclose(split['position_camera_m'], direct['position_camera_m'])
    assert split['model_position_radius_99_m'] == pytest.approx(direct['model_position_radius_99_m'])


def test_stable_prediction_does_not_switch_models_at_short_horizon_boundary():
    tracker, identifier, last = learned()
    predictions = [tracker.predict(identifier, last+dt) for dt in [.1, .3, .35, .36, 1., 2.]]
    assert all(p['state'] == 'available' for p in predictions)
    assert all(p['motion_model'] == 'stable_window_constant_velocity' for p in predictions)
    radii = [p['model_position_radius_99_m'] for p in predictions]
    assert radii == sorted(radii)
    # Adjacent forecasts remain on one line, with no position jump at 0.35 s.
    left, right = predictions[2:4]
    expected_delta = .01*np.array(left['velocity_camera_m_s'])
    np.testing.assert_allclose(np.array(right['position_camera_m'])-left['position_camera_m'], expected_delta)


def test_source_capture_prediction_is_retracted_when_feed_stalls():
    raw = {'localizations': [{'state': 'missing', 'center_camera_m': None,
        'capture_prediction': {'state': 'available', 'position_camera_m': [.1, 0, .65],
            'measurement_source': 'prediction', 'target_timestamp_s': 2.}}]}
    view = current_result_view(raw, {'receive_age_s': 1.1, 'current_observation_valid': False,
        'state': 'stale', 'reason': 'local_receive_age_exceeded'})
    pred = view['localizations'][0]['capture_prediction']
    assert pred['state'] == 'unavailable' and pred['position_camera_m'] is None
    assert raw['localizations'][0]['capture_prediction']['state'] == 'available'
