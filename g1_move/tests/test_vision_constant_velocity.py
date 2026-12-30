"""Independent numerical motion inputs; no camera, transport, or robot access."""
import numpy as np
import pytest

from g1_move.vision_constant_velocity import StableMotionHistory


def learn(speed=.15, timestamps=None, **config):
    history = StableMotionHistory(**config)
    timestamps = np.linspace(0., 3., 31) if timestamps is None else timestamps
    for timestamp in timestamps:
        assert history.observe(float(timestamp), [speed*timestamp, .12, .6])
    return history, float(timestamps[-1])


@pytest.mark.parametrize('speed', [.04, .15, .20])
@pytest.mark.parametrize('blackout_s', [1., 2.])
def test_stable_motion_coasts_through_brief_reflection(speed, blackout_s):
    history, now = learn(speed)
    result = history.predict(now+blackout_s)
    assert result['state'] == 'available'
    assert result['position_camera_m'] == pytest.approx([speed*(now+blackout_s), .12, .6], abs=1e-10)
    assert result['velocity_camera_m_s'] == pytest.approx([speed, 0, 0], abs=1e-10)
    assert 0 < result['model_position_radius_99_m'] <= .025
    assert result['measurement_source'] == 'prediction'
    assert result['uncertainty_scope'] == 'model_assumed_not_calibrated'
    assert result['reference_frame'] == 'camera'
    assert not result['world_velocity_available']
    assert not result['execution_allowed']


def test_age_and_uncertainty_are_independent_limits():
    history, now = learn()
    assert history.predict(now+2.001)['reason'] == 'prediction_horizon_exceeded'
    assert history.predict(now-.1)['reason'] == 'target_precedes_last_observation'
    tight, now = learn(max_prediction_radius_m=.002)
    assert tight.predict(now+1.)['reason'] == 'prediction_uncertainty_exceeded'


def test_short_learning_cannot_manufacture_reliable_velocity():
    history, now = learn(timestamps=np.linspace(0., 3., 7))
    assert history.predict(now+1.)['reason'] == 'insufficient_reliable_observations'
    fast, now = learn(timestamps=np.linspace(0., .1, 20))
    assert fast.predict(now+1.)['reason'] == 'insufficient_observation_span'
    assert not fast.ready()


def test_isolated_false_depth_cannot_change_trusted_history():
    history, now = learn()
    before = history.predict(now+1.)
    assert not history.accepts(now+.1, [.15*(now+.1)+.08, .12, .6])
    assert not history.observe(now+.1, [.15*(now+.1)+.08, .12, .6])
    assert history.last_observed_timestamp_s == now
    assert history.observation_count == 31
    assert history.predict(now+1.) == before
    assert history.observe(now+.2, [.15*(now+.2), .12, .6])
    assert history.ready()


def test_initial_learning_trims_an_isolated_outlier():
    history = StableMotionHistory()
    for index, timestamp in enumerate(np.linspace(0., 3., 31)):
        offset = .1 if index == 4 else 0.
        history.observe(timestamp, [.15*timestamp+offset, .12, .6])
    result = history.predict(4.)
    assert result['state'] == 'available'
    assert result['position_camera_m'] == pytest.approx([.6, .12, .6], abs=1e-9)


def test_excluded_latest_point_cannot_reset_prediction_age():
    history = StableMotionHistory()
    for timestamp in np.linspace(0., .7, 8):
        history.observe(timestamp, [.15*timestamp, .12, .6])
    history.observe(1.3, [.15*1.3+.2, .12, .6])
    assert history.predict(1.5)['state'] == 'unavailable'
    assert not history.ready()


def test_sustained_departure_does_not_extend_an_old_stable_trajectory():
    history, now = learn()
    for timestamp in np.linspace(now+.1, now+1.9, 19):
        assert not history.observe(timestamp, [.15*timestamp+.1, .12, .6])
    assert history.last_observed_timestamp_s == now
    assert history.predict(now+2.01)['reason'] == 'prediction_horizon_exceeded'


@pytest.mark.parametrize('kind', ['acceleration', 'speed_change'])
def test_non_constant_motion_is_not_qualified_for_long_prediction(kind):
    history = StableMotionHistory()
    timestamps = (np.linspace(0., 3., 31) if kind == 'acceleration' else
                  np.r_[np.linspace(0., 1.5, 7), np.linspace(1.7, 3., 14)])
    for timestamp in timestamps:
        position = (.04*timestamp+.5*.04*timestamp**2 if kind == 'acceleration'
                    else .04*timestamp+.08*max(0., timestamp-1.5))
        history.observe(timestamp, [position, .12, .6])
    result = history.predict(4.)
    assert result['state'] == 'unavailable'
    assert result['reason'] in {'non_constant_velocity', 'non_constant_motion_residual',
                                'too_many_inconsistent_observations'}


def test_predictions_are_nonmutating_and_uncertainty_grows_with_blackout():
    history, now = learn()
    expected = history.predict(now+2.)
    radii = []
    for horizon in np.linspace(0., 2., 201):
        radii.append(history.predict(now+float(horizon))['model_position_radius_99_m'])
    assert np.all(np.diff(radii) >= 0.)
    assert history.predict(now+2.) == expected
    assert history.last_observed_timestamp_s == now
    assert history.observation_count == 31


def test_irregular_source_sampling_preserves_constant_velocity():
    history, now = learn(.20, timestamps=[0., .02, .21, .43, .7, 1.1, 1.3, 1.8, 2.2, 2.9])
    result = history.predict(now+2.)
    assert result['state'] == 'available'
    assert result['position_camera_m'][0] == pytest.approx(.20*(now+2.))


def test_duplicate_timestamp_rejected_and_long_gap_relearns():
    history, now = learn()
    with pytest.raises(ValueError):
        history.observe(now, [.15*now, .12, .6])
    assert history.observe(now+2.1, [.15*(now+2.1), .12, .6])
    assert history.observation_count == 1
    assert not history.ready()
    history.clear()
    assert history.predict(now+3.)['reason'] == 'no_reliable_observations'


@pytest.mark.parametrize('timestamp', [None, True, float('inf'), float('nan')])
def test_invalid_prediction_time_is_explicitly_unavailable(timestamp):
    history, _ = learn()
    assert history.predict(timestamp)['reason'] == 'invalid_target_timestamp'


@pytest.mark.parametrize('parameters', [dict(min_observations=3), dict(min_span_s=4.),
                                      dict(window_s=True), dict(measurement_std_m=0.),
                                      dict(max_outlier_fraction=.5)])
def test_invalid_model_assumptions_are_rejected(parameters):
    with pytest.raises(ValueError):
        StableMotionHistory(**parameters)
