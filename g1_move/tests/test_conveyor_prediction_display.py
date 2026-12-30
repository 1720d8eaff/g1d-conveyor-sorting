import numpy as np

from g1_move.vision_constant_velocity import StableMotionHistory
from g1_move.conveyor_prediction_display import build_display_predictions


def moving_history():
    history = StableMotionHistory(max_prediction_radius_m=.01)
    for t in np.linspace(0, 2, 21):
        assert history.observe(t, [.5, .1+.02*t, .2])
    return history


def test_display_extrapolates_from_now_without_changing_execution_prediction():
    history = moving_history()
    before = history.predict(10.2)
    count = history.observation_count
    out = build_display_predictions(history, now_s=2.2, T_fixed_display=np.eye(4), source_seq=42,
                                    source_sample_id='demo:42')
    assert out['display_only'] and out['execution_allowed'] is False
    assert out['source_seq'] == 42 and out['source_sample_id'] == 'demo:42'
    assert [p['horizon_s'] for p in out['points']] == [1, 3, 5, 8]
    for p in out['points']:
        assert p['status'] == 'ok'
        assert np.allclose(p['position_m'], [.5, .1+.02*(2.2+p['horizon_s']), .2])
    assert out['points'][-1]['uncertainty_m'] > out['points'][0]['uncertainty_m'] > 0
    assert history.predict(10.2) == before
    assert before['state'] == 'unavailable'
    assert history.observation_count == count


def test_display_coordinates_follow_current_torso_transform():
    transform = np.array([[0., -1, 0, .4], [1, 0, 0, .1], [0, 0, 1, .2], [0, 0, 0, 1]])
    out = build_display_predictions(moving_history(), now_s=2, T_fixed_display=transform)
    assert out['frame_id'] == 'torso_link'
    assert np.allclose(out['points'][0]['position_m'], [.06, -.1, 0])


def test_stale_or_insufficient_history_never_shows_invented_positions():
    for history, now, reason in [(moving_history(), 3.1, 'stale_observation'),
                                 (StableMotionHistory(), 2, 'no_reliable_observations')]:
        out = build_display_predictions(history, now_s=now, T_fixed_display=np.eye(4))
        assert all(p['status'] == 'unavailable' and p['position_m'] is None for p in out['points'])
        assert out['reason'] == reason


def test_invalid_transform_and_clock_are_explicitly_unavailable():
    for transform, now in [(np.ones((4, 4)), 2), (np.eye(4), float('nan')), (np.eye(4), 1.9)]:
        out = build_display_predictions(moving_history(), now_s=now, T_fixed_display=transform)
        assert all(p['status'] == 'unavailable' for p in out['points'])
