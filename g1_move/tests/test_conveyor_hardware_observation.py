"""Read-only display preserves frame identity and never forwards camera controls."""
import json

import pytest

from g1_move.conveyor_hardware_observation import HardwareObservation, observation_view


def status(age=.1, state='running'):
    return {'state': state, 'csrf_token': 'must-not-leave-source-service', 'last_result': {
        'sample_id': 'session-a:123', 'source_session': 'session-a',
        'freshness': {'current_observation_valid': age <= 1, 'receive_age_s': age},
        'geometry': {'frame': 'torso_link', 'points': [[.4, .1, -.1], [float('nan'), 0, 0]],
                     'colors': [[1., .8, 0.], [1, 1, 1]], 'clusters': []},
        'localizations': [{'id': 'yellow-cube', 'state': 'observed', 'center_torso_m': [.4, .1, -.1],
                           'center_camera_m': [.01, .2, .7]}],
        'timing': {'capture_timestamp_s': 1234.5, 'total_age_known': False}}}


def test_same_frame_view_retains_explicit_coordinates_and_local_identity():
    result = observation_view(status(), .05)
    assert result['sample_id'] == 'session-a:123'
    assert result['image_url'] == '/hardware-observation.jpg?id=session-a%3A123'
    assert result['source_session'] == 'session-a'
    assert result['geometry']['frame'] == 'torso_link'
    assert result['geometry']['points'] == [[.4, .1, -.1]]
    assert result['geometry']['colors'] == [[1., .8, 0.]]
    assert result['localizations'][0]['center_torso_m'] == [.4, .1, -.1]
    assert result['current'] is True
    assert result['receive_age_s'] == pytest.approx(.15)
    assert result['total_age_known'] is False
    assert result['execution_allowed'] is False and result['hardware_commands_sent'] == 0
    assert 'csrf_token' not in result and 'must-not-leave' not in json.dumps(result)


def test_historical_cloud_is_labelled_and_coordinates_not_promoted_as_current():
    result = observation_view(status(.95), .1)
    assert result['available'] and not result['current']
    assert result['geometry']['points']
    assert result['localizations'][0]['center_torso_m'] is None
    stopped = observation_view(status(state='stopped'))
    assert not stopped['available'] and stopped['geometry'] is None
    assert stopped['sample_id'] is None and 'image_url' not in stopped


def test_source_requests_are_fixed_read_only_and_image_uses_exact_sample():
    calls = []
    def get(path):
        calls.append(path)
        return json.dumps(status()).encode() if path.endswith('/status') else b'jpeg'
    clock = iter([10., 10.2])
    observation = HardwareObservation(get=get, clock=lambda: next(clock))
    assert observation.snapshot()['receive_age_s'] == pytest.approx(.3)
    assert observation.image('session-a:123') == b'jpeg'
    assert calls == ['/api/live/status', '/api/live/image?id=session-a%3A123']
    for invalid in ['', '../settings', 'http://remote/', 'x&id=other', 'a' * 161, None]:
        with pytest.raises(ValueError): observation.image(invalid)
    assert len(calls) == 2
