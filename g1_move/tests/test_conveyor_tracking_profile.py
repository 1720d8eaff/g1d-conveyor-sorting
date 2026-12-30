"""Second-step profile resolution, independent of teleop configuration."""
import math

import pytest

from g1_move.conveyor_tracking_profile import resolve_tracking_limits


def test_tracking_profile_defaults_ignore_unrelated_teleop_limits():
    result = resolve_tracking_limits({
        'arms': {'velocity_rad_s': .15}, 'waist': {'velocity_rad_s': .075}})
    assert result == dict(speed_profile='simulation_aligned', arm_speed_rad_s=.75,
                         waist_speed_rad_s=.75, stream_arm_speed_rad_s=.75,
                         stream_waist_speed_rad_s=.75)


def test_explicit_lower_controller_limit_keeps_selected_backend_profile():
    result = resolve_tracking_limits(dict(arm_speed_rad_s=.4, waist_speed_rad_s=.2))
    assert result['arm_speed_rad_s'] == .4
    assert result['waist_speed_rad_s'] == .2
    assert result['stream_arm_speed_rad_s'] == .75
    assert result['stream_waist_speed_rad_s'] == .75


def test_explicit_legacy_profile_preserves_existing_controller_and_stream_caps():
    assert resolve_tracking_limits({'conveyor_tracking_speed_profile': 'legacy'}) == dict(
        speed_profile='legacy', arm_speed_rad_s=.15, waist_speed_rad_s=.075,
        stream_arm_speed_rad_s=.35, stream_waist_speed_rad_s=.075)


@pytest.mark.parametrize('config', [
    {'conveyor_tracking_speed_profile': 'unknown'},
    {'arm_speed_rad_s': .751}, {'waist_speed_rad_s': .751},
    {'arm_speed_rad_s': math.nan}, {'waist_speed_rad_s': math.inf},
    {'arm_speed_rad_s': 0}, {'waist_speed_rad_s': -.1},
    {'conveyor_tracking_speed_profile': 'legacy', 'waist_speed_rad_s': .1},
])
def test_invalid_tracking_profile_or_limit_is_rejected(config):
    with pytest.raises(ValueError):
        resolve_tracking_limits(config)
