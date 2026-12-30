import numpy as np
import pytest

from g1_move.conveyor_target_motion import ConveyorMotionHistory, normalize_motion_settings
from g1_move.conveyor_prediction_display import build_motion_preview


def history(speed=.04, mode='manual', manual=6.):
    value = ConveyorMotionHistory(motion_settings={'mode': mode, 'manual_speed_cm_s': manual},
        min_span_s=.35, max_prediction_horizon_s=20., max_prediction_radius_m=.010)
    for t in np.linspace(0, 1, 21):
        assert value.observe(float(t), [.3, speed*t, .2])
    return value


def test_manual_speed_changes_prediction_but_preserves_measured_speed_and_anchor():
    h = history()
    out = build_motion_preview(h, now_s=1., T_fixed_display=np.eye(4), source_seq=21,
                              source_sample_id='camera:21', source_session='camera')
    assert out['current'] is True
    assert out['visual_speed_cm_s'] == pytest.approx(4.)
    assert out['prediction_speed_cm_s'] == pytest.approx(6.)
    assert out['velocity_source'] == 'manual'
    assert out['direction_status'] == 'observed'
    for point in out['display_predictions']['points']:
        assert point['position_m'] == pytest.approx([.3, .04+.06*point['horizon_s'], .2])
    assert h.observation_count == 21
    assert h.predict(1.)['position_camera_m'] == pytest.approx([.3,.04,.2])


def test_auto_mode_and_static_manual_mode_have_distinct_velocities():
    for mode, manual, expected in [('vision', 12., 4.), ('manual', 0., 0.)]:
        out = build_motion_preview(history(mode=mode,manual=manual),now_s=1.,T_fixed_display=np.eye(4))
        assert out['visual_speed_cm_s'] == pytest.approx(4.)
        assert out['prediction_speed_cm_s'] == pytest.approx(expected)
        assert out['display_predictions']['points'][0]['position_m'][1] == pytest.approx(.04+expected/100.)


def test_direction_and_position_cannot_be_invented_by_manual_speed():
    out = build_motion_preview(history(speed=0.),now_s=1.,T_fixed_display=np.eye(4))
    assert out['visual_speed_cm_s'] == pytest.approx(0.)
    assert out['direction_status'] == 'waiting'
    assert all(p['position_m'] is None for p in out['display_predictions']['points'])
    empty=ConveyorMotionHistory(motion_settings={'mode':'manual','manual_speed_cm_s':4.})
    assert not build_motion_preview(empty,now_s=1.,T_fixed_display=np.eye(4))['current']


def test_manual_disagreement_is_not_hidden_from_uncertainty_or_execution():
    manual, automatic = history(manual=20.), history(mode='vision')
    assert manual.predict(1.3)['reason'] == 'prediction_uncertainty_exceeded'
    assert automatic.predict(1.3)['state'] == 'available'
    out=build_motion_preview(manual,now_s=2.1,T_fixed_display=np.eye(4))
    assert out['current'] is False
    assert out['visual_speed_cm_s'] is None
    assert all(p['position_m'] is None for p in out['display_predictions']['points'])


def test_manual_speed_does_not_filter_real_measurements_or_corrupt_visual_speed():
    h=ConveyorMotionHistory(motion_settings={'mode':'manual','manual_speed_cm_s':20.},
        min_span_s=.35,max_prediction_horizon_s=20.)
    for t in np.arange(0.,4.,.3):
        assert h.observe(float(t),[.3,.04*t,.2])
    fit,reason=h.visual_fit()
    assert reason is None
    assert fit['coefficients'][1] == pytest.approx([0,.04,0])
    assert h.last_observed_timestamp_s == pytest.approx(3.9)


@pytest.mark.parametrize('value',[{'mode':'manual','manual_speed_cm_s':True},
    {'mode':'manual','manual_speed_cm_s':float('nan')},{'mode':'manual','manual_speed_cm_s':21},
    {'mode':'manual','manual_speed_cm_s':-1},{'mode':'fake','manual_speed_cm_s':4},
    {'mode':'manual','manual_speed_cm_s':4,'url':'elsewhere'}])
def test_invalid_motion_settings_are_rejected(value):
    with pytest.raises(ValueError): normalize_motion_settings(value)


@pytest.mark.parametrize('direction, expected', [
    ('robot_left', [0, 1, 0]), ('robot_right', [0, -1, 0]),
    ('robot_forward', [1, 0, 0]), ('robot_backward', [-1, 0, 0]),
])
def test_explicit_manual_direction_uses_fixed_base_axes(direction, expected):
    from g1_move.conveyor_target_motion import manual_direction_vector
    value = dict(mode='manual', manual_speed_cm_s=4., manual_direction=direction)
    assert normalize_motion_settings(value) == value
    assert manual_direction_vector(direction) == pytest.approx(expected)
    old = dict(mode='manual', manual_speed_cm_s=4.)
    assert normalize_motion_settings(old) == old


@pytest.mark.parametrize('direction', ['', 'camera_left', [0, 1, 0], True, None])
def test_positive_manual_speed_requires_valid_explicit_direction(direction):
    with pytest.raises(ValueError):
        normalize_motion_settings(dict(mode='manual', manual_speed_cm_s=4., manual_direction=direction))


def test_stationary_manual_speed_accepts_empty_direction():
    value = dict(mode='manual', manual_speed_cm_s=0., manual_direction=None)
    assert normalize_motion_settings(value) == value


def test_explicit_direction_predicts_after_three_locations_without_visual_motion():
    h = ConveyorMotionHistory(motion_settings=dict(mode='manual', manual_speed_cm_s=4.,
        manual_direction='robot_left'), min_span_s=.35, max_prediction_horizon_s=20.)
    for t in [0., .2]:
        h.observe(t, [.3, .1, .8])
    assert build_motion_preview(h, now_s=.2, T_fixed_display=np.eye(4))['display_predictions']['points'][0]['position_m'] is None
    h.observe(.4, [.3, .1, .8])
    # A ninety-degree waist turn changes displayed axes, never the selected AGV direction.
    torso = np.eye(4)
    torso[:2, :2] = [[0., -1.], [1., 0.]]
    out = build_motion_preview(h, now_s=.4, T_fixed_display=torso)
    assert out['visual_speed_cm_s'] is None
    assert out['prediction_speed_cm_s'] == 4.
    assert out['direction_status'] == 'manual'
    assert out['manual_direction'] == 'robot_left'
    assert out['direction_vector'] == pytest.approx([1., 0., 0.])
    for p in out['display_predictions']['points']:
        assert p['position_m'] == pytest.approx([.1+.04*p['horizon_s'], -.3, .8])


def test_explicit_direction_preserves_visual_speed_for_comparison():
    h = ConveyorMotionHistory(motion_settings=dict(mode='manual', manual_speed_cm_s=6.,
        manual_direction='robot_right'), min_span_s=.35)
    for t in np.linspace(0., 1., 11):
        h.observe(float(t), [.3+.02*t, .1, .8])
    out = build_motion_preview(h, now_s=1., T_fixed_display=np.eye(4))
    assert out['visual_speed_cm_s'] == pytest.approx(2.)
    assert out['direction_vector'] == pytest.approx([0., -1., 0.])
    assert out['display_predictions']['points'][0]['position_m'] == pytest.approx([.32, .04, .8])


def test_missing_display_transform_does_not_show_manual_direction_or_prediction():
    h = ConveyorMotionHistory(motion_settings=dict(mode='manual', manual_speed_cm_s=4.,
        manual_direction='robot_left'), min_span_s=.35)
    for t in [0., .2, .4]:
        h.observe(t, [.3, .1, .8])
    out = build_motion_preview(h, now_s=.4, T_fixed_display=None)
    assert out['direction_vector'] is None
    assert all(p['position_m'] is None for p in out['display_predictions']['points'])


def test_explicit_direction_display_uses_latest_location_and_reconfirms_large_jumps():
    h = ConveyorMotionHistory(motion_settings=dict(mode='manual', manual_speed_cm_s=4.,
        manual_direction='robot_left'), min_span_s=.35)
    for t in np.linspace(0., 1., 11):
        assert h.observe(float(t), [.3, .1, .8])
    # Valid localization change must not be vetoed by a visual speed fit.
    assert h.observe(1.1, [.32, .1, .8])
    out = build_motion_preview(h, now_s=1.1, T_fixed_display=np.eye(4))
    assert out['display_predictions']['points'][0]['position_m'] == pytest.approx([.32, .14, .8])
    # Match ThreeFrameTrack's horizontal association reset, then wait for confirmation again.
    assert h.observe(1.2, [.5, .1, .8])
    out = build_motion_preview(h, now_s=1.2, T_fixed_display=np.eye(4))
    assert out['reason'] == 'three_valid_locations_required'
