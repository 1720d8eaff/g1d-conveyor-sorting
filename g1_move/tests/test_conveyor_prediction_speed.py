"""Causal, device-free checks for one-time visual speed selection."""
import numpy as np
import pytest

from g1_move.conveyor_predictive_grasp import (
    LockedTrajectory, ThreeFrameTrack, predictive_grasp_config, start_decision,
)


def make_track(*, manual=1.4, collect=True, direction='robot_right', velocity=None,
               times=None, positions=None):
    track = ThreeFrameTrack('session', 'camera', manual, horizontal_only=True,
        manual_direction=direction, collect_speed_history=collect)
    times = np.linspace(10., 14., 17) if times is None else times
    velocity = np.array([0., -.017, 0.]) if velocity is None else np.asarray(velocity)
    for index, timestamp in enumerate(times):
        position = (np.array([.4, .3, .8])+velocity*(timestamp-10.) if positions is None
                    else positions[index])
        assert track.observe('session', 'camera', index, float(timestamp), position)
    return track


def test_selection_is_opt_in_and_keeps_three_frame_confirmation_and_manual_value():
    legacy = make_track(collect=False)
    enabled = make_track()
    assert legacy.ready and enabled.ready
    assert len(enabled.samples) == len(legacy.samples) == 8
    assert enabled.confirmation_span_s == legacy.confirmation_span_s == .5
    assert enabled.velocity_m_s == pytest.approx([0., -.014, 0.])
    assert legacy.freeze_prediction_speed(14.4)['reason'] == 'correction_disabled'
    result = enabled.freeze_prediction_speed(14.4)
    assert result['source'] == 'stable_visual_once'
    assert result['reason'] == 'stable_visual_speed_selected'
    assert result['manual_speed_cm_s'] == enabled.manual_speed_cm_s == 1.4
    assert result['effective_speed_cm_s'] == pytest.approx(1.7)
    assert result['fit']['reference_frame'] == 'AGV_link'
    assert result['fit']['reliable_observations'] == 17
    assert result['fit']['observation_span_s'] == 4.
    assert result['fit']['fit_rms_m'] < 1e-10
    assert enabled.velocity_m_s == pytest.approx([0., -.017, 0.])
    assert legacy.velocity_m_s == pytest.approx([0., -.014, 0.])


def test_freeze_updates_prediction_start_gate_and_locked_trajectory_consistently_once():
    track = make_track()
    selected = track.freeze_prediction_speed(14.4)
    predicted = track.predict(20.)
    assert predicted == pytest.approx([.4, .13, .8])
    assert start_decision(track, now_s=14.4, arrival_s=20., planned_center_m=predicted)['ready']
    locked = LockedTrajectory(track, [.01, .02, .03])
    assert locked.estimate(20.)['center_m'] == pytest.approx(predicted)
    assert locked.estimate(20.)['position_source'] == 'locked_stable_visual_trajectory'
    assert track.observe('session', 'camera', 17, 14.5, [.4, .223, .8])
    assert track.freeze_prediction_speed(14.6) == selected
    assert track.velocity_m_s == pytest.approx([0., -.017, 0.])
    assert locked.estimate(20.)['center_m'] == pytest.approx(predicted)
    selected['fit']['fit_rms_m'] = 99.
    assert track.snapshot()['speed_selection']['fit']['fit_rms_m'] < 1e-10
    assert track.snapshot()['effective_speed_cm_s'] == pytest.approx(1.7)
    assert track.snapshot()['speed_source'] == 'stable_visual_once'


@pytest.mark.parametrize('manual,speed', [(.1, .12), (1.4, 1.7), (10., 12.), (20., 20.)])
def test_supported_speed_range_is_not_limited_to_slow_conveyor(manual, speed):
    track = make_track(manual=manual, velocity=[0., -speed/100., 0.])
    assert track.freeze_prediction_speed(14.5)['source'] == 'stable_visual_once'
    assert track.velocity_m_s == pytest.approx([0., -speed/100., 0.])


@pytest.mark.parametrize('kwargs,reason', [
    ({'manual': 0.}, 'manual_stop'),
    ({'direction': None}, 'manual_direction_required'),
    ({'times': [10., 10.2]}, 'track_not_confirmed'),
    ({'times': [10., 10.2, 10.4]}, 'insufficient_reliable_observations'),
    ({'times': np.linspace(10., 11., 17)}, 'insufficient_observation_span'),
    ({'velocity': [0., .014, 0.]}, 'visual_motion_opposes_manual_direction'),
    ({'velocity': [.003, -.014, 0.]}, 'visual_motion_cross_axis'),
    ({'manual': .5, 'velocity': [.001, -.005, 0.]}, 'visual_motion_direction_mismatch'),
    ({'velocity': [0., -.018, 0.]}, 'visual_speed_outside_manual_band'),
    ({'manual': 20., 'velocity': [0., -.2001, 0.]}, 'visual_speed_outside_supported_range'),
])
def test_unqualified_fit_falls_back_to_original_manual_speed(kwargs, reason):
    track = make_track(**kwargs)
    now = track.samples[-1][1]+.1
    selected = track.freeze_prediction_speed(now)
    assert selected['source'] == 'manual'
    assert selected['reason'] == reason
    assert selected['effective_speed_cm_s'] == track.manual_speed_cm_s
    if track.ready:
        assert np.linalg.norm(track.velocity_m_s) == pytest.approx(track.manual_speed_cm_s/100.)


@pytest.mark.parametrize('now,reason', [(14.70001, 'latest_location_stale'),
                                      (13.9, 'latest_location_from_future')])
def test_selection_requires_current_fresh_observation(now, reason):
    track = make_track()
    assert track.freeze_prediction_speed(now)['reason'] == reason
    assert track.velocity_m_s == pytest.approx([0., -.014, 0.])


def test_speed_selection_uses_same_seven_tenths_age_as_target_confirmation():
    track = make_track()
    selected = track.freeze_prediction_speed(14.6)
    assert selected['source'] == 'stable_visual_once'
    assert selected['fit']['observation_age_s'] == pytest.approx(.6)


def test_manual_fallback_is_also_one_time_even_if_more_history_arrives():
    track = make_track(times=[10., 10.2, 10.4])
    selected = track.freeze_prediction_speed(10.5)
    for seq, timestamp in enumerate(np.linspace(10.6, 14., 18), 3):
        track.observe('session', 'camera', seq, float(timestamp), [.4, .3-.017*(timestamp-10.), .8])
    assert track.freeze_prediction_speed(14.1) == selected
    assert track.velocity_m_s == pytest.approx([0., -.014, 0.])


def test_history_gap_cannot_bridge_old_stable_speed_to_new_frame():
    track = make_track()
    track.observe('session', 'camera', 17, 16.1, [.4, .3-.017*6.1, .8])
    selected = track.freeze_prediction_speed(16.2)
    assert selected['source'] == 'manual'
    assert selected['reason'] == 'insufficient_reliable_observations'
    assert selected['fit']['observation_count'] == 1


def test_latest_innovation_rejection_cannot_reuse_older_fit():
    track = make_track()
    # Below the fixed-belt 25 mm association gate, but beyond the mature
    # history gate; keep this test focused on speed-innovation rejection.
    track.observe('session', 'camera', 17, 14.25, [.42, .3-.017*4.25, .8])
    assert track.freeze_prediction_speed(14.3)['reason'] == 'latest_speed_observation_rejected'


def test_speed_change_cannot_be_selected():
    positions = [[.4, .3-.014*t-.004*max(0., t-2.), .8]
                 for t in np.linspace(0., 4., 17)]
    track = make_track(positions=positions)
    selected = track.freeze_prediction_speed(14.4)
    assert selected['source'] == 'manual'
    assert selected['reason'] == 'non_constant_velocity'


def sparse_horizontal_observations(*, late_speed_cm_s=1.26, cross_speed_m_s=0.):
    """Eleven real-time-like observations need more than a four-second fit window."""
    times = np.linspace(10., 16.4, 11)
    positions = []
    for index, timestamp in enumerate(times):
        elapsed = timestamp-10.
        along_m = .0126*min(elapsed, 3.2)
        along_m += late_speed_cm_s/100.*max(0., elapsed-3.2)
        positions.append([.4+cross_speed_m_s*elapsed, .3-along_m,
                          .8+.006*(-1)**index])
    return times, positions


def test_sparse_seven_second_horizontal_track_ignores_depth_noise_for_speed():
    times, positions = sparse_horizontal_observations()
    track = make_track(manual=1.5, times=times, positions=positions)
    selected = track.freeze_prediction_speed(16.5)
    assert selected['source'] == 'stable_visual_once'
    assert selected['effective_speed_cm_s'] == pytest.approx(1.26, abs=.02)
    assert selected['fit']['reliable_observations'] >= 10
    assert selected['fit']['observation_span_s'] >= 6.
    assert track.velocity_m_s == pytest.approx([0., -.0126, 0.], abs=.0002)


@pytest.mark.parametrize('late_speed,cross_speed', [(.25, 0.), (1.26, .003)])
def test_sparse_horizontal_track_rejects_speed_change_or_cross_axis_drift(
        late_speed, cross_speed):
    times, positions = sparse_horizontal_observations(
        late_speed_cm_s=late_speed, cross_speed_m_s=cross_speed)
    track = make_track(manual=1.5, times=times, positions=positions)
    selected = track.freeze_prediction_speed(16.5)
    assert selected['source'] == 'manual'
    assert selected['effective_speed_cm_s'] == 1.5
    assert selected['reason'] != 'stable_visual_speed_selected'


def test_sparse_horizontal_track_rejects_stale_latest_frame_and_identity_change():
    times, positions = sparse_horizontal_observations()
    stale = make_track(manual=1.5, times=times, positions=positions)
    assert not stale.observe('session', 'camera', 11, times[-1]-.1, positions[-1])
    assert stale.freeze_prediction_speed(float(times[-1]+.71))['reason'] == 'latest_location_stale'
    assert stale.snapshot()['speed_source'] == 'manual'

    changed = make_track(manual=1.5, times=times, positions=positions)
    assert not changed.observe('other_session', 'camera', 11, times[-1]+.2, positions[-1])
    assert changed.freeze_prediction_speed(float(times[-1]+.3))['reason'] == 'track_not_confirmed'
    assert changed.snapshot()['speed_source'] == 'manual'

    selected = make_track(manual=1.5, times=times, positions=positions)
    assert selected.freeze_prediction_speed(16.5)['source'] == 'stable_visual_once'
    assert not selected.observe('session', 'other_camera', 11, 16.6, positions[-1])
    assert selected.snapshot()['speed_selection_invalidated']
    with pytest.raises(ValueError, match='speed_selection_invalidated'):
        _ = selected.velocity_m_s


def test_duplicate_frame_never_adds_speed_evidence_or_changes_confirmation():
    track = make_track()
    before = track.snapshot()
    assert not track.observe('session', 'camera', 16, 14., [.5, .8, .9])
    assert track.snapshot() == before
    assert track.freeze_prediction_speed(14.4)['fit']['reliable_observations'] == 17


@pytest.mark.parametrize('fault', ['identity', 'association', 'explicit'])
def test_invalidated_selected_speed_is_cleared_and_never_silently_changes_after_planning(fault):
    track = make_track()
    assert track.freeze_prediction_speed(14.4)['source'] == 'stable_visual_once'
    if fault == 'identity':
        assert not track.observe('other_session', 'camera', 17, 14.5, [.4, .22, .8])
    elif fault == 'association':
        track.observe('session', 'camera', 17, 14.5, [.8, .22, .8])
    else:
        track.invalidate('lost_object')
    snapshot = track.snapshot()
    assert snapshot['speed_selection_invalidated']
    assert snapshot['effective_speed_cm_s'] is None
    assert snapshot['speed_selection']['fit'] is None
    # New visual confirmation is insufficient to validate the old planned speed.
    for seq, timestamp in enumerate([15., 15.25, 15.5], 18):
        track.observe('session', 'camera', seq, timestamp, [.8, .22-.017*(timestamp-15.), .8])
    assert track.ready
    with pytest.raises(ValueError, match='speed_selection_invalidated'):
        _ = track.velocity_m_s
    with pytest.raises(ValueError, match='speed_selection_invalidated'):
        track.predict(16.)
    with pytest.raises(ValueError, match='speed_selection_invalidated'):
        LockedTrajectory(track, [0., 0., 0.])
    assert track.freeze_prediction_speed(15.5)['reason'] == 'speed_selection_invalidated'


@pytest.mark.parametrize('collect,manual', [(False, 1.4), (True, 0.), (True, 3.)])
def test_manual_fallback_and_disabled_mode_keep_legacy_reconfirmation(collect, manual):
    track = make_track(collect=collect, manual=manual)
    assert track.freeze_prediction_speed(14.4)['source'] == 'manual'
    track.invalidate('lost_object')
    for seq, timestamp in enumerate([15., 15.25, 15.5], 18):
        track.observe('session', 'camera', seq, timestamp, [.4, .2, .8])
    assert track.ready
    assert not track.snapshot()['speed_selection_invalidated']
    assert track.velocity_m_s == pytest.approx([0., -manual/100., 0.])
    assert LockedTrajectory(track, [0., 0., 0.]).estimate(16.)['position_source'] == 'locked_manual_trajectory'


def test_invalidation_before_freeze_clears_fit_but_can_learn_new_identity_lifetime():
    track = make_track()
    track.invalidate('object_association_changed')
    for seq, timestamp in enumerate([15., 15.25, 15.5], 18):
        track.observe('session', 'camera', seq, timestamp, [.4, .2-.017*(timestamp-15.), .8])
    selected = track.freeze_prediction_speed(15.5)
    assert selected['source'] == 'manual'
    assert selected['fit']['observation_count'] == 3


@pytest.mark.parametrize('value', [None, 1, 'true'])
def test_collection_flag_is_explicit_boolean(value):
    with pytest.raises(ValueError, match='boolean'):
        ThreeFrameTrack('s', 'c', 1., collect_speed_history=value)


@pytest.mark.parametrize('value', [None, True, '14.4', float('nan'), float('inf')])
def test_freeze_rejects_invalid_board_time(value):
    track = make_track()
    with pytest.raises(ValueError):
        track.freeze_prediction_speed(value)


@pytest.mark.parametrize('taught,moving,expected', [
    (False, False, None), (False, True, None), (True, False, .08), (True, True, .08),
])
def test_explicit_taught_overhead_height_is_retained_with_stopped_or_moving_belt(taught, moving, expected):
    config = predictive_grasp_config(taught, moving_target=moving, overhead_height_m=.08)
    assert config.overhead_alignment_height_m == expected
    default = predictive_grasp_config(taught, moving_target=moving)
    assert default.overhead_alignment_height_m == (.05 if taught else None)


@pytest.mark.parametrize('value', [None, True, '.08', float('nan'), float('inf'), .049, .151])
def test_overhead_height_rejects_malformed_or_out_of_range_value(value):
    with pytest.raises(ValueError, match='overhead'):
        predictive_grasp_config(True, moving_target=True, overhead_height_m=value)


@pytest.mark.parametrize('value', [.05, .15])
def test_overhead_height_includes_both_documented_boundaries(value):
    assert predictive_grasp_config(True, moving_target=True,
        overhead_height_m=value).overhead_alignment_height_m == value


def test_eight_cm_overhead_requires_measured_clearance_before_lateral_alignment():
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
    config = predictive_grasp_config(True, moving_target=True, overhead_height_m=.08)
    policy = DynamicGraspPolicy(config)
    target = dict(ready=True, tcp_m=np.array([.4, .1, .815]),
                  center_m=np.array([.4, .1, .8]), velocity_m_s=np.array([0., -.017, 0.]))
    measured = np.array([.45, .15, .815+.055])
    action = policy.step(0., measured, 0., target)
    assert action['overhead_alignment_phase'] == 'raising'
    assert action['position_m'][:2] == pytest.approx(measured[:2])
    assert action['position_m'][2] == pytest.approx(.815+.08)
    assert not action['close_now']
    action = policy.step(.05, [.45, .15, .815+.08], 0., target)
    assert action['overhead_alignment_phase'] == 'aligning_xy'
    assert action['position_m'][:2] == pytest.approx(target['tcp_m'][:2])
