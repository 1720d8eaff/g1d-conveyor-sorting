"""A newly checked plan may select a fresh speed; an existing plan may not."""
import numpy as np
import pytest

from g1_move.conveyor_predictive_grasp import LockedTrajectory, ThreeFrameTrack


OLD_SPEED_CM_S = 1.3164664012523408


def track_with_history(*, manual=1.4, collect=True, direction='robot_right', count=17):
    track = ThreeFrameTrack('session', 'camera', manual, horizontal_only=True,
        manual_direction=direction, collect_speed_history=collect)
    for seq in range(count):
        timestamp = 10.+.25*seq
        assert track.observe('session', 'camera', seq, timestamp,
            [.4, .3-OLD_SPEED_CM_S/100.*(timestamp-10.), .8])
    return track


def test_new_plan_uses_independent_long_gap_after_short_local_history():
    track = track_with_history()
    first = track.freeze_prediction_speed(14.1)
    locked = LockedTrajectory(track, [.01, .02, 0.])
    before = locked.estimate(30.)
    # Complete planning leaves a >2 s gap, then only two frames. The short
    # local fit is unavailable, but their fixed-frame displacement from the
    # prior frozen selection provides independent, fresh speed evidence.
    assert track.observe('session', 'camera', 17, 19.2, [.4, .17, .8])
    assert track.observe('session', 'camera', 18, 20.1, [.4, .1574, .8])
    assert track.freeze_prediction_speed(20.2) == first
    assert track.velocity_m_s == pytest.approx([0., -OLD_SPEED_CM_S/100., 0.])

    refreshed = track.refresh_prediction_speed_for_replan(20.2)
    expected_gap_speed = 100.*(first['source_center_agv_m'][1]-.1574)/(20.1-first['source_timestamp_s'])
    assert refreshed['source'] == 'visual_gap_recheck'
    assert refreshed['reason'] == 'consistent_long_gap_displacement'
    assert refreshed['gap_recheck']['gap_endpoint_speed_cm_s'] == pytest.approx(expected_gap_speed)
    assert refreshed['gap_recheck']['visual_fit']['observation_count'] == 8
    assert refreshed['effective_speed_cm_s'] == pytest.approx(
        refreshed['gap_recheck']['visual_fit']['speed_cm_s'])
    assert refreshed['fit']['observation_count'] == 2
    assert refreshed['selection_generation'] == 2
    assert refreshed['selection_trigger'] == 'full_replan'
    assert refreshed['previous_selection']['selection_generation'] == 1
    assert refreshed['previous_selection']['source'] == 'stable_visual_once'
    assert refreshed['previous_selection']['effective_speed_cm_s'] == pytest.approx(OLD_SPEED_CM_S)
    assert track.freeze_prediction_speed(20.3) == refreshed
    assert track.predict(30.) == pytest.approx([
        .4, .1574-refreshed['effective_speed_cm_s']/100.*9.9, .8])
    assert locked.estimate(30.)['center_m'] == pytest.approx(before['center_m'])
    assert locked.estimate(30.)['velocity_m_s'] == pytest.approx(before['velocity_m_s'])
    assert locked.estimate(30.)['position_source'] == 'locked_stable_visual_trajectory'


def test_new_plan_falls_back_after_short_local_history_when_gap_is_cross_axis():
    track = track_with_history()
    first = track.freeze_prediction_speed(14.1)
    assert track.observe('session', 'camera', 17, 19.2, [.42, .17, .8])
    assert track.observe('session', 'camera', 18, 20.1, [.42, .1574, .8])
    refreshed = track.refresh_prediction_speed_for_replan(20.2)
    assert refreshed['source'] == 'manual'
    assert refreshed['effective_speed_cm_s'] == pytest.approx(1.4)
    assert refreshed['previous_selection']['source'] == first['source']


def test_observation_history_continues_but_only_full_replan_can_change_velocity():
    track = track_with_history()
    first = track.freeze_prediction_speed(14.1)
    old_y = .3-OLD_SPEED_CM_S/100.*4.
    for seq in range(17, 34):
        timestamp = 14.25+.25*(seq-17)
        assert track.observe('session', 'camera', seq, timestamp,
            [.4, old_y-.014*(timestamp-14.), .8])
        assert track.velocity_m_s == pytest.approx([0., -OLD_SPEED_CM_S/100., 0.])
    assert track.freeze_prediction_speed(18.35) == first
    refreshed = track.refresh_prediction_speed_for_replan(18.35)
    assert refreshed['source'] == 'stable_visual_once'
    assert refreshed['effective_speed_cm_s'] == pytest.approx(1.4)
    assert refreshed['fit']['reliable_observations'] == 17
    assert track.velocity_m_s == pytest.approx([0., -.014, 0.])
    refreshed['previous_selection']['source'] = 'modified_by_caller'
    assert track.snapshot()['speed_selection']['previous_selection']['source'] == 'stable_visual_once'
    third = track.refresh_prediction_speed_for_replan(18.4)
    assert third['selection_generation'] == 3
    assert third['previous_selection']['selection_generation'] == 2
    assert 'previous_selection' not in third['previous_selection']


def test_initial_manual_fallback_stays_frozen_until_an_explicit_new_plan():
    track = track_with_history(count=3)
    first = track.freeze_prediction_speed(10.6)
    for seq in range(3, 17):
        timestamp = 10.+.25*seq
        assert track.observe('session', 'camera', seq, timestamp,
            [.4, .3-OLD_SPEED_CM_S/100.*(timestamp-10.), .8])
    assert track.freeze_prediction_speed(14.1) == first
    assert track.velocity_m_s == pytest.approx([0., -.014, 0.])
    assert track.refresh_prediction_speed_for_replan(14.1)['source'] == 'stable_visual_once'
    assert track.velocity_m_s == pytest.approx([0., -OLD_SPEED_CM_S/100., 0.])


@pytest.mark.parametrize('fault', ['identity', 'association', 'explicit'])
def test_refresh_cannot_revive_an_invalidated_visual_selection(fault):
    track = track_with_history()
    track.freeze_prediction_speed(14.1)
    if fault == 'identity':
        assert not track.observe('other', 'camera', 17, 14.25, [.4, .24, .8])
    elif fault == 'association':
        assert track.observe('session', 'camera', 17, 14.25, [.8, .24, .8])
    else:
        track.invalidate('lost_object')
    for seq in range(18, 35):
        timestamp = 15.+.25*(seq-18)
        assert track.observe('session', 'camera', seq, timestamp,
            [.8, .24-.014*(timestamp-15.), .8])
    assert track.ready
    before = track.snapshot()
    with pytest.raises(ValueError, match='speed_selection_invalidated'):
        track.refresh_prediction_speed_for_replan(19.1)
    assert track.snapshot() == before
    with pytest.raises(ValueError, match='speed_selection_invalidated'):
        _ = track.velocity_m_s


@pytest.mark.parametrize('now', [None, True, '14.1', float('nan'), float('inf')])
def test_invalid_refresh_time_does_not_discard_the_current_selection(now):
    track = track_with_history()
    track.freeze_prediction_speed(14.1)
    before = track.snapshot()
    with pytest.raises(ValueError):
        track.refresh_prediction_speed_for_replan(now)
    assert track.snapshot() == before


@pytest.mark.parametrize('options,reason,speed', [
    ({'collect': False}, 'correction_disabled', 1.4),
    ({'manual': 0.}, 'manual_stop', 0.),
    ({'direction': None}, 'manual_direction_required', 1.4),
])
def test_refresh_preserves_manual_disabled_and_stop_behavior(options, reason, speed):
    track = track_with_history(**options)
    track.freeze_prediction_speed(14.1)
    refreshed = track.refresh_prediction_speed_for_replan(14.2)
    assert refreshed['source'] == 'manual'
    assert refreshed['reason'] == reason
    assert refreshed['effective_speed_cm_s'] == speed
    assert np.linalg.norm(track.velocity_m_s) == pytest.approx(speed/100.)
    if not track.collect_speed_history:
        assert track.launch_speed_drift(14.2, 17.)['reason'] == 'correction_disabled'


def test_refresh_rejects_latest_innovation_instead_of_reusing_the_previous_fit():
    track = track_with_history()
    track.freeze_prediction_speed(14.1)
    assert track.observe('session', 'camera', 17, 14.25,
        [.42, .3-OLD_SPEED_CM_S/100.*4.25, .8])
    refreshed = track.refresh_prediction_speed_for_replan(14.3)
    assert refreshed['source'] == 'manual'
    assert refreshed['reason'] == 'latest_speed_observation_rejected'
    assert refreshed['effective_speed_cm_s'] == 1.4


def test_planning_gap_drift_forces_fresh_plan_and_preserves_old_locked_trajectory():
    track = track_with_history(manual=1.5)
    first = track.freeze_prediction_speed(14.1)
    locked = LockedTrajectory(track, [.01, .02, 0.])
    old_estimate = locked.estimate(24.)
    source_y = track.samples[-1][2][1]
    assert track.observe('session', 'camera', 17, 18.5,
        [.4, source_y-.0145*(18.5-14.), .8])
    drift = track.launch_speed_drift(18.55, 9.14)
    assert drift['replan_needed']
    assert drift['gap_endpoint_speed_cm_s'] == pytest.approx(1.45)
    assert drift['visual_fit']['observation_count'] == 8
    assert drift['observed_speed_cm_s'] == pytest.approx(drift['visual_fit']['speed_cm_s'])
    assert drift['gap_residual_m'] >= .004
    assert drift['projected_close_drift_m'] > .008
    assert track.snapshot()['effective_speed_cm_s'] == first['effective_speed_cm_s']
    refreshed = track.refresh_prediction_speed_for_replan(18.55, gap_evidence=drift)
    assert refreshed['source'] == 'visual_gap_recheck'
    assert refreshed['effective_speed_cm_s'] == pytest.approx(drift['observed_speed_cm_s'])
    assert refreshed['selection_trigger'] == 'full_replan'
    assert LockedTrajectory(track, [.01, .02, 0.]).estimate(24.)['position_source'] == 'locked_gap_visual_trajectory'
    assert locked.estimate(24.)['tcp_m'] == pytest.approx(old_estimate['tcp_m'])
    assert locked.estimate(24.)['velocity_m_s'] == pytest.approx(old_estimate['velocity_m_s'])
    track.invalidate('object_lost')
    assert track.snapshot()['speed_selection_invalidated']


def gap_rechecked_track():
    """Reproduce a manual first plan followed by a reliable long-gap replan."""
    track = track_with_history(manual=1.5, count=3)
    assert track.freeze_prediction_speed(10.6)['source'] == 'manual'
    first_y = track.samples[-1][2][1]-.01305*(15.-10.5)
    assert track.observe('session', 'camera', 3, 15., [.4, first_y, .8])
    drift = track.launch_speed_drift(15.05, 9.14)
    assert drift['replan_needed']
    selected = track.refresh_prediction_speed_for_replan(15.05, gap_evidence=drift)
    assert selected['source'] == 'visual_gap_recheck'
    assert selected['effective_speed_cm_s'] == pytest.approx(1.305)
    return track, first_y


def test_consecutive_long_gap_replans_keep_current_visual_speed_instead_of_manual_oscillation():
    track, first_y = gap_rechecked_track()
    locked = LockedTrajectory(track, [.01, .02, 0.])
    old_estimate = locked.estimate(24.)
    # A second full planning interval has only a few locally usable samples,
    # yet its fixed-frame long-gap displacement independently confirms 1.346 cm/s.
    assert track.observe('session', 'camera', 4, 20.5,
                         [.4025, first_y-.01346*5.5, .8])
    evidence = track.launch_speed_drift(20.55, 9.14)
    assert evidence['reason'] == 'within_speed_drift_budget'
    assert evidence['observed_speed_cm_s'] == pytest.approx(1.346)
    assert track.freeze_prediction_speed(20.55)['effective_speed_cm_s'] == pytest.approx(1.305)

    refreshed = track.refresh_prediction_speed_for_replan(20.55)
    assert refreshed['source'] == 'visual_gap_recheck'
    assert refreshed['effective_speed_cm_s'] == pytest.approx(1.346)
    assert refreshed['selection_generation'] == 3
    assert refreshed['previous_selection']['effective_speed_cm_s'] == pytest.approx(1.305)
    assert track.velocity_m_s == pytest.approx([0., -.01346, 0.])
    assert locked.estimate(24.)['center_m'] == pytest.approx(old_estimate['center_m'])
    assert locked.estimate(24.)['velocity_m_s'] == pytest.approx(old_estimate['velocity_m_s'])


@pytest.mark.parametrize('latest_x,speed_cm_s,now_s', [
    (.42, 1.346, 20.55),  # excessive cross-axis displacement
    (.4, 2.0, 20.55),     # outside the operator's speed band
    (.4, 1.346, 21.5),   # stale latest position
    (.4, 1.346, 16.55),  # too short for reliable gap evidence
])
def test_consecutive_gap_recheck_requires_new_fresh_consistent_motion(latest_x, speed_cm_s, now_s):
    track, first_y = gap_rechecked_track()
    latest_time = 16.5 if now_s == 16.55 else 20.5
    elapsed = latest_time-15.
    assert track.observe('session', 'camera', 4, latest_time,
                         [latest_x, first_y-speed_cm_s/100.*elapsed, .8])
    refreshed = track.refresh_prediction_speed_for_replan(now_s)
    assert refreshed['source'] == 'manual'
    assert refreshed['effective_speed_cm_s'] == pytest.approx(1.5)


def test_planning_gap_drift_requires_fresh_consistent_same_axis_measurement():
    track = track_with_history(manual=1.5)
    track.freeze_prediction_speed(14.1)
    assert not track.launch_speed_drift(18.5, 9.)['replan_needed']
    source_y = track.samples[-1][2][1]
    assert track.observe('session', 'camera', 17, 18.5,
        [.42, source_y-.0145*(18.5-14.), .8])
    assert track.launch_speed_drift(18.55, 9.)['reason'] == 'gap_motion_inconsistent'
    assert not track.launch_speed_drift(19.5, 9.)['replan_needed']


def test_gap_speed_cannot_cross_a_lost_target_association():
    track = track_with_history(manual=1.5, count=3)
    track.freeze_prediction_speed(10.6)
    source_y = track.samples[-1][2][1]
    assert track.observe('session', 'camera', 3, 14.5,
        [.4, source_y-.012*(14.5-10.5), .8])
    drift = track.launch_speed_drift(14.55, 9.)
    assert drift['replan_needed']
    track.invalidate('target_lost')
    for seq, stamp in enumerate((15., 15.25, 15.5), 4):
        assert track.observe('session', 'camera', seq, stamp,
            [.4, .18-.015*(stamp-15.), .8])
    assert not track.launch_speed_drift(15.55, 9.)['replan_needed']
    refreshed = track.refresh_prediction_speed_for_replan(15.55, gap_evidence=drift)
    assert refreshed['source'] == 'manual'
    assert refreshed['effective_speed_cm_s'] == 1.5


@pytest.mark.parametrize('actual_cm_s', [1.03, 2.0])
def test_corroborated_speed_outside_manual_band_requires_fully_new_plan(actual_cm_s):
    """Both forward and backward prediction errors must use measured speed."""
    track = ThreeFrameTrack('session', 'camera', 1.5, horizontal_only=True,
        manual_direction='robot_right', collect_speed_history=True)
    for seq in range(3):
        stamp = 10.+.25*seq
        assert track.observe('session', 'camera', seq, stamp,
            [.4, .3-actual_cm_s/100.*(stamp-10.), .8])
    assert track.freeze_prediction_speed(10.6)['source'] == 'manual'
    old_lock = LockedTrajectory(track, [.01, .02, 0.])
    old_velocity = old_lock.velocity_m_s.copy()
    for seq, stamp in enumerate((11.5, 12.5, 13.5, 14.5, 16.5, 17.5, 18.5), 3):
        assert track.observe('session', 'camera', seq, stamp,
            [.4, .3-actual_cm_s/100.*(stamp-10.), .8])
    evidence = track.launch_speed_drift(18.55, 17.)
    assert evidence['reason'] == 'material_speed_drift'
    assert evidence['replan_needed'] and evidence['launch_allowed']
    assert evidence['visual_fit']['observation_count'] >= 6
    assert evidence['observed_speed_cm_s'] == pytest.approx(actual_cm_s)
    assert abs(evidence['projected_close_drift_m']) > .03
    assert track.velocity_m_s == pytest.approx(old_velocity)
    refreshed = track.refresh_prediction_speed_for_replan(18.55, gap_evidence=evidence)
    assert refreshed['source'] == 'visual_gap_recheck'
    assert refreshed['effective_speed_cm_s'] == pytest.approx(actual_cm_s)
    assert refreshed['selection_trigger'] == 'full_replan'
    assert track.velocity_m_s == pytest.approx([0., -actual_cm_s/100., 0.])
    assert old_lock.velocity_m_s == pytest.approx(old_velocity)


def test_single_out_of_band_endpoint_cannot_silently_launch_manual_plan():
    track = track_with_history(manual=1.5, count=3)
    assert track.freeze_prediction_speed(10.6)['source'] == 'manual'
    source_y = track.samples[-1][2][1]
    assert track.observe('session', 'camera', 3, 18.5,
        [.4, source_y-.0103*(18.5-10.5), .8])
    evidence = track.launch_speed_drift(18.55, 17.)
    assert evidence['reason'] == 'visual_manual_speed_conflict_unverified'
    assert evidence['launch_allowed'] is False
    assert evidence['replan_needed'] is False
    assert track.velocity_m_s == pytest.approx([0., -.015, 0.])


def test_sparse_slowing_track_from_field_pattern_corrects_manual_speed():
    # Shape of the 16:53 run: short history at planning, then three sparse
    # observations across eight seconds. All coordinates are fixed AGV_link.
    track = ThreeFrameTrack('session', 'camera', 1.5, horizontal_only=True,
        manual_direction='robot_right', collect_speed_history=True)
    rows = (
        (0., .3656866, .4413972), (.3663, .3673199, .4384514),
        (1.3668, .3664351, .4256145), (1.6668, .3663062, .4213291),
        (3.0678, .3652566, .4057638), (9.6727, .3647005, .3397290),
        (10.0068, .3631722, .3364374), (11.1069, .3634451, .3275829),
    )
    for seq, (elapsed, x, y) in enumerate(rows[:5]):
        assert track.observe('session', 'camera', seq, 10.+elapsed, [x, y, .8])
    assert track.freeze_prediction_speed(13.6)['source'] == 'manual'
    for seq, (elapsed, x, y) in enumerate(rows[5:], 5):
        assert track.observe('session', 'camera', seq, 10.+elapsed, [x, y, .8])
    evidence = track.launch_speed_drift(21.16, 17.)
    assert evidence['reason'] == 'material_speed_drift'
    assert evidence['launch_allowed'] and evidence['replan_needed']
    assert evidence['gap_endpoint_speed_cm_s'] == pytest.approx(.973, abs=.002)
    assert evidence['observed_speed_cm_s'] == pytest.approx(1.03, abs=.01)
    assert evidence['projected_close_drift_m'] < -.07
    refreshed = track.refresh_prediction_speed_for_replan(21.16, gap_evidence=evidence)
    assert refreshed['source'] == 'visual_gap_recheck'
    assert refreshed['effective_speed_cm_s'] == pytest.approx(1.03, abs=.01)
