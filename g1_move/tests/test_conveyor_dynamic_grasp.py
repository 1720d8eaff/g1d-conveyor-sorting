"""Pure numerical checks for continuous grasp/closure/lift evidence."""
import copy
import json

import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import (
    ClosureProgress, DynamicGraspConfig, DynamicGraspPolicy, MovingGraspTarget,
)


@pytest.mark.parametrize('velocity', [[.04, 0., 0.], [0., -.04, 0.], [0., 0., 0.]])
def test_close_to_lift_keeps_moving_xy_command_but_lifts_from_measured_z(velocity):
    policy = DynamicGraspPolicy(DynamicGraspConfig(hold_position_during_close=True, vertical_approach=True))
    velocity = np.asarray(velocity)
    policy.stage, policy.stage_time = 'closing', 1.
    policy.close_tcp, policy.close_velocity = np.array([.4, .1, .815]), velocity
    target = dict(ready=True, tcp_m=np.array([.4, .1, .815]),
                  center_m=np.array([.4, .1, .84]), velocity_m_s=velocity)
    # A measured 6 mm lag at hand closure must not pull the moving command back.
    measured = policy.close_tcp+velocity*.3
    measured[:2] -= velocity[:2]*.15
    measured[2] = .809
    command = policy.step(1.3, measured, 0., target, closure_ready=True)
    assert command['stage'] == 'lifting'
    np.testing.assert_array_equal(policy.capture_tcp, measured)
    next_command = policy.step(1.35, measured, 0., dict(ready=False, reason='hand_occlusion'))
    origin = command['position_m'] if np.linalg.norm(velocity) else measured
    np.testing.assert_allclose(next_command['position_m'][:2], (origin+velocity*.05)[:2])
    final = policy.step(1.75, next_command['position_m'], 0., dict(ready=False))
    # Lift origin is measured, not a claim of physical grasp success.
    assert not final['physical_grasp_verified']
    expected_origin = measured if policy.lift_reference_tcp is None else policy.lift_reference_tcp
    assert expected_origin[2] == pytest.approx(.809)


@pytest.mark.parametrize('speed', [.04, -.04, 0.])
def test_entering_close_preserves_moving_reference_and_static_measured_enclosure(speed):
    from g1_move.conveyor_predictive_grasp import predictive_grasp_config
    policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=True, speed_scale=3.))
    policy.stage, policy.height, policy.stage_time = 'descending', 0., 1.
    tcp = np.array([.4, .1, .815])
    velocity = np.array([speed, 0., 0.])
    measured = tcp-velocity*.15  # 6 mm tracking lag
    policy.last_tick, policy.last_tcp = 1., measured-velocity*.1
    target_data = dict(ready=True, tcp_m=tcp, center_m=tcp, velocity_m_s=velocity)
    action = policy.step(1.1, measured, 0., target_data)
    assert action['close_now']
    np.testing.assert_allclose(action['position_m'][:2], (tcp if speed else measured)[:2])
    assert action['position_m'][2] == pytest.approx(.815)


def moving_tracker():
    tracker = MovingGraspTarget("session", "camera", np.eye(4), [0., 0., .5], [0., 0., .5])
    for seq in range(16):
        stamp = seq * .1
        tracker.observe(dict(status="ready", target_camera_m=[.04 * stamp, 0., .5]),
                        dict(source_session="session", camera_serial="camera", seq=seq,
                             board_received_monotonic_s=stamp))
    return tracker


def test_lift_observation_is_retained_even_when_conveyor_motion_fit_rejects_it():
    tracker = moving_tracker()
    assert tracker.predict(1.5)["ready"]
    accepted = tracker.observe(dict(status="ready", target_camera_m=[.064, 0., .55]),
        dict(source_session="session", camera_serial="camera", seq=16, board_received_monotonic_s=1.6))
    assert not accepted  # A 5 cm vertical displacement is not conveyor motion.
    assert tracker.last_motion_observation["seq"] == 15
    assert tracker.last_observation["seq"] == 16
    assert tracker.last_observation["position_m"][2] == .55
    assert tracker.predict(1.6, allow_occlusion=True)["latest_observation"]["position_m"][2] == .55
    result = tracker.predict(1.96, prediction_lead_s=.1)
    assert result['ready']
    assert result['age_s'] == pytest.approx(.46)


def test_eight_independent_observations_fit_at_three_hertz():
    tracker = MovingGraspTarget('session', 'camera', np.eye(4), [0., 0., .5], [0., 0., .5])
    for seq in range(8):
        stamp = seq/3.
        tracker.observe(dict(status='ready', target_camera_m=[.02*stamp, 0., .5]),
            dict(source_session='session', camera_serial='camera', seq=seq,
                 board_received_monotonic_s=stamp))
    estimate = tracker.predict(7/3.+.1)
    assert estimate['ready']
    np.testing.assert_allclose(estimate['velocity_m_s'], [.02, 0., 0.], atol=1e-10)


def assert_prediction_diagnostics_are_json(result):
    json.dumps({key: result[key] for key in ('age_s', 'prediction_lead_s', 'estimate')},
               allow_nan=False)


def test_prediction_lead_does_not_make_a_fresh_observation_stale():
    tracker = moving_tracker()
    result = tracker.predict(1.96, prediction_lead_s=.1)
    assert result['ready']
    assert result['age_s'] == pytest.approx(.46)
    assert result['prediction_lead_s'] == .1
    np.testing.assert_allclose(result['center_m'], [.04 * 2.06, 0., .5], atol=1e-10)
    assert result['estimate']['horizon_s'] == pytest.approx(.56)
    assert result['estimate']['reliable_observations'] == 16
    assert result['estimate']['observation_span_s'] == pytest.approx(1.5)
    assert result['estimate']['model_position_radius_99_m'] <= .01
    assert_prediction_diagnostics_are_json(result)


def test_prediction_lead_still_rejects_an_actually_stale_observation():
    result = moving_tracker().predict(2.01, prediction_lead_s=.1)
    assert not result['ready']
    assert result['reason'] == 'fresh_target_required_before_final_approach'
    assert result['age_s'] == pytest.approx(.51)
    assert result['estimate']['state'] == 'available'
    assert result['estimate']['horizon_s'] == pytest.approx(.61)
    assert_prediction_diagnostics_are_json(result)


def test_prediction_lead_checks_future_uncertainty_even_with_a_fresh_observation():
    result = moving_tracker().predict(1.6, prediction_lead_s=3.4)
    assert not result['ready']
    assert result['reason'] == 'prediction_uncertainty_exceeded'
    assert result['age_s'] == pytest.approx(.1)
    assert result['prediction_lead_s'] == 3.4
    assert result['estimate']['model_position_radius_99_m'] > .01
    assert result['estimate']['reliable_observations'] == 16
    assert_prediction_diagnostics_are_json(result)


def test_prediction_diagnostics_before_observations_are_json():
    tracker = MovingGraspTarget('session', 'camera', np.eye(4), [0., 0., .5], [0., 0., .5])
    result = tracker.predict(1., prediction_lead_s=.1)
    assert not result['ready']
    assert result['reason'] == 'no_reliable_observations'
    assert result['age_s'] is None
    assert result['prediction_lead_s'] == .1
    assert_prediction_diagnostics_are_json(result)


def test_prediction_lead_cannot_hide_a_current_time_before_the_last_observation():
    result = moving_tracker().predict(1.4, prediction_lead_s=.2)
    assert not result['ready']
    assert result['reason'] == 'current_time_precedes_last_observation'
    assert result['age_s'] == pytest.approx(-.1)
    assert_prediction_diagnostics_are_json(result)


def test_invalid_current_time_has_json_diagnostics():
    result = moving_tracker().predict(float('nan'), prediction_lead_s=.1)
    assert not result['ready']
    assert result['reason'] == 'invalid_target_timestamp'
    assert result['age_s'] is None
    assert_prediction_diagnostics_are_json(result)


@pytest.mark.parametrize('lead', [-.1, float('nan'), float('inf'), -float('inf'), True, None, '0.1'])
def test_prediction_lead_requires_a_finite_nonnegative_number(lead):
    with pytest.raises(ValueError, match='prediction_lead_s'):
        moving_tracker().predict(1.6, prediction_lead_s=lead)


def test_twenty_second_occlusion_is_a_ceiling_and_uncertainty_can_stop_earlier():
    tracker = moving_tracker()
    assert tracker.config.occlusion_timeout_s == 20.
    coast = tracker.predict(2.1, allow_occlusion=True)
    assert coast["ready"] and coast["radius_m"] <= .01
    assert not tracker.predict(2.1, allow_occlusion=False)["ready"]
    uncertain = tracker.predict(5., allow_occlusion=True)
    assert not uncertain["ready"] and uncertain["reason"] == "prediction_uncertainty_exceeded"
    expired = tracker.predict(21.6, allow_occlusion=True)
    assert not expired["ready"] and expired["reason"] == "prediction_horizon_exceeded"
    assert tracker.last_observation["timestamp_s"] == 1.5


def static_tracker(*, mode='manual', speed=0., observations=1):
    tracker = MovingGraspTarget('session', 'camera', np.eye(4), [0., 0., .5], [.01, -.02, .53],
        motion_settings={'mode': mode, 'manual_speed_cm_s': speed})
    for seq in range(observations):
        tracker.observe(dict(status='ready', target_camera_m=[0., 0., .5]),
            dict(source_session='session', camera_serial='camera', seq=seq,
                 board_received_monotonic_s=seq*.1))
    return tracker


def test_manual_zero_uses_real_position_before_velocity_fit_is_available():
    tracker = static_tracker()
    history_before = copy.deepcopy(tracker.history._samples)
    fit = tracker.history.predict(.1)
    assert fit['state'] == 'unavailable'
    result = tracker.predict(.1)
    assert result['ready']
    np.testing.assert_allclose(result['center_m'], [0., 0., .5])
    np.testing.assert_allclose(result['tcp_m'], [.01, -.02, .53])
    np.testing.assert_array_equal(result['velocity_m_s'], np.zeros(3))
    assert result['position_source'] == 'static_real_observation'
    assert result['fresh_observation'] is True
    assert result['radius_m'] is None  # No invented 99% positional confidence.
    assert result['estimate']['state'] == 'unavailable'  # Dynamic fit remains honest.
    assert len(tracker.history._samples) == len(history_before)
    for actual, saved in zip(tracker.history._samples, history_before):
        assert actual[0] == saved[0]
        np.testing.assert_array_equal(actual[1], saved[1])
    assert_prediction_diagnostics_are_json(result)


def test_manual_zero_position_is_not_rejected_by_dynamic_prediction_uncertainty():
    tracker = static_tracker(observations=16)
    result = tracker.predict(1.9, prediction_lead_s=3.)
    assert result['estimate']['reason'] == 'prediction_uncertainty_exceeded'
    assert result['ready'] and result['age_s'] == pytest.approx(.4)
    np.testing.assert_allclose(result['tcp_m'], [.01, -.02, .53])
    assert_prediction_diagnostics_are_json(result)


def test_manual_zero_uses_latest_valid_geometry_even_if_velocity_gate_rejects_it():
    tracker = static_tracker(observations=16)
    assert not tracker.observe(dict(status='ready', target_camera_m=[0., 0., .55]),
        dict(source_session='session', camera_serial='camera', seq=16,
             board_received_monotonic_s=1.6))
    result = tracker.predict(1.7)
    assert result['ready'] and result['age_s'] == pytest.approx(.1)
    np.testing.assert_allclose(result['tcp_m'], [.01, -.02, .58])
    assert result['latest_observation']['seq'] == 16
    assert tracker.last_motion_observation['seq'] == 15


@pytest.mark.parametrize('age,occlusion,ready,reason', [
    (.5, False, True, None),
    (.51, False, False, 'fresh_target_required_before_final_approach'),
    (20., True, True, None),
    (21., True, False, 'prediction_horizon_exceeded'),
    (-.1, True, False, 'current_time_precedes_last_observation'),
    (float('nan'), True, False, 'invalid_target_timestamp'),
])
def test_manual_zero_keeps_real_observation_age_and_occlusion_ceiling(age, occlusion, ready, reason):
    tracker = static_tracker()
    result = tracker.predict(age, prediction_lead_s=.1, allow_occlusion=occlusion)
    assert result['ready'] is ready
    if reason:
        assert result['reason'] == reason
    if ready and age > .5:
        assert result['fresh_observation'] is False and result['predicted'] is True
        assert result['position_source'] == 'static_cached_observation'
        assert result['age_s'] == 20.
        assert result['latest_observation']['timestamp_s'] == 0.
    assert_prediction_diagnostics_are_json(result)


def test_manual_zero_still_needs_real_observation_and_same_camera_identity():
    tracker = static_tracker(observations=0)
    assert not tracker.predict(0., allow_occlusion=True)['ready']
    for change in ({'source_session': 'other'}, {'camera_serial': 'other'}):
        with pytest.raises(ValueError, match='identity'):
            tracker.observe(dict(status='ready', target_camera_m=[0., 0., .5]),
                dict(source_session='session', camera_serial='camera', seq=0,
                     board_received_monotonic_s=0.) | change)
    assert tracker.last_observation is None


@pytest.mark.parametrize('mode,speed', [('manual', 4.), ('vision', 0.), ('vision', 4.)])
def test_nonzero_manual_and_vision_modes_still_require_dynamic_fit(mode, speed):
    result = static_tracker(mode=mode, speed=speed).predict(.1)
    assert not result['ready']
    assert result['reason'] == result['estimate']['reason']


OPEN = [1500.] * 6
CLOSE = [1300.] * 6


def hand(stamp, values=OPEN, *, ack=True):
    return dict(ready=True, angle=dict(values=list(values), finger_ids=list(range(1, 7)),
                                     received_board_monotonic_s=stamp),
                force=dict(values=[10] * 6, native_unit="raw_register_physical_unit_unverified"),
                command_acks={2: dict(command="close", status="controller_ack", board_monotonic_s=.01)} if ack else {})


def test_partial_measured_closure_can_settle_below_eighty_percent_without_claiming_grasp():
    monitor = ClosureProgress(hand(0.), 2, OPEN, CLOSE)
    half = [1500., 1500., 1400., 1400., 1500., 1500.]
    assert not monitor.update(hand(.05, half, ack=False))["ready"]
    for stamp in (.10, .15, .20, .25, .30, .35):
        result = monitor.update(hand(stamp, half))
    assert result["ready"] and result["settled_angle_window"]
    assert result["progress"] == [.5, .5]
    assert not result["contact_verified"]
    duplicate = monitor.update(hand(.35, half))
    assert not duplicate["ready"] and duplicate["reason"] == "waiting_new_angle_feedback"


def test_continuous_slow_closure_and_ack_without_movement_are_not_settled():
    monitor = ClosureProgress(hand(0.), 2, OPEN, CLOSE)
    assert not monitor.update(hand(.05))["ready"]
    for index in range(1, 10):
        values = list(OPEN)
        values[2] = values[3] = 1470. - 2. * index
        result = monitor.update(hand(.05 + index * .05, values))
        assert not result["ready"]
        assert not result["settled_angle_window"]


def target(now):
    point = np.array([.04 * now, 0., 0.])
    return dict(ready=True, tcp_m=point, center_m=point, velocity_m_s=np.array([.04, 0., 0.]))


def test_approach_and_closure_keep_following_and_request_close_only_once():
    policy = DynamicGraspPolicy(DynamicGraspConfig(pregrasp_height_m=0.))
    close_times = []
    for index in range(20):
        now = index * .05
        action = policy.step(now, target(now)["tcp_m"], 0., target(now))
        if action["close_now"]:
            close_times.append(now)
        assert action["velocity_m_s"] == pytest.approx([.04, 0., 0.])
        assert action["position_m"] == pytest.approx(target(now)["tcp_m"])
    assert len(close_times) == 1 and policy.stage == "closing"
    action = policy.step(1., target(1.)["tcp_m"], 0., target(1.), closure_ready=True)
    assert action["stage"] == "lifting" and not action["physical_grasp_verified"]
    action = policy.step(1.05, target(1.05)["tcp_m"], 0., dict(ready=False))
    assert action["position_m"][0] == pytest.approx(.042)
    assert action["velocity_m_s"][0] == pytest.approx(.04)
    assert action["position_m"][2] > 0.


def test_closure_timeout_still_fires_when_target_prediction_disappears():
    policy = DynamicGraspPolicy()
    policy.stage, policy.stage_time = "closing", 0.
    with pytest.raises(RuntimeError, match="闭手反馈"):
        policy.step(3.1, [0., 0., 0.], 0., dict(ready=False))


def lift_policy():
    policy = DynamicGraspPolicy()
    policy.stage, policy.stage_time = "lifting", 0.
    policy.capture_tcp = np.array([.3, .1, .2])
    policy.capture_center = np.array([.3, .1, .15])
    policy.capture_velocity = np.zeros(3)
    return policy


@pytest.mark.parametrize("evidence", ["fresh_following", "none", "repeated_frame", "not_following"])
def test_lift_motion_completion_requires_distinct_fresh_visual_following_for_success(evidence):
    policy = lift_policy()
    position = policy.capture_tcp + [0., 0., .05]
    center = policy.capture_center + [0., 0., .05]
    for index in range(13):
        now = 3. + index * .05
        kwargs = {}
        if evidence != "none":
            kwargs["observed_center"] = center + ([.04, 0., 0.] if evidence == "not_following" else [0., 0., 0.])
            kwargs["observed_age_s"] = now - 3. if evidence == "repeated_frame" else 0.
        result = policy.step(now, position, 0., dict(ready=False), **kwargs)
    assert result["motion_completed"]
    assert result["physical_grasp_verified"] is (evidence == "fresh_following")
