"""Pure preflight guards: simulated success must never become robot authority."""
import copy
import importlib
import math

import pytest

from g1_move.joints import UPPER_JOINTS


def api():
    return importlib.import_module('g1_move.conveyor_protection')


def ready(stage='preparing'):
    return dict(
        lowstate=dict(source='hardware', fresh=True, age_s=.01,
                      mode_machine=5, mode_pr=0,
                      positions=dict.fromkeys(UPPER_JOINTS, 0.),
                      velocities=dict.fromkeys(UPPER_JOINTS, 0.)),
        calibration=dict(trusted=True, source='hardware_verified'),
        geometry=dict(onsite_verified=True, frame='AGV_link', scene_id='onsite-1'),
        path=dict(source='hardware_model', scene_id='onsite-1',
                  start_state_verified=True, start_transition_checked=True,
                  all_points_checked=True, collision_free=True,
                  checked_points=20, total_points=20, minimum_clearance_m=.0021),
        motion=dict(authorized=True, authorization_source='operator_real',
                    authorized_stage=stage, authorization_id='real-attempt-1',
                    controller_limits_verified=True, arm_speed_rad_s=.15,
                    waist_speed_rad_s=.075, fault_latched=False,
                    automatic_retry=False, retry_count=0),
        vision=dict(source='hardware_camera', total_age_known=True,
                    capture_age_s=.10, observation_id='capture-1',
                    candidate_observation_id='capture-1', confirmed=True),
        hand=dict(source='hardware', identity_verified=True, mapping_verified=True,
                  force_calibration_verified=True, groups={
                      'angle_act': dict(age_s=.1, values=[500]*6),
                      'force_act': dict(age_s=.1, values=[10]*5),
                      'status': dict(age_s=.1, values=[1]*6),
                      'error': dict(age_s=.1, values=[0]*6)}),
        contact=dict(source='hardware_sensor_fusion', verified=True, age_s=.1,
                     opposed_finger_contact=True, relative_speed_m_s=.01,
                     slip_m=.001, stable_duration_s=.3))


def test_preparing_needs_no_target_and_never_enables_motion_or_mutates_input():
    evidence = ready()
    del evidence['vision']
    evidence.update(execution_allowed=True, motion_bridge_available=True)
    before = copy.deepcopy(evidence)
    result = api().evaluate_hardware_protection('preparing', evidence)
    assert result['guard_checks_passed'] is True
    assert result['execution_allowed'] is False
    assert result['integration_status'] == 'preflight_only_motion_bridge_missing'
    assert evidence == before
    assert all(check['passed'] for check in result['checks'].values())


@pytest.mark.parametrize('stage', ['tracking', 'closing', 'closed', 'lifting'])
def test_complete_actual_evidence_can_pass_guards_but_has_no_motion_bridge(stage):
    result = api().evaluate_hardware_protection(stage, ready(stage))
    assert result['guard_checks_passed'] is True
    assert result['execution_allowed'] is False
    assert result['blockers']  # Missing bridge remains explicit even if guards pass.


@pytest.mark.parametrize('group,key,value', [
    ('lowstate', 'age_s', .101), ('lowstate', 'fresh', 1),
    ('calibration', 'trusted', False), ('calibration', 'trusted', 'true'),
    ('geometry', 'onsite_verified', False), ('geometry', 'frame', 'world'),
    ('path', 'minimum_clearance_m', .002), ('path', 'minimum_clearance_m', math.nan),
    ('path', 'checked_points', 19), ('path', 'start_transition_checked', False),
    ('path', 'collision_free', False), ('path', 'scene_id', 'old-scene'),
    ('motion', 'arm_speed_rad_s', .75), ('motion', 'waist_speed_rad_s', .75),
    ('motion', 'fault_latched', True), ('motion', 'automatic_retry', True),
    ('motion', 'retry_count', 1), ('motion', 'authorization_source', 'simulation'),
])
def test_common_guards_fail_closed(group, key, value):
    evidence = ready()
    evidence[group][key] = value
    result = api().evaluate_hardware_protection('preparing', evidence)
    assert result['guard_checks_passed'] is False
    assert result['execution_allowed'] is False


@pytest.mark.parametrize('bad_value', [math.nan, math.inf, True, '0.0'])
def test_lowstate_requires_finite_numeric_measurements(bad_value):
    evidence = ready()
    evidence['lowstate']['positions'][UPPER_JOINTS[0]] = bad_value
    assert not api().evaluate_hardware_protection('preparing', evidence)['guard_checks_passed']


def test_lowstate_requires_all_measured_joints():
    evidence = ready()
    del evidence['lowstate']['velocities'][UPPER_JOINTS[-1]]
    assert not api().evaluate_hardware_protection('preparing', evidence)['guard_checks_passed']


@pytest.mark.parametrize('key,value', [('total_age_known', False),
    ('capture_age_s', .301), ('capture_age_s', -1), ('capture_age_s', math.nan),
    ('candidate_observation_id', 'previous-capture'), ('source', 'simulation')])
def test_tracking_needs_actual_capture_freshness_and_same_observation(key, value):
    evidence = ready('tracking')
    evidence['vision'][key] = value
    assert not api().evaluate_hardware_protection('tracking', evidence)['guard_checks_passed']


def occluded(age):
    evidence = ready('tracking')
    evidence['vision']['confirmed'] = False
    evidence['vision']['occlusion'] = dict(
        expected_self_occlusion=True, target_in_frame=True,
        frame_observation_id='capture-1', anchor_observation_id='capture-1',
        anchor_age_s=age, position_residual_m=.006, velocity_uncertainty_m_s=.02,
        velocity_sample_count=3, target_speed_m_s=.15,
        approach_error_m=.01, orientation_error_deg=5.,
        hypothesis_error_m=.005, contact_started=False)
    return evidence


def test_occlusion_uses_original_capture_and_error_budget_before_twenty_seconds():
    assert api().evaluate_hardware_protection('tracking', occluded(.5))['guard_checks_passed']
    rejected = api().evaluate_hardware_protection('tracking', occluded(.6))
    assert not rejected['guard_checks_passed']
    assert rejected['checks']['visual_tracking']['prediction_error_m'] > .025
    assert api().prediction_error_budget(.5, 0., 0.) == pytest.approx(.02225)
    assert not api().evaluate_hardware_protection('tracking', occluded(20.1))['guard_checks_passed']


@pytest.mark.parametrize('field,value', [('expected_self_occlusion', False),
    ('target_in_frame', False), ('contact_started', True),
    ('anchor_observation_id', 'old'), ('velocity_sample_count', 2),
    ('approach_error_m', .041), ('orientation_error_deg', 21.),
    ('hypothesis_error_m', .016)])
def test_prediction_never_substitutes_for_occlusion_evidence(field, value):
    evidence = occluded(.1)
    evidence['vision']['occlusion'][field] = value
    assert not api().evaluate_hardware_protection('tracking', evidence)['guard_checks_passed']


@pytest.mark.parametrize('args', [(-1, 0, 0), (0, -.1, 0), (0, 0, -.1),
    (math.inf, 0, 0), (0, math.nan, 0), (0, 0, True), (0, '0', 0)])
def test_invalid_error_budget_inputs_fail(args):
    with pytest.raises(ValueError):
        api().prediction_error_budget(*args)


def test_simulated_hold_or_close_ack_cannot_authorize_lift():
    evidence = ready('lifting')
    evidence['contact'] = dict(source='mujoco', verified=True, captured=True,
                               close_ack=True, contact_hold_ready=True)
    assert not api().evaluate_hardware_protection('lifting', evidence)['guard_checks_passed']
    evidence = ready('lifting')
    evidence['hand']['source'] = 'simulation'
    assert not api().evaluate_hardware_protection('lifting', evidence)['guard_checks_passed']


@pytest.mark.parametrize('group', ['angle_act', 'force_act', 'status', 'error'])
def test_every_hand_feedback_group_must_be_fresh(group):
    evidence = ready('closed')
    evidence['hand']['groups'][group]['age_s'] = .501
    assert not api().evaluate_hardware_protection('closed', evidence)['guard_checks_passed']


def test_hand_error_and_unstable_actual_contact_block_lifting():
    evidence = ready('lifting')
    evidence['hand']['groups']['error']['values'][2] = 1
    assert not api().evaluate_hardware_protection('lifting', evidence)['guard_checks_passed']
    evidence = ready('lifting')
    evidence['contact']['relative_speed_m_s'] = .021
    assert not api().evaluate_hardware_protection('lifting', evidence)['guard_checks_passed']


@pytest.mark.parametrize('stage,evidence', [('unknown', {}), (None, {}),
    ([], {}), ('preparing', None), ('preparing', {'lowstate': []})])
def test_unknown_stage_and_malformed_evidence_fail_closed(stage, evidence):
    result = api().evaluate_hardware_protection(stage, evidence)
    assert not result['guard_checks_passed']
    assert result['execution_allowed'] is False


def test_policy_is_fresh_copy_and_real_limits_do_not_inherit_simulation_scales():
    summary = api().protection_summary()
    assert summary['mesh_clearance_m'] == .002
    assert summary['camera_max_age_s'] == .3
    assert summary['occlusion_max_horizon_s'] == 20.
    assert summary['occlusion_max_error_m'] == .025
    assert summary['hardware_arm_speed_limit_rad_s'] == .15
    assert summary['hardware_waist_speed_limit_rad_s'] == .075
    summary['hardware_arm_speed_limit_rad_s'] = 5.
    assert api().protection_summary()['hardware_arm_speed_limit_rad_s'] == .15


@pytest.mark.parametrize('stage,scope', [('preparing', 'first_step'),
    ('tracking', 'second_step'), ('closing', 'second_step'),
    ('closed', 'second_step'), ('lifting', 'second_step')])
def test_two_step_authorization_covers_continuous_second_step_without_new_approvals(stage, scope):
    evidence = ready(stage)
    evidence['motion']['authorized_stage'] = scope
    assert api().evaluate_hardware_protection(stage, evidence)['guard_checks_passed']


@pytest.mark.parametrize('stage,scope', [('preparing', 'second_step'),
    ('tracking', 'first_step'), ('lifting', 'first_step')])
def test_first_and_second_step_authorization_cannot_be_reused_across_steps(stage, scope):
    evidence = ready(stage)
    evidence['motion']['authorized_stage'] = scope
    assert not api().evaluate_hardware_protection(stage, evidence)['guard_checks_passed']


def test_green_belt_and_fresh_preview_are_not_confirmed_grasp_target_evidence():
    evidence = ready('tracking')
    evidence['vision'] = dict(status='detected', available=True, frame_age_s=.01,
                              source='hardware_camera', total_age_known=False)
    evidence['green_belt'] = dict(status='detected')
    evidence['camera'] = dict(available=True, frame_age_s=.01)
    assert not api().evaluate_hardware_protection('tracking', evidence)['guard_checks_passed']


def test_freshness_does_not_replace_actual_hand_error_and_contact_checks():
    evidence = ready('lifting')
    evidence['contact']['opposed_finger_contact'] = 1
    assert not api().evaluate_hardware_protection('lifting', evidence)['guard_checks_passed']
    evidence = ready('lifting')
    evidence['hand']['groups']['force_act']['values'] = [math.nan]*5
    assert not api().evaluate_hardware_protection('lifting', evidence)['guard_checks_passed']
