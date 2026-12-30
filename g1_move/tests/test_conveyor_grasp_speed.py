"""The requested second-step speedup must leave other actions and belt speed alone."""
from copy import deepcopy
from dataclasses import asdict
import json

import numpy as np
import pytest

from g1_move import conveyor_tracking_profile as speeds
from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
from g1_move.conveyor_predictive_grasp import predictive_grasp_config


@pytest.mark.parametrize('scale', [1., 2., 3., 3.5, 4.])
def test_speedup_is_opt_in_at_predictive_executor_not_global_tracking(scale):
    raw = dict(conveyor_grasp_speed_scale=scale, conveyor_tracking_speed_profile='simulation_aligned',
               conveyor_preaction_speed_scale=2., conveyor_target_motion={'manual_speed_cm_s': 4.})
    original = deepcopy(raw)
    # Height teaching and the old continuous runner consume the raw config.
    assert speeds.resolve_tracking_limits(raw)['arm_speed_rad_s'] == .75
    effective = speeds.predictive_execution_config(raw)
    limits = speeds.resolve_tracking_limits(effective)
    assert limits['arm_speed_rad_s'] == limits['waist_speed_rad_s'] == .75*scale
    assert limits['stream_arm_speed_rad_s'] == limits['stream_waist_speed_rad_s'] == .75*scale
    assert speeds.tracking_motion_scale(limits['speed_profile']) == scale
    assert raw == original
    assert effective['conveyor_preaction_speed_scale'] == 2.
    assert effective['conveyor_target_motion'] == {'manual_speed_cm_s': 4.}


@pytest.mark.parametrize('scale', [2., 3., 3.5, 4.])
def test_existing_explicit_grasp_speeds_are_scaled_once_and_defaults_unchanged(scale):
    raw = dict(conveyor_grasp_speed_scale=scale, arm_speed_rad_s=.4, waist_speed_rad_s=.3)
    effective = speeds.predictive_execution_config(raw)
    assert speeds.resolve_tracking_limits(effective)['arm_speed_rad_s'] == .4*scale
    assert speeds.resolve_tracking_limits(effective)['waist_speed_rad_s'] == .3*scale
    assert speeds.predictive_execution_config(effective) == effective
    assert speeds.resolve_tracking_limits(speeds.predictive_execution_config({}))['arm_speed_rad_s'] == .75


@pytest.mark.parametrize('scale', [2., 3., 3.5, 4.])
def test_workbench_contract_reads_new_grasp_speed_without_changing_preaction(tmp_path, scale):
    from g1_move.conveyor_hardware_adapter import RealHardwareAdapter
    adapter = RealHardwareAdapter.__new__(RealHardwareAdapter)
    adapter.root = tmp_path
    adapter.execution_mode = 'predictive_topdown'
    adapter.grasp_control_mode = 'coordinated'
    adapter._hardware_config = {'conveyor_preaction_speed_scale': 2.}
    (tmp_path/'config').mkdir()
    (tmp_path/'config/hardware.json').write_text(json.dumps(dict(conveyor_grasp_speed_scale=scale,
        conveyor_preaction_speed_scale=2.)))
    result = adapter.execution_contract()
    assert result['grasp_speed_scale'] == scale
    assert result['arm_speed_rad_s'] == result['stream_arm_speed_rad_s'] == .75*scale
    assert result['preaction_speed_scale'] == 2.
    adapter.execution_mode = 'continuous_tracking'
    assert adapter.execution_contract()['arm_speed_rad_s'] == .75


@pytest.mark.parametrize('moving', [False, True])
@pytest.mark.parametrize('scale', [3.5, 4.])
def test_faster_grasp_retains_closure_geometry_follow_time_and_lift_distance(moving, scale):
    baseline = asdict(predictive_grasp_config(taught_height=True, moving_target=moving))
    faster = asdict(predictive_grasp_config(taught_height=True, speed_scale=scale, moving_target=moving))
    assert faster.pop('descent_speed_m_s') == scale*baseline.pop('descent_speed_m_s')
    assert faster.pop('lift_duration_s') == baseline.pop('lift_duration_s')/scale
    assert faster == baseline
    assert faster['moving_follow_s'] == (1. if moving else 0.)
    assert faster['lift_m'] == .05


@pytest.mark.parametrize('invalid', [True, '3.5', 0., 3.25, 5., float('nan'), float('inf')])
def test_speedup_requires_an_explicit_supported_numeric_profile(invalid):
    with pytest.raises(ValueError):
        speeds.predictive_execution_config({'conveyor_grasp_speed_scale': invalid})
    with pytest.raises(ValueError):
        predictive_grasp_config(speed_scale=invalid)


def target(t=0.):
    p = np.array([.4+.04*t, .1, .815])
    return dict(ready=True, tcp_m=p, center_m=p.copy(), velocity_m_s=np.array([.04, 0., 0.]))


@pytest.mark.parametrize('speedup', [2., 3., 3.5, 4.])
def test_fast_descent_scales_without_changing_belt_translation(speedup):
    actions = []
    for scale in (1., speedup):
        policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=True, speed_scale=scale))
        policy.begin_feedback_approach(0., [.4, .1, .875], target()['tcp_m'])
        policy.step(.05, target(.05)['tcp_m']+[0.,0.,.06], 0., target(.05))
        action = policy.step(.1, target(.1)['tcp_m']+[0.,0.,.06], 0., target(.1))
        assert action['position_m'][:2] == pytest.approx([.404, .1])
        assert action['velocity_m_s'][:2] == pytest.approx([.04, 0.])
        actions.append(action)
    assert .875-actions[1]['position_m'][2] == pytest.approx(speedup*(.875-actions[0]['position_m'][2]))


@pytest.mark.parametrize('speedup', [2., 3., 3.5, 4.])
def test_fast_lift_has_same_distance_at_scaled_reference_time(speedup):
    positions = []
    for scale in (1., speedup):
        policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=True, speed_scale=scale))
        policy.stage, policy.stage_time = 'lifting', 0.
        policy.capture_tcp = np.array([.4, .1, .815])
        policy.capture_center = policy.capture_tcp.copy()
        policy.capture_velocity = np.zeros(3)
        now = 1.25/scale
        policy.last_tick = now-.05
        action = policy.step(now, policy.capture_tcp, 0., dict(ready=False))
        positions.append(action['position_m'])
    assert positions[0] == pytest.approx([.4, .1, .84])
    assert positions[1] == pytest.approx(positions[0])


@pytest.mark.parametrize('measured_z', [.870213129, .858692068])
@pytest.mark.parametrize('scale', [2., 3., 3.5, 4.])
def test_fast_mode_still_waits_for_actual_descent_before_closure(measured_z, scale):
    policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=True, speed_scale=scale))
    policy.begin_feedback_approach(0., [.4, .1, measured_z], target()['tcp_m'])
    for index in range(1, 81):
        now = index*.05
        a = policy.step(now, [target(now)['tcp_m'][0], .1, measured_z], 0., target(now))
        assert not a['close_now']
        assert measured_z-a['position_m'][2] <= .01000001
