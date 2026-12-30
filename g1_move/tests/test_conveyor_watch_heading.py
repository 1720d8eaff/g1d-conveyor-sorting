"""Offline heading geometry and constrained yaw-only proposal regressions."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from g1_move.conveyor_heading import waist_heading_target
from g1_move.conveyor_dynamic_model import DynamicRobotModel
from g1_move.conveyor_motion_constraints import solve_tracking_velocity
from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS
from test_conveyor_dynamic_model import prepared_fixture


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def test_heading_respects_joint_origin_fixed_rotation_and_negative_axis():
    zero = np.eye(4)
    zero[:3, :3] = rz(.4)
    zero[:3, 3] = [.2, -.1, .8]
    target = zero[:3, 3]+[np.cos(.9), np.sin(.9), -.1]
    velocity = np.array([-.04*np.sin(.9), .04*np.cos(.9), 0.])
    out = waist_heading_target(zero, [0., 0., -1.], target, velocity, 0., -2.7, 2.7)
    assert out['target_joint_rad'] == pytest.approx(-.5)
    assert out['target_bearing_rad'] == pytest.approx(.9)
    assert out['target_bearing_velocity_rad_s'] == pytest.approx(.04)
    assert out['joint_feedforward_rad_s'] == pytest.approx(-.04)


def test_held_pitch_changes_joint_heading_mapping_and_feedforward():
    pitch, bearing = .6, .7
    zero = np.eye(4)
    c, s = np.cos(pitch), np.sin(pitch)
    zero[:3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
    target = [np.cos(bearing), np.sin(bearing), .5]
    velocity = [-.04*np.sin(bearing), .04*np.cos(bearing), 0.]
    out = waist_heading_target(zero, [0., 0., 1.], target, velocity, 0., -2.7, 2.7)
    expected = np.arctan2(np.cos(pitch)*np.sin(bearing), np.cos(bearing))
    assert out['target_joint_rad'] == pytest.approx(expected)
    assert abs(out['target_joint_rad']-bearing) > .05
    eps = 1e-6
    def heading(q):
        direction = zero[:3, :3]@rz(q)[:, 0]
        return np.arctan2(direction[1], direction[0])
    derivative = (heading(expected+eps)-heading(expected-eps))/(2*eps)
    assert out['joint_feedforward_rad_s'] == pytest.approx(.04/derivative)


def test_heading_uses_nearest_equivalent_within_joint_limits_and_reports_saturation():
    target = [np.cos(-3.0), np.sin(-3.0), 0.]
    out = waist_heading_target(np.eye(4), [0, 0, 1], target, [0, 0, 0], 3.1, -3.5, 3.5)
    assert out['target_joint_rad'] == pytest.approx(2*np.pi-3.)
    limited = waist_heading_target(np.eye(4), [0, 0, 1], [0, 1, 0], [-.04, 0, 0], 0., -.5, .5)
    assert limited['target_joint_rad'] == pytest.approx(.5)
    assert limited['heading_limited'] is True
    assert limited['target_bearing_velocity_rad_s'] == pytest.approx(.04)
    assert limited['joint_feedforward_rad_s'] == 0., 'clipped target joint is fixed at the limit'


def test_strict_heading_secondary_uses_redundancy_without_changing_tcp_twist():
    jac, twist = np.array([[1., 1.]]), [1.]
    baseline, _ = solve_tracking_velocity(jac, twist, [-2., -2.], [2., 2.])
    chosen, report = solve_tracking_velocity(jac, twist, [-2., -2.], [2., 2.],
        waist_index=1, waist_preference=1., waist_weight=1., preserve_task_for_waist=True)
    assert chosen[1] > .99
    assert jac@chosen == pytest.approx(jac@baseline, abs=1e-10)
    assert report['waist_secondary']['task_velocity_change_norm'] < 1e-10
    limited, _ = solve_tracking_velocity(jac, twist, [-2., -2.], [2., 2.],
        [[0., -1.]], [-.4], waist_index=1, waist_preference=1., waist_weight=1.,
        preserve_task_for_waist=True)
    constrained_baseline, _ = solve_tracking_velocity(jac, twist, [-2., -2.], [2., 2.],
        [[0., -1.]], [-.4])
    assert limited[1] <= .4+1e-8
    assert jac@limited == pytest.approx(jac@constrained_baseline, abs=1e-10)


def test_strict_heading_cannot_change_nonredundant_tcp_task():
    baseline, _ = solve_tracking_velocity(np.eye(2), [.1, .2], [-1., -1.], [1., 1.])
    chosen, report = solve_tracking_velocity(np.eye(2), [.1, .2], [-1., -1.], [1., 1.],
        waist_index=1, waist_preference=-.8, waist_weight=1., preserve_task_for_waist=True)
    assert chosen == pytest.approx(baseline, abs=1e-12)
    assert report['waist_secondary']['reason'] == 'no_tcp_nullspace'


@pytest.fixture(scope='module')
def real_model():
    plan, q = prepared_fixture()
    model = DynamicRobotModel(Path(__file__).resolve().parents[1], plan, {})
    yield model, q
    model.close()


def test_watch_heading_moves_only_yaw_and_preserves_full_scene_relationships(real_model):
    model, q = real_model
    before = model.observe(q)
    tables = {name: model.model.geom('conveyor_'+name).pos.copy() for name in model._world_boxes}
    right = model.model.body('right_wrist_yaw_link').id
    before_right = model.data.xpos[right].copy()
    target = before['T_base_torso'][:3, 3]+[.4, .08, -.1]
    result = model.propose_watch_heading(q, target, [0., .04, 0.], .05, q,
        held_arm_positions={n: q[n] for n in LEFT_JOINTS})
    assert not result['blocked'], result
    assert result['positions']['torso_Joint'] > q['torso_Joint']
    assert result['positions']['Yaw_Joint'] == q['Yaw_Joint']
    assert all(result['positions'][n] == q[n] for n in LEFT_JOINTS)
    assert abs(result['positions']['torso_Joint']-q['torso_Joint']) <= model.waist_speed*.05+1e-10
    after = model.observe({**q, **result['positions']})
    # A torso-mounted camera and both arms rotate; the fixed-world table does not.
    assert not np.allclose(after['T_base_torso'], before['T_base_torso'])
    assert np.linalg.norm(model.data.xpos[right]-before_right) > .001
    assert all(model.data.qpos[model._addresses[n]] == q[n] for n in RIGHT_JOINTS)
    for name, position in tables.items():
        assert model.model.geom('conveyor_'+name).pos == pytest.approx(position)
    assert result['report']['heading']['target_bearing_velocity_rad_s'] == pytest.approx(.4*.04/(.4**2+.08**2))


def test_watch_heading_does_not_bypass_original_cad(real_model):
    model, q = real_model
    target = model.observe(q)['T_base_torso'][:3, 3]+[.4, .08, -.1]
    with patch.object(model, '_cad', return_value=(dict(passed=False, minimum_distance_m=.001), [], [])):
        result = model.propose_watch_heading(q, target, [0., .04, 0.], .05, q)
    assert result['blocked'] is True
    assert result['report']['reason'] == 'global_path_measured_seam_cad'


def test_watch_tracks_manual_one_and_two_cm_per_second_proportionally(real_model):
    model, q = real_model
    origin = model.observe(q)['T_base_torso'][:3, 3]
    target = origin+[.4, 0., -.1]
    command = {**q, 'torso_Joint': model._target_heading(q, target, [0., 0., 0.])['target_joint_rad']}
    rates = []
    for speed in (.01, .02):
        result = model.propose_watch_heading(q, target, [0., -speed, 0.], .05, command)
        assert not result['blocked'], result
        rates.append(result['report']['watch_yaw_velocity_rad_s'])
    # Facing setpoint is aligned, so compare pure follow rate without the
    # independent heading-error correction needed by the saved starting pose.
    assert rates == pytest.approx([-.025, -.05], abs=1e-10)


def test_watch_never_restores_changed_arm_commands_by_moving_the_arm(real_model):
    model, q = real_model
    target = model.observe(q)['T_base_torso'][:3, 3]+[.4, .08, -.1]
    changed = {**q, LEFT_JOINTS[0]: q[LEFT_JOINTS[0]]+.001}
    with pytest.raises(ValueError, match='original prepared'):
        model.propose_watch_heading(q, target, [0., .04, 0.], .05, changed,
            held_arm_positions={n: q[n] for n in LEFT_JOINTS})


def test_fixed_waist_mode_does_not_silently_add_yaw_control():
    model = DynamicRobotModel.__new__(DynamicRobotModel)
    model.waist_held = True
    out = model.propose_watch_heading({}, [.4, .1, .8], [0., .04, 0.], .05, {})
    assert out['blocked'] is True
    assert out['report']['reason'] == 'watch_heading_requires_coordinated_model'


def test_watch_does_not_integrate_past_stationary_target_due_to_measured_pd_lag(real_model):
    model, q = real_model
    origin = model.observe(q)['T_base_torso'][:3, 3]
    target = origin+[.4*np.cos(.1), .4*np.sin(.1), -.1]
    command = {**q, 'torso_Joint': .1}
    with patch.object(model, 'propose_joint_step', return_value=dict(blocked=False, positions=command, report={})) as step:
        result = model.propose_watch_heading(q, target, [0., 0., 0.], .05, command)
    assert result['report']['watch_yaw_velocity_rad_s'] == pytest.approx(0., abs=1e-12)
    assert step.call_args.args[1][-1] == pytest.approx(.1)


def test_explicit_face_target_is_reported_and_old_static_mode_is_unchanged(real_model):
    model, q = real_model
    observed = model.observe(q)
    args = (q, observed['position_m'], observed['rotation'], [0., .01, 0.], .05, q)
    old = model.propose(*args)
    disabled = model.propose(*args, face_target=False)
    assert old['positions'] == disabled['positions']
    enabled = model.propose(*args, face_target=True)
    assert not enabled['blocked'], enabled
    assert enabled['report']['heading']['source'] == 'urdf_joint_heading'
    assert enabled['report']['attempts'][-1]['solver']['waist_secondary']['task_velocity_change_norm'] < 1e-8
    center = observed['T_base_torso'][:3, 3]+[.4, -.03, -.05]
    facing_center = model.propose(*args, face_target=True, face_target_position=center)
    assert not facing_center['blocked'], facing_center
    assert facing_center['report']['heading']['target_bearing_rad'] == pytest.approx(np.arctan2(-.03, .4))
    after_capture = model.propose(*args, face_target=True, face_target_position=center, captured=True)
    assert 'heading' not in after_capture['report']
