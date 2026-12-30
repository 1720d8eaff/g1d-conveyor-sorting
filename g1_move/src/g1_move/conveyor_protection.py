"""Shared numerical guards and a pure, non-executing hardware preflight.

Evidence must be assembled by trusted local adapters, never copied from an
operator/browser claim. This module has no robot clients, I/O, clock, or writer.
Even complete evidence cannot enable motion: the conveyor hardware bridge is
not implemented. The caller owns persistent fault latching and authorization.
"""
import math
from numbers import Real

from .joints import UPPER_JOINTS

MESH_CLEARANCE_M = .002
CAMERA_MAX_AGE_S = .30
OCCLUSION_MAX_ERROR_M = .025
OCCLUSION_MAX_HORIZON_S = 20.
OCCLUSION_ACCELERATION_M_S2 = .05

HARDWARE_ARM_SPEED_LIMIT_RAD_S = .15
HARDWARE_WAIST_SPEED_LIMIT_RAD_S = .075
LOWSTATE_MAX_AGE_S = .10
HAND_FEEDBACK_MAX_AGE_S = .50
INTEGRATION_STATUS = 'preflight_only_motion_bridge_missing'
_STAGES = ('preparing', 'tracking', 'closing', 'closed', 'lifting')
_BRIDGE_BLOCKER = '尚未接入真机抓取执行桥；本结果仅为预检'


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _within(value, maximum, minimum=0.):
    return _finite(value) and minimum <= value <= maximum


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


def prediction_error_budget(age_s, residual_m, velocity_uncertainty_m_s):
    """Original capture age -> engineering radius; invalid inputs raise ValueError.

    This is a conservative engineering budget, not a measured confidence bound.
    It must be checked together with the independent elapsed-time limit.
    """
    values = (age_s, residual_m, velocity_uncertainty_m_s)
    if not all(_finite(value) and value >= 0. for value in values):
        raise ValueError('prediction budget inputs must be finite nonnegative numbers')
    radius = (max(.006, residual_m) + max(.02, velocity_uncertainty_m_s)*age_s
              + .5*OCCLUSION_ACCELERATION_M_S2*age_s*age_s)
    if not math.isfinite(radius):
        raise ValueError('prediction budget overflow')
    return float(radius)


def protection_summary():
    """Return a new display dictionary; input/simulation settings cannot widen it."""
    return dict(
        mesh_clearance_m=MESH_CLEARANCE_M,
        mesh_clearance_comparison='strictly_greater_than',
        camera_max_age_s=CAMERA_MAX_AGE_S,
        camera_age_basis='capture_to_now_total',
        occlusion_max_horizon_s=OCCLUSION_MAX_HORIZON_S,
        occlusion_max_error_m=OCCLUSION_MAX_ERROR_M,
        occlusion_acceleration_m_s2=OCCLUSION_ACCELERATION_M_S2,
        occlusion_requires_both_budgets=True,
        lowstate_max_age_s=LOWSTATE_MAX_AGE_S,
        hand_feedback_max_age_s=HAND_FEEDBACK_MAX_AGE_S,
        hardware_arm_speed_limit_rad_s=HARDWARE_ARM_SPEED_LIMIT_RAD_S,
        hardware_waist_speed_limit_rad_s=HARDWARE_WAIST_SPEED_LIMIT_RAD_S,
        automatic_retry_allowed=False,
        stop_means_control_released=False,
        fault_requires_explicit_recovery=True,
        integration_status=INTEGRATION_STATUS,
        execution_allowed=False,
    )


def _joint_measurements(values):
    values = _mapping(values)
    return all(name in values and _finite(values[name]) for name in UPPER_JOINTS)


def _visual_check(vision):
    observation = vision.get('observation_id')
    candidate = vision.get('candidate_observation_id')
    frame_ok = (vision.get('source') == 'hardware_camera'
                and vision.get('total_age_known') is True
                and _within(vision.get('capture_age_s'), CAMERA_MAX_AGE_S)
                and _identifier(observation) and _identifier(candidate))
    if vision.get('confirmed') is True:
        return frame_ok and observation == candidate, None
    occlusion = _mapping(vision.get('occlusion'))
    try:
        radius = prediction_error_budget(occlusion.get('anchor_age_s'),
                                        occlusion.get('position_residual_m'),
                                        occlusion.get('velocity_uncertainty_m_s'))
    except ValueError:
        return False, None
    samples = occlusion.get('velocity_sample_count')
    passed = (frame_ok
              and occlusion.get('expected_self_occlusion') is True
              and occlusion.get('target_in_frame') is True
              and occlusion.get('contact_started') is False
              and occlusion.get('frame_observation_id') == observation
              and occlusion.get('anchor_observation_id') == candidate
              and _within(occlusion.get('anchor_age_s'), OCCLUSION_MAX_HORIZON_S)
              and occlusion['anchor_age_s'] >= vision['capture_age_s']
              and radius <= OCCLUSION_MAX_ERROR_M
              and type(samples) is int and samples >= 3
              and _within(occlusion.get('target_speed_m_s'), .6)
              and _within(occlusion.get('approach_error_m'), .04)
              and _within(occlusion.get('orientation_error_deg'), 20.)
              and _within(occlusion.get('hypothesis_error_m'), .015))
    return bool(passed), radius


def _hand_check(hand):
    if not (hand.get('source') == 'hardware'
            and hand.get('identity_verified') is True
            and hand.get('mapping_verified') is True
            and hand.get('force_calibration_verified') is True):
        return False
    groups = _mapping(hand.get('groups'))
    for name in ('angle_act', 'force_act', 'status', 'error'):
        group = _mapping(groups.get(name))
        values = group.get('values')
        if (not _within(group.get('age_s'), HAND_FEEDBACK_MAX_AGE_S)
                or not isinstance(values, (list, tuple))
                or len(values) not in ((5, 6) if name == 'force_act' else (6,))
                or not all(_finite(value) for value in values)):
            return False
        if name == 'status' and not all(type(value) is int and 0 <= value <= 3 for value in values):
            return False
        if name == 'error' and not all(type(value) is int and value == 0 for value in values):
            return False
        if name == 'force_act' and not all(value >= 0. for value in values):
            return False
    return True


def evaluate_hardware_protection(stage, evidence):
    """Evaluate stage-specific evidence without enabling or changing robot control.

    ``checks`` contains guard results; ``blockers`` additionally always contains
    the absent motion bridge. Preparing intentionally has no target requirement.
    A failed check must be latched by any future executor; repeating this pure
    function is not recovery or permission to retry an interrupted experiment.
    """
    evidence = _mapping(evidence)
    checks = {}
    blockers = []

    def check(name, passed, reason, **details):
        passed = bool(passed)
        checks[name] = dict(passed=passed, reason=None if passed else reason, **details)
        if not passed:
            blockers.append(reason)

    valid_stage = isinstance(stage, str) and stage in _STAGES
    check('stage', valid_stage, '未知实验阶段，禁止推断执行条件')
    low = _mapping(evidence.get('lowstate'))
    check('lowstate', low.get('source') == 'hardware' and low.get('fresh') is True
          and _within(low.get('age_s'), LOWSTATE_MAX_AGE_S)
          and type(low.get('mode_machine')) is int and low['mode_machine'] == 5
          and type(low.get('mode_pr')) is int and low['mode_pr'] == 0
          and _joint_measurements(low.get('positions'))
          and _joint_measurements(low.get('velocities')),
          '需要完整、新鲜且模式正确的真实腰臂反馈')

    calibration = _mapping(evidence.get('calibration'))
    check('calibration', calibration.get('trusted') is True
          and calibration.get('source') == 'hardware_verified',
          '真实相机、模型与工具标定尚未受信验证')
    geometry = _mapping(evidence.get('geometry'))
    scene = geometry.get('scene_id')
    check('geometry', geometry.get('onsite_verified') is True
          and geometry.get('frame') == 'AGV_link' and _identifier(scene),
          '现场桌面与机器人几何尚未确认')

    path = _mapping(evidence.get('path'))
    checked, total = path.get('checked_points'), path.get('total_points')
    clearance = path.get('minimum_clearance_m')
    check('path', path.get('source') == 'hardware_model'
          and _identifier(scene) and path.get('scene_id') == scene
          and path.get('start_state_verified') is True
          and path.get('start_transition_checked') is True
          and path.get('all_points_checked') is True
          and path.get('collision_free') is True
          and type(checked) is int and type(total) is int and total > 0 and checked == total
          and _finite(clearance) and clearance > MESH_CLEARANCE_M,
          '真实起点过渡及完整路径碰撞预检未通过（余量须大于 2 毫米）')

    motion = _mapping(evidence.get('motion'))
    scope = motion.get('authorized_stage')
    scope_valid = (scope == stage
                   or (scope == 'first_step' and stage == 'preparing')
                   or (scope == 'second_step' and stage in ('tracking', 'closing', 'closed', 'lifting')))
    check('authorization', motion.get('authorized') is True
          and motion.get('authorization_source') == 'operator_real'
          and valid_stage and scope_valid
          and _identifier(motion.get('authorization_id')),
          '缺少覆盖当前步骤的真实动作授权')
    arm, waist = motion.get('arm_speed_rad_s'), motion.get('waist_speed_rad_s')
    check('hardware_limits', motion.get('controller_limits_verified') is True
          and _within(arm, HARDWARE_ARM_SPEED_LIMIT_RAD_S) and arm > 0.
          and _within(waist, HARDWARE_WAIST_SPEED_LIMIT_RAD_S) and waist > 0.,
          '真实限速须验证并保持手臂 0.15、腰部 0.075 弧度每秒上限')
    check('fault_and_retry', motion.get('fault_latched') is False
          and motion.get('automatic_retry') is False
          and type(motion.get('retry_count')) is int and motion['retry_count'] == 0,
          '故障未显式恢复或存在自动重试请求')

    if stage in ('tracking', 'closing'):
        passed, radius = _visual_check(_mapping(evidence.get('vision')))
        check('visual_tracking', passed,
              '视觉世代、新鲜度或末段遮挡双预算未通过', prediction_error_m=radius)
    if stage in ('closing', 'closed', 'lifting'):
        check('hand_feedback', _hand_check(_mapping(evidence.get('hand'))),
              '需要已核对身份和映射的新鲜真实灵巧手反馈')
    if stage in ('closed', 'lifting'):
        contact = _mapping(evidence.get('contact'))
        check('actual_contact', contact.get('source') == 'hardware_sensor_fusion'
              and contact.get('verified') is True
              and _within(contact.get('age_s'), CAMERA_MAX_AGE_S)
              and contact.get('opposed_finger_contact') is True
              and _within(contact.get('relative_speed_m_s'), .02)
              and _within(contact.get('slip_m'), .015)
              and _finite(contact.get('stable_duration_s')) and contact['stable_duration_s'] >= .25,
              '尚无新鲜的真实对向接触、相对运动及稳定保持证据')

    passed = all(item['passed'] for item in checks.values())
    blockers.append(_BRIDGE_BLOCKER)
    return dict(stage=stage if isinstance(stage, str) else None,
                guard_checks_passed=passed, execution_allowed=False,
                integration_status=INTEGRATION_STATUS, blockers=blockers,
                checks=checks, policy=protection_summary(), automatic_retry_allowed=False)
