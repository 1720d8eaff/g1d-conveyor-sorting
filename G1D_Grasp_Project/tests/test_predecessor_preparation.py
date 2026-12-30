"""Nine-axis preparation contracts, using the real validator/execution loop offline."""
import ast
from copy import deepcopy
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

import pytest

from test_predecessor_backend import RUNTIME, case, payload


GROUP = 'left_arm_waist_preparation'
WAIST = ['torso_Joint', 'Yaw_Joint']


def preparation(case, first_time=0):
    data = payload(case, first_time)
    data['joint_names'] += WAIST
    for point in data['points']:
        point['positions'] += [case.q[12], case.q[14]]
    return data


def run(case, data, feedback=True):
    error, group, normalized = case.b._validate_trajectory(data)
    assert error is None, error
    clock = NS(now=0.)

    def now():
        clock.now += .02
        return clock.now

    ns = case.mod.build_hold_command.__globals__
    ns['time'] = NS(monotonic=now, sleep=lambda _: None)
    ns['LEFT_ARM_FINAL_FEEDBACK_ENABLED'] = feedback
    case.clock = clock
    case.b._execute_trajectory('test', group, normalized)
    return case.statuses[-1]


def test_preparation_accepts_nine_axes_with_correct_hardware_mapping(case):
    error, group, normalized = case.b._validate_trajectory(preparation(case))
    assert error is None
    assert group == GROUP
    assert len(normalized['joint_names']) == 9
    assert case.mod.JOINT_TO_INDEX['torso_Joint'] == 12
    assert case.mod.JOINT_TO_INDEX['Yaw_Joint'] == 14


@pytest.mark.parametrize('offset', [7, 8])
@pytest.mark.parametrize('first', [False, True])
def test_waist_speed_above_point075_is_rejected(case, offset, first):
    data = preparation(case, 500_000_000 if first else 0)
    data['points'][0 if first else 1]['positions'][offset] += .04 if first else .08
    error, _, _ = case.b._validate_trajectory(data)
    assert error and '分段速度过大' in error


@pytest.mark.parametrize('name,index', [('torso_Joint', 12), ('Yaw_Joint', 14)])
@pytest.mark.parametrize('bound', ['lower', 'upper'])
def test_waist_limits_match_urdf_and_reject_outside_targets(case, name, index, bound):
    root = ET.parse(RUNTIME / 'laptop/ros_packages/g1_d_description/g1_d_ros.urdf').getroot()
    limit = root.find(f"joint[@name='{name}']/limit")
    edge = float(limit.attrib[bound])
    case.q[index] = edge
    data = preparation(case)
    offset = data['joint_names'].index(name)
    data['points'][1]['positions'][offset] = edge + (-.001 if bound == 'lower' else .001)
    error, _, _ = case.b._validate_trajectory(data)
    assert error and '腰关节位置超限' in error


def test_preparation_accepts_slow_waist_motion_and_extended_duration_only_for_preparation(case):
    data = preparation(case)
    data['points'][1]['positions'][7] = .074
    assert case.b._validate_trajectory(data)[0] is None
    data['points'][1]['time_from_start_ns'] = 120_000_000_000
    assert case.b._validate_trajectory(data)[0] is None
    data['points'][1]['time_from_start_ns'] += 1
    assert '超过 120.0s' in case.b._validate_trajectory(data)[0]
    original = payload(case)
    original['points'][1]['time_from_start_ns'] = 60_000_000_001
    assert '超过 60.0s' in case.b._validate_trajectory(original)[0]


@pytest.mark.parametrize('feedback', [False, True])
def test_preparation_static_point08_error_succeeds_without_integral_or_right_write(case, feedback):
    data = preparation(case)
    data['points'][1]['positions'][1] += .08
    right_before = [deepcopy(vars(case.command.motor_cmd[i])) for i in range(22, 29)]
    result = run(case, data, feedback)
    assert result[1] == 'succeeded', result
    assert case.writer.get_targets()[16] == pytest.approx(.95)
    assert [vars(case.command.motor_cmd[i]) for i in range(22, 29)] == right_before
    assert not any('bounded_endpoint_feedback started' in event[2] for event in case.statuses)


@pytest.mark.parametrize('index', [12, 14, 15, 22])
@pytest.mark.parametrize('feedback', [False, True])
def test_preparation_endpoint_hard_speed_includes_held_right_arm(case, index, feedback):
    case.dq[index] = -.1212
    result = run(case, preparation(case), feedback)
    assert result[1] == 'aborted'
    assert '终点反馈硬速度保护触发' in result[2]
    assert case.b._state == 'RECOVERY_REQUIRED'


def test_preparation_cannot_finish_while_held_right_arm_is_not_slow(case):
    case.dq[22] = .04
    result = run(case, preparation(case))
    assert result[1] == 'aborted'
    assert '最终目标等待超时' in result[2]


def test_preparation_coarse_error_is_still_bounded(case):
    data = preparation(case)
    data['points'][1]['positions'][1] += .11
    result = run(case, data)
    assert result[1] == 'aborted'
    assert '最终目标等待超时' in result[2]


def test_original_left_arm_still_uses_v2_for_point08_error(case):
    data = payload(case)
    data['points'][1]['positions'][1] += .08
    result = run(case, data)
    assert result[1] == 'aborted'
    assert any('bounded_endpoint_feedback started' in event[2] for event in case.statuses)


def test_preparation_waits_a_quarter_second_before_reporting_stable(case):
    stamped = []
    publish = case.b._publish_status

    def record(*args):
        publish(*args)
        stamped.append((case.clock.now, args))

    case.b._publish_status = record
    assert run(case, preparation(case))[1] == 'succeeded'
    first_settle = next(t for t, event in stamped if 'final_settling' in event[2])
    assert stamped[-1][0] - first_settle >= .25


@pytest.mark.parametrize('failure', ['cancel', 'stale'])
def test_preparation_settling_preserves_cancel_and_freshness_guards(case, failure):
    publish = case.b._publish_status

    def inject(*args):
        publish(*args)
        if 'final_settling' in args[2]:
            if failure == 'cancel':
                case.b._cancel_event.set()
            else:
                case.b._cache.snapshot = lambda: (case.q, case.dq, 5, 0, .101)

    case.b._publish_status = inject
    result = run(case, preparation(case))
    assert result[1] == ('canceled' if failure == 'cancel' else 'aborted')
    assert ('取消' if failure == 'cancel' else 'LowState 超时') in result[2]
    assert case.b._state == 'RECOVERY_REQUIRED'


def test_relay_registers_dedicated_preparation_action_without_replacing_originals():
    path = RUNTIME / 'laptop/bridge/g1_d_moveit_bridge/trajectory_action_relay.py'
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Import) and any(a.name == 'rclpy' for a in n.names)
        or isinstance(n, ast.ImportFrom) and (n.module or '').startswith(
            ('rclpy', 'control_msgs', 'std_msgs', 'trajectory_msgs')))]
    tree.body.insert(0, ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0))
    calls = []
    noop = lambda *a, **kw: None

    class Node:
        __init__ = noop
        create_publisher = create_subscription = noop
        get_logger = lambda _: NS(info=noop, warning=noop)

    ns = {'__name__': 'offline_relay', 'Node': Node, 'ReentrantCallbackGroup': lambda: None,
          'JointTrajectory': object, 'String': object}
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), ns)
    cls = ns['TrajectoryActionRelay']
    cls._create_action_server = lambda self, *args: calls.append(args)
    cls()
    assert [entry[0] for entry in calls] == [
        '/left_arm_controller/follow_joint_trajectory',
        '/right_arm_controller/follow_joint_trajectory',
        '/dual_arm_controller/follow_joint_trajectory',
        '/conveyor_preparation_controller/follow_joint_trajectory']
    assert calls[-1][1:] == (GROUP, ns['LEFT_ARM_JOINTS'] + WAIST)
