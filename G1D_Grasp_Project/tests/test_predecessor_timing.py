"""Original predecessor timing and selection contracts; no ROS, SDK or hardware."""
import ast
import copy
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'tracks/predecessor_anygrasp/runtime'
PIPELINE = RUNTIME / 'laptop/pipeline'
MOTION = PIPELINE / 'execute_full_taught_to_anygrasp_continuous.py'
BASE = PIPELINE / 'execute_left_taught_with_auto_start.py'
LEFT = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
        'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint',
        'left_wrist_pitch_joint', 'left_wrist_yaw_joint']


class Duration:
    def __init__(self, seconds):
        self.ns = round(seconds * 1e9)

    def to_msg(self):
        return NS(sec=self.ns // 1_000_000_000, nanosec=self.ns % 1_000_000_000)


def load_functions(path, names, namespace=None):
    """Compile original function bodies, omitting only imports and ROS constructors."""
    tree = ast.parse(path.read_text())
    selected = []
    ns = {'copy': copy, 'math': math, 'json': json, 'Duration': Duration,
          'LEFT_ARM_JOINTS': LEFT}
    ns.update(namespace or {})
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    ns[target.id] = value
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node = copy.deepcopy(node)
            node.decorator_list = []
            selected.append(node)
    assert {node.name for node in selected} == set(names)
    selected.insert(0, ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
                 str(path), 'exec'), ns)
    return ns


def trajectory(count=2, interval=1.):
    points = [NS(positions=[.1 + i * .001] * 7, velocities=[.4] * 7,
                 accelerations=[.8] * 7, effort=[],
                 time_from_start=Duration(i * interval).to_msg()) for i in range(count)]
    return NS(joint_trajectory=NS(joint_names=LEFT.copy(), points=points, header=NS()))


def test_original_alignment_and_245_taught_points_keep_original_timing():
    functions = load_functions(BASE, ['combine_alignment_and_taught', 'duration_sec'])
    segment = load_functions(PIPELINE / 'left_taught_segment.py', ['plan_left_taught_segment'])
    alignment, taught = trajectory(), trajectory(245).joint_trajectory
    before = copy.deepcopy(taught)
    noop = lambda *a, **kw: None
    node = NS(validate_path_shape=noop, validate_taught_collisions=noop,
              validate_path_collisions=noop, densify_trajectory=lambda value, label: value,
              plan_alignment=lambda *a: (alignment, object(), .1))
    node.combine_alignment_and_taught = lambda a, t: functions['combine_alignment_and_taught'](node, a, t)
    result = segment['plan_left_taught_segment'](node, taught,
        {'taught_start_positions_rad': [.1] * 7}, object())
    points = result['trajectory'].joint_trajectory.points
    assert functions['duration_sec'](points[1].time_from_start) == 1.
    assert taught == before
    assert len(points[2:]) == 245
    for actual, original in zip(points[2:], before.points):
        assert actual.positions == original.positions
        assert actual.velocities == original.velocities
        assert actual.accelerations == original.accelerations
        assert functions['duration_sec'](actual.time_from_start) == pytest.approx(
            1.04 + functions['duration_sec'](original.time_from_start), abs=1e-8)
    main = next(n for n in ast.parse(MOTION.read_text()).body if getattr(n, 'name', '') == 'main')
    assert not any(isinstance(n, ast.Constant) and n.value == .95 for n in ast.walk(main))
    assert 'GENERATED_SEGMENT_TIME_SCALE' not in MOTION.read_text()


def test_relay_timing_audit_uses_5_point_4_and_3_seconds_and_keeps_60_second_limit():
    ns = load_functions(MOTION, ['duration_sec', 'audit_relay_timing'])
    assert ns['audit_relay_timing'](trajectory(interval=10.))[:3] == (10., 54., 57.)
    with pytest.raises(RuntimeError, match='60秒限制'):
        ns['audit_relay_timing'](trajectory(interval=11.))


def test_relay_actually_scales_derivatives_and_appends_final_settle_point():
    path = RUNTIME / 'laptop/bridge/g1_d_moveit_bridge/trajectory_action_relay.py'
    result_type = type('Result', (), {'SUCCESSFUL': 0, 'INVALID_GOAL': -1,
                                     'PATH_TOLERANCE_VIOLATED': -4})
    ns = load_functions(path, ['_make_execute_callback', '_resample_trajectory',
        '_trajectory_metrics', '_duration_seconds'], {
        'FollowJointTrajectory': NS(Result=result_type),
        'rclpy': NS(ok=lambda: True), 'time': NS(monotonic=lambda: 0.)})
    sent = []
    noop = lambda *a, **kw: None
    node = NS(_trajectory_publisher=NS(publish=sent.append),
        _status_condition=threading.Condition(), _status_by_goal={},
        _busy_lock=threading.Lock(), _busy=True,
        _wait_for_onboard_subscriber=lambda *a: True,
        _wait_for_status=lambda *a, **kw: {'state': 'succeeded'},
        get_logger=lambda: NS(info=noop, error=noop, warning=noop))
    node._resample_trajectory = lambda *a, **kw: ns['_resample_trajectory'](node, *a, **kw)
    node._trajectory_metrics = lambda value: ns['_trajectory_metrics'](node, value)
    node._duration_seconds = ns['_duration_seconds']
    goal = NS(goal_id=NS(uuid=[0]*16), request=NS(trajectory=trajectory(interval=2.).joint_trajectory),
              is_cancel_requested=False, succeed=noop, abort=noop, canceled=noop)
    result = ns['_make_execute_callback'](node, 'offline fixture')(goal)
    assert result.error_code == 0
    assert len(sent) == 1
    points = sent[0].points
    assert len(points) == 3
    seconds = ns['_duration_seconds']
    assert [seconds(p.time_from_start) for p in points] == pytest.approx([0., 10.8, 13.8])
    assert points[1].velocities == pytest.approx([.4 / 5.4] * 7)
    assert points[1].accelerations == pytest.approx([.8 / 5.4**2] * 7)
    assert points[2].positions == points[1].positions
    assert points[2].velocities == points[2].accelerations == [0.] * 7


@pytest.mark.parametrize('board_start', [True, False])
def test_close_timer_waits_for_board_executing_and_ignores_action_acceptance(board_start):
    clock = NS(now=0.)
    callbacks, logs = [], []
    events = iter([(5., 'accepted'), (100., 'executing' if board_start else 'accepted'),
                   (108.9, None), (109., None), (110., None)])
    result = NS(result=NS(error_code=NS(val=1)))
    result_future = NS(done=lambda: clock.now >= 110., result=lambda: result)
    handle = NS(accepted=True, get_result_async=lambda: result_future)
    future = NS(result=lambda: handle)
    logger = NS(info=logs.append, warn=logs.append, error=logs.append)
    node = NS(execute_client=NS(wait_for_server=lambda **kw: True,
        send_goal_async=lambda _: future), get_logger=lambda: logger)
    ns = load_functions(BASE, ['on_trajectory_status', 'execute_trajectory'], {
        'time': NS(monotonic=lambda: clock.now), 'ExecuteTrajectory': NS(Goal=lambda: NS())})

    def spin_once(target, **kwargs):
        clock.now, event = next(events)
        if event:
            ns['on_trajectory_status'](target, NS(data=json.dumps({'state': event, 'goal_id': 'fixture'})))
        if clock.now == 5.:
            assert target.execution_start_monotonic is None
            assert not callbacks

    ns['rclpy'] = NS(ok=lambda: True, spin_until_future_complete=lambda *a: None, spin_once=spin_once)
    invoke = lambda: ns['execute_trajectory'](node, object(), 'fixture',
        before_end_callback=lambda: callbacks.append(clock.now), motion_duration_sec=10., before_end_sec=1.)
    if board_start:
        invoke()
        assert callbacks == [109.]
        assert node.execution_start_monotonic == 100.
    else:
        with pytest.raises(RuntimeError, match='未发送回调命令'):
            invoke()
        assert callbacks == []


def test_ik_candidates_sort_by_displacement_and_truncate_without_reserved_seed():
    path = PIPELINE / 'anygrasp_segment.py'
    measured = NS(name=LEFT, position=[0.] * 7)
    make_solution = lambda value: NS(name=LEFT, position=[value, 0., 0., 0., 0., 0., .01])
    extra = make_solution(.99)
    regular = [make_solution(i / 10) for i in range(9, 0, -1)]
    pipeline = NS(base=NS(LEFT_ARM_JOINTS=LEFT, JOINT_LIMIT_MARGIN_RAD=.01),
        MIN_THUMB_BODYWARD_COMPONENT=0., MIN_THUMB_DOWNWARD_COMPONENT=0.,
        apply_local_x_roll=lambda pose, _: pose,
        left_thumb_direction_components=lambda _: (1.,1.,0.))
    ns = load_functions(path, ['collision_free_ik_candidates'], {
        'pipeline': pipeline, 'make_wrist_yaw_ik_constraint': lambda *a: None,
        'add_final_approach_wrist_yaw_seeds': lambda seeds, _: seeds,
        'FINAL_APPROACH_IK_ROLL_RELAXATIONS_DEG': (0.,), 'MAX_OVERHEAD_IK_CANDIDATES': 4,
        'wrist_yaw_within_limit': lambda v, a, b: a <= v <= b,
        'joint_state_minimum_limit_margin': lambda _: (1., 'left_elbow_joint'),
        'wrist_yaw_from_joint_state': lambda s: s.position[-1]})
    node = NS(make_ik_seed_states=lambda _: regular, call_position_ik=lambda seed, *a, **kw: (1, seed),
              get_logger=lambda: NS(info=lambda _: None))
    candidates, _, _ = ns['collision_free_ik_candidates'](node, measured, object(),
        -.1, .1, 'fixture', 'fixture', extra_seeds=[extra])
    assert [solution.position[0] for _, solution in candidates] == [.1,.2,.3,.4]


def test_selector_keeps_original_candidate_a_even_if_b_is_closer():
    np = pytest.importorskip('numpy')
    path = RUNTIME / 'laptop/anygrasp/anygrasp_left_auto_selector.py'
    ns = load_functions(path, ['select_candidate'], {'rotation_angle_deg': lambda current, other: other[0,0]})
    a, b = np.eye(4), np.eye(4)
    a[0,0], b[0,0] = 170., 0.
    node = NS(get_current_tcp_R=lambda: np.eye(3))
    assert ns['select_candidate'](node, a, b)[:3] == ('A', 170., 0.)
    node.get_current_tcp_R = lambda: None
    assert ns['select_candidate'](node, a, b)[0] == 'A'
