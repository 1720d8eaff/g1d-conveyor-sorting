#!/usr/bin/env python3
"""One supervised real first step through the original trajectory relay.

Default is an offline timing report. --execute is explicit: take control once,
send the prepared path through one controller owner. The user's supervised_taught
policy skips first-step CAD only and retains feedback, joint limits, timing and
STOP; explicit cad_checked plans retain the original review contract. with_waist appends
the original observation turn; without_waist holds both measured waist axes.
--hold-after keeps the completed observation pose until the existing STOP.
--leave-holding returns after verified completion, leaving the original writer
ARMED for the next explicit workflow stage. Exceptions still cancel and STOP.
No gripper commands, retries, simulation coordinates or new interpolator.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from g1_move.conveyor_real_timing import retime_left_arm_trajectory
from g1_move.conveyor_real_timing import FINAL_SETTLE_S, PREPARATION_MAX_DURATION_S, TIME_SCALE
from g1_move.conveyor_real_preaction import build_real_preaction, WAIST_SPEED_RAD_S
from g1_move.conveyor_preaction_mode import validate_preaction_mode
from g1_move.conveyor_preaction_speed import scale_preaction_timing
from g1_move.conveyor_supervised_preaction import REVIEW_POLICIES, load_joint_limits, validate_joint_limits
from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS


def lift_reference_snapshot(config):
    """Read the configured column result as a model reference, not live feedback."""
    height = config.get('lift_reference_m')
    if type(height) not in (int, float) or not math.isfinite(height) or not 0. <= height <= .15:
        raise ValueError('配置立柱参考值必须为 0～15 cm 的有限数字')
    return dict(lift_reference_m=float(height),
                lift_reference_source=deepcopy(config.get('lift_reference_source', {})))


def require_trajectory_channel(action, control):
    if not action.wait_for_server(timeout_sec=5):
        raise RuntimeError('电脑轨迹 relay 未提供 /conveyor_preparation_controller/follow_joint_trajectory；预动作未下发')
    if not control.wait_for_service(timeout_sec=5):
        raise RuntimeError('机器人板端 trajectory_frontend 未提供 /g1_d/set_trajectory_control；预动作未下发')


def preparation_geometry(plan):
    """Fixed workcell geometry, not the location of a detected/spawned cube."""
    belt = next(item for item in plan['candidate_geometry'] if item['id'] == 'work_table')
    dimensions = [value - .004 for value in belt['padded_size']]
    if any(not math.isfinite(value) or value <= 0 for value in dimensions):
        raise ValueError('Invalid saved conveyor dimensions')
    return dict(belt_center_m=list(belt['center']), belt_dimensions_m=dimensions,
                belt_long_axis_world=[0., -1., 0.],
                initial_torso_position_m=list(plan['model_torso_world_m']))


def reviewed_current_pose_departure(plan, review):
    """A photographed current-pose model mismatch is local to outward exit.

    Raw CAD failure is preserved. No later re-entry or second pair is exempted.
    Both this departure and its evidence remain bound to the exact saved path.
    """
    departure = plan.get('outward_departure') or {}
    scoped = review.get('scoped_departure_review') or {}
    return (departure.get('current_model_discrepancy_operator_confirmed') is True
        and departure.get('joint') == 'left_shoulder_roll_joint'
        and scoped.get('scope') == 'operator_confirmed_current_pose_outward_departure_only'
        and set(scoped.get('pair', [])) == {'LZ_it_Link','left_rh56h1_collision_link'}
        and all(scoped.get(key) is True for key in ('passed','clearance_monotonic',
            'all_other_queries_above_2mm','all_post_departure_queries_above_2mm')))


def cad_rejection_message(review):
    failure = review.get('first_cad_failure') or {}
    sample = failure.get('sample')
    where = '实测起始姿态' if sample == 0 else f'路径采样 {sample}'
    labels = dict(left_shoulder_yaw_link='左肩旋转连杆', torso_link='躯干',
                  left_rh56h1_collision_link='左手', LZ_it_Link='立柱')
    failed = [item for item in failure.get('cad', []) if item.get('above_2mm') is not True]
    if not failed:
        return 'CAD 路径检查未通过；尚未发送动作，请查看本次检查记录。'
    item = failed[0]
    pair = '与'.join(labels.get(name,name) for name in item.get('links',[]))
    distance = item.get('distance_m')
    value = (f'{distance*1000:.3f} mm' if type(distance) in (int,float) and math.isfinite(distance)
             else '无法计算')
    return f'CAD 检查未通过：{where}的{pair}模型间隙为 {value}，路径要求大于 2.000 mm；尚未发送动作。'


def fixed_waist_preaction(arm_timing, measured_waist):
    """Keep the newly measured waist at every arm waypoint, with no turn tail."""
    values = [measured_waist[name] for name in WAIST_JOINTS]
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError('Measured fixed waist must contain two finite angles')
    trajectory = deepcopy(arm_timing['trajectory'])
    trajectory['joint_names'] = list(LEFT_JOINTS) + list(WAIST_JOINTS)
    for point in trajectory['points']:
        point['positions'].extend(values)
        point['velocities'], point['accelerations'], point['effort'] = [], [], []
    duration = arm_timing['actual_duration_s']
    return dict(status='prepared', trajectory=trajectory, trajectories=[trajectory],
                timing_valid=True, fits_backend_duration=True, execution_allowed=False,
                waist_path_geometry_verified=False, observation_target=None,
                waist_start=deepcopy(measured_waist), waist_target_rad=values[0],
                waist_pitch_rad=values[1], max_waist_speed_rad_s=0., max_waist_step_rad=0.,
                phase_durations_s=dict(arm=duration-FINAL_SETTLE_S, waist=0.),
                goal_durations_s=[duration], actual_duration_s=duration,
                total_actual_duration_s=duration, merged_actual_duration_s=duration,
                max_arm_speed_rad_s=arm_timing['max_segment_speed_rad_s'],
                relay_time_scale=TIME_SCALE, final_settle_per_goal_s=FINAL_SETTLE_S,
                max_goal_duration_s=arm_timing['max_duration_s'], waist_speed_limit_rad_s=WAIST_SPEED_RAD_S,
                split_reason=None, rejection_reason=None, control_handover_between_goals=False,
                seam_source='previous_nominal_command_endpoint',
                requires_each_goal_success_and_stop_recheck=True, smoothness_verified=False)


def prepare(path, *, require_review=True, preaction_mode=None):
    plan = json.loads(path.read_text())
    policy = plan.get('review_policy', 'cad_checked')
    if policy not in REVIEW_POLICIES:
        raise ValueError('未知预动作检查策略')
    supervised = policy == 'supervised_taught'
    if supervised and (plan.get('review_scope') != 'operator_supervised_replay'
                       or plan.get('cad_checked') is not False):
        raise ValueError('现场示教回放必须明确记录预动作 CAD 未执行')
    mode = validate_preaction_mode(plan.get('preaction_mode', 'with_waist'))
    if preaction_mode is not None and validate_preaction_mode(preaction_mode) != mode:
        raise ValueError('Requested preaction mode does not match the saved plan')
    checked = None
    if require_review and not supervised:
        checked = json.loads((path.parent / 'preaction_review_input_snapshot.json').read_text())
        if checked.get('plan') != plan:
            raise ValueError('CAD review does not match the current measured plan')
    expected_phase = 'supervised_taught_plan_available' if supervised else 'diagnostic_plan_available'
    if plan.get('phase') != expected_phase:
        raise ValueError('A complete measured-start plan is required')
    arm_timing = retime_left_arm_trajectory(plan['combined']['joint_trajectory'],
                                          max_duration_s=PREPARATION_MAX_DURATION_S)
    if arm_timing.get('trajectory') is None:
        raise ValueError('The checked continuous path does not fit the existing controller timing.')
    measured_waist = {name: plan['measured_state'][name] for name in WAIST_JOINTS}
    if mode == 'without_waist':
        timing = fixed_waist_preaction(arm_timing, measured_waist)
    else:
        baseline = json.loads((path.parent.parent / 'yesterday/config/conveyor_web_preset.json').read_text())
        timing = build_real_preaction(arm_timing['trajectory'],
            measured_waist=measured_waist, geometry=preparation_geometry(plan),
            observation_side=baseline['observation_side'], spawn_mode=baseline['spawn_mode'],
            public_spawn_config={'fixed_distance_from_left_end_m': .03},
            max_duration_s=PREPARATION_MAX_DURATION_S)
    timing = scale_preaction_timing(timing, plan.get('preaction_speed_scale', 1.))
    timing.update(preaction_mode=mode, waist_motion_requested=mode == 'with_waist',
                  review_policy=policy, cad_checked=bool(require_review and not supervised))
    if not timing.get('trajectories'):
        raise ValueError('The arm and waist preparation does not fit the controller timing.')
    if supervised:
        timing['joint_limit_review'] = validate_joint_limits(timing['trajectories'], load_joint_limits(ROOT))
    if require_review and not supervised:
        cad = json.loads((path.parent / 'preaction_review.json').read_text())
        if checked != dict(plan=plan, trajectories=timing['trajectories']):
            raise ValueError('CAD 检查与当前腰臂路径不一致；尚未发送动作。')
        if cad.get('complete') is not True:
            raise ValueError('CAD 路径检查尚未完成；尚未发送动作。')
        if not (cad.get('full_preaction_cad_queries_above_2mm') is True
                or reviewed_current_pose_departure(plan,cad)):
            raise ValueError(cad_rejection_message(cad))
    return plan, timing


def verify_start(sample, plan, trajectory):
    """Bind measured arms and frozen waist to the exact reviewed CAD input."""
    q = dict(zip(sample['name'], sample['position']))
    first = dict(zip(trajectory['joint_names'], trajectory['points'][0]['positions']))
    ref = plan['operator_confirmed_stationary_baseline']['right_joint_reference']
    error = max(abs(q[name]-first[name]) for name in LEFT_JOINTS)
    right_error = max(abs(q[name]-ref[name]) for name in RIGHT_JOINTS)
    waist_error = max(abs(q[name]-plan['measured_state'][name]) for name in WAIST_JOINTS)
    if max(error, right_error, waist_error) > .008:
        raise RuntimeError(f'实测姿态已改变，需要重新衔接规划：左臂 {error:.5f}，右臂 {right_error:.5f}，腰部 {waist_error:.5f} rad')
    return dict(start_sample=sample['metadata'], start_error_rad=error,
                fixed_right_error_rad=right_error, fixed_waist_error_rad=waist_error)


def verify_phase_transition(previous, following, live, prior_stop, sample):
    """Keep the same setpoints/owner between arm and waist; STOP wins."""
    if (previous['joint_names'] != following['joint_names']
            or previous['points'][-1]['positions'] != following['points'][0]['positions']):
        raise RuntimeError('预动作阶段接缝不连续，未继续转腰')
    if (live.get('backend_state') != 'ARMED'
            or (live.get('stop_status') or {}).get('request_id') != prior_stop):
        raise RuntimeError('已收到停止请求或控制不再就绪，未继续转腰')
    measured = dict(zip(sample['name'], sample['position']))
    target = dict(zip(following['joint_names'], following['points'][0]['positions']))
    error = max(abs(measured[name] - value) for name, value in target.items())
    if error > .10:
        raise RuntimeError(f'手臂预动作尚未粗到位：{error:.5f} rad，未继续转腰')
    return error


def populate_goal_trajectory(goal, trajectory):
    # Humble set_message_fields replaces entries of a supplied ROS-message
    # array in place. Keep the reviewed JSON path intact for the phase seam
    # and measured final-position checks after the real action completes.
    from rosidl_runtime_py.set_message import set_message_fields
    set_message_fields(goal.trajectory, deepcopy(trajectory))


def request_release(board, control, make_disable_request, wait_future):
    """One HTTP stop attempt; use original DISARM once if HTTP is unavailable."""
    try:
        return board.request('/conveyor/stop', {})
    except Exception as http_error:
        response = wait_future(control.call_async(make_disable_request()), 70)
        if response is None or not response.success:
            raise RuntimeError('原 DISARM 未确认：' + (response.message if response else '无响应')) from http_error
        return dict(accepted=True, via='legacy_set_control_false', message=response.message,
                    http_error=str(http_error), control_released=None)


def observation_hold_active(live, prior_stop):
    """STOP wins; lost feedback/publishing exits through the existing release."""
    if (live.get('backend_state') != 'ARMED'
            or (live.get('stop_status') or {}).get('request_id') != prior_stop):
        return False
    if live.get('feedback_fresh') is not True:
        raise RuntimeError('观察姿态保持期间真机反馈已过期，正在停止并释放控制')
    if live.get('command_writer_error'):
        raise RuntimeError('观察姿态保持发布异常：' + str(live['command_writer_error']))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--preaction-mode', type=validate_preaction_mode,
                        help='默认沿用保存计划的模式；旧计划为 with_waist')
    holding = parser.add_mutually_exclusive_group()
    holding.add_argument('--hold-after', action='store_true', help='完成后保持观察姿态，直到网页一键停止')
    holding.add_argument('--leave-holding', action='store_true', help='完成后保持原控制器 ARMED 并返回，供第二步继续')
    args = parser.parse_args()
    plan, timing = prepare(args.plan, require_review=args.execute, preaction_mode=args.preaction_mode)
    preaction_mode = validate_preaction_mode(plan.get('preaction_mode', 'with_waist'))
    run = args.plan.parent
    (run / 'first_step_timing.json').write_text(json.dumps(timing, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in timing.items() if k not in ('trajectory','trajectories','source_derivatives')}, ensure_ascii=False), flush=True)
    if not args.execute:
        return

    import rclpy
    from rclpy.action import ActionClient
    from control_msgs.action import FollowJointTrajectory
    from std_srvs.srv import SetBool
    from g1_move.hardware_control import BoardHTTPClient
    from g1_move.conveyor_joint_state import JointStateReader

    config = json.loads((ROOT / 'config/hardware.json').read_text())
    lift_reference = lift_reference_snapshot(config)
    board = BoardHTTPClient(config['forwarded_url'], ROOT / config['token_file'])
    reader = JointStateReader(board, lift_reference_m=lift_reference['lift_reference_m'])
    result = dict(stage='checking_measured_start', execute_requested=True,
                  user_supervised=True, motion_goals_submitted=0, physical_grasp_verified=False,
                  review_policy=plan.get('review_policy','cad_checked'),
                  review_scope=plan.get('review_scope','exact_preaction_cad'),
                  cad_checked=plan.get('review_policy','cad_checked') == 'cad_checked',
                  preaction_mode=preaction_mode, waist_motion_requested=preaction_mode == 'with_waist',
                  preaction_speed_scale=timing['preaction_speed_scale'],
                  planned_duration_s=timing['actual_duration_s'],
                  waist_motion_completed=False,
                  motion_scope=plan.get('motion_scope', 'arm_then_waist_preparation'), **lift_reference)
    waist_only = result['motion_scope'] == 'waist_only_current_arms_held'
    handle = None
    takeover_requested = False
    leave_holding_verified = False
    rclpy.init()
    node = rclpy.create_node('conveyor_supervised_first_step')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('收到终止请求')))

    def save(**changes):
        result.update(changes)
        result['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
        tmp = run / 'real_first_step.tmp'
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        tmp.replace(run / 'real_first_step.json')
        print(json.dumps(changes, ensure_ascii=False), flush=True)

    def read_fresh():
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                sample = reader.poll()
                if sample is not None:
                    return sample
            except ValueError:
                pass
            time.sleep(.03)
        raise RuntimeError('新鲜真机关节反馈不可用，未继续动作')

    def check_start():
        sample = read_fresh()
        save(**verify_start(sample, plan, timing['trajectories'][0]))
        return sample

    def wait_future(future, timeout):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
        if not future.done():
            raise TimeoutError('原轨迹通道等待超时')
        return future.result()

    try:
        save()
        check_start()
        before = board.request('/state/live')
        if before.get('backend_state') != 'DISARMED' or before.get('control_released') is not True:
            raise RuntimeError('现有控制尚未交还，拒绝重复接管')
        prior_stop = (before.get('stop_status') or {}).get('request_id')
        action = ActionClient(node, FollowJointTrajectory, '/conveyor_preparation_controller/follow_joint_trajectory')
        control = node.create_client(SetBool, '/g1_d/set_trajectory_control')
        require_trajectory_channel(action, control)
        save(stage='taking_control')
        takeover_requested = True
        armed = wait_future(control.call_async(SetBool.Request(data=True)), 45)
        if armed is None or not armed.success:
            raise RuntimeError('原控制器接管失败：' + (armed.message if armed else '无响应'))
        check_start()
        live = board.request('/state/live')
        if (live.get('backend_state') != 'ARMED'
                or (live.get('stop_status') or {}).get('request_id') != prior_stop):
            raise RuntimeError('已收到停止请求或控制不再就绪，未提交轨迹')
        started = time.monotonic()
        for index, trajectory in enumerate(timing['trajectories']):
            if index:
                sample = read_fresh()
                live = board.request('/state/live')
                verify_phase_transition(timing['trajectories'][index-1], trajectory,
                                        live, prior_stop, sample)
            goal = FollowJointTrajectory.Goal()
            populate_goal_trajectory(goal, trajectory)
            save(stage='orienting' if index or waist_only else 'executing_preaction',
                 motion_goals_submitted=index+1, planned_goals=len(timing['trajectories']))
            handle = wait_future(action.send_goal_async(goal), 5)
            if handle is None or not handle.accepted:
                raise RuntimeError('原轨迹转发器拒绝本次路径')
            future = handle.get_result_async()
            deadline = time.monotonic() + PREPARATION_MAX_DURATION_S + 30.
            last_progress = 0.
            while not future.done():
                if time.monotonic() >= deadline:
                    raise TimeoutError('本次预动作未在原轨迹与到位窗口内完成')
                rclpy.spin_once(node, timeout_sec=.05)
                elapsed = time.monotonic()-started
                if elapsed-last_progress >= 5:
                    live = board.request('/state/live')
                    save(elapsed_s=round(elapsed,2), controller_state=live.get('backend_state'),
                         active_goal_id=live.get('active_goal_id'))
                    last_progress = elapsed
            wrapped = future.result()
            if wrapped is None or wrapped.result.error_code != 0:
                raise RuntimeError('预动作未完成：' + (wrapped.result.error_string if wrapped else '无结果'))
        final = read_fresh()
        q = dict(zip(final['name'],final['position']))
        last = timing['trajectories'][-1]
        target = dict(zip(last['joint_names'],last['points'][-1]['positions']))
        error = max(abs(q[name]-target[name]) for name in last['joint_names'])
        if error > .10:
            raise RuntimeError(f'预动作实测终点误差 {error:.5f} rad 未通过原终点检查')
        save(stage='waist_verification_completed' if waist_only else 'preaction_completed',
             completed=True, full_preaction_completed=not waist_only, final_error_rad=error,
             waist_motion_completed=preaction_mode == 'with_waist',
             final_joint_positions=q, waist_target_rad=target['torso_Joint'],
             waist_measured_rad=q['torso_Joint'], camera_stage='watching_green_belt')
        if args.leave_holding:
            live = board.request('/state/live')
            if not observation_hold_active(live, prior_stop) or live.get('active_goal_id'):
                raise RuntimeError('控制已停止或仍有活动轨迹，未交接第二步保持状态')
            save(stage='watching_green_belt', holding_observation_pose=True,
                 controller_state='ARMED', control_released=False,
                 nominal_joint_positions=target, control_cycle_stop_id=prior_stop)
            leave_holding_verified = True
        if args.hold_after:
            save(stage='watching_green_belt', holding_observation_pose=True)
            while True:
                rclpy.spin_once(node, timeout_sec=.1)
                live = board.request('/state/live')
                if not observation_hold_active(live, prior_stop):
                    save(stage='observation_stopped', holding_observation_pose=False)
                    break
                time.sleep(.4)
    except BaseException as exc:
        leave_holding_verified = False
        save(stage='stopped', completed=False, holding_observation_pose=False, error=str(exc))
        if handle is not None and handle.accepted:
            handle.cancel_goal_async()
        raise
    finally:
        if takeover_requested and not leave_holding_verified:
            try:
                stopped = request_release(board, control, lambda: SetBool.Request(data=False), wait_future)
                save(stop_request=stopped)
                deadline = time.monotonic()+65
                while time.monotonic() < deadline:
                    live = board.request('/state/live')
                    save(control_released=live.get('control_released'), controller_state=live.get('backend_state'))
                    if live.get('control_released') is True:
                        break
                    if (live.get('stop_status') or {}).get('error'):
                        save(release_error=live['stop_status']['error'])
                        break
                    time.sleep(1)
            except Exception as exc:
                save(release_error=str(exc), control_released=False)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
