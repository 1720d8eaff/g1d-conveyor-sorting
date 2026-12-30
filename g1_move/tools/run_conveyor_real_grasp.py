#!/usr/bin/env python3
"""Two-phase original AnyGrasp grasp cycle. Default only plans and audits.

--execute loads the exact saved plan, waits for the parent's fresh visual
handshake, then uses the existing left-arm relay and RH56H1 stage once.
No ARM, cached AnyGrasp topic, interactive approval or automatic motion retry.
"""
import argparse
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT.parent / 'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/pipeline'
sys.path.insert(0, str(ROOT/'src'))
from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS, UPPER_JOINTS
from g1_move.conveyor_real_timing import retime_left_arm_trajectory
from g1_move.conveyor_hardware_preaction import CAD_PYTHON


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def finite_vector(value, size):
    return (isinstance(value, list) and len(value) == size and
            all(type(v) in (int, float) and math.isfinite(v) for v in value))


def target_binding(value):
    if (value.get('status') != 'ready' or
            value.get('source_mode') not in ('real_rgbd_anygrasp_legacy_taught_mapping',
                                            'real_rgbd_anygrasp_taught_reference_se3') or
            value.get('geometric_fallback_used') is not False):
        raise ValueError('需要真实 RGBD + AnyGrasp 的 ready 目标，不允许几何回退')
    session, seq = value.get('source_session'), value.get('seq')
    if (not isinstance(session, str) or not session or type(seq) is not int or seq < 0
            or value.get('sample_id') != f'{session}:{seq}'):
        raise ValueError('目标源帧身份无效')
    tcp = value.get('tcp_target_torso') or {}
    width = value.get('object_width_m')
    if (tcp.get('frame_id') != 'torso_link' or tcp.get('tcp_link') != 'left_grasp_tcp'
            or not finite_vector(tcp.get('position_m'), 3)
            or not finite_vector(tcp.get('quaternion_xyzw'), 4)
            or abs(sum(x*x for x in tcp['quaternion_xyzw'])-1.) > 1e-5
            or type(width) not in (int, float) or not math.isfinite(width)
            or not .025 <= width <= .078):
        raise ValueError('目标 TCP 或原 RH56H1 物体宽度无效')
    keys = ('source_mode', 'source_session', 'seq', 'sample_id', 'request_id',
            'request_path', 'network_result_path', 'tcp_target_torso', 'object_width_m')
    if any(not isinstance(value.get(k), str) or not value[k]
           for k in ('request_id', 'request_path', 'network_result_path')):
        raise ValueError('网络目标缺少请求/结果来源')
    # Bind visual color with the exact selected frame, while accepting legacy
    # grasp-only records that predate color sorting as explicitly unknown.
    color = value.get('object_color', 'unknown')
    if color not in ('yellow', 'green', 'unknown'):
        raise ValueError('目标颜色无效')
    return deepcopy({**{k: value[k] for k in keys}, 'object_color': color})


def prepend_nominal_bridge(trajectory, nominal):
    result = deepcopy(trajectory)
    names = result.get('joint_names')
    if names != LEFT_JOINTS or len(result.get('points', [])) < 2:
        raise ValueError('需要原左臂七轴规划')
    first = result['points'][0]
    start = [nominal.get(n) for n in names]
    actual = first.get('positions')
    if (not finite_vector(start, 7) or not finite_vector(actual, 7)
            or first.get('time_from_start') != dict(sec=0, nanosec=0)):
        raise ValueError('名义命令与实测规划起点无效')
    delta = max(abs(a-b) for a,b in zip(start, actual))
    if delta > .10:
        raise ValueError('上一名义命令与实测偏差超过原预动作粗到位范围，需要重新衔接')
    if delta > 0:
        count = max(1, math.ceil(delta/.02))
        duration = math.ceil(delta/(.15*5.4)*1e9)
        prefix = []
        for index in range(count+1):
            sec, nanosec = divmod(duration*index//count, 1_000_000_000)
            prefix.append(dict(positions=[a+(b-a)*index/count for a,b in zip(start,actual)],
                               velocities=[], accelerations=[], effort=[],
                               time_from_start=dict(sec=sec,nanosec=nanosec)))
        # Keep the exact measured endpoint and every later planner position.
        prefix[-1]['positions'] = list(actual)
        for point in result['points'][1:]:
            stamp = point['time_from_start']
            sec, nanosec = divmod(stamp['sec']*1_000_000_000+stamp['nanosec']+duration,1_000_000_000)
            point['time_from_start'] = dict(sec=sec,nanosec=nanosec)
            prefix.append(point)
        result['points'] = prefix
    timing = retime_left_arm_trajectory(result)
    if timing.get('trajectory') is None:
        raise ValueError('接近含名义命令衔接超过原60秒限制，未拆分或截断')
    return timing


def visual_validation_ok(value, target, *, ready_id, ready_at, now, previous_sample_id=None):
    if not isinstance(value, dict):
        return False
    stamp, shift = value.get('observed_at_unix_s'), value.get('object_shift_m')
    sample = value.get('sample_id')
    def sequence(identity):
        prefix=target['source_session']+':'
        if not isinstance(identity,str) or not identity.startswith(prefix):return None
        suffix=identity[len(prefix):]
        if not suffix.isascii() or not suffix.isdecimal():return None
        number=int(suffix)
        return number if str(number)==suffix else None
    seq=sequence(sample)
    previous_seq=target['seq'] if previous_sample_id is None else sequence(previous_sample_id)
    return (value.get('ready_id') == ready_id and value.get('confirmed') is True
            and value.get('source_session') == target['source_session']
            and seq is not None and previous_seq is not None and seq>max(target['seq'],previous_seq)
            and type(stamp) in (int,float) and math.isfinite(stamp)
            and ready_at <= stamp <= now and now-stamp <= 1.
            and type(shift) in (int,float) and math.isfinite(shift) and 0 <= shift <= .01)


class NeedsObservation(RuntimeError):
    pass


def planning_ik_no_solution(exc):
    """Only the original planner's two explicit, side-effect-free IK misses.

    Anchoring prevents a path/CAD/control error that merely quotes an earlier
    IK failure from being classified as a new observation request.
    """
    code = r'(FINAL_GRASP_IK_NO_SOLUTION|TOP_DOWN_OVERHEAD_IK_NO_SOLUTION)'
    number = r'-?\d+(?:\.\d+)?'
    match = re.fullmatch(code, str(exc)) or re.fullmatch(
        r'AnyGrasp抓取规划失败：'+code+r' with left_wrist_yaw_joint in \['
        +number+r', '+number+r'\]rad', str(exc))
    return match.group(1) if isinstance(exc, RuntimeError) and match else None


def validate_start_positions(actual, nominal, prepared_initial, planned_start=None):
    reference=planned_start if planned_start is not None else prepared_initial
    frozen=UPPER_JOINTS if planned_start is not None else RIGHT_JOINTS
    if (not finite_vector([actual.get(n) for n in UPPER_JOINTS],len(UPPER_JOINTS))
            or not finite_vector([reference.get(n) for n in frozen],len(frozen))
            or any(abs(actual[n]-reference[n])>.008 for n in frozen)):
        raise RuntimeError('实测起点或冻结右臂改变，需要重新规划')
    # The unchanged PD writer may hold a stable measured pose away from its
    # setpoint. Accept only the original preparation's coarse endpoint bound;
    # execution still binds every joint to this plan's measured start above.
    if (not finite_vector([nominal.get(n) for n in WAIST_JOINTS],len(WAIST_JOINTS))
            or any(abs(actual[n]-nominal[n])>.10 for n in WAIST_JOINTS)):
        raise RuntimeError('实测腰与上一保持命令超过原预动作粗到位范围')


def validate_measured_waist(actual, reference):
    if (not finite_vector([actual.get(n) for n in WAIST_JOINTS],len(WAIST_JOINTS))
            or not finite_vector([reference.get(n) for n in WAIST_JOINTS],len(WAIST_JOINTS))
            or any(abs(actual[n]-reference[n])>.008 for n in WAIST_JOINTS)):
        raise RuntimeError('实测腰相对本次规划姿态漂移，需要停止并重新规划')


def execute_cycle(io):
    """No physical side effect is allowed before the relevant visual handshake."""
    hand_commands=0
    try:
        io.check_start()
        io.read_hand()
        if not io.validate_visual('before_preopen'):
            return dict(status='needs_new_observation',completed=False,hand_commands_sent=0,
                        motion_goals_submitted=0,physical_grasp_verified=False)
        io.preopen()
        hand_commands=1
        io.read_hand()
        if not io.validate_visual('before_approach'):
            return dict(status='needs_new_observation',completed=False,hand_commands_sent=1,
                        motion_goals_submitted=0,physical_grasp_verified=False)
        io.check_start()
        io.execute_arm('approach')
        io.check_endpoint('approach')
        io.close()
        io.read_hand()
        io.execute_arm('lift')
        io.check_endpoint('lift')
        return dict(status='completed',completed=True,hand_commands_sent=2,motion_goals_submitted=2,
                    holding_observation_pose=True,control_released=False,physical_grasp_verified=False,
                    lift_command_m=.05)
    except NeedsObservation as exc:
        return dict(status='needs_new_observation',completed=False,reason=str(exc),
                    hand_commands_sent=hand_commands,motion_goals_submitted=0,physical_grasp_verified=False)
    except BaseException as exc:
        try:
            io.stop()
        except Exception as stop_error:
            raise RuntimeError(f'{exc}；原停止交接未确认：{stop_error}') from exc
        raise


def load_prepared(run):
    from g1_move.conveyor_preaction_mode import validate_preaction_mode

    record = load(run/'real_first_step.json')
    if (record.get('completed') is not True or record.get('full_preaction_completed') is not True
            or record.get('holding_observation_pose') is not True
            or record.get('control_released') is not False or record.get('controller_state') != 'ARMED'
            or record.get('motion_scope') == 'waist_only_current_arms_held'):
        raise ValueError('第二步需要本次完整第一步完成且原控制器保持，waist-only 不可替代')
    record_mode = validate_preaction_mode(record.get('preaction_mode', 'with_waist'))
    nominal = record.get('nominal_joint_positions') or {}
    if set(nominal) != set(LEFT_JOINTS+WAIST_JOINTS) or not finite_vector(list(nominal.values()),9):
        raise ValueError('缺少完整上一名义九轴命令，不能从实测值跳写')
    spec = importlib.util.spec_from_file_location('conveyor_grasp_first_step',ROOT/'tools/run_conveyor_real_first_step.py')
    first = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(first)
    plan, timing = first.prepare(run/'moveit_preaction_plan.json',require_review=True)
    plan_mode = validate_preaction_mode(plan.get('preaction_mode', 'with_waist'))
    if record_mode != plan_mode:
        raise ValueError('预动作结果模式与已审计规划模式不一致')
    last = timing['trajectories'][-1]
    if nominal != dict(zip(last['joint_names'],last['points'][-1]['positions'])):
        raise ValueError('上一保持命令不匹配完整第一步审计路径')
    return record, plan, first


def with_waist(trajectory, measured_waist):
    """Expand seven-axis commands for CAD only; never submit this model path."""
    result = deepcopy(trajectory)
    result['joint_names'] = LEFT_JOINTS+WAIST_JOINTS
    for point in result['points']:
        point['positions'] += [measured_waist[n] for n in WAIST_JOINTS]
        for name in ('velocities','accelerations','effort'):
            point[name] = []
    return result


def build_cad_context(prepared_plan,sample,trajectories,nominal,lift_reference):
    measured=dict(zip(sample['name'],sample['position']))
    validate_start_positions(measured,nominal,measured)
    command_waist={n:nominal[n] for n in WAIST_JOINTS}
    measured_waist={n:measured[n] for n in WAIST_JOINTS}
    scope='seven_axis_motion_with_fixed_measured_waist'
    cad_plan=deepcopy(prepared_plan)
    cad_plan.pop('outward_departure',None)
    cad_plan.update(measured_state=deepcopy(measured),
                    measured_state_provenance=deepcopy(sample['metadata']),
                    waist_command_reference=deepcopy(command_waist),
                    waist_measured_reference=deepcopy(measured_waist),
                    cad_geometry_scope=scope,
                    alignment=dict(joint_trajectory=deepcopy(trajectories['approach'])),
                    combined=dict(joint_trajectory=deepcopy(trajectories['approach'])))
    cad_plan.update(deepcopy(lift_reference))
    return dict(measured_state=measured,measured_state_provenance=deepcopy(sample['metadata']),
                waist_command_reference=command_waist,waist_measured_reference=measured_waist,
                cad_geometry_scope=scope,cad_plan=cad_plan,
                cad_trajectories=[with_waist(trajectories[name],measured_waist)
                                  for name in ('approach','lift')])


class RealIO:
    def __init__(self, args, record, prepared_plan, first):
        # ROS and predecessor pipeline imports occur only after explicit CLI
        # mode selection and complete local input validation.
        cfg=load(ROOT/'config/hardware.json')
        self.lift_reference=first.lift_reference_snapshot(cfg)
        os.environ['G1D_RUN_DIR'] = str(args.run)
        sys.path.insert(0,str(PIPELINE))
        import rclpy
        import execute_left_taught_then_anygrasp as pipeline
        from rclpy.action import ActionClient
        from control_msgs.action import FollowJointTrajectory
        from std_srvs.srv import SetBool
        from g1_move.hardware_control import BoardHTTPClient
        from g1_move.conveyor_joint_state import JointStateReader
        self.args,self.record,self.prepared_plan,self.first=args,record,prepared_plan,first
        self.rclpy,self.pipeline,self.action_type,self.set_bool=rclpy,pipeline,FollowJointTrajectory,SetBool
        rclpy.init()
        self.node=pipeline.TaughtThenAnyGrasp()
        self.board=BoardHTTPClient(cfg['forwarded_url'],ROOT/cfg['token_file'])
        self.reader=JointStateReader(self.board,lift_reference_m=self.lift_reference['lift_reference_m'])
        self.action=ActionClient(self.node,FollowJointTrajectory,'/left_arm_controller/follow_joint_trajectory')
        self.control=self.node.create_client(SetBool,'/g1_d/set_trajectory_control')
        self.handle=None
        self.plan=None
        self.events=[]
        self.gripper=None
        self.last_validation=None
        self.stopped=False

    def event(self, stage, **fields):
        item=dict(stage=stage,at_unix_s=time.time(),**fields)
        if self.last_validation:
            item['visual_validation_age_s']=time.time()-self.last_validation['observed_at_unix_s']
        self.events.append(item)
        save(self.args.run/'real_grasp_progress.json',item)

    def fresh(self):
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            try:
                sample=self.reader.poll()
                if sample is not None:return sample
            except ValueError:pass
            self.rclpy.spin_once(self.node,timeout_sec=.03)
        raise RuntimeError('缺少新鲜真实关节反馈')

    def current_control(self):
        live=self.board.request('/state/live')
        if (live.get('backend_state')!='ARMED' or live.get('feedback_fresh') is not True
                or live.get('command_writer_error') or live.get('active_goal_id')
                or (live.get('stop_status') or {}).get('request_id')!=self.record.get('control_cycle_stop_id')):
            raise RuntimeError('原保持控制周期已改变、停止或存在其他活动轨迹')
        return live

    def joint_state(self,sample):
        from sensor_msgs.msg import JointState
        result=JointState(name=list(sample['name']),position=list(sample['position']),velocity=list(sample['velocity']))
        result.header.stamp=self.node.get_clock().now().to_msg()
        for side in ('left','right'):
            for digit,count in (('index',2),('middle',2),('thumb',3)):
                for index in range(count):
                    result.name.append(f'{side}_hand_{digit}_{index}_joint')
                    result.position.append(0.)
                    result.velocity.append(0.)
        return result

    def check_start(self):
        self.current_control()
        sample=self.fresh()
        q=dict(zip(sample['name'],sample['position']))
        validate_start_positions(q,self.record['nominal_joint_positions'],self.prepared_plan['measured_state'],
                                 self.plan['measured_state'] if self.plan else None)
        return sample

    def check_waist(self):
        sample=self.fresh()
        validate_measured_waist(dict(zip(sample['name'],sample['position'])),
                                self.plan['waist_measured_reference'])

    def wait(self,future,timeout,*,monitor_waist=False):
        deadline=time.monotonic()+timeout
        next_check=0.
        while not future.done() and time.monotonic()<deadline:
            if monitor_waist and time.monotonic()>=next_check:
                self.check_waist()
                next_check=time.monotonic()+.10
            self.rclpy.spin_once(self.node,timeout_sec=.05)
        if not future.done():raise TimeoutError('原控制接口等待超时')
        if monitor_waist:self.check_waist()
        return future.result()

    def read_hand(self):
        command=['/usr/bin/python3',str(ROOT/'tools/read_conveyor_hand_state.py'),
                 '--ssh-socket','/tmp/g1d-real-debug-20261026.sock',
                 '--host','unitree@192.168.123.164','--timeout','6','--max-age','0.5']
        reply=subprocess.run(command,capture_output=True,text=True,timeout=15)
        value=json.loads(reply.stdout.strip().splitlines()[-1])
        if reply.returncode or value.get('ready') is not True:
            raise RuntimeError('原手部真实反馈不可用：'+str(value.get('error')))
        self.event('hand_feedback',feedback=value)
        return value

    def validate_visual(self, stage):
        ready_id=uuid4().hex
        ready_at=time.time()
        save(self.args.run/'awaiting_visual_validation.json',dict(ready_id=ready_id,stage=stage,
             ready_at_unix_s=ready_at,source_session=self.plan['target']['source_session'],
             source_sample_id=self.plan['target']['sample_id']))
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            path=self.args.run/'latest_visual_validation.json'
            try:value=load(path)
            except (FileNotFoundError,json.JSONDecodeError):value={}
            if value.get('ready_id')==ready_id:
                if visual_validation_ok(value,self.plan['target'],ready_id=ready_id,ready_at=ready_at,now=time.time(),
                                        previous_sample_id=self.last_validation.get('sample_id') if self.last_validation else None):
                    self.last_validation=value
                    return True
                return False
            self.rclpy.spin_once(self.node,timeout_sec=.05)
        return False

    def preopen(self):
        self.current_control()
        if not self.last_validation or time.time()-self.last_validation['observed_at_unix_s']>1.:
            raise NeedsObservation('视觉确认在张手前过期')
        self.event('preopen')
        self.gripper.preopen()

    def close(self):
        self.current_control()
        self.event('close_command')
        self.gripper.close()

    def execute_arm(self,name):
        self.current_control()
        if not self.action.wait_for_server(timeout_sec=5):raise RuntimeError('原左臂轨迹接口不可用')
        self.check_waist()
        if name=='approach' and (not self.last_validation or time.time()-self.last_validation['observed_at_unix_s']>1.):
            raise NeedsObservation('视觉确认在接近前过期')
        goal=self.action_type.Goal()
        self.first.populate_goal_trajectory(goal,self.plan['trajectories'][name])
        self.event(name)
        self.handle=self.wait(self.action.send_goal_async(goal),5)
        if self.handle is None or not self.handle.accepted:raise RuntimeError('原左臂接口拒绝轨迹')
        wrapped=self.wait(self.handle.get_result_async(),75,monitor_waist=True)
        if wrapped is None or wrapped.result.error_code!=0 or getattr(wrapped,'status',4)!=4:
            raise RuntimeError('原左臂轨迹未成功：'+(wrapped.result.error_string if wrapped else '无响应'))

    def check_endpoint(self,name):
        sample=self.fresh()
        q=dict(zip(sample['name'],sample['position']))
        validate_measured_waist(q,self.plan['waist_measured_reference'])
        target=self.plan['trajectories'][name]['points'][-1]['positions']
        error=max(abs(q[n]-v) for n,v in zip(LEFT_JOINTS,target))
        self.event(name+'_endpoint',maximum_error_rad=error,measured_sample=sample['metadata'])
        if error>self.pipeline.GRASP_ENDPOINT_TOLERANCE_RAD:
            raise RuntimeError(f'原抓取实测终点容差未通过：{error:.6f} rad')

    def stop(self):
        if self.stopped:return
        self.stopped=True
        if self.handle is not None and self.handle.accepted:self.handle.cancel_goal_async()
        release=self.first.request_release(self.board,self.control,lambda:self.set_bool.Request(data=False),self.wait)
        self.event('stopped',stop_request=release)

    def shutdown(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def checked_cad(run,packet):
    snapshot=load(run/'preaction_review_input_snapshot.json')
    review=load(run/'preaction_review.json')
    expected=dict(plan=packet['cad_plan'],trajectories=packet['cad_trajectories'])
    nominal=packet['prepared_record']['nominal_joint_positions']
    measured=packet['measured_state']
    command_waist={n:nominal[n] for n in WAIST_JOINTS}
    measured_waist={n:measured[n] for n in WAIST_JOINTS}
    scope='seven_axis_motion_with_fixed_measured_waist'
    if (packet.get('waist_command_reference')!=command_waist
            or packet.get('waist_measured_reference')!=measured_waist
            or packet.get('cad_geometry_scope')!=scope
            or packet['cad_plan'].get('measured_state')!=measured
            or packet['cad_plan'].get('measured_state_provenance')!=packet['measured_state_provenance']
            or packet['cad_plan'].get('waist_command_reference')!=command_waist
            or packet['cad_plan'].get('waist_measured_reference')!=measured_waist
            or packet['cad_plan'].get('cad_geometry_scope')!=scope):
        raise ValueError('CAD 腰部命令、实测参考或模型范围不匹配')
    try:validate_start_positions(measured,nominal,measured)
    except RuntimeError as exc:raise ValueError('CAD 腰部实测参考无效：'+str(exc)) from exc
    executable=[packet['trajectories'][name] for name in ('approach','lift')]
    derived=[with_waist(trajectory,measured_waist) for trajectory in executable]
    if derived!=packet['cad_trajectories']:
        raise ValueError('实际执行轨迹与 CAD 轨迹不一致')
    if (executable[0]['points'][0]['positions']!=[nominal[n] for n in LEFT_JOINTS]
            or executable[0]['points'][-1]['positions']!=executable[1]['points'][0]['positions']):
        raise ValueError('CAD 路径未保持上一名义命令或抬升接缝')
    for trajectory in executable:
        timing=retime_left_arm_trajectory(trajectory)
        if (timing.get('trajectory') is None or
                [p['time_from_start'] for p in timing['trajectory']['points']]!=
                [p['time_from_start'] for p in trajectory['points']]):
            raise ValueError('CAD 路径时长或原限速复验失败')
    if (snapshot!=expected or review.get('complete') is not True
            or review.get('full_preaction_cad_queries_above_2mm') is not True):
        raise ValueError('本次接缝、接近及抬升的精确 CAD 审计未通过')


def make_plan(io,target):
    import anygrasp_segment as approach
    import execute_full_taught_to_anygrasp_continuous as full
    from geometry_msgs.msg import PoseStamped
    from moveit_msgs.msg import RobotTrajectory
    from rosidl_runtime_py.convert import message_to_ordereddict
    from rosidl_runtime_py.set_message import set_message_fields
    if full.POST_GRASP_LIFT_M!=.05:raise ValueError('原抬升配置必须保持5cm')
    sample=io.check_start()
    measured=io.joint_state(sample)
    pose=PoseStamped()
    pose.header.frame_id='torso_link'
    pose.header.stamp=io.node.get_clock().now().to_msg()
    pose.pose.position.x,pose.pose.position.y,pose.pose.position.z=target['tcp_target_torso']['position_m']
    pose.pose.orientation.x,pose.pose.orientation.y,pose.pose.orientation.z,pose.pose.orientation.w=target['tcp_target_torso']['quaternion_xyzw']
    # A reachable grasp whose departure fails is not a complete solution.
    # Backtrack inside the candidate loop before paying for the connector.
    def validate_departure(descent, _selected_target):
        full.plan_post_grasp_lift(io.node, measured, descent)
    planned=approach.plan_low_detour_top_down(io.node,measured,measured,pose,
        continuation_validator=validate_departure)[0]
    timing=prepend_nominal_bridge(dict(message_to_ordereddict(planned.joint_trajectory)),io.record['nominal_joint_positions'])
    main=RobotTrajectory()
    set_message_fields(main.joint_trajectory,deepcopy(timing['trajectory']))
    io.node.validate_path_shape(main.joint_trajectory,'nominal bridge and live AnyGrasp approach')
    io.node.validate_path_collisions(main.joint_trajectory,measured,'nominal bridge and live AnyGrasp approach')
    lift,_,lift_metadata=full.plan_post_grasp_lift(io.node,measured,main)
    lift_timing=retime_left_arm_trajectory(dict(message_to_ordereddict(lift.joint_trajectory)))
    if lift_timing.get('trajectory') is None:raise ValueError('原5cm抬升超过60秒限制')
    trajectories=dict(approach=timing['trajectory'],lift=lift_timing['trajectory'])
    if trajectories['approach']['points'][-1]['positions']!=trajectories['lift']['points'][0]['positions']:
        raise ValueError('接近到抬升名义命令接缝不一致')
    context=build_cad_context(io.prepared_plan,sample,trajectories,
                              io.record['nominal_joint_positions'],io.lift_reference)
    packet=dict(schema_version=1,status='planned',target=target,prepared_run=str(io.args.prepared_run),
        prepared_record=io.record,trajectories=trajectories,lift_metadata=lift_metadata,**context,
        timing={name:{k:v for k,v in value.items() if k not in ('trajectory','source_derivatives')}
                for name,value in [('approach',timing),('lift',lift_timing)]},
        physical_grasp_verified=False,hardware_commands_sent=0,**deepcopy(io.lift_reference))
    save(io.args.run/'moveit_preaction_plan.json',packet['cad_plan'])
    save(io.args.run/'cad_trajectories.json',packet['cad_trajectories'])
    command=[CAD_PYTHON,str(ROOT/'runs/hardware_baseline_20261026/waist_outward_preaction/audit_preaction_cad.py'),
             '--run',str(io.args.run),'--baseline',str(ROOT/'runs/hardware_baseline_20261026/yesterday'),
             '--trajectories',str(io.args.run/'cad_trajectories.json')]
    env=dict(os.environ,MUJOCO_GL='egl',PYTHONPATH=str(ROOT/'src'))
    with (io.args.run/'cad.log').open('w') as output:
        subprocess.run(command,env=env,stdout=output,stderr=subprocess.STDOUT,check=True,timeout=180)
    checked_cad(io.args.run,packet)
    save(io.args.run/'real_grasp_plan.json',packet)
    return packet


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--prepared-run',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    args.run=args.run.resolve();args.prepared_run=args.prepared_run.resolve()
    args.run.mkdir(parents=True,exist_ok=True)
    io=None
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt('收到取消请求')))
    try:
        target=target_binding(load(args.target))
        record,prepared_plan,first=load_prepared(args.prepared_run)
        packet=None
        if args.execute:
            packet=load(args.run/'real_grasp_plan.json')
            if (packet.get('target')!=target or packet.get('prepared_record')!=record
                    or packet.get('prepared_run')!=str(args.prepared_run)):
                raise ValueError('执行输入不再匹配本次精确规划')
            checked_cad(args.run,packet)
        elif (args.run/'real_grasp_plan.json').exists():
            raise ValueError('运行目录已有规划，禁止覆盖或复用旧目标')
        io=RealIO(args,record,prepared_plan,first)
        if args.execute:
            io.plan=packet
            from rh56h1_gripper_stage import RH56H1GripperStage
            io.gripper=RH56H1GripperStage(io.node,object_width_m=packet['target']['object_width_m'])
            result=execute_cycle(io)
        else:
            try:
                packet=make_plan(io,target)
                result=dict(status='planned',completed=False,hardware_commands_sent=0,physical_grasp_verified=False)
            except RuntimeError as exc:
                kind=planning_ik_no_solution(exc)
                if kind is None or io.events:
                    raise
                result=dict(status='needs_new_observation',reason_code='ik_no_solution',
                    planner_reason=kind,planner_diagnostic=str(exc),
                    reason='当前位置暂时无法规划抓取；保持预动作，请调整方块位置后放稳，检测到位置变化会自动重新规划',
                    completed=False,hardware_commands_sent=0,hand_commands_sent=0,
                    motion_goals_submitted=0,execution_allowed=False,physical_grasp_verified=False)
        result=dict(result,events=io.events)
        save(args.run/'real_grasp_result.json',result)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
        return 0
    except BaseException as exc:
        if args.execute and io is not None:
            try:io.stop()
            except Exception as stop_error:
                if io is not None:io.events.append(dict(stage='stop_failed',error=str(stop_error)))
        save(args.run/'real_grasp_result.json',dict(status='error',completed=False,error=str(exc),
            events=io.events if io else [],physical_grasp_verified=False))
        print(str(exc),file=sys.stderr,flush=True)
        return 1
    finally:
        if io is not None:io.shutdown()


if __name__=='__main__':
    raise SystemExit(main())
