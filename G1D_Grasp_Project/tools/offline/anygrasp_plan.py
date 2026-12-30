#!/usr/bin/python3
"""Review saved AnyGrasp targets with isolated MoveIt; no execution or scene approval."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cube_grasp.core import qmatrix
from graspnet_offline.path_checks import (LEFT_ARM_JOINTS, require_cartesian_complete, require_start_matches,
    prepare_taught_trajectory, merge_observed_world)
from tools.offline.full_plan import plan_taught_prelude
from tools.offline.anygrasp_scene import table_spec, table_specs, table_matrix, table_in_fixed_frame, verify_table_world, read_verified_tables
from graspnet_offline.planning import quaternion
from graspnet_offline.rh56h1_adapter import read, save, transform

LEFT = LEFT_ARM_JOINTS
NS = '/offline_graspnet'
MARGIN = .10
MAX_GRASP_SEGMENT_DETOUR_RAD = 1.20
FINAL_WRIST = tuple(map(math.radians, (-5., 5.)))
APPROACH_WRIST = tuple(map(math.radians, (-10., 30.)))
CALIBRATION = ROOT/'data/references/left_grasp_manual_teach_calibration_20260909.json'
TAUGHT = ROOT/'data/taught/g1_left_taught_motion.json'
TABLE = ROOT/'config/geometry/column_15cm_existing_tf_operator_confirmed.json'
RECORDED_START_SCHEMA = 'g1d_recorded_live_start_state_v1'
MEASURED_JOINT_NAMES = ('Yaw_Joint', 'torso_Joint', *LEFT,
    *(name.replace('left_', 'right_', 1) for name in LEFT))
ASSUMED_JOINT_NAMES = ('Left_Wheel_Joint', 'Right_Wheel_Joint', 'LZ_mt_Joint', 'LZ_it_Joint',
    *(side+'hand_'+joint for side in ('left_', 'right_') for joint in (
        'index_0_joint', 'index_1_joint', 'middle_0_joint', 'middle_1_joint',
        'thumb_0_joint', 'thumb_1_joint', 'thumb_2_joint')))


def guard(env=None):
    env = os.environ if env is None else env
    if env.get('ROS_DOMAIN_ID') != '91' or env.get('ROS_LOCALHOST_ONLY') != '1':
        raise RuntimeError('offline wrapper required: domain 91 and localhost only')


def positive_time(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(label+' must be a finite positive numeric timestamp')
    return float(value)


def validate_replay(report):
    if (report.get('execution_allowed') is not False or report.get('response_validated') is not True or
            report.get('grasp_returned') is not True):
        raise ValueError('a validated, successful saved inference result is required')
    mode = report.get('mode')
    if mode in ('service_replay', 'live_board_service_capture'):
        if report.get('service_response_received') is not True:
            raise ValueError('service replay lacks an actual received response')
        if mode == 'live_board_service_capture':
            evidence = report.get('capture_evidence')
            if not isinstance(evidence, dict):
                raise ValueError('live board capture requires capture_evidence')
            times = {name:positive_time(evidence.get(name), 'capture_evidence.'+name) for name in (
                'source_color_time', 'source_depth_time', 'receive_time', 'observed_unix_s')}
            if times['receive_time'] < max(times['source_color_time'], times['source_depth_time']):
                raise ValueError('capture receive_time predates source color/depth time')
    elif mode == 'offline_sdk_comparison':
        if report.get('model_inference_verified') is not True or report.get('service_response_received') is not False:
            raise ValueError('direct SDK inference must be verified and must not claim a service response')
        if report.get('selected_observed_cloud_checks', {}).get('offline_usable') is not True:
            raise ValueError('selected direct SDK grasp did not pass full observed cloud checks')
    else:
        raise ValueError('unsupported saved inference mode')
    if report.get('frame') != 'color_optical_frame' or report.get('units') != 'metres':
        raise ValueError('expected camera color optical frame in metres')
    response = report.get('response', {})
    if response.get('success') is not True or not np.isfinite(float(response.get('score', float('nan')))):
        raise ValueError('invalid model response')
    return transform(response.get('pose'))


def make_targets(report, camera, calibration):
    camera_grasp = validate_replay(report)
    if (calibration.get('artifact_type') != 'g1_left_grasp_manual_teach_calibration' or
            calibration.get('frame_id') != 'torso_link' or calibration.get('tcp_link') != 'left_grasp_tcp'):
        raise ValueError('unexpected historical calibration contract')
    source = np.asarray(calibration['source_anygrasp_position_m'], float)
    endpoint = np.asarray(calibration['endpoint_tcp_position_m_diagnostic'], float)
    offset = np.asarray(calibration['world_tcp_position_offset_m'], float)
    if (any(v.shape != (3,) for v in (source, endpoint, offset)) or
            not np.isfinite([source, endpoint, offset]).all() or
            not np.allclose(endpoint-source, offset, atol=1e-9, rtol=0)):
        raise ValueError('inconsistent historical world position offset')
    q = np.asarray(calibration['endpoint_tcp_quaternion_xyzw'], float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('invalid historical taught orientation')
    raw = transform(camera) @ camera_grasp
    mapping = np.eye(4); mapping[:3, :3] = [[1,0,0],[0,0,1],[0,-1,0]]
    candidate_a = raw @ mapping
    grasp = candidate_a.copy()
    grasp[:3, 3] += offset
    grasp[:3, :3] = qmatrix(q / np.linalg.norm(q))
    pre = grasp.copy(); pre[2, 3] += .05
    return dict(camera_grasp=camera_grasp, torso_raw=raw, candidate_a=candidate_a,
                grasp=transform(grasp), pregrasp=transform(pre))


def historical_targets(calibration):
    """Archived TCP control only; it is never labeled as new model inference."""
    grasp=np.eye(4)
    grasp[:3,3]=calibration['endpoint_tcp_position_m_diagnostic']
    grasp[:3,:3]=qmatrix(calibration['endpoint_tcp_quaternion_xyzw'])
    pre=grasp.copy();pre[2,3]+=.05
    return dict(grasp=transform(grasp),pregrasp=transform(pre))


def assumed_start(scene_state, metadata):
    if metadata.get('artifact_type') != 'g1_left_taught_motion' or metadata.get('joint_names') != LEFT:
        raise ValueError('invalid taught trajectory metadata')
    values = np.asarray(metadata['taught_end_positions_rad'], float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError('invalid taught endpoint')
    result = copy.deepcopy(scene_state)
    names = list(result.joint_state.name)
    if (len(set(names)) != len(names) or len(names) != len(result.joint_state.position) or
            not set(LEFT).issubset(names) or not np.isfinite(result.joint_state.position).all()):
        raise ValueError('isolated scene lacks complete finite joint state')
    for name, value in zip(LEFT, values):
        result.joint_state.position[names.index(name)] = float(value)
    return result


def recorded_start(scene_state, report):
    """Use a complete saved bridge snapshot; never treat its assumed joints as measured.

    The v1 report requires source/execution/capture fields, a complete ROS JointState
    dictionary, and the exact measured/assumed name sets declared above. Positions
    for bridge-assumed joints must remain zero. Extra report provenance is allowed;
    unknown JointState/header fields and unknown or missing joints are rejected.
    """
    if (not isinstance(report, dict) or report.get('schema') != RECORDED_START_SCHEMA or
            report.get('execution_allowed') is not False or
            report.get('source') != 'recorded_live_joint_states'):
        raise ValueError('invalid recorded live start-state report contract')
    captured = positive_time(report.get('captured_unix_s'), 'captured_unix_s')

    def names(value, label):
        if (not isinstance(value, (list, tuple)) or not value or
                any(not isinstance(name, str) or not name for name in value) or
                len(set(value)) != len(value)):
            raise ValueError(label+' must contain unique joint names')
        return list(value)

    measured = names(report.get('measured_joint_names'), 'measured_joint_names')
    assumed = names(report.get('assumed_joint_names'), 'assumed_joint_names')
    if (set(measured) != set(MEASURED_JOINT_NAMES) or set(assumed) != set(ASSUMED_JOINT_NAMES) or
            set(measured) & set(assumed)):
        raise ValueError('measured and assumed joints must match the bridge provenance partition')
    joint = report.get('joint_state')
    if not isinstance(joint, dict) or set(joint) != {'header','name','position','velocity','effort'}:
        raise ValueError('joint_state must be a complete ROS JointState dictionary')
    captured_names = names(joint['name'], 'joint_state.name')
    scene_names = names(list(scene_state.joint_state.name), 'scene joint names')
    expected = set(measured) | set(assumed)
    if set(captured_names) != expected or set(scene_names) != expected:
        raise ValueError('recorded state must exactly cover scene joints without missing or unknown names')

    vectors = {}
    for field in ('position', 'velocity', 'effort'):
        values = joint[field]
        allowed_lengths = (len(captured_names),) if field == 'position' else (0, len(captured_names))
        if (not isinstance(values, list) or len(values) not in allowed_lengths or
                any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
            raise ValueError('joint_state.'+field+' must contain a complete finite numeric vector or be optional empty')
        by_name = dict(zip(captured_names, values))
        vectors[field] = [float(by_name[name]) for name in scene_names] if values else []
    by_name = dict(zip(scene_names, vectors['position']))
    if any(by_name[name] != 0. for name in assumed):
        raise ValueError('bridge-assumed joint positions must be zero')
    header = joint['header']
    if not isinstance(header, dict) or set(header) != {'stamp','frame_id'} or not isinstance(header['frame_id'], str):
        raise ValueError('invalid ROS JointState header')
    stamp = header['stamp']
    if (not isinstance(stamp, dict) or set(stamp) != {'sec','nanosec'} or
            type(stamp['sec']) is not int or not -(2**31) <= stamp['sec'] < 2**31 or
            type(stamp['nanosec']) is not int or not 0 <= stamp['nanosec'] < 1_000_000_000):
        raise ValueError('invalid ROS JointState timestamp')

    result = copy.deepcopy(scene_state)
    for field, values in vectors.items():
        setattr(result.joint_state, field, values)
    result.joint_state.header.frame_id = header['frame_id']
    result.joint_state.header.stamp.sec = stamp['sec']
    result.joint_state.header.stamp.nanosec = stamp['nanosec']
    result.is_diff = False
    provenance = dict(schema=RECORDED_START_SCHEMA, source='recorded_live_joint_states',
        captured_unix_s=captured, is_current_live_state=False, fully_measured=False,
        contains_assumed_joints=True, measured_joint_names=measured, assumed_joint_names=assumed,
        assumed_position_policy='bridge_hardcoded_zero',
        freshness='recorded_snapshot_only_not_current_live_state')
    return result, provenance



def merge_ik_state(seed, answer):
    """Accept only the left-arm IK update, retaining the seed's full context."""
    vectors = []
    for label, state in (('seed', seed), ('answer', answer)):
        names = list(state.joint_state.name)
        positions = np.asarray(state.joint_state.position, float)
        if (len(set(names)) != len(names) or positions.shape != (len(names),) or
                not np.isfinite(positions).all() or not set(LEFT).issubset(names)):
            raise ValueError('invalid or incomplete IK '+label+' joint state')
        vectors.append(dict(zip(names, positions)))
    original, returned = vectors
    for name, value in returned.items():
        if name not in LEFT and (name not in original or
                not np.isclose(value, original[name], atol=1e-9, rtol=0)):
            raise ValueError('IK changed or introduced non-left joint: '+name)
    result = copy.deepcopy(seed)
    for index, name in enumerate(result.joint_state.name):
        if name in LEFT:
            result.joint_state.position[index] = float(returned[name])
    result.is_diff = False
    return result


def require_detour_limit(*trajectories):
    """Apply the legacy variation-minus-direct gate to one or joined stages."""
    positions = []
    for trajectory in trajectories:
        jt = trajectory.joint_trajectory
        names = list(jt.joint_names)
        if len(names) != len(LEFT) or set(names) != set(LEFT) or len(jt.points) < 2:
            raise ValueError('invalid left-arm trajectory for detour audit')
        order = [names.index(name) for name in LEFT]
        for point in jt.points:
            row = np.asarray(point.positions, float)
            if row.shape != (len(LEFT),) or not np.isfinite(row).all():
                raise ValueError('invalid trajectory positions for detour audit')
            positions.append(row[order])
    if len(positions) < 2:
        raise ValueError('detour audit requires a trajectory')
    positions = np.asarray(positions)
    variation = np.abs(np.diff(positions, axis=0)).sum(axis=0)
    direct = np.abs(positions[-1]-positions[0])
    detours = np.maximum(0., variation-direct)
    maximum = float(detours.max())
    if maximum > MAX_GRASP_SEGMENT_DETOUR_RAD+1e-8:
        raise ValueError(f'historical joint detour exceeds 1.20 rad: {maximum:.6f}')
    return dict(maximum_joint_detour_rad=maximum,
                joint_detours_rad={name:float(value) for name,value in zip(LEFT,detours)})


def validate_joints(names, positions, limits, wrist=None):
    names = list(names); values = np.asarray(positions, float)
    if len(names) != len(set(names)) or values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError('invalid joint vector')
    by_name = dict(zip(names, values))
    if not set(LEFT).issubset(by_name):
        raise ValueError('left-arm joints missing')
    margins = []
    for name in LEFT:
        lower, upper = limits[name]; value = by_name[name]
        margins.append(min(value-lower, upper-value))
    if min(margins) < MARGIN-1e-8:
        raise ValueError('joint limit margin below historical 0.10 rad')
    if wrist is not None and not wrist[0]-1e-6 <= by_name[LEFT[-1]] <= wrist[1]+1e-6:
        raise ValueError('wrist yaw outside historical constraint: '
                         f'{by_name[LEFT[-1]]:.6f} rad not in [{wrist[0]:.6f}, {wrist[1]:.6f}]')
    return float(min(margins))


def endpoint_metrics(actual, requested):
    actual = transform(actual); requested = transform(requested)
    position = float(np.linalg.norm(actual[:3, 3]-requested[:3, 3]))
    angle = math.acos(float(np.clip((np.trace(actual[:3,:3].T @ requested[:3,:3])-1)/2, -1, 1)))
    if position > .006 or angle > .06:
        raise ValueError(f'endpoint differs from requested TCP: {position:.6f} m, {angle:.6f} rad')
    return dict(endpoint_position_error_m=position, endpoint_rotation_error_rad=angle)


def audit_trajectory(trajectory, start, target, fk, state_valid, limits, wrist=APPROACH_WRIST, *, grasp_detour=True):
    jt = trajectory.joint_trajectory
    if (set(jt.joint_names) != set(LEFT) or len(jt.joint_names) != 7 or len(jt.points) < 2 or
            trajectory.multi_dof_joint_trajectory.points):
        raise ValueError('invalid left-arm trajectory')
    detour = require_detour_limit(trajectory) if grasp_detour else {}
    state = copy.deepcopy(start)
    indices = [state.joint_state.name.index(n) for n in jt.joint_names]
    previous = np.asarray([state.joint_state.position[i] for i in indices])
    require_start_matches(jt.joint_names, previous, jt.points[0].positions, tolerance=.005)
    checked = 0; margin = float('inf')
    for point in jt.points:
        current = np.asarray(point.positions, float)
        validate_joints(jt.joint_names, current, limits, wrist)
        steps = max(1, int(np.ceil(np.max(abs(current-previous))/.02)))
        if steps > 100:
            raise ValueError('unexpected large joint trajectory step')
        for a in np.linspace(0, 1, steps+1):
            values = previous+a*(current-previous)
            margin = min(margin, validate_joints(jt.joint_names, values, limits, wrist))
            for index, value in zip(indices, values): state.joint_state.position[index] = float(value)
            state_valid(state); checked += 1
        previous = current
    return state, dict(checked_states=checked, minimum_joint_limit_margin_rad=margin,
                       **detour, **endpoint_metrics(fk(state), target))


def joint_limits(urdf):
    result = {}
    for joint in ET.fromstring(urdf).findall('joint'):
        if joint.get('name') in LEFT:
            limit = joint.find('limit')
            if limit is None: raise ValueError('joint has no URDF limit')
            result[joint.get('name')] = (float(limit.get('lower')), float(limit.get('upper')))
    if set(result) != set(LEFT) or not np.isfinite(list(result.values())).all():
        raise ValueError('robot model joint limits missing/nonfinite')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-report', type=Path, nargs='+', default=[])
    parser.add_argument('--historical-reference', action='store_true', help='Include the archived TCP control; not model inference')
    parser.add_argument('--table-profile', type=Path, default=TABLE, help='Inherited geometry hypothesis; never current approval')
    parser.add_argument('--start-mode', choices=('full-prelude','taught-end'), default='full-prelude',
                        help='Default: synthetic isolated start, alignment and unchanged 245-point taught path')
    parser.add_argument('--start-state-report', type=Path,
                        help='Recorded live JointState report with explicit bridge assumptions; full-prelude only')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.replay_report and not args.historical_reference:
        parser.error('provide --replay-report and/or --historical-reference')
    if args.start_state_report and args.start_mode != 'full-prelude':
        parser.error('--start-state-report requires --start-mode full-prelude')
    guard()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = dict(schema='g1d_anygrasp_offline_plan_review_v2', execution_allowed=False,
        complete_grasp_validated=False, calibration_status='inherited_unverified',
        scene_status='inherited_table_profile_hypothesis_unverified_for_current_setup',
        collision_scope='robot_and_inherited_table_with_preserved_world_and_inherited_SRDF_allowances',
        input_grasp_source='explicit_per_candidate_provenance', robot_state_is_synthetic=True,
        robot_state_source=('isolated_scene_synthetic_start_with_taught_prelude' if args.start_mode=='full-prelude'
                            else 'isolated_scene_with_archived_taught_left_arm_endpoint'),
        start_mode=args.start_mode, full_path_planned=False,
        constraint_scope=dict(joint_margin_rad=MARGIN, final_wrist_yaw_deg=[-5,5],approach_wrist_yaw_deg=[-10,30],
            grasp_detour_rad=MAX_GRASP_SEGMENT_DETOUR_RAD,
            taught_prelude='unchanged recorded joints; collision, joint margins and seams audited; grasp wrist/detour bounds apply after taught endpoint'),
        pose_policy='0.3.13-live-position-taught-orientation',
        source_files=dict(camera=str(ROOT/'config/cube_grasp.json'),manual_calibration=str(CALIBRATION),taught_start=str(TAUGHT),table_profile=str(args.table_profile.resolve())),
        limitations=['Historical camera extrinsics and taught TCP correction are inherited and unverified.',
            'Table profile is an inherited hypothesis; no current scene, object, finger contact, retention or real-world collision approval.',
            'Synthetic robot start and inherited hand proxy are not current measured state or verified finger geometry.',
            'The original IK search is reused; other planning stages remain isolated adaptations. Finite IK failure alone is not proof of global unreachability.',
            'One saved result does not validate live target stability or timestamp freshness.'],
        candidates=[], status='running')
    node = None; original = None; apply = None
    prelude_paths=[]; prelude_starts=[]
    try:
        import rclpy
        from rclpy.node import Node
        from geometry_msgs.msg import Pose, PoseStamped
        from types import SimpleNamespace
        from moveit_msgs.msg import Constraints, JointConstraint, DisplayTrajectory, PlanningScene, CollisionObject, RobotTrajectory
        from trajectory_msgs.msg import JointTrajectory
        from shape_msgs.msg import SolidPrimitive
        from rclpy.serialization import deserialize_message
        from moveit_msgs.srv import (GetPlanningScene, GetPositionIK, GetPositionFK, GetStateValidity,
                                    GetMotionPlan, GetCartesianPath, ApplyPlanningScene)
        from rcl_interfaces.srv import GetParameters
        from rosidl_runtime_py.convert import message_to_ordereddict
        from tools.replay_anygrasp_pipeline import preserve_ros_environment
        # The original modules set live ROS environment variables at import.
        # Reuse their pure search functions without constructing an executor,
        # and restore the isolated environment before creating any ROS context.
        with preserve_ros_environment():
            sys.path.insert(0,str(ROOT/'laptop/pipeline'))
            try:
                import anygrasp_segment as legacy_segment
            finally:
                sys.path.pop(0)
        guard()
        rclpy.init(); node = Node('anygrasp_offline_plan_review')
        report['ik_search']=dict(source='original anygrasp_segment.collision_free_ik_candidates',
            base_seed_count=22,seed_reference='taught nominal endpoint; original manual endpoint extra seed',
            timeout_sec=legacy_segment.pipeline.IK_TIMEOUT_SEC,roll_relaxations_deg=[0.0],
            candidate_selection='ranked shortlist plus valid unique final-seed branches',
            domain_id=node.context.get_domain_id())
        def call(kind, suffix, request):
            client = node.create_client(kind, NS+suffix)
            try:
                if not client.wait_for_service(timeout_sec=5):
                    raise RuntimeError('isolated service unavailable: '+suffix)
                future = client.call_async(request)
                rclpy.spin_until_future_complete(node, future, timeout_sec=35)
                if not future.done() or future.result() is None:
                    raise RuntimeError('isolated service failed/timed out: '+suffix)
                return future.result()
            finally:
                node.destroy_client(client)
        values = call(GetParameters, '/move_group/get_parameters', GetParameters.Request(
            names=['allow_trajectory_execution','robot_description','robot_description_semantic'])).values
        if len(values) != 3 or values[0].type != 1 or values[0].bool_value:
            raise RuntimeError('MoveIt trajectory execution must be explicitly disabled')
        limits = joint_limits(values[1].string_value)
        model=ET.fromstring(values[1].string_value)
        root_links={link.get('name') for link in model.findall('link')}-{joint.find('child').get('link') for joint in model.findall('joint')}
        if len(root_links)!=1: raise ValueError('robot model must have one fixed root frame')
        fixed_frame=root_links.pop()
        save(args.output_dir/'robot_model.json', dict(urdf=values[1].string_value,srdf=values[2].string_value))
        def scene_read():
            request=GetPlanningScene.Request(); request.components.components=1023
            return call(GetPlanningScene,'/get_planning_scene',request).scene
        def apply(value):
            if not call(ApplyPlanningScene,'/apply_planning_scene',ApplyPlanningScene.Request(scene=value)).success:
                raise RuntimeError('isolated scene apply rejected')
        original=scene_read()
        if original.world.octomap.octomap.data or original.robot_state.attached_collision_objects:
            raise RuntimeError('isolated review requires no octomap or attached objects')
        metadata=read(TAUGHT); calibration=read(CALIBRATION)
        camera=read(ROOT/'config/cube_grasp.json')['T_torso_color_optical']
        if args.start_state_report:
            snapshot=read(args.start_state_report)
            start,provenance=recorded_start(original.robot_state,snapshot)
            report.update(robot_state_source='recorded_live_joint_states_with_bridge_assumptions',
                robot_state_is_synthetic=True, robot_state_is_fully_measured=False,
                robot_state_is_current_live=False, robot_state_contains_assumptions=True,
                start_state_provenance=provenance)
            report['source_files']['start_state_report']=str(args.start_state_report.resolve())
            report['limitations'][2]=('Robot start is a recorded snapshot, not the current live state; '
                'wheel, column and finger positions remain bridge assumptions and the hand proxy is unverified.')
            save(args.output_dir/'recorded_start_state_report.json',snapshot)
        else:
            start=(copy.deepcopy(original.robot_state) if args.start_mode=='full-prelude'
                   else assumed_start(original.robot_state,metadata))
        start.is_diff=False; initial_start=copy.deepcopy(start)
        save(args.output_dir/'original_scene.json',dict(message_to_ordereddict(original)))
        save(args.output_dir/'start_state.json',dict(message_to_ordereddict(start)))
        profile=read(args.table_profile); tables=table_specs(profile)
        report['table_assumption']=dict(profile_file=str(args.table_profile.resolve()),profile=profile,
            current_geometry_verified=False, status='inherited_profile_hypothesis',expected_tables=tables)
        report['manual_endpoint_is_only_ik_seed']=calibration['endpoint_positions_rad']
        report['recorded_start_left_arm_rad' if args.start_state_report else 'assumed_start_left_arm_rad']=[
            start.joint_state.position[start.joint_state.name.index(n)] for n in LEFT]
        report['robot_model_file']='robot_model.json'
        def pose(matrix):
            matrix = transform(matrix); p = Pose()
            p.position.x,p.position.y,p.position.z = map(float,matrix[:3,3])
            p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w = map(float,quaternion(matrix[:3,:3]))
            return p
        def pose_matrix(p):
            matrix = np.eye(4)
            matrix[:3,:3] = qmatrix([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w])
            matrix[:3,3] = [p.position.x,p.position.y,p.position.z]
            return matrix
        def fixed_fk(state,link):
            req = GetPositionFK.Request(); req.header.frame_id = fixed_frame
            req.fk_link_names = [link]; req.robot_state = state
            answer = call(GetPositionFK, '/compute_fk', req)
            if answer.error_code.val != 1 or len(answer.pose_stamped) != 1:
                raise RuntimeError('FK failed')
            return pose_matrix(answer.pose_stamped[0].pose)
        # Moving header frames may be resolved through the background TF state,
        # which differs from this saved RobotState. All requests use the URDF root.
        fixed_from_torso=fixed_fk(start,'torso_link')
        torso_from_fixed=np.linalg.inv(fixed_from_torso)
        report['frame_resolution']=dict(fixed_frame=fixed_frame,
            fixed_from_recorded_torso=fixed_from_torso.tolist(),
            source='FK of the complete planning start state in the fixed URDF root',
            nonleft_joints_held_fixed=True)
        def fk(state):
            return transform(torso_from_fixed@fixed_fk(state,'left_grasp_tcp'))
        def valid(state):
            answer = call(GetStateValidity, '/check_state_validity',
                          GetStateValidity.Request(robot_state=state,group_name='left_arm'))
            if not answer.valid:
                pairs = sorted({(c.contact_body_1,c.contact_body_2) for c in answer.contacts})
                raise RuntimeError('robot state invalid/collision: '+str(pairs))
        def wrist_constraint(bounds):
            midpoint = sum(bounds)/2; half = (bounds[1]-bounds[0])/2
            return Constraints(name='historical_wrist_yaw', joint_constraints=[JointConstraint(
                joint_name=LEFT[-1],position=midpoint,tolerance_above=half,tolerance_below=half,weight=1.)])
        def with_left(seed, positions):
            result = copy.deepcopy(seed)
            if len(positions) != 7 or not np.isfinite(positions).all(): raise ValueError('bad IK seed')
            for name,value in zip(LEFT,positions):
                result.joint_state.position[result.joint_state.name.index(name)] = float(value)
            return result
        def ik(goal,bounds,extra=()):
            errors=[]; solutions=[]
            adapter=SimpleNamespace(
                make_ik_seed_states=lambda measured:legacy_segment.pipeline.TaughtThenAnyGrasp.make_ik_seed_states(None,measured),
                get_logger=node.get_logger,grasp_ik_constraints=None)
            def original_ik_call(joints,target,avoid_collisions):
                seed=copy.deepcopy(start);seed.joint_state=copy.deepcopy(joints)
                req=GetPositionIK.Request(); request=req.ik_request
                request.group_name='left_arm'; request.ik_link_name='left_grasp_tcp'
                request.robot_state=seed; request.avoid_collisions=avoid_collisions
                request.pose_stamped.header.frame_id=fixed_frame
                request.pose_stamped.pose=pose(fixed_from_torso@pose_matrix(target.pose))
                request.timeout.sec,request.timeout.nanosec=divmod(round(legacy_segment.pipeline.IK_TIMEOUT_SEC*1e9),1_000_000_000)
                request.constraints=copy.deepcopy(adapter.grasp_ik_constraints)
                answer=call(GetPositionIK,'/compute_ik',req)
                if answer.error_code.val!=1: errors.append(dict(code=answer.error_code.val))
                return answer.error_code.val,answer.solution.joint_state
            adapter.call_position_ik=original_ik_call
            target=PoseStamped();target.header.frame_id='torso_link';target.pose=pose(goal)
            try:
                candidates,_,_=legacy_segment.collision_free_ik_candidates(adapter,start.joint_state,target,
                    *bounds,'historical_wrist_yaw','isolated_review',
                    extra_seeds=[s.joint_state for s in extra],roll_relaxations=(0.0,))
            except RuntimeError as exc:
                raise RuntimeError(str(exc)+'; attempts='+json.dumps(errors)) from exc
            for _,joints in candidates:
                try:
                    solution=merge_ik_state(start,SimpleNamespace(joint_state=joints))
                    margin=validate_joints(solution.joint_state.name,solution.joint_state.position,limits,bounds)
                    valid(solution); metrics=endpoint_metrics(fk(solution),goal)
                except (ValueError,RuntimeError) as exc:
                    errors.append(dict(rejected_solution=str(exc))); continue
                vector=[solution.joint_state.position[solution.joint_state.name.index(n)] for n in LEFT]
                solutions.append((solution,vector,dict(minimum_joint_limit_margin_rad=margin,**metrics)))
            if not solutions: raise RuntimeError('IK_NO_SOLUTION with historical wrist/limit/collision gates; attempts='+json.dumps(errors))
            return solutions,errors
        def joint_plan(state,solution,bounds=APPROACH_WRIST):
            req=GetMotionPlan.Request(); request=req.motion_plan_request
            request.group_name='left_arm'; request.start_state=state
            request.allowed_planning_time=5.; request.num_planning_attempts=3
            request.max_velocity_scaling_factor=.1; request.max_acceleration_scaling_factor=.1
            if bounds is not None: request.path_constraints=wrist_constraint(bounds)
            values=dict(zip(solution.joint_state.name,solution.joint_state.position))
            request.goal_constraints=[Constraints(joint_constraints=[JointConstraint(joint_name=n,
                position=float(values[n]),tolerance_above=.001,tolerance_below=.001,weight=1.) for n in LEFT])]
            answer=call(GetMotionPlan,'/plan_kinematic_path',req).motion_plan_response
            if answer.error_code.val != 1:
                label='alignment to taught start' if bounds is None else 'pregrasp'
                raise RuntimeError(label+' joint planning code '+str(answer.error_code.val))
            return answer.trajectory
        def descend(state,goal):
            req=GetCartesianPath.Request(); req.header.frame_id=fixed_frame; req.start_state=state
            req.group_name='left_arm'; req.link_name='left_grasp_tcp'; req.waypoints=[pose(fixed_from_torso@goal)]
            req.max_step=.003; req.jump_threshold=2.; req.revolute_jump_threshold=.10
            req.avoid_collisions=True; req.path_constraints=wrist_constraint(APPROACH_WRIST)
            req.max_velocity_scaling_factor=.1; req.max_acceleration_scaling_factor=.1
            answer=call(GetCartesianPath,'/compute_cartesian_path',req)
            require_cartesian_complete(answer.error_code.val,answer.fraction)
            # Review-only timing matches the legacy 0.27 rad/s segment cap.
            elapsed=0.; previous=None
            for point in answer.solution.joint_trajectory.points:
                if previous is not None: elapsed+=max(.04,float(np.max(abs(np.asarray(point.positions)-previous)))/.27)
                point.time_from_start.sec,point.time_from_start.nanosec=divmod(round(elapsed*1e9),1_000_000_000)
                point.velocities=[]; point.accelerations=[]
                previous=np.asarray(point.positions)
            return answer.solution,float(answer.fraction)
        # The historical table is a review hypothesis. No live-domain table script is imported.
        objects=[]
        for table in tables:
            obj=CollisionObject(); obj.id=table['id']; obj.header.frame_id=fixed_frame; obj.operation=CollisionObject.ADD
            obj.pose.orientation.w=1.0
            obj.primitives=[SolidPrimitive(type=SolidPrimitive.BOX,dimensions=table['size_xyz_m'])]
            obj.primitive_poses=[pose(table_in_fixed_frame(table,fixed_from_torso))];objects.append(obj)
        scene=copy.deepcopy(original); scene.is_diff=False; scene.robot_state=copy.deepcopy(start)
        preserved=[o.id for o in original.world.collision_objects if o.id not in {t['id'] for t in tables}]
        scene.world.collision_objects=merge_observed_world(original.world.collision_objects,objects)
        save(args.output_dir/'requested_scene.json',dict(message_to_ordereddict(scene)))
        apply(scene)
        report['table_assumption']['readback_frames_to_torso']={}
        def frame_to_torso(frame):
            matrix=torso_from_fixed if frame==fixed_frame else torso_from_fixed@fixed_fk(start,frame)
            report['table_assumption']['readback_frames_to_torso'][frame]=matrix.tolist()
            return matrix
        loaded,read_attempts=read_verified_tables(scene_read,tables,frame_to_torso,preserved)
        report['table_assumption']['readback_attempts']=read_attempts
        save(args.output_dir/'loaded_scene_before_review.json',dict(message_to_ordereddict(loaded)))
        loaded.robot_state=copy.deepcopy(initial_start)
        save(args.output_dir/'scene.json',dict(message_to_ordereddict(loaded)))
        report['table_assumption']['readback_verified']=True
        report['preserved_world_object_ids']=preserved
        validate_joints(start.joint_state.name,start.joint_state.position,limits)
        valid(start)
        if args.start_mode=='full-prelude':
            taught=RobotTrajectory()
            taught.joint_trajectory=deserialize_message(TAUGHT.with_suffix('.cdr').read_bytes(),JointTrajectory)
            taught=prepare_taught_trajectory(taught,metadata)
            report['prelude']=dict(status='running',execution_allowed=False,point_count=len(taught.joint_trajectory.points),
                trajectory_file=str(TAUGHT.with_suffix('.cdr')),metadata_file=str(TAUGHT),stages=[],display_files=[])
            try:
                start,prelude_paths,prelude_starts,stages=plan_taught_prelude(start,taught,
                    lambda state,goal:joint_plan(state,with_left(state,goal),bounds=None),
                    lambda trajectory,state,target:audit_trajectory(trajectory,state,target,fk,valid,limits,wrist=None,grasp_detour=False),fk)
                for stage,(trajectory,state) in enumerate(zip(prelude_paths,prelude_starts)):
                    save(args.output_dir/f'prelude_stage_{stage}.json',dict(message_to_ordereddict(trajectory)))
                    view=DisplayTrajectory();view.model_id='G1_D';view.trajectory_start=state;view.trajectory=[trajectory]
                    filename=f'prelude_display_{stage}.json';save(args.output_dir/filename,dict(message_to_ordereddict(view)))
                    report['prelude']['display_files'].append(filename)
                report['prelude'].update(status='taught_prelude_path_found',stages=stages,
                    endpoint_robot_state=dict(message_to_ordereddict(start)))
            except Exception as exc:
                report['prelude'].update(status='failed',reason=f'{type(exc).__name__}: {exc}')
                raise
        save(args.output_dir/'grasp_start_state.json',dict(message_to_ordereddict(start)))
        inputs=([None] if args.historical_reference else [])+args.replay_report
        for index,path in enumerate(inputs):
            result=dict(candidate_id=index,replay_report=str(path.resolve()) if path else None,status='running',stages=[])
            report['candidates'].append(result)
            try:
                if path is None:
                    targets=historical_targets(calibration)
                    result.update(input_source='historical_calibration_reference',model_inference_claimed=False,
                                  model_inference_verified=False,service_response_received=False)
                else:
                    replay=read(path); targets=make_targets(replay,camera,calibration)
                    result['score']=float(replay['response']['score']); result['snapshot']=replay.get('snapshot')
                    result['input_source']='saved_real_rgbd_model_inference'
                    if replay['mode']=='live_board_service_capture':
                        result['input_source']='recorded_live_board_service_capture'
                        result['capture_evidence']=copy.deepcopy(replay['capture_evidence'])
                        result['pose_provenance']=copy.deepcopy(replay.get('pose_provenance'))
                    result['inference_mode']=replay['mode']
                    result['input_mode']=replay.get('input_mode',replay['mode'])
                    result['seed']=replay.get('seed')
                    result['service_response_received']=replay['service_response_received']
                    result['model_inference_verified']=replay.get('model_inference_verified')
                    result['selected_observed_cloud_checks']=replay.get('selected_observed_cloud_checks')
                    result['cloud_audit_status']=('passed_observed_cloud_checks' if replay['mode']=='offline_sdk_comparison'
                                                  else 'cloud_audit_not_available')
                result['targets']={key:value.tolist() for key,value in targets.items()}
                # Preserve predecessor downward approach and hand branch checks.
                if ('candidate_a' in targets and targets['candidate_a'][2,0] > -.35) or targets['grasp'][2,0] > -.35:
                    raise ValueError('historical downward approach gate failed')
                thumb=-targets['grasp'][:3,1]
                if -thumb[0] < .15 or -thumb[2] < .15:
                    raise ValueError('historical thumb bodyward/downward gate failed')
                result['active_stage']='final_ik'
                final,failed_ik=ik(targets['grasp'],FINAL_WRIST)
                result['final_ik']=dict(solutions=[dict(left_joint_positions_rad=v,**m) for _,v,m in final],rejected_attempts=failed_ik)
                result['active_stage']='pregrasp_ik'
                overhead,failed_overhead=ik(targets['pregrasp'],APPROACH_WRIST,[s for s,_,_ in final])
                result['pregrasp_ik']=dict(solutions=[dict(left_joint_positions_rad=v,**m) for _,v,m in overhead],rejected_attempts=failed_overhead)
                attempts=[]; success=False
                for attempt,(solution,_,_) in enumerate(overhead):
                    try:
                        result['active_stage']='plan_and_audit_pregrasp'
                        pre=joint_plan(start,solution)
                        at_pre,pre_metrics=audit_trajectory(pre,start,targets['pregrasp'],fk,valid,limits)
                        result['active_stage']='plan_and_audit_descent'
                        down,fraction=descend(at_pre,targets['grasp'])
                        diagnostic=f'candidate_{index}_attempt_{attempt}_descent.json'
                        save(args.output_dir/diagnostic,dict(message_to_ordereddict(down)))
                        end,down_metrics=audit_trajectory(down,at_pre,targets['grasp'],fk,valid,limits)
                        result['active_stage']='audit_final_wrist_yaw'
                        validate_joints(end.joint_state.name,end.joint_state.position,limits,FINAL_WRIST)
                        result['active_stage']='audit_combined_detour'
                        result['combined_detour']=require_detour_limit(pre,down)
                        result['stages']=[dict(stage='joint_plan_to_pregrasp',**pre_metrics),
                            dict(stage='vertical_cartesian_descent',fraction=fraction,**down_metrics)]
                        result['trajectory_files']=[]; result['display_files']=[]
                        for stage,(trajectory,stage_start) in enumerate(((pre,start),(down,at_pre))):
                            name=f'candidate_{index}_stage_{stage}.json'; save(args.output_dir/name,dict(message_to_ordereddict(trajectory)))
                            result['trajectory_files'].append(name)
                            view=DisplayTrajectory(); view.model_id='G1_D'; view.trajectory_start=stage_start; view.trajectory=[trajectory]
                            name=f'candidate_{index}_display_{stage}.json'; save(args.output_dir/name,dict(message_to_ordereddict(view)))
                            result['display_files'].append(name)
                        combined=DisplayTrajectory();combined.model_id='G1_D';combined.trajectory_start=initial_start
                        combined.trajectory=prelude_paths+[pre,down]
                        filename=f'candidate_{index}_display_full.json'
                        save(args.output_dir/filename,dict(message_to_ordereddict(combined)))
                        result['full_display_file']=filename
                        result['full_stage_count']=len(combined.trajectory)
                        result['full_path_planned']=args.start_mode=='full-prelude'
                        result.update(status=('full_path_with_inherited_table_found' if args.start_mode=='full-prelude'
                                              else 'two_stage_inherited_table_path_found'),
                                      selected_pregrasp_ik=attempt,active_stage='completed')
                        success=True; break
                    except (ValueError,RuntimeError) as exc:
                        attempts.append(result['active_stage']+': '+str(exc))
                result['planning_attempt_failures']=attempts
                if not success: raise RuntimeError('all finite pregrasp IK path attempts failed: '+'; '.join(attempts))
            except Exception as exc:
                result.update(status='failed',reason=f'{type(exc).__name__}: {exc}')
            save(args.output_dir/'report.json',report)
        success=all(c['status'] in ('full_path_with_inherited_table_found','two_stage_inherited_table_path_found') for c in report['candidates'])
        report['full_path_planned']=any(c.get('full_path_planned') for c in report['candidates'])
        report['status']='completed' if success else 'completed_with_failures'
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        if original is not None and apply is not None:
            try:
                original.is_diff=False;apply(original)
                report['isolated_scene_restored']=True
            except Exception as exc:
                report.update(status='failed',restore_error=str(exc),isolated_scene_restored=False)
        save(args.output_dir/'report.json',report)
        print('REPORT='+str(args.output_dir/'report.json'))
        if node is not None:
            node.destroy_node()
            rclpy.shutdown()
    return 0 if report['status']=='completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
