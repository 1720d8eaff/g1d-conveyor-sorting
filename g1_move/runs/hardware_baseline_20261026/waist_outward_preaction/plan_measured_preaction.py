"""One-shot diagnostic only. No execution, ARM, relay or hardware writes."""
import copy
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / 'config/hardware.json').is_file()
            and (parent / 'src/g1_move').is_dir())
PIPELINE = ROOT.parent / 'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/pipeline'
os.environ['G1D_RUN_DIR'] = str(RUN)
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools'), str(PIPELINE)]
sys.path.insert(0, str(PIPELINE.parent / 'moveit'))
from add_g1_table_collision import compose_pose, normalized_quaternion, orientation_distance
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Pose
from moveit_msgs.msg import RobotState, CollisionObject, PlanningScene, PlanningSceneComponents, AllowedCollisionEntry
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene, GetStateValidity
from rcl_interfaces.srv import GetParameters
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformListener
from rosidl_runtime_py.convert import message_to_ordereddict
from g1_move.hardware_control import BoardHTTPClient
from g1_move.conveyor_joint_state import JointStateReader
from run_conveyor_real_first_step import lift_reference_snapshot
from g1_move.conveyor_hardware_preaction import outward_departure_target
from g1_move.conveyor_preaction_mode import validate_preaction_mode
from execute_left_taught_then_anygrasp import TaughtThenAnyGrasp, load_local_taught_artifacts

REPORT = dict(execution_allowed=False, hardware_commands_sent=0,
              phase='initializing', scene_verified=False,
              assumptions=['Four wheel/column axes are model references.',
                           '14 hand joints use URDF default zero for diagnosis only, not measured.',
                           'Table lateral center and 1.1m span are conservative model assumptions.',
                           'Support slab envelope spans 0.65..0.82m; support exact height unconfirmed, no invented solid pedestal.',
                           'AGV model floor offset 0.113m is not a new physical calibration.'])

def save():
    (RUN / 'moveit_preaction_plan.json').write_text(json.dumps(REPORT, ensure_ascii=False, indent=2))

def call(node, kind, name, request, timeout=10):
    client = node.create_client(kind, name)
    if not client.wait_for_service(timeout_sec=5):
        raise RuntimeError(name + ' unavailable')
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done() or future.result() is None:
        raise RuntimeError(name + ' timeout')
    return future.result()

def fresh_sample(reader):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            value = reader.poll()
            if value is not None:
                return value
        except ValueError as exc:
            REPORT.setdefault('rejected_feedback_samples', []).append(str(exc))
        time.sleep(.05)
    raise RuntimeError('No valid fresh measured state within 3 seconds')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--departure-shoulder-roll', type=float)
    parser.add_argument('--preaction-mode', type=validate_preaction_mode, default='with_waist')
    parser.add_argument('--fixed-scene-plan', type=Path,
                        help='Use the saved world scene; never relocate tables from the current rotated shoulder TF')
    args = parser.parse_args()
    REPORT.update(preaction_mode=args.preaction_mode,
                  waist_motion_requested=args.preaction_mode == 'with_waist',
                  motion_scope=('arm_then_waist_preparation' if args.preaction_mode == 'with_waist'
                                else 'arm_preparation_fixed_measured_waist'))
    rclpy.init()
    node = TaughtThenAnyGrasp()
    try:
        req = GetParameters.Request(names=['allow_trajectory_execution'])
        result = call(node, GetParameters, '/move_group/get_parameters', req)
        if len(result.values) != 1 or result.values[0].type != 1 or result.values[0].bool_value:
            raise RuntimeError('diagnostic requires allow_trajectory_execution=false')
        cfg = json.loads((ROOT / 'config/hardware.json').read_text())
        lift_reference = lift_reference_snapshot(cfg)
        REPORT.update(lift_reference)
        reader = JointStateReader(BoardHTTPClient(cfg['forwarded_url'], ROOT / cfg['token_file']),
                                  lift_reference_m=lift_reference['lift_reference_m'])
        buffer = Buffer()
        listener = TransformListener(buffer, node)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            if buffer.can_transform('world', 'left_shoulder_pitch_link', Time()):
                break
        shoulder = buffer.lookup_transform('world', 'left_shoulder_pitch_link', Time()).transform.translation
        torso = buffer.lookup_transform('world', 'torso_link', Time()).transform.translation
        REPORT['model_shoulder_world_m'] = [shoulder.x, shoulder.y, shoulder.z]
        REPORT['model_torso_world_m'] = [torso.x, torso.y, torso.z]
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        # Belt/support slabs, with a 2mm external-object margin. Do not invent
        # a solid floor-to-table pedestal that would incorrectly fill the
        # space in which the real mobile base may sit below the tabletop.
        objects = [
            ('work_table', [shoulder.x + .23 + .10, torso.y, .82 - .07/2], [.20, 1.10, .07]),
            ('support_table', [shoulder.x + .20 + .35, torso.y, .82 - .17/2], [.70, 1.10, .17]),
        ]
        objects = [(name, center, [v+.004 for v in size]) for name,center,size in objects]
        if args.fixed_scene_plan is not None:
            from g1_move.conveyor_hardware_preaction import fixed_scene_geometry
            fixed = fixed_scene_geometry(json.loads(args.fixed_scene_plan.read_text()))
            REPORT['current_shoulder_world_m'] = REPORT['model_shoulder_world_m']
            REPORT['current_torso_world_m'] = REPORT['model_torso_world_m']
            REPORT['model_shoulder_world_m'] = fixed['model_shoulder_world_m']
            REPORT['model_torso_world_m'] = fixed['model_torso_world_m']
            REPORT['fixed_scene_source'] = str(args.fixed_scene_plan.resolve())
            objects = [(row['id'], row['center'], row['padded_size']) for row in fixed['candidate_geometry']]
        REPORT['candidate_geometry'] = []
        for name, center, padded_size in objects:
            obj = CollisionObject(id=name)
            obj.header.frame_id = 'world'
            obj.operation = CollisionObject.ADD
            obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=padded_size)]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = center
            pose.orientation.w = 1.
            obj.primitive_poses = [pose]
            scene.world.collision_objects.append(obj)
            REPORT['candidate_geometry'].append(dict(id=name, frame='world', center=center,
                                                     padded_size=padded_size))
        if not call(node, ApplyPlanningScene, '/apply_planning_scene', ApplyPlanningScene.Request(scene=scene)).success:
            raise RuntimeError('candidate scene rejected')
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        reply = call(node, GetPlanningScene, '/get_planning_scene', req)
        readback = {o.id: o for o in reply.scene.world.collision_objects}
        REPORT['scene_readback'] = {name: message_to_ordereddict(obj) for name,obj in readback.items()}
        for expected in scene.world.collision_objects:
            actual = readback[expected.id]
            transform = buffer.lookup_transform('world', actual.header.frame_id, Time()).transform
            xyz = [transform.translation.x, transform.translation.y, transform.translation.z]
            q = normalized_quaternion(transform.rotation)
            xyz, q = compose_pose(xyz, q, actual.pose)
            xyz, q = compose_pose(xyz, q, actual.primitive_poses[0])
            wanted = expected.primitive_poses[0]
            expected_xyz = [wanted.position.x, wanted.position.y, wanted.position.z]
            if (actual.primitives != expected.primitives
                    or max(abs(a-b) for a,b in zip(xyz, expected_xyz)) > 1e-8
                    or orientation_distance(q, normalized_quaternion(wanted.orientation)) > 1e-8):
                raise RuntimeError('candidate geometry readback differs: ' + expected.id)
        REPORT['scene_readback_exact'] = True
        sample = fresh_sample(reader)
        measured = JointState(name=sample['name'], position=sample['position'], velocity=sample['velocity'])
        measured.header.stamp = node.get_clock().now().to_msg()
        REPORT['measured_state_provenance'] = sample['metadata']
        REPORT['measured_state'] = dict(zip(measured.name, measured.position))
        # Operator explicitly confirmed this current stationary right-shoulder
        # posture is physically clear. Preserve the original SRDF and all other
        # pairs; bind this one diagnostic scene exception to the fixed right arm.
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        acm = copy.deepcopy(call(node, GetPlanningScene, '/get_planning_scene', req).scene.allowed_collision_matrix)
        pair = ['right_shoulder_yaw_link', 'torso_link']
        for name in pair:
            if name not in acm.entry_names:
                for row in acm.entry_values:
                    row.enabled.append(False)
                acm.entry_names.append(name)
                acm.entry_values.append(AllowedCollisionEntry(enabled=[False]*len(acm.entry_names)))
        a,b = [acm.entry_names.index(name) for name in pair]
        acm.entry_values[a].enabled[b] = True
        acm.entry_values[b].enabled[a] = True
        scoped = PlanningScene(is_diff=True)
        scoped.robot_state.is_diff = True
        scoped.allowed_collision_matrix = acm
        if not call(node, ApplyPlanningScene, '/apply_planning_scene', ApplyPlanningScene.Request(scene=scoped)).success:
            raise RuntimeError('scoped stationary baseline scene rejected')
        REPORT['operator_confirmed_stationary_baseline'] = dict(
            pair=pair, user_confirmation='这个不会的，我已经确认过了',
            scope='current stationary right arm only; no right-arm movement; left-arm collision pairs unchanged',
            right_joint_reference={name:value for name,value in zip(measured.name,measured.position) if name.startswith('right_')},
            binding_tolerance_rad=.008, execution_allowed=False)
        for side in ('left','right'):
            for digit, count in (('index',2),('middle',2),('thumb',3)):
                for index in range(count):
                    measured.name.append(f'{side}_hand_{digit}_{index}_joint')
                    measured.position.append(0.)
                    measured.velocity.append(0.)
        taught, metadata = load_local_taught_artifacts()
        REPORT['taught_shape'] = node.validate_path_shape(taught, 'taught')
        names = list(taught.joint_names)
        indices = [measured.name.index(name) for name in names]
        rows = [('actual', list(measured.position))]
        for i, point in enumerate(taught.points):
            positions = list(measured.position)
            for index, value in zip(indices, point.positions):
                positions[index] = value
            rows.append((f'taught_{i}', positions))
        REPORT['phase'] = 'checking_original_path'
        REPORT['collision_checks'] = []
        save()
        for i, (label, positions) in enumerate(rows):
            state = RobotState(is_diff=False)
            state.joint_state = copy.deepcopy(measured)
            state.joint_state.position = positions
            req = GetStateValidity.Request(robot_state=state, group_name='')
            response = call(node, GetStateValidity, '/check_state_validity', req, timeout=2)
            REPORT['collision_checks'].append(dict(label=label, valid=response.valid,
                contacts=[dict(a=c.contact_body_1, b=c.contact_body_2, depth=c.depth,
                               point=message_to_ordereddict(c.position), frame=c.header.frame_id)
                          for c in response.contacts]))
            if i % 50 == 0:
                print(f'checked {i+1}/{len(rows)}', flush=True)
        save()
        failures = [v for v in REPORT['collision_checks'] if not v['valid']]
        if failures:
            REPORT['phase'] = 'blocked_collision'
            REPORT['invalid_states'] = len(failures)
            REPORT['first_failure'] = failures[0]
            return
        # A new direct sample binds planning to the actual current pose.
        sample2 = fresh_sample(reader)
        ref = REPORT['operator_confirmed_stationary_baseline']['right_joint_reference']
        if any(abs(value-ref[name]) > .008 for name,value in zip(sample2['name'],sample2['position']) if name in ref):
            raise RuntimeError('stationary right-arm baseline moved; scoped exception invalid')
        for name, value in zip(sample2['name'], sample2['position']):
            measured.position[measured.name.index(name)] = value
        REPORT['measured_state'] = dict(zip(sample2['name'],sample2['position']))
        REPORT['measured_state_provenance'] = sample2['metadata']
        REPORT['phase'] = 'planning_current_to_taught_start'
        save()
        planning_start = copy.deepcopy(measured)
        departure_target = None
        if args.departure_shoulder_roll is not None:
            roll_index = planning_start.name.index('left_shoulder_roll_joint')
            departure_target = outward_departure_target(planning_start.position[roll_index],
                                                       args.departure_shoulder_roll)
            if departure_target is not None:
                planning_start.position[roll_index] = departure_target
        alignment, start, elapsed = node.plan_alignment(planning_start, metadata['taught_start_positions_rad'])
        alignment = node.densify_trajectory(alignment, 'alignment')
        node.validate_path_collisions(alignment.joint_trajectory, planning_start, 'alignment')
        if departure_target is not None:
            # Only the departure endpoint is a planned pose; measured remains
            # the real initial state and is used for final trajectory binding.
            first = [measured.position[measured.name.index(n)] for n in names]
            last = [planning_start.position[planning_start.name.index(n)] for n in names]
            delta = max(abs(a-b) for a,b in zip(first,last))
            count = max(1, math.ceil(delta/.015))
            duration_ns = math.ceil(delta / (.15 * 5.4) * 1e9)
            prefix=[]
            for i in range(count+1):
                point=JointTrajectoryPoint()
                point.positions=[a+(b-a)*i/count for a,b in zip(first,last)]
                sec,nsec=divmod(duration_ns*i//count,1000000000)
                point.time_from_start=Duration(sec=sec,nanosec=nsec)
                prefix.append(point)
            assert max(abs(a-b) for a,b in zip(last,alignment.joint_trajectory.points[0].positions)) < 1e-8
            for point in alignment.joint_trajectory.points[1:]:
                stamp=point.time_from_start.sec*1000000000+point.time_from_start.nanosec+duration_ns
                sec,nsec=divmod(stamp,1000000000)
                point.time_from_start=Duration(sec=sec,nanosec=nsec)
                prefix.append(point)
            alignment.joint_trajectory.points=prefix
            start.joint_state=copy.deepcopy(measured)
            REPORT['outward_departure'] = dict(joint='left_shoulder_roll_joint',
                target_rad=departure_target, prefix_points=count+1,
                source='planned outward departure from fresh measured state',
                current_model_discrepancy_operator_confirmed=False,
                full_path_cad_pending=True)
        combined = node.combine_alignment_and_taught(alignment, taught)
        node.publish_preview(start, alignment, taught)
        REPORT.update(phase='diagnostic_plan_available', planning_time_s=elapsed,
                      alignment=message_to_ordereddict(alignment), combined=message_to_ordereddict(combined))
    except Exception as exc:
        REPORT.update(phase='failed', error=str(exc))
        raise
    finally:
        save()
        print(json.dumps({k:REPORT[k] for k in ('phase','invalid_states','first_failure','error') if k in REPORT}, ensure_ascii=False), flush=True)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
