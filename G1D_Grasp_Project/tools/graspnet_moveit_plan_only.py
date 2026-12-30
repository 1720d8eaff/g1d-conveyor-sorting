#!/usr/bin/env python3
"""Read/plan services only. Requires an independently launched /offline_graspnet MoveIt.

No action client, trajectory publisher, ARM, hand, or scene mutation API.
This is a pregrasp reachability screen, not a complete grasp validator.
"""
import argparse
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graspnet_offline.planning import fingerprint, prepare, validate_context, quaternion
from graspnet_offline.rh56h1_adapter import read, save, transform

NS = '/offline_graspnet'


def canonical_scene(scene):
    from rosidl_runtime_py.convert import message_to_ordereddict
    data = dict(message_to_ordereddict(scene))
    # Preserve complete world, robot state and ACM; ignore timestamps only.
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k != 'stamp'}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    return strip({key: data[key] for key in ('world', 'robot_state', 'allowed_collision_matrix',
                                            'fixed_frame_transforms', 'link_padding', 'link_scale')})


def main():
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetPlanningScene, GetMotionPlan
    from moveit_msgs.msg import PlanningSceneComponents, Constraints, PositionConstraint, OrientationConstraint
    from rcl_interfaces.srv import GetParameters
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    from rosidl_runtime_py.set_message import set_message_fields
    from rosidl_runtime_py.convert import message_to_ordereddict

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cap = sub.add_parser('capture-context')
    cap.add_argument('--candidates', type=Path, required=True, help='Candidates generated from the scene loaded in this isolated instance')
    cap.add_argument('--calibration', type=Path, required=True)
    cap.add_argument('--hand-model-reviewed', action='store_true', help='Only after checking hand collision model in the isolated instance')
    cap.add_argument('--output-dir', type=Path, required=True)
    run = sub.add_parser('plan')
    run.add_argument('--request', type=Path, required=True)
    run.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = Node('graspnet_pregrasp_service_client')
    report = dict(execution_allowed=False, complete_grasp_validated=False, scope='pregrasp_only', candidates=[])

    def call(service, name, request):
        client = node.create_client(service, NS+name)
        try:
            if not client.wait_for_service(timeout_sec=5):
                raise RuntimeError('isolated service unavailable: '+NS+name)
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=30)
            if not future.done() or future.result() is None:
                raise RuntimeError('service timed out/failed: '+name)
            return future.result()
        finally:
            node.destroy_client(client)

    def capture():
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY |
            PlanningSceneComponents.ROBOT_STATE | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
            PlanningSceneComponents.ALLOWED_COLLISION_MATRIX | PlanningSceneComponents.TRANSFORMS |
            PlanningSceneComponents.LINK_PADDING_AND_SCALING | PlanningSceneComponents.OCTOMAP)
        scene = canonical_scene(call(GetPlanningScene, '/get_planning_scene', req).scene)
        param = GetParameters.Request(names=['robot_description', 'robot_description_semantic'])
        values = call(GetParameters, '/move_group/get_parameters', param).values
        if len(values) != 2 or any(v.type != 4 or not v.string_value for v in values):
            raise ValueError('robot model unavailable')
        return scene, fingerprint([v.string_value for v in values])

    try:
        scene, model = capture()
        if args.command == 'capture-context':
            cal = read(args.calibration)
            context = dict(schema='g1d_offline_moveit_context_v1', namespace=NS, scene=scene,
                scene_sha256=fingerprint(scene), robot_model_sha256=model,
                calibration_id=cal['calibration_id'], adapter_calibration_sha256=fingerprint(cal),
                source_candidates_sha256=fingerprint(read(args.candidates)),
                hand_model_reviewed=args.hand_model_reviewed, execution_allowed=False)
            validate_context(context)
            save(args.output_dir/'context.json', context)
            report['status'] = 'context_captured'
            return 0
        supplied = read(args.request)
        request = prepare(supplied['source_candidates'], supplied['calibration'], supplied['context'])
        context = request['context']
        if fingerprint(scene) != context['scene_sha256'] or model != context['robot_model_sha256']:
            raise ValueError('scene, robot state or model changed; capture and prepare again')
        report['request_sha256'] = fingerprint(supplied)
        report['unchecked_stages'] = request['unchecked_stages']
        for candidate in request['candidates']:
            item = copy.deepcopy(candidate)
            report['candidates'].append(item)
            if candidate['blockers']:
                continue
            # Recheck context immediately before each independent candidate.
            current, current_model = capture()
            if fingerprint(current) != context['scene_sha256'] or current_model != model:
                raise ValueError('planning context changed between candidates')
            req = GetMotionPlan.Request()
            motion = req.motion_plan_request
            motion.group_name = 'left_arm'
            motion.allowed_planning_time = 5.0
            motion.num_planning_attempts = 5
            motion.max_velocity_scaling_factor = .1
            motion.max_acceleration_scaling_factor = .1
            set_message_fields(motion.start_state, scene['robot_state'])
            motion.start_state.is_diff = False
            matrix = transform(candidate['goal']['T_frame_tcp'])
            goal = Constraints()
            pc = PositionConstraint()
            pc.header.frame_id = 'torso_link'
            pc.link_name = 'left_grasp_tcp'
            pc.weight = 1.0
            sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.003])
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, matrix[:3, 3])
            pose.orientation.w = 1.0
            pc.constraint_region.primitives = [sphere]
            pc.constraint_region.primitive_poses = [pose]
            oc = OrientationConstraint()
            oc.header.frame_id = 'torso_link'
            oc.link_name = 'left_grasp_tcp'
            q = quaternion(matrix[:3, :3])
            oc.orientation.x, oc.orientation.y, oc.orientation.z, oc.orientation.w = map(float, q)
            oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = .03
            oc.weight = 1.0
            goal.position_constraints, goal.orientation_constraints = [pc], [oc]
            motion.goal_constraints = [goal]
            response = call(GetMotionPlan, '/plan_kinematic_path', req).motion_plan_response
            item['moveit_error_code'] = response.error_code.val
            item['planning_time_s'] = response.planning_time
            item['status'] = 'pregrasp_plan_found' if response.error_code.val == 1 and response.trajectory.joint_trajectory.points else 'pregrasp_plan_failed'
            if item['status'] == 'pregrasp_plan_found':
                save(args.output_dir/f"candidate_{candidate['candidate_id']}_trajectory.json", dict(message_to_ordereddict(response.trajectory)))
        report['status'] = 'completed'
        return 0 if any(c['status'] == 'pregrasp_plan_found' for c in report['candidates']) else 2
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        return 2
    finally:
        save(args.output_dir/'report.json', report)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    raise SystemExit(main())
