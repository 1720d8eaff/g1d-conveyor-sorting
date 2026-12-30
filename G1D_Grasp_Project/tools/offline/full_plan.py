#!/usr/bin/python3
"""Isolated three-stage MoveIt experiment and RViz display; never execution."""
import argparse
import copy
import html
import json
import math
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graspnet_offline.planning import quaternion
from graspnet_offline.rh56h1_adapter import read, save, transform
from cube_grasp.core import qmatrix
from graspnet_offline.path_checks import (require_cartesian_complete, payload_in_tcp, require_start_matches,
    prepare_taught_trajectory, require_candidate_sources, merge_observed_world, LEFT_ARM_JOINTS)

NS = '/offline_graspnet'
LEFT = LEFT_ARM_JOINTS
ROOT = Path(__file__).resolve().parents[2]


def guard():
    if os.environ.get('ROS_DOMAIN_ID') != '91' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        raise RuntimeError('use g1d-offline-moveit wrapper; domain 91 and localhost only required')


def matrix(p):
    t = np.eye(4)
    t[:3, :3] = qmatrix([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w])
    t[:3, 3] = [p.position.x,p.position.y,p.position.z]
    return t


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true', help='Synthetic FK-derived target; NOT real candidates')
    p.add_argument('--adaptation', type=Path, help='RH56H1 adaptation JSON with non-null torso poses')
    p.add_argument('--observation', type=Path, help='Saved adaptive scene with selected cube')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--test-obstacle', action='store_true', help='Synthetic negative integration test only')
    p.add_argument('--display-seconds', type=float, default=0)
    p.add_argument('--taught-prelude', action='store_true', help='Align to and review the archived 245-point left-arm path first')
    p.add_argument('--prelude-only', action='store_true', help='Review only the taught prelude in the current isolated scene; no TCP calibration needed')
    args = p.parse_args(argv)
    if args.prelude_only:
        if not args.taught_prelude or args.self_test or args.adaptation or args.observation:
            p.error('--prelude-only requires --taught-prelude and no grasp scene/candidate arguments')
    elif args.self_test == bool(args.adaptation) or (not args.self_test and not args.observation):
        p.error('choose --self-test OR --adaptation with --observation')
    if args.test_obstacle and not args.self_test:
        p.error('--test-obstacle requires --self-test')
    return args


def plan_taught_prelude(start, taught, align, audit, fk):
    """Use isolated planning callbacks; never import the live-domain pipeline."""
    def state_at(positions):
        state = copy.deepcopy(start)
        for name, value in zip(LEFT, positions):
            state.joint_state.position[state.joint_state.name.index(name)] = float(value)
        return state

    first = taught.joint_trajectory.points[0].positions
    alignment = align(start, first)
    aligned, alignment_checks = audit(alignment, start, fk(state_at(first)))
    # A different IK branch can have the same TCP. Require the actual joint seam too.
    aligned_values = [aligned.joint_state.position[aligned.joint_state.name.index(n)] for n in LEFT]
    require_start_matches(LEFT, aligned_values, first)
    end, taught_checks = audit(taught, aligned, fk(state_at(taught.joint_trajectory.points[-1].positions)))
    return (end, [alignment, taught], [copy.deepcopy(start), copy.deepcopy(aligned)],
            [dict(stage='align_to_taught_start', **alignment_checks), dict(stage='taught_motion', **taught_checks)])


def main():
    guard()
    args = parse_args()
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from rclpy.serialization import deserialize_message
    from moveit_msgs.srv import (GetPlanningScene, ApplyPlanningScene, GetMotionPlan,
        GetCartesianPath, GetPositionFK, GetStateValidity)
    from moveit_msgs.msg import (PlanningScene, CollisionObject, RobotTrajectory, JointConstraint,
        AttachedCollisionObject, Constraints, PositionConstraint, OrientationConstraint, DisplayTrajectory)
    from trajectory_msgs.msg import JointTrajectory
    from geometry_msgs.msg import Pose
    from shape_msgs.msg import SolidPrimitive
    from rcl_interfaces.srv import GetParameters
    from rosidl_runtime_py.convert import message_to_ordereddict
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = Node('graspnet_full_path_experiment')
    report = dict(schema='g1d_full_path_experiment_v1', execution_allowed=False,
        complete_grasp_validated=False, synthetic=args.self_test, candidates=[],
        robot_state_source='isolated_planning_scene_not_real_robot_measurement',
        limitations=['Finger closure sweep and actual contact are unverified.',
                     'Hand collision envelope is an inherited rigid proxy.',
                     'Attached cube lift assumes rigid retention, not measured grip.',
                     'Synthetic initial joints are not real robot state.',
                     'Archived candidate-to-scene correspondence requires operator review.'])
    original = None
    prelude_paths = []
    initial_start = None

    def call(kind, suffix, req):
        client = node.create_client(kind, NS+suffix)
        try:
            if not client.wait_for_service(timeout_sec=5):
                raise RuntimeError('service unavailable: '+suffix)
            f = client.call_async(req)
            rclpy.spin_until_future_complete(node, f, timeout_sec=35)
            if not f.done() or f.result() is None:
                raise RuntimeError('service failed: '+suffix)
            return f.result()
        finally:
            node.destroy_client(client)

    def scene_read():
        req = GetPlanningScene.Request()
        req.components.components = 1023
        return call(GetPlanningScene, '/get_planning_scene', req).scene

    def apply(scene):
        if not call(ApplyPlanningScene, '/apply_planning_scene', ApplyPlanningScene.Request(scene=scene)).success:
            raise RuntimeError('scene apply rejected')

    def pose(t):
        transform(t)
        out = Pose()
        out.position.x,out.position.y,out.position.z = map(float,t[:3,3])
        out.orientation.x,out.orientation.y,out.orientation.z,out.orientation.w = map(float,quaternion(t[:3,:3]))
        return out

    def box(name, size, t):
        obj = CollisionObject()
        obj.header.frame_id='torso_link'; obj.id=name; obj.operation=CollisionObject.ADD
        obj.primitives=[SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float,size)))]
        obj.primitive_poses=[pose(t)]
        return obj

    def verify_world(actual, expected, preserved_ids=()):
        found={o.id:o for o in actual.world.collision_objects}
        if not set(preserved_ids).issubset(found):
            raise RuntimeError('unobserved collision obstacle disappeared from planning scene')
        for wanted in expected:
            got=found.get(wanted.id)
            if got is None or len(got.primitives)!=1 or len(got.primitive_poses)!=1 or got.meshes or got.planes:
                raise RuntimeError('world geometry readback missing: '+wanted.id)
            if got.primitives[0].type!=SolidPrimitive.BOX or not np.allclose(got.primitives[0].dimensions,wanted.primitives[0].dimensions,atol=1e-8):
                raise RuntimeError('world dimensions readback mismatch')
            t=matrix(got.pose)@matrix(got.primitive_poses[0])
            if got.header.frame_id!='torso_link':
                req=GetPositionFK.Request(); req.header.frame_id='torso_link'; req.robot_state=start
                req.fk_link_names=[got.header.frame_id]
                response=call(GetPositionFK,'/compute_fk',req)
                if response.error_code.val!=1 or len(response.pose_stamped)!=1:
                    raise RuntimeError('world readback frame unavailable')
                t=matrix(response.pose_stamped[0].pose)@t
            if not np.allclose(t,matrix(wanted.primitive_poses[0]),atol=1e-6):
                raise RuntimeError('world pose readback mismatch: '+wanted.id)

    def fk(state):
        req=GetPositionFK.Request()
        req.header.frame_id='torso_link'; req.fk_link_names=['left_grasp_tcp']; req.robot_state=state
        r=call(GetPositionFK,'/compute_fk',req)
        if r.error_code.val != 1 or len(r.pose_stamped)!=1:
            raise RuntimeError('FK failed')
        return matrix(r.pose_stamped[0].pose)

    def state_valid(state):
        req=GetStateValidity.Request(robot_state=state, group_name='left_arm')
        r=call(GetStateValidity,'/check_state_validity',req)
        if not r.valid:
            pairs=sorted({(c.contact_body_1,c.contact_body_2) for c in r.contacts})
            raise RuntimeError('collision/invalid state: '+str(pairs))

    def audit(trajectory, start, target):
        jt=trajectory.joint_trajectory
        if set(jt.joint_names)!=set(LEFT) or len(jt.joint_names)!=7 or len(jt.points)<2 or trajectory.multi_dof_joint_trajectory.points:
            raise RuntimeError('invalid left-arm trajectory')
        state=copy.deepcopy(start)
        indices=[state.joint_state.name.index(n) for n in jt.joint_names]
        previous=np.array([state.joint_state.position[i] for i in indices])
        require_start_matches(jt.joint_names,previous,jt.points[0].positions)
        checked=0
        for point in jt.points:
            current=np.asarray(point.positions)
            if current.shape!=(7,) or not np.isfinite(current).all():
                raise RuntimeError('invalid trajectory positions')
            steps=max(1, int(np.ceil(np.max(abs(current-previous))/.02)))
            if steps>100:
                raise RuntimeError('unexpected large joint step')
            for a in np.linspace(0,1,steps+1):
                vals=previous+a*(current-previous)
                for i,v in zip(indices,vals): state.joint_state.position[i]=float(v)
                state_valid(state); checked+=1
            previous=current
        end=fk(state)
        position_error=float(np.linalg.norm(end[:3,3]-target[:3,3]))
        angle=math.acos(float(np.clip((np.trace(end[:3,:3].T@target[:3,:3])-1)/2,-1,1)))
        if position_error>.006 or angle>.06:
            raise RuntimeError('endpoint differs from requested TCP')
        return state, dict(checked_states=checked, endpoint_position_error_m=position_error, endpoint_rotation_error_rad=angle)

    def plan(start, target=None, *, joint_goal=None):
        req=GetMotionPlan.Request(); m=req.motion_plan_request
        m.start_state=start; m.group_name='left_arm'; m.allowed_planning_time=5.; m.num_planning_attempts=5
        m.max_velocity_scaling_factor=.1; m.max_acceleration_scaling_factor=.1
        if joint_goal is not None:
            m.goal_constraints=[Constraints(joint_constraints=[
                JointConstraint(joint_name=name, position=float(value), tolerance_above=.001,
                                tolerance_below=.001, weight=1.) for name,value in zip(LEFT,joint_goal)])]
        else:
            pc=PositionConstraint(); pc.header.frame_id='torso_link'; pc.link_name='left_grasp_tcp'; pc.weight=1.
            pc.constraint_region.primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.003])]
            pc.constraint_region.primitive_poses=[pose(target)]
            oc=OrientationConstraint(); oc.header.frame_id='torso_link'; oc.link_name='left_grasp_tcp'; oc.weight=1.
            oc.orientation=pose(target).orientation
            oc.absolute_x_axis_tolerance=oc.absolute_y_axis_tolerance=oc.absolute_z_axis_tolerance=.03
            m.goal_constraints=[Constraints(position_constraints=[pc],orientation_constraints=[oc])]
        r=call(GetMotionPlan,'/plan_kinematic_path',req).motion_plan_response
        if r.error_code.val!=1: raise RuntimeError('joint alignment planning code ' + str(r.error_code.val)
                                                   if joint_goal is not None else 'pregrasp planning code '+str(r.error_code.val))
        return r.trajectory

    def straight(start,target):
        req=GetCartesianPath.Request()
        req.header.frame_id='torso_link'; req.start_state=start; req.group_name='left_arm'; req.link_name='left_grasp_tcp'
        req.waypoints=[pose(target)]; req.max_step=.003; req.jump_threshold=2.; req.revolute_jump_threshold=.2
        req.avoid_collisions=True; req.max_velocity_scaling_factor=.1; req.max_acceleration_scaling_factor=.1
        r=call(GetCartesianPath,'/compute_cartesian_path',req)
        require_cartesian_complete(r.error_code.val,r.fraction)
        return r.solution

    def save_display(trajectory, start_state, filename):
        view=DisplayTrajectory(); view.model_id='G1_D'
        view.trajectory_start=start_state; view.trajectory=[trajectory]
        save(args.output_dir/filename,dict(message_to_ordereddict(view)))

    def display_paths(trajectories, start_state):
        view=DisplayTrajectory(); view.model_id='G1_D'
        view.trajectory_start=start_state; view.trajectory=trajectories
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        pub=node.create_publisher(DisplayTrajectory,NS+'/display_planned_path',qos)
        import time
        stop=time.monotonic()+max(0,args.display_seconds)
        pub.publish(view)
        while time.monotonic()<stop:
            rclpy.spin_once(node,timeout_sec=.2)

    def review_prelude(start_state):
        trajectory_path=ROOT/'data/taught/g1_left_taught_motion.cdr'
        metadata_path=trajectory_path.with_suffix('.json')
        metadata=read(metadata_path)
        taught=RobotTrajectory()
        taught.joint_trajectory=deserialize_message(trajectory_path.read_bytes(),JointTrajectory)
        taught=prepare_taught_trajectory(taught,metadata)
        report['prelude']=dict(status='running', execution_allowed=False,
            trajectory_file=str(trajectory_path), metadata_file=str(metadata_path),
            point_count=len(taught.joint_trajectory.points),
            time_scale_from_relay=metadata['relay_time_scale_compensation'],
            scene_source='current_isolated_planning_scene', stages=[], display_files=[])
        try:
            end, paths, starts, stages=plan_taught_prelude(
                start_state,taught,lambda state,goal: plan(state,joint_goal=goal),audit,fk)
        except Exception as exc:
            report['prelude'].update(status='failed',reason=f'{type(exc).__name__}: {exc}')
            raise
        filenames=[]
        for i,(trajectory,stage_start) in enumerate(zip(paths,starts)):
            save(args.output_dir/f'prelude_stage_{i}.json',dict(message_to_ordereddict(trajectory)))
            filename=f'prelude_display_{i}.json'
            save_display(trajectory,stage_start,filename)
            filenames.append(filename)
        report['prelude'].update(status='taught_prelude_path_found',stages=stages,
            display_files=filenames, endpoint_robot_state=dict(message_to_ordereddict(end)))
        return end,paths

    try:
        values=call(GetParameters,'/move_group/get_parameters',GetParameters.Request(names=['allow_trajectory_execution','robot_description','robot_description_semantic'])).values
        if len(values)!=3 or values[0].type!=1 or values[0].bool_value:
            raise RuntimeError('MoveIt trajectory execution must explicitly be disabled')
        save(args.output_dir/'robot_model.json',dict(urdf=values[1].string_value,srdf=values[2].string_value))
        report['robot_model_file']='robot_model.json'
        original=scene_read()
        if original.robot_state.attached_collision_objects:
            raise RuntimeError('isolated scene already has attached objects')
        start=copy.deepcopy(original.robot_state); start.is_diff=False
        initial_start=copy.deepcopy(start)
        state_valid(start)
        if args.prelude_only:
            save(args.output_dir/'scene.json',dict(message_to_ordereddict(original)))
            start,prelude_paths=review_prelude(start)
            report['status']='taught_prelude_path_found'
            report['scope']='alignment_and_taught_only_no_grasp_or_real_scene_claim'
            display_paths(prelude_paths,initial_start)
            return 0
        if args.self_test:
            base=PlanningScene(); base.is_diff=True; base.robot_state.is_diff=True
            for obj in original.world.collision_objects:
                remove=CollisionObject(id=obj.id,operation=CollisionObject.REMOVE)
                base.world.collision_objects.append(remove)
            apply(base)
            # Create a reachable bent-arm target via FK; use separate experiment output only.
            bent=copy.deepcopy(start)
            for name,value in [('left_shoulder_pitch_joint',-.25),('left_elbow_joint',.6),('left_shoulder_roll_joint',.15)]:
                bent.joint_state.position[bent.joint_state.name.index(name)]=value
            grasp=fk(bent); pre=grasp.copy(); pre[:3,3]-=.025*grasp[:3,0]
            centre=grasp.copy(); centre[:3,:3]=np.eye(3)
            edge=.0495
            table=np.eye(4); table[:3,3]=[grasp[0,3]+.2,grasp[1,3],grasp[2,3]-.20]
            support=table.copy(); support[2,3]-=.1
            world=[box('work_table',[.6,.8,.05],table),box('support_table',[.8,1.,.07],support)]
            if args.test_obstacle:
                obstacle=grasp.copy(); obstacle[:3,:3]=np.eye(3)
                world.append(box('synthetic_blocking_obstacle',[.20,.20,.20],obstacle))
            target=box('color_cube_synthetic',[edge]*3,centre)
            candidates=[dict(candidate_id=0,pre=pre,grasp=grasp)]
        else:
            a=read(args.adaptation); obs=read(args.observation)
            if a.get('schema')!='g1d_rh56h1_adaptation_drafts_v1' or a.get('execution_allowed') is not False:
                raise ValueError('invalid offline adaptation contract')
            # Strictly preserve calibration blockers; no hypothesis silently promoted.
            from graspnet_offline.rh56h1_adapter import adapt_bundle, load_hand_profile
            provenance=a.get('provenance',{})
            source=Path(provenance.get('candidate_file',''))
            if not source.is_file():
                raise ValueError('original candidate provenance missing/changed')
            source_bundle=read(source)
            require_candidate_sources(source_bundle,a)
            a=adapt_bundle(source_bundle,a['calibration'],load_hand_profile())
            candidates=[]
            for c in a['candidates']:
                blocks=c['candidate_blockers']+c['calibration_blockers']
                if blocks or not c.get('tcp_draft'):
                    report['candidates'].append(dict(candidate_id=c['candidate_id'],status='blocked',reasons=blocks or ['TCP missing']))
                    continue
                d=c['tcp_draft']
                candidates.append(dict(candidate_id=c['candidate_id'],pre=transform(d['torso_pregrasp']['T_frame_tcp']),grasp=transform(d['torso_grasp']['T_frame_tcp'])))
            if not candidates:
                report['status']='blocked_no_calibrated_candidates'
                return 2
            # Scene loading requires the existing adaptive validation, including calibration identity.
            from cube_grasp.adaptive import load_adaptive_settings, decode_adaptive_packet
            cfg,cal,settings=load_adaptive_settings(Path(__file__).resolve().parents[2],require_verified=True)
            decode_adaptive_packet(json.dumps(obs),cfg,cal,settings,obs['capture_unix_s'])
            if len(obs['cubes'])!=1: raise ValueError('single-cube experiment only')
            world=[]
            for name in ('work_table','support_table'):
                item=obs['scene'][name]; t=np.eye(4); t[:3,:3]=qmatrix(item['quaternion_xyzw']); t[:3,3]=item['center_xyz_m']
                world.append(box(name,item['size_xyz_m'],t))
            if not np.allclose(a['calibration']['camera']['T_parent_child'],cfg['T_torso_color_optical'],atol=1e-8):
                raise ValueError('adapter and scene camera transforms differ')
            cube=obs['cubes'][0]; centre=np.eye(4); y=cube['yaw_rad']; centre[:3,:3]=[[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]]; centre[:3,3]=cube['center_m']
            target=box('color_cube_'+cube['color'],[cube['edge_m']]*3,centre)
            report['input_files']=[str(f.resolve()) for f in (args.adaptation,args.observation)]
        # A narrow target↔hand allowance models intended contact only. Tables remain collidable.
        touch=['left_grasp_tcp','left_rh56h1_collision_link','left_hand_palm_link']
        from moveit_msgs.msg import AllowedCollisionEntry
        scene=PlanningScene(); scene.is_diff=True; scene.robot_state.is_diff=True
        scene.world.collision_objects=merge_observed_world(
            original.world.collision_objects,world+[target],synthetic=args.self_test)
        observed_ids={obj.id for obj in world+[target]}
        preserved_ids=[obj.id for obj in scene.world.collision_objects if obj.id not in observed_ids]
        report['preserved_obstacle_ids']=preserved_ids
        scene.allowed_collision_matrix=copy.deepcopy(original.allowed_collision_matrix)
        if args.taught_prelude:
            # The prelude does not get the target-contact allowances of the grasp.
            apply(scene)
            verify_world(scene_read(),world+[target],preserved_ids)
            start,prelude_paths=review_prelude(start)
        acm=scene.allowed_collision_matrix
        for name in [target.id]+touch:
            if name not in acm.entry_names:
                acm.entry_names.append(name)
                for row in acm.entry_values: row.enabled.append(False)
                acm.entry_values.append(AllowedCollisionEntry(enabled=[False]*len(acm.entry_names)))
        for name in touch:
            i,j=acm.entry_names.index(name),acm.entry_names.index(target.id)
            acm.entry_values[i].enabled[j]=acm.entry_values[j].enabled[i]=True
        apply(scene)
        loaded=scene_read()
        verify_world(loaded,world+[target],preserved_ids)
        save(args.output_dir/'scene.json',dict(message_to_ordereddict(loaded)))
        displays=[]
        for c in candidates:
            result=dict(candidate_id=c['candidate_id'],status='running',stages=[])
            report['candidates'].append(result)
            try:
                state_valid(start)
                trajectories=[]; starts=[]; state=copy.deepcopy(start)
                for label,goal in [('pregrasp',c['pre']),('approach',c['grasp'])]:
                    starts.append(copy.deepcopy(state))
                    trajectory=plan(state,goal) if label=='pregrasp' else straight(state,goal)
                    state,metrics=audit(trajectory,state,goal)
                    trajectories.append(trajectory)
                    result['stages'].append(dict(stage=label,**metrics))
                # Attach using ACTUAL FK endpoint, preserving world pose without teleportation.
                actual=fk(state)
                attached=AttachedCollisionObject(); attached.link_name='left_grasp_tcp'; attached.touch_links=touch
                attached.object=copy.deepcopy(target); attached.object.header.frame_id='left_grasp_tcp'
                attached.object.primitive_poses=[pose(payload_in_tcp(actual,centre))]
                diff=PlanningScene(); diff.is_diff=True; diff.robot_state.is_diff=True
                # MoveIt automatically removes the world object when attaching it.
                # Sending a second REMOVE in the same diff makes ApplyPlanningScene fail.
                diff.robot_state.attached_collision_objects=[attached]
                apply(diff)
                readback=scene_read()
                if (not any(o.object.id==target.id for o in readback.robot_state.attached_collision_objects)
                        or any(o.id==target.id for o in readback.world.collision_objects)):
                    raise RuntimeError('attached payload readback missing')
                actual_attachment=next(o for o in readback.robot_state.attached_collision_objects if o.object.id==target.id)
                if (actual_attachment.link_name!='left_grasp_tcp' or set(actual_attachment.touch_links)!=set(touch)
                        or not np.allclose(matrix(actual_attachment.object.pose)@matrix(actual_attachment.object.primitive_poses[0]),payload_in_tcp(actual,centre),atol=1e-6)):
                    raise RuntimeError('attached payload pose/touch-links readback mismatch')
                state.attached_collision_objects=[attached]
                lift=actual.copy(); lift[2,3]+=.05
                starts.append(copy.deepcopy(state))
                trajectory=straight(state,lift)
                state,metrics=audit(trajectory,state,lift)
                trajectories.append(trajectory)
                result['stages'].append(dict(stage='lift_with_attached_cube',**metrics))
                result['status']='three_stage_proxy_path_found'
                result['display_files']=[]
                for i,traj in enumerate(trajectories):
                    save(args.output_dir/f"candidate_{c['candidate_id']}_stage_{i}.json",dict(message_to_ordereddict(traj)))
                    filename=f"candidate_{c['candidate_id']}_display_{i}.json"
                    save_display(traj,starts[i],filename)
                    result['display_files'].append(filename)
                display=DisplayTrajectory(); display.model_id='G1_D'; display.trajectory_start=initial_start
                display.trajectory=prelude_paths+trajectories
                displays.append(display)
            except Exception as exc:
                result.update(status='failed',reason=f'{type(exc).__name__}: {exc}')
            finally:
                detach=PlanningScene(); detach.is_diff=True; detach.robot_state.is_diff=True
                rem=AttachedCollisionObject(); rem.object.id=target.id; rem.object.operation=CollisionObject.REMOVE
                detach.robot_state.attached_collision_objects=[rem]
                apply(detach); apply(scene)
            save(args.output_dir/'report.json',report)
        report['status']='completed'
        if displays:
            display_paths(displays[0].trajectory,displays[0].trajectory_start)
        return 0 if displays else 2
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        return 2
    finally:
        # Restore only this isolated scene, including failure paths.
        if original is not None:
            try:
                original.is_diff=False
                apply(original)
            except Exception as exc:
                report['restore_error']=str(exc)
        save(args.output_dir/'report.json',report)
        rows=''.join('<tr><td>'+html.escape(str(c.get('candidate_id', 'prelude')))+ '</td><td>'+html.escape(c['status'])+'</td><td>'+html.escape(str(c.get('reason',c.get('reasons',''))))+'</td></tr>' for c in ([report['prelude']] if 'prelude' in report else [])+report['candidates'])
        (args.output_dir/'report.html').write_text('<meta charset="utf-8"><h1>离线路径实验</h1><p>不可执行；合成测试：'+str(args.self_test)+'</p><p>手指闭合与物理接触尚未验证。</p><table>'+rows+'</table><p><a href="report.json">完整指标</a></p>')
        print('REPORT='+str(args.output_dir/'report.json'))
        node.destroy_node(); rclpy.shutdown()

if __name__=='__main__':
    raise SystemExit(main())
