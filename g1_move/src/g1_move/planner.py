"""cuRoboV2 MotionPlanner adapter. CUDA is imported only when planning starts."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import numpy as np
from .core import (load_json, save_json, validate_goal, validate_state, validate_scene,
                   validate_trajectory, sample_trajectory, xyzw_to_wxyz)


def scene_to_curobo(scene):
    validate_scene(scene)
    return {'cuboid':{b['name']:{'dims':b['size'], 'pose':b['position']+xyzw_to_wxyz(b['quaternion_xyzw'])} for b in scene['boxes']}}


def solver_diagnostics(result):
    """Read only a normally returned result; never call after a CUDA exception."""
    if result is None:
        return {'result_returned':False,'stage':'ik_or_graph_search',
                'reason':'逆运动学或路径搜索未找到可用解，请检查目标姿态、关节范围和碰撞场景。'}
    def values(value):
        if value is None:return None
        if hasattr(value,'detach'):value=value.detach().cpu().numpy()
        def finite(item):
            if isinstance(item,list):return [finite(x) for x in item]
            if isinstance(item,float) and not math.isfinite(item):return None
            return item
        return finite(np.asarray(value).tolist())
    diagnostics={'result_returned':True,'stage':'trajectory_optimization',
                 'reason':'轨迹优化未同时通过位姿、碰撞和运动约束，具体误差见诊断记录。'}
    for source,destination in [('success','success'),('feasible','feasible'),
                               ('position_error','position_error_m'),('rotation_error','orientation_error_rad')]:
        diagnostics[destination]=values(getattr(result,source,None))
    diagnostics['interpolated_feasible']=values(getattr(getattr(result,'interpolated_metrics',None),'feasible',None))
    diagnostics['trajectory_dt_sec']=values(getattr(getattr(result,'js_solution',None),'dt',None))
    if np.asarray(diagnostics['success']).any():diagnostics.pop('reason')
    return diagnostics


def retime_for_board(positions, joint_names, model, dt, speed_scale=1.):
    """Slow only as much as segment speed requires; never old relay fixed scaling."""
    if isinstance(speed_scale,bool) or not isinstance(speed_scale,(int,float)) or not math.isfinite(speed_scale) or not 0<speed_scale<=1:
        raise ValueError('speed_scale must be finite and in (0,1]')
    q=np.asarray(positions,dtype=float)
    if q.ndim!=2 or q.shape[1]!=len(joint_names) or len(q)<2 or not np.isfinite(q).all():
        raise ValueError('规划器返回非法轨迹')
    if dt<=0: raise ValueError('invalid planner dt')
    limits=np.array([min(.35,model['velocity_limits'][n]) for n in joint_names])
    # 2% numerical headroom, no speedup. Time scaling preserves geometric path.
    factor=max(1.,float(np.max(np.abs(np.diff(q,axis=0))/dt/limits))*1.02)/speed_scale
    traj={'joint_names':list(joint_names),'points':[{'positions':row.tolist(),'time_from_start':float(i*dt*factor)} for i,row in enumerate(q)]}
    # Subdivide any long position segment without altering its linear path.
    points=[traj['points'][0]]
    for a,b in zip(traj['points'],traj['points'][1:]):
        n=max(1,math.ceil(max(abs(y-x) for x,y in zip(a['positions'],b['positions']))/.08))
        for i in range(1,n+1):
            f=i/n
            points.append({'positions':[x+f*(y-x) for x,y in zip(a['positions'],b['positions'])],
                           'time_from_start':a['time_from_start']+f*(b['time_from_start']-a['time_from_start'])})
    traj['points']=points
    validate_trajectory(traj,model)
    return traj,factor


class CuroboPlanner:
    def __init__(self,root,model):
        self.root=Path(root); self.model=model
        self.planner=None; self._fixed_key=None; self._scene_key=None; self.calls=0
        self.stage='idle'
        settings=self.root/'config/planner.json'
        self.settings=load_json(settings) if settings.exists() else {}

    def _prepare(self,fixed_joints,scene):
        import torch
        from curobo.motion_planner import MotionPlanner,MotionPlannerCfg
        from curobo._src.geom.types import SceneCfg
        from curobo.content import get_task_configs_path
        import yaml
        from .model import build_curobo_config
        if not torch.cuda.is_available(): raise RuntimeError('CUDA 不可用，不能生成 cuRoboV2 轨迹')
        fixed_key=json.dumps(fixed_joints,sort_keys=True)
        world=scene_to_curobo(scene); scene_key=json.dumps(world,sort_keys=True)
        prepare_start=time.perf_counter()
        rebuilt=self.planner is None or self._fixed_key!=fixed_key
        if rebuilt:
            if self.planner is not None:
                self.planner.destroy(); self.planner=None
                import gc; gc.collect(); torch.cuda.empty_cache()
            robot_path=build_curobo_config(self.model,fixed_joints,self.root/'runs/model_snapshot')
            graph_path=Path(get_task_configs_path())/'graph_planner/exact_graph_planner.yml'
            graph=yaml.safe_load(graph_path.read_text())
            graph['graph_planner'].update({'max_nodes':4000,'feasibility_buffer_size':128,'steer_buffer_size':512,'sampler_buffer_size':512})
            cfg=MotionPlannerCfg.create(robot=str(robot_path), scene_model=world,graph_planner_config=graph,
                collision_cache={'cuboid':64}, self_collision_check=True,
                num_ik_seeds=int(self.settings.get('num_ik_seeds',16)),
                num_trajopt_seeds=int(self.settings.get('num_trajopt_seeds',2)),
                interpolation_dt=.025,interpolation_buffer_size=1000,
                position_tolerance=.005,orientation_tolerance=.05,
                use_cuda_graph=bool(self.settings.get('use_cuda_graph',True)))
            self.planner=MotionPlanner(cfg)
            self._solver_names=list(self.planner.joint_names)
            self._to_solver,self._to_model=joint_permutation(self.model['joint_names'],self._solver_names)
            self._fixed_key=fixed_key
            # Warmup is timed separately from the first real planning request.
            # Upstream PRM warmup assumes enough random collision-free samples;
            # narrow whole-body envelopes can produce fewer and break batching.
            # Keep PRM enabled for real requests; skip only random PRM warmup.
            self.planner.warmup(enable_graph=False,num_warmup_iterations=1)
            self.calls=0
        elif scene_key!=self._scene_key:
            self.planner.update_world(SceneCfg.create(world))
        self._scene_key=scene_key
        torch.cuda.synchronize()
        return {'initialize_and_warmup_sec':time.perf_counter()-prepare_start,'planner_rebuilt':rebuilt}

    def plan(self,goal,state,scene,fixed_joints):
        from .model import forward_kinematics
        self.stage='input_validation'
        validate_state(state,self.model); validate_scene(scene,self.model['base_link'])
        goal=validate_goal(goal,self.model)
        joint_goal=goal.get('type')=='joint'
        if set(fixed_joints)&set(self.model['joint_names']):
            raise ValueError('Active joints must not be frozen in planning request')
        all_q=dict(state['joint_positions']);all_q.update(fixed_joints)
        start_pose=forward_kinematics(self.model,all_q)
        if not joint_goal: goal.setdefault('quaternion_xyzw',start_pose['quaternion_xyzw'])
        # Unreachable absurd positions fail before allocating the GPU.
        if not joint_goal and np.linalg.norm(goal['position'])>3:
            raise ValueError('目标位于机器人可达区域之外（距离躯干超过 3m）')
        self.stage='prepare_and_warmup'
        timing=self._prepare(fixed_joints,scene)
        import torch
        from curobo.types import JointState,GoalToolPose
        q0=np.array([state['joint_positions'][n] for n in self.model['joint_names']])
        q_tensor=torch.tensor(q0[None][:,self._to_solver],device='cuda',dtype=torch.float32)
        self.stage='start_feasibility'
        if not bool(self.planner.graph_planner.check_samples_feasibility(q_tensor).all()):
            raise ValueError('起点处于碰撞或超限状态，不能规划；请检查离线样例、固定姿态与场景')
        # Cross-check independent URDF FK and CUDA FK at every planning start.
        self.stage='start_fk_crosscheck'
        ks=self.planner.compute_kinematics(JointState.from_position(q_tensor,joint_names=self._solver_names))
        gpu_start=ks.tool_poses.position.detach().cpu().numpy().reshape(-1,3)[0]
        fk_delta=float(np.linalg.norm(gpu_start-np.array(start_pose['position'])))
        gpu_quat=ks.tool_poses.quaternion.detach().cpu().numpy().reshape(-1,4)[0].astype(float)
        gpu_quat=gpu_quat[[1,2,3,0]];gpu_quat/=np.linalg.norm(gpu_quat)
        fk_rot_delta=2*math.acos(min(1.,abs(float(np.dot(gpu_quat,start_pose['quaternion_xyzw'])))))
        if fk_delta>1e-4 or fk_rot_delta>1e-3: raise ValueError(f'URDF/CUDA FK不一致: {fk_delta}m, {fk_rot_delta}rad')
        if joint_goal:
            target=JointState.from_position(torch.tensor([[goal['joint_positions'][n] for n in self._solver_names]],device='cuda',dtype=torch.float32),joint_names=self._solver_names)
        else:
            target=GoalToolPose(tool_frames=self.planner.tool_frames,
                position=torch.tensor(goal['position'],device='cuda',dtype=torch.float32).reshape(1,1,1,1,3),
                quaternion=torch.tensor(xyzw_to_wxyz(goal['quaternion_xyzw']),device='cuda',dtype=torch.float32).reshape(1,1,1,1,4))
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        self.stage='plan_cspace' if joint_goal else 'plan_pose'
        solve=self.planner.plan_cspace if joint_goal else self.planner.plan_pose
        result=solve(target,JointState.from_position(q_tensor,joint_names=self._solver_names),
                                       max_attempts=int(self.settings.get('max_attempts',5)))
        self.stage='solve_synchronize'
        torch.cuda.synchronize()
        timing.update({'solve_wall_sec':time.perf_counter()-started,'warm_call_index':self.calls,
                       'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                       'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20})
        self.calls+=1
        self.stage='solver_result'
        diagnostics=solver_diagnostics(result)
        if result is None or not bool(result.success.any()):
            return {'goal':goal,'checks':{'passed':False,'category':'no_solution',
                    'reason':diagnostics['reason'],'solver':diagnostics},'timing':timing}
        self.stage='interpolation_and_retime'
        dense=result.get_interpolated_plan()
        q=dense.position.detach().cpu().numpy().reshape(-1,len(q0)).astype(float)[:,self._to_model]
        if np.max(np.abs(q[0]-q0))>.002: raise ValueError('规划轨迹起点与输入状态不一致')
        q[0]=q0
        trajectory,scale=retime_for_board(q,self.model['joint_names'],self.model,self.planner.trajopt_solver.config.interpolation_dt,speed_scale=goal.get('speed_scale',1.))
        sample_start=time.perf_counter()
        self.stage='sampled_validation'
        sampled=sample_trajectory(trajectory,.002)
        positions=np.array([p['positions'] for p in sampled['points']],dtype=np.float32)
        feasible=True; checked=0
        for i in range(0,len(positions),512):
            mask=self.planner.graph_planner.check_samples_feasibility(torch.tensor(positions[i:i+512][:,self._to_solver],device='cuda'))
            feasible=feasible and bool(mask.all()); checked+=len(mask.reshape(-1))
        end_q=dict(fixed_joints); end_q.update(zip(self.model['joint_names'],trajectory['points'][-1]['positions']))
        endpoint=forward_kinematics(self.model,end_q)
        if joint_goal:
            joint_error=float(np.max(np.abs(np.asarray(trajectory['points'][-1]['positions'])-np.array([goal['joint_positions'][n] for n in self.model['joint_names']]))))
            poserr=roterr=None
            passed=feasible and joint_error<=.005
        else:
            joint_error=None
            poserr=float(np.linalg.norm(np.array(endpoint['position'])-goal['position']))
            dot=abs(float(np.dot(endpoint['quaternion_xyzw'],goal['quaternion_xyzw'])))
            roterr=2*math.acos(min(1.,max(0.,dot)))
            passed=feasible and poserr<=.005 and roterr<=.05
        from .execution import trajectory_signature
        timing['sample_validation_sec']=time.perf_counter()-sample_start
        timing['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
        self.stage='complete'
        return {'goal':goal, 'trajectory':trajectory,
                'checks':{'passed':passed,'category':'passed' if passed else 'trajectory_validation',
                    **({} if passed else {'reason':'板端插值采样后的碰撞、限位或终点误差检查未通过。'}),
                    'solver':diagnostics,'collision_and_limits_passed':feasible,
                    'board_interpolation':'piecewise_linear_position_time','sample_period_sec':.002,
                    'validated_sample_count':checked,'sampling_note':'500Hz ticks plus all trajectory knots; discrete check, not continuous-time proof',
                    'start_fk_crosscheck_error_m':fk_delta,'start_fk_orientation_error_rad':fk_rot_delta,'endpoint_position_error_m':poserr,
                    'endpoint_orientation_error_rad':roterr,'endpoint_joint_error_rad':joint_error,'model_estimated_tcp':endpoint,
                    'time_scale_from_segment_velocity':scale,'phase_speed_scale':goal.get('speed_scale',1.),'trajectory_sha256':trajectory_signature(trajectory),
                    'sent_fields':['positions','time_from_start'],'torque_compensation_verified':False},'timing':timing}


def joint_permutation(model_names, solver_names):
    """Validated name mapping; external artifacts retain shared board order."""
    if len(set(model_names))!=len(model_names) or len(set(solver_names))!=len(solver_names) or set(model_names)!=set(solver_names):
        raise ValueError('cuRobo joint set does not match selected group')
    return [model_names.index(n) for n in solver_names], [solver_names.index(n) for n in model_names]
