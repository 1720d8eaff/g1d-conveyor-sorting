"""One application service for CLI and browser; no implicit hardware actions."""
from __future__ import annotations
import copy
import importlib.util
import os
import platform
import subprocess
import threading
import time
from pathlib import Path
from uuid import UUID,uuid4
from .core import project_root,load_json,save_json,utc_now,validate_goal,validate_scene,validate_state,validate_artifact
from .planning_worker import PlanningWorker,PlanningWorkerError


class ProjectService:
    def __init__(self,root=None,*,planning_worker_factory=None):
        self.root=Path(root or project_root()).resolve()
        self._planning_worker=None
        self._planning_worker_factory=planning_worker_factory or PlanningWorker
        self._plan_lock=threading.Lock()
        self._scene_lock=threading.RLock()
        self._transports={}
        self._active_transport=None
        self._execute_lock=threading.Lock()

    def close(self):
        with self._plan_lock:
            if self._planning_worker is not None:
                self._planning_worker.close()
                self._planning_worker=None

    @property
    def model(self):
        from .model import load_model
        return load_model(self.root)

    def catalog(self):
        from .sorting import load_catalog
        return load_catalog(self.root)

    @staticmethod
    def _entry(collection, identifier, label):
        if isinstance(collection, dict):
            if identifier in collection: return copy.deepcopy(collection[identifier])
        elif isinstance(collection, list):
            for entry in collection:
                if entry.get('id') == identifier: return copy.deepcopy(entry)
        raise ValueError(f'未知{label}: {identifier}')

    def resolve_context(self, context=None):
        from .joints import GROUPS
        if context is not None and not isinstance(context, dict): raise ValueError('规划上下文必须为对象')
        value={'group':'left_arm','payload_id':'empty','station_id':'default'}
        value.update(context or {})
        if set(value)!={'group','payload_id','station_id'}: raise ValueError('未知规划上下文字段')
        if any(not isinstance(v,str) for v in value.values()): raise ValueError('上下文标识必须是字符串')
        if value['group'] not in GROUPS: raise ValueError('未知关节组 group')
        catalog=self.catalog()
        self._entry(catalog['payloads'],value['payload_id'],'负载 payload')
        self._entry(catalog['stations'],value['station_id'],'工位 station')
        return value

    def context_snapshot(self, context):
        catalog=self.catalog()
        return {'context':copy.deepcopy(context),
                'payload':self._entry(catalog['payloads'],context['payload_id'],'负载'),
                'station':self._entry(catalog['stations'],context['station_id'],'工位')}

    def model_for_context(self, context):
        from .model import load_model
        context=self.resolve_context(context)
        snapshot=self.context_snapshot(context)
        payload=snapshot['payload']
        if isinstance(payload,dict) and 'model' in payload: payload=payload['model']
        if context['payload_id']=='empty': payload=None
        elif not isinstance(payload,dict) or payload.get('mass_kg') is None:
            raise ValueError('该负载尚未登记质量、重心和碰撞包络，不能用于规划')
        model=load_model(self.root,group=context['group'],payload=payload)
        station=snapshot['station']
        if context['station_id']!='default':
            # Alternate stations need explicit measured geometry; labels alone are not a setup.
            if not isinstance(station,dict) or not station.get('fixed_joint_positions'):
                raise ValueError('工位缺少明确的固定关节配置')
            from .core import number
            fixed=station['fixed_joint_positions']
            if not isinstance(fixed,dict) or set(fixed)-set(model['fixed_joint_defaults']):
                raise ValueError('工位只能覆盖已声明的非实测固定关节，不能覆盖活动或实测关节')
            for name,value in fixed.items():
                value=number(value,name)
                if name not in model['all_joint_limits'] or not model['all_joint_limits'][name][0]<=value<=model['all_joint_limits'][name][1]:
                    raise ValueError('工位固定关节超出模型限位：'+name)
            model['fixed_joint_defaults'].update(fixed)
            model['station_verified']=station.get('verified') is True
            model['selected_station']=station
            from .model import refresh_model_signature
            refresh_model_signature(self.root,model)
        return model

    def scene_for_context(self, context=None):
        if context is None or context.get('station_id','default')=='default': return self.scene()
        station=self.context_snapshot(self.resolve_context(context))['station']
        if not isinstance(station,dict) or not isinstance(station.get('scene'),dict):
            raise ValueError('工位缺少对应场景')
        return validate_scene(station['scene'])

    def precision_status(self):
        from .sorting import validate_catalog
        catalog=self.catalog()
        return {'target':{'position_m':.010,'yaw_deg':5.,'success_rate':.95},
                'measurement_target':{'position_m':.003,'yaw_deg':1.},
                'catalog':catalog,'registration':validate_catalog(catalog),
                'hardware_acceptance':False,'compensation_enabled':False,
                'lift':{'measured':False,'enabled':False,'reason':'缺少经验证的位置反馈和控制接口'},
                'note':'本页只读取本地配置；实际验收以完整基准报告为准。'}

    def doctor(self):
        from .gpu_health import gpu_recovery_status
        model=self.model
        gpu=[]
        try:
            completed=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
            gpu=completed.stdout.strip().splitlines()
        except (OSError,subprocess.TimeoutExpired): pass
        return {'project':'g1_move','python':platform.python_version(),'planning_python':str(self.root/'.venv/bin/python'),
                'curobo_installed':importlib.util.find_spec('curobo') is not None,
                'gpu':gpu,'gpu_health':gpu_recovery_status(),'backend':'cuRoboV2.MotionPlanner',
                'model_id':model['model_id'],'model_verified':model.get('model_verified',False),
                'tcp_verified':model.get('tcp_verified',False),'station_verified':model.get('station_verified',False),
                'onsite_verified':self.scene()['onsite_verified'],
                'collision_verified':model.get('collision_verified',False),
                'backend_policy_check':'required_at_execution; doctor_does_not_connect',
                'doctor_is_read_only':True,
                'gateway':os.environ.get('G1_MOVE_GATEWAY','http://127.0.0.1:8766'),
                'note':'doctor 仅检查本机软件，不连接机器人；验证标记未完成时执行会被拒绝。'}

    def _transport(self, model=None):
        if model is None and self._active_transport is not None: return self._active_transport
        if os.environ.get('G1_MOVE_EXECUTION_TRANSPORT')=='legacy':
            from .execution import HTTPTransport
            if 'legacy' not in self._transports:
                self._transports['legacy']=HTTPTransport(os.environ.get('G1_MOVE_GATEWAY','http://127.0.0.1:8766'))
            return self._transports['legacy']
        from .board_transport import BoardHTTPTransport
        config=load_json(self.root/'config/hardware.json')
        model=model or self.model
        key=(model.get('group','left_arm'),model.get('model_signature'))
        if key not in self._transports:
            self._transports[key]=BoardHTTPTransport(base_url=config['forwarded_url'],token_path=self.root/config['token_file'],
                                                   model=model,record_dir=self.root/'runs'/'unified_execution')
        return self._transports[key]

    def state(self,offline=False):
        if offline:
            result=load_json(self.root/'config/offline_state.json')
            result['provenance']='offline'
            result['source_verified']=False
        else:
            result=self._transport().get_state()
        validate_state(result,self.model,require_live=not offline)
        return result

    def scene(self):
        with self._scene_lock:
            return validate_scene(load_json(self.root/'config/scene.json'))

    def update_scene(self,scene):
        with self._scene_lock:
            value=copy.deepcopy(scene)
            value['schema_version']=1; value['frame']='torso_link'
            value['revision']=self.scene()['revision']+1
            value['onsite_verified']=False
            validate_scene(value)
            save_json(self.root/'config/scene.json',value)
            return value

    def geometry(self,state=None,context=None):
        from .model import web_geometry
        model=self.model_for_context(context) if context is not None else self.model
        state=state or self.state(offline=True)
        positions=dict(state['joint_positions']);positions.update(model['fixed_joint_defaults'])
        return web_geometry(model,positions)

    def plan(self,goal,state=None,scene=None,context=None):
        model=self.model_for_context(context) if context is not None else self.model
        context=self.resolve_context(context) if context is not None else {'group':'left_arm','payload_id':'empty','station_id':'default'}
        goal=validate_goal(goal,model=model)
        state=copy.deepcopy(state) if state is not None else self.state()
        validate_state(state,model)
        scene=validate_scene(scene if scene is not None else self.scene_for_context(context))
        source_scene=copy.deepcopy(scene)
        if model['base_link']!=scene['frame']:
            from .model import transform_scene_for_model
            scene=transform_scene_for_model(scene,state,model)
        fixed=dict(model['fixed_joint_defaults'])
        for name in model.get('observed_fixed_joint_names',[]):
            if name not in state['joint_positions']: raise ValueError(f'缺少固定关节实测值 {name}')
            fixed[name]=state['joint_positions'][name]
        from .execution import safety_model_snapshot
        artifact={'schema_version':1,'plan_id':str(uuid4()),'created_at':utc_now(),'provenance':state['provenance'],
                  'source_state':state,'goal':goal,'model_id':model['model_id'],
                  'model_signature':model.get('model_signature'),'model_snapshot':safety_model_snapshot(model),
                  'scene':scene,'fixed_joints':fixed,'checks':{'passed':False},'timing':{},
                  'evidence':'offline_gpu_planning' if state['provenance']=='offline' else 'live_state_planning_no_execution'}
        artifact['context']=context
        artifact['source_scene']=source_scene
        if (self.root/'config/sorting_catalog.json').exists():
            artifact['context_snapshot']=self.context_snapshot(context)
        run_dir=self.root/'runs'/artifact['plan_id'];run_dir.mkdir(parents=True,exist_ok=False)
        started=time.perf_counter()
        with self._plan_lock:
            try:
                if self._planning_worker is None or self._planning_worker.model!=model:
                    if self._planning_worker is not None:self._planning_worker.close()
                    self._planning_worker=self._planning_worker_factory(self.root,model)
                artifact.update(self._planning_worker.plan(goal,state,scene,fixed))
                artifact['timing']['request_wall_sec']=time.perf_counter()-started
                if artifact['checks']['passed']: validate_artifact(artifact,model,scene)
            except Exception as exc:
                artifact['checks']={'passed':False,'reason':str(exc),'error_type':type(exc).__name__}
                if isinstance(exc,PlanningWorkerError):
                    artifact['checks'].update(category=exc.category,error_type=exc.error_type,stage=exc.stage)
                    artifact['planning_runtime']=exc.runtime
                artifact['timing']['request_wall_sec']=time.perf_counter()-started
                artifact.pop('trajectory',None)
            save_json(run_dir/'plan.json',artifact)
        return artifact

    def load_plan(self,plan_id):
        # Never let web-supplied ids become arbitrary filesystem paths.
        normalized=str(UUID(str(plan_id)))
        if normalized!=str(plan_id): raise ValueError('plan_id must be canonical UUID')
        return load_json(self.root/'runs'/normalized/'plan.json')

    def execute(self,plan_id,reviewed=False):
        if reviewed is not True: raise ValueError('必须明确指定并审阅轨迹')
        artifact=self.load_plan(plan_id)
        context=artifact.get('context')
        model=self.model_for_context(context) if context is not None else self.model
        scene=self.scene_for_context(context)
        if artifact.get('source_scene',artifact['scene'])!=scene: raise ValueError('工位场景已改变，请重新规划')
        if artifact.get('context_snapshot') is not None and artifact['context_snapshot']!=self.context_snapshot(context):
            raise ValueError('负载或工位登记已改变，请重新规划')
        if model['base_link']!=scene['frame']:
            from .model import transform_scene_for_model
            scene=transform_scene_for_model(scene,artifact['source_state'],model)
        validate_artifact(artifact,model,scene)
        if artifact['provenance']!='live': raise ValueError('离线轨迹禁止真机执行')
        # Gateway repeats all checks against current files/state immediately before publish.
        if not self._execute_lock.acquire(blocking=False): raise ValueError('已有执行请求，不能切换控制对象')
        try:
            transport=self._transport(model=model)
            if self._active_transport is not None and self._active_transport is not transport:
                try:control=self._active_transport.get_control()
                except Exception as exc: raise ValueError('原执行控制状态未知，保留原取消入口') from exc
                if control.get('activity_known') is not True or control.get('outstanding') is not False:
                    raise ValueError('原执行尚未结束或控制状态未知，保留原取消入口')
            self._active_transport=transport
            result=transport.execute(artifact,scene,reviewed=True)
            save_json(self.root/'runs'/plan_id/'execution.json',result)
            return result
        finally:self._execute_lock.release()

    def active_execution(self):
        return self._transport().get_control()

    def cancel(self,goal_id):
        transport=self._transport()
        if goal_id=='active':
            goal_id=transport.get_control().get('gateway_owned_goal_id')
            if not goal_id: raise ValueError('没有可取消的活动轨迹；这不表示控制已释放')
        return transport.cancel(str(UUID(str(goal_id))))
