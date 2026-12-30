"""Sorting adapters use the same reviewed ProjectService as CLI/web.

Preview returns preview_only, never a fabricated completed motion. A physical
attempt needs a commissioned observer/gripper and an explicit review callback.
"""
import copy
import math

from .core import number, quaternion, vector

PHASE_SPEEDS={'approach':.5,'grasp':.2,'transport':.6,'preplace':.2,'correction':.15}


class ProjectMotionAdapter:
    supports_live=True
    native_interface_verified=False

    def __init__(self,service,*,mode='preview',review=None):
        if mode not in ('preview','live'): raise ValueError('mode must be preview/live')
        self.service=service;self.mode=mode;self.review=review
        self.supports_live=mode=='live'

    def plan(self,stage,trial,snapshot):
        if stage not in PHASE_SPEEDS: raise ValueError('未知分拣运动阶段')
        if trial.get('arm') not in ('left','right'): raise ValueError('必须明确左臂或右臂')
        goals=trial.get('goals',{})
        goal=copy.deepcopy(goals.get('preplace' if stage=='correction' else stage))
        if not isinstance(goal,dict): raise ValueError('缺少已标定的阶段目标：'+stage)
        if stage=='correction':
            correction=trial.get('correction',{})
            if correction.get('delta_frame')!=goal.get('frame','torso_link'):
                raise ValueError('外部修正量坐标系未转换为规划坐标系')
            delta=vector(correction.get('position_delta_m'),3,'correction')
            angle=number(correction.get('orientation_delta_deg'),'correction yaw')
            if math.sqrt(sum(x*x for x in delta))>.010 or abs(angle)>5:
                raise ValueError('修正超过已声明的边界')
            goal['position']=[a+b for a,b in zip(vector(goal['position'],3,'position'),delta)]
            x,y,z,w=quaternion(goal['quaternion_xyzw']);s=math.sin(math.radians(angle)/2);c=math.cos(math.radians(angle)/2)
            goal['quaternion_xyzw']=[c*x-s*y,c*y+s*x,c*z+s*w,c*w-s*z]
        phase=trial.get('phase_speed_scale',PHASE_SPEEDS[stage])
        scale=number(phase.get(stage,PHASE_SPEEDS[stage]) if isinstance(phase,dict) else phase,'phase speed')
        if not 0<scale<=PHASE_SPEEDS[stage]: raise ValueError('阶段速度不得超过已配置比例')
        goal['speed_scale']=scale
        payload='empty' if stage in ('approach','grasp') else trial.get('payload_id')
        if not isinstance(payload,str) or (stage not in ('approach','grasp') and payload=='empty'):
            raise ValueError('搬运必须明确登记所持物体负载，不能回退为空手')
        if snapshot.get('payload_id')!=payload: raise ValueError('所持负载与规划负载不一致')
        state=copy.deepcopy(snapshot.get('state'))
        if not isinstance(state,dict): raise ValueError('缺少完整关节起点')
        if self.mode=='preview' and state.get('provenance')!='offline':
            raise ValueError('预览需要明确离线状态，不能把实时状态悄悄改为离线')
        artifact=self.service.plan(goal,state=state,scene=snapshot.get('scene'),
                                   context={'group':trial['arm']+'_arm','payload_id':payload,'station_id':trial.get('station_id','default')})
        return {'plan_id':artifact['plan_id'],'stage':stage,'valid':artifact['checks']['passed'],
                'state_revision':snapshot['state_revision'],'load_revision':snapshot['load_revision'],
                'provenance':'hardware' if artifact['provenance']=='live' else 'offline_gpu_planning',
                'artifact':artifact,'phase_speed_scale':scale}

    def execute(self,plan,fresh_snapshot):
        if any(plan.get(k)!=fresh_snapshot.get(k) for k in ('state_revision','load_revision')):
            raise ValueError('状态或负载已变化，拒绝旧阶段轨迹')
        if self.mode=='preview':
            return {'status':'preview_only','plan_id':plan['plan_id'],'robot_commands_sent':0,
                    'note':'已规划阶段轨迹；预览不代表运动完成，后续阶段不能据此自动推进。'}
        if self.native_interface_verified is not True or not callable(self.review) or self.review(plan['artifact']) is not True:
            raise ValueError('统一执行接口未完成现场联调，或当前阶段轨迹尚未明确审阅')
        result=self.service.execute(plan['plan_id'],reviewed=True)
        return {'status':'completed' if result.get('state')=='succeeded' and result.get('board_success') is True and result.get('arrival_verified') is True else 'failed',
                'plan_id':plan['plan_id'],'execution':result,'provenance':'hardware'}


class ExistingGripperAdapter:
    """Wrap existing RH56H1GripperStage instances with explicit arm routing.

    Construction does not import ROS or open a device. Callers supply already
    configured left/right stage objects in the ROS process. ACKs remain ACKs.
    """
    supports_live=True
    native_interface_verified=False

    def __init__(self,stages):
        if not isinstance(stages,dict) or set(stages)-{'left','right'}: raise ValueError('抓手路由必须明确到手臂')
        self.stages=dict(stages)

    def _stage(self,trial):
        if self.native_interface_verified is not True: raise ValueError('灵巧手左右路由尚未现场核验')
        side=trial.get('arm')
        if side not in self.stages: raise ValueError('该手臂未接入现有灵巧手驱动')
        width=number(trial.get('object_width_m'),'物体宽度')
        if not .025<=width<=.078: raise ValueError('物体宽度超出现有高层抓手接口范围')
        stage=self.stages[side];stage.object_width_m=width;stage.width_ready=False
        return stage

    def close(self,trial):
        self._stage(trial).close()
        return {'ack':True,'command':'CLOSE','grasp_verified':False}

    def open(self,trial):
        self._stage(trial).preopen()
        return {'ack':True,'command':'PREOPEN','release_verified':False}
