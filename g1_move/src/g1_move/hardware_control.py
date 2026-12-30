"""Real-state console transport. Never ARM or replay a pose automatically."""
from __future__ import annotations
import copy
import json
import math
import secrets
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .control_web import ControlRuntime
from .core import save_json, utc_now


MEASURED_AXES=('torso_Joint','Yaw_Joint')+tuple(
    f'{side}_{suffix}_joint' for side in ('left','right')
    for suffix in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw'))


class BoardHTTPClient:
    def __init__(self,url,token_path,timeout=.8):
        parsed=urlsplit(url)
        if parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost') or parsed.username or parsed.query or parsed.fragment or parsed.path not in ('','/'):
            raise ValueError('真机接口只能使用 SSH 转发到本机的 HTTP 地址')
        self.url=url.rstrip('/');self.timeout=timeout
        self.token=Path(token_path).read_text().strip()
        if len(self.token)<16: raise ValueError('板端接口令牌无效')

    def request(self,path,payload=None):
        body=None if payload is None else json.dumps(payload,allow_nan=False).encode()
        req=Request(self.url+path,data=body,headers={'Authorization':'Bearer '+self.token,'Content-Type':'application/json'})
        try:
            timeout=max(self.timeout,12.) if path=='/precision/prepare' else self.timeout
            with urlopen(req,timeout=timeout) as response:
                data=json.loads(response.read(131072))
        except HTTPError as exc:
            try: value=json.loads(exc.read(131072))
            except (ValueError,OSError): value={}
            raise ValueError(value.get('error',f'板端拒绝请求：{exc.code}')) from exc
        except (URLError,TimeoutError,OSError) as exc:
            raise RuntimeError(f'板端连接不可用：{exc}') from exc
        if not isinstance(data,dict): raise RuntimeError('板端响应无效')
        return data


class HardwareRuntime(ControlRuntime):
    """Render measured joints; forward time-bounded input, never model positions."""
    def __init__(self,root,client=None,scene_factory=None,start_threads=True,clock=time.monotonic,lift_reference_m=None):
        self.root=Path(root);self.clock=clock
        config={}
        if client is None:
            config=json.loads((self.root/'config/hardware.json').read_text())
        operator_reference=lift_reference_m is not None or 'lift_reference_m' in config
        if lift_reference_m is None:lift_reference_m=config.get('lift_reference_m',.15)
        if (isinstance(lift_reference_m,bool) or not isinstance(lift_reference_m,(int,float))
                or not math.isfinite(lift_reference_m) or not 0.<=lift_reference_m<=.5):
            raise ValueError('lift_reference_m 必须是 0..0.5 m 范围内的有限显示参考值')
        self.lift_reference_m=float(lift_reference_m)
        reference_source='操作者设定' if operator_reference else '兼容旧版默认'
        self.lift_reference_note=f'升降 {self.lift_reference_m:g} m：{reference_source}的显示参考，非实测，不用于运动命令。'
        if client is None:
            client=BoardHTTPClient(config['forwarded_url'],self.root/config['token_file'])
        self.client=client
        self.lock=threading.RLock();self.done=threading.Event()
        self.cached={};self.received=clock();self.connected=False;self.link_error=None
        self.owns_session=False;self._fault_stopped=False
        self._precision_begin_pending=False;self._control_generation=0
        self._precision_prepare_pending=None
        self._precision_restore_pending=None
        self.jpeg=None;self.frame_at=None;self.render_error=None;self.render_ms=0.;self.frames=0
        self.started_at=utc_now();self.events=[];self.last_status=None
        self.record=self.root/'runs'/f'hardware-control-{time.strftime("%Y%m%d-%H%M%S")}-{secrets.token_hex(3)}.json'
        self._receive(self.client.request('/state/live'))
        if scene_factory is None:
            from .control_model import MujocoScene
            scene_factory=MujocoScene
        self.scene=scene_factory(root)
        self.axes=copy.deepcopy(self.cached.get('axes',[]))
        arm_window=max((a.get('window',0.) for a in self.axes if a.get('group') in ('left','right')),default=0.)
        waist_window=max((a.get('window',0.) for a in self.axes if a.get('group')=='body'),default=0.)
        self.render_period=1/30
        self.metadata=dict(self.scene.metadata,mode='hardware',hardware_enabled=True,
                           initial_pose='真实 LowState；'+self.lift_reference_note,
                           limitations=[self.lift_reference_note,'复位只回到本次接管姿态。','低速小范围联调，未做自动避碰。','手部外观和动力学参数未经实物校核。'],
                           feedback_source='board raw LowState',lift_measured=False,
                           lift_reference_m=self.lift_reference_m,lift_reference_note=self.lift_reference_note,
                           limits_description=f'接管姿态附近：臂 ±{arm_window:g} rad、腰 ±{waist_window:g} rad；同时受模型限位约束，不进行自动避碰')
        self.camera_state=dict(self.metadata.get('default_camera',{'azimuth':160.,'elevation':-14.,'distance':2.65}))
        self.control=self
        self.threads=[]
        if start_threads:
            self.threads=[threading.Thread(target=self._control_loop,name='hardware-state',daemon=True),
                          threading.Thread(target=self._render_loop,name='hardware-render',daemon=True)]
            for thread in self.threads:thread.start()

    def _receive(self,state,elapsed=0.):
        if state.get('mode')!='hardware' or state.get('hardware_enabled') is not True or not isinstance(state.get('positions'),dict):
            raise ValueError('板端模式/反馈格式错误，不允许切回离线状态')
        positions=state['positions']
        if set(MEASURED_AXES+('lift',))-set(positions):
            raise ValueError('真实反馈缺少腰臂关节，不能使用离线姿态补齐')
        for name in MEASURED_AXES+('lift',):
            value=positions[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError('真实关节反馈不是有限数值')
        age=state.get('lowstate_age')
        if isinstance(age,bool) or not isinstance(age,(int,float)) or not math.isfinite(age) or age<0:
            raise ValueError('真实反馈时间无效，禁止使用该状态')
        epoch=state.get('epoch');sample=state.get('sample_monotonic')
        if type(epoch) is not int or epoch<0:
            raise ValueError('板端操作序号无效')
        if isinstance(sample,bool) or not isinstance(sample,(int,float)) or not math.isfinite(sample) or sample<0:
            raise ValueError('板端采样时间无效')
        with self.lock:
            # Concurrent responses may arrive after a stop/re-arm epoch.
            if self.cached and state.get('epoch',-1)<self.cached.get('epoch',0):return
            if self.cached and state.get('sample_monotonic',0)<self.cached.get('sample_monotonic',0):return
            self.cached=copy.deepcopy(state)
            # Local visualization only; never modify board feedback or commands.
            self.cached['positions']['lift']=self.lift_reference_m
            self.cached.update(lift_reference_m=self.lift_reference_m,lift_measured=False,
                               lift_reference_note=self.lift_reference_note)
            self.cached['lowstate_age']=float(age)+elapsed
            self.received=self.clock();self.connected=True;self.link_error=None
            self.axes=copy.deepcopy(state.get('axes',[]))
            if state.get('backend_state')=='DISARMED' and state.get('control_released') is True:
                self.owns_session=False

    def snapshot(self):
        with self.lock:
            state=copy.deepcopy(self.cached)
            age=max(0,self.clock()-self.received)+float(state.get('lowstate_age',1e9))
            fresh=self.connected and bool(state.get('feedback_fresh')) and age<=.2
            state.update(connected=self.connected,feedback_fresh=fresh,lowstate_age=age)
            state['hardware_ready']=fresh and bool(state.get('hardware_ready'))
            if not fresh:
                state['measured_stopped']=False
                state['holding']=None;state['control_released']=None
                state['reason']=self.link_error or '真实反馈已过期，禁止新增运动'
            state['render']={'available':self.jpeg is not None,'age_s':None if self.frame_at is None else time.monotonic()-self.frame_at,
                             'error':self.render_error,'render_ms':self.render_ms,'frames':self.frames}
            return state

    def poll_once(self):
        started=self.clock()
        try:self._receive(self.client.request('/state/live'),self.clock()-started)
        except (ValueError,RuntimeError,OSError) as exc:
            with self.lock:self.connected=False;self.link_error=str(exc)
        state=self.snapshot()
        bad_render=self.render_error or (self.frame_at is not None and time.monotonic()-self.frame_at>.6)
        if self.owns_session and (not state['feedback_fresh'] or bad_render) and not self._fault_stopped:
            self._fault_stopped=True
            try:self.stop('反馈或画面中断，已请求停止输入')
            except (ValueError,RuntimeError,OSError):pass
        status=(state.get('backend_state'),state.get('status'),state.get('connected'))
        if status!=self.last_status:
            self.events.append({'at':utc_now(),'backend_state':status[0],'status':status[1],
                                'connected':status[2],'reason':state.get('reason')})
            self.last_status=status
        return state

    def _set_scene_positions(self,positions):
        self.scene.set_measured_positions(positions)

    def _control_loop(self):
        while not self.done.is_set():
            try:self.poll_once()
            except Exception as exc:
                with self.lock:self.connected=False;self.link_error=f'真实状态读取异常：{exc}'
                if self.owns_session and not self._fault_stopped:
                    self._fault_stopped=True
                    try:self.stop('状态读取异常，停止输入')
                    except Exception:pass
            with self.lock:
                precision_busy = (
                    self._precision_prepare_pending or self._precision_begin_pending or self._precision_restore_pending
                    or (self.cached.get('precision_experiment') or {}).get('active') is True
                )
            self.done.wait(.05 if precision_busy else .02)

    def _forward(self,path,payload):
        started=self.clock()
        try:state=self.client.request(path,payload)
        except ValueError:
            self.poll_once()
            raise
        self._receive(state,self.clock()-started)
        return self.snapshot()

    def _require_view(self):
        state=self.snapshot()
        if not state['feedback_fresh']:raise ValueError('真实反馈不新鲜，禁止接管、点动或开始试验')
        if self.render_error or self.frame_at is None or time.monotonic()-self.frame_at>.6:
            raise ValueError('实时画面未就绪，禁止接管、点动或开始试验')

    def _precision_locked(self, state=None):
        state=self.cached if state is None else state
        experiment=state.get('precision_experiment') or {}
        return (bool(self._precision_prepare_pending) or bool(self._precision_restore_pending) or self._precision_begin_pending or experiment.get('active') is True
                or experiment.get('requires_recovery') is True)

    @staticmethod
    def _upper_profile(profile):
        return (isinstance(profile,dict) and profile.get('strategy_kind')=='upper'
                and profile.get('allow_tracking') is True and profile.get('allow_restore') is False)

    @staticmethod
    def _precision_prepared(state):
        runtime=state.get('precision_runtime') or {}
        return (runtime.get('prepared') is True and runtime.get('epoch')==state.get('epoch')
                and runtime.get('profile_id')==(state.get('precision_profile') or {}).get('profile_id'))

    def precision_prepare(self,payload):
        if (not isinstance(payload,dict) or set(payload)!={'epoch','reviewed_profile_id'}
                or type(payload.get('epoch')) is not int or not isinstance(payload.get('reviewed_profile_id'),str)):
            raise ValueError('准备重力进程需要当前操作序号和已审阅方案编号')
        self._require_view()
        with self.lock:
            state=self.snapshot();profile=state.get('precision_profile') or {}
            if (not self._upper_profile(profile) or profile.get('consumed') is True
                    or profile.get('profile_id')!=payload['reviewed_profile_id']
                    or payload['epoch']!=state.get('epoch') or state.get('backend_state')!='ARMED'
                    or self._precision_locked(state) or state.get('owner') or state.get('lease')
                    or state.get('operation') is not None or state.get('status')!='locked'):
                raise ValueError('重力进程准备需要本轮ARM完成、点动已锁定且没有其他试验')
            version=self._control_generation;ticket=object()
            self._precision_prepare_pending=ticket
        def current():
            return version==self._control_generation and self.cached.get('epoch')==payload['epoch']
        try:
            self.client.request('/precision/prepare',dict(payload))
            with self.lock:
                if not current():raise ValueError('重力准备响应已过期，不会恢复或启动试验')
            started=self.clock();next_state=self.client.request('/state/live')
            with self.lock:
                if not current():raise ValueError('重力准备响应已过期，不会恢复或启动试验')
                self._receive(next_state,self.clock()-started)
                if not current():raise ValueError('重力准备所属接管轮次已改变')
                return self.snapshot()
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        finally:
            with self.lock:
                if self._precision_prepare_pending is ticket:self._precision_prepare_pending=None

    def precision_begin(self,payload):
        if (not isinstance(payload,dict) or set(payload)!={'epoch','reviewed_profile_id','physical_ready'}
                or type(payload.get('epoch')) is not int or payload.get('physical_ready') is not True
                or not isinstance(payload.get('reviewed_profile_id'),str)):
            raise ValueError('试验只接受操作序号、已审阅参数编号和明确现场确认')
        self._require_view()
        with self.lock:
            state=self.snapshot();profile=state.get('precision_profile')
            expected={'delta_tau_nm':.5,'ff_rate_nm_s':.2,'q_reference_delta_rad':-.0125}
            upper=self._upper_profile(profile)
            if (not isinstance(profile,dict) or (not upper and profile.get('allow_restore') is not False and not self._restore_profile(profile)) or profile.get('consumed') is True
                    or not profile.get('profile_id') or payload['reviewed_profile_id']!=profile['profile_id']
                    or (upper and not self._precision_prepared(state))
                    or (not upper and any(type(profile.get(key)) not in (int,float) or
                           not math.isfinite(profile[key]) or abs(profile[key]-value)>1e-12
                           for key,value in expected.items()))):
                raise ValueError('板端没有提供本次已审阅且就绪的承重接入参数')
            experiment=state.get('precision_experiment') or {}
            if (payload['epoch']!=state.get('epoch') or state.get('backend_state')!='ARMED'
                    or self._precision_locked(state) or state.get('owner') or state.get('lease')
                    or state.get('operation') is not None or state.get('status')!='locked'
                    or (experiment.get('entry') or {}).get('qualified') is not True):
                raise ValueError('当前接管、独占或试验准入条件不满足')
            version=self._control_generation
            self._precision_begin_pending=True
            # Own the pending request too: render/link failure must send STOP
            # even before the board's begin response is received.
            self.owns_session=True;self._fault_stopped=False
        try:
            self.client.request('/precision/begin',dict(payload))
            result=self._forward('/state/live',None)
            with self.lock: invalidated=version!=self._control_generation
            if invalidated:
                self.stop('试验开始期间输入已失效，保持停止状态')
                raise ValueError('试验开始响应已过期；已再次请求停止，禁止自动恢复')
            return result
        finally:
            with self.lock:self._precision_begin_pending=False

    @staticmethod
    def _restore_profile(profile):
        expected = dict(delta_tau_nm=.5, ff_rate_nm_s=.2, q_reference_delta_rad=-.0125,
            restore_delta_rad=.0125, restore_q_rate_rad_s=.005,
            restore_ideal_torque_rate_nm_s=.2, restore_phase_deadline_s=6.,
            restored_hold_s=20., max_total_duration_s=50.)
        return (isinstance(profile, dict) and profile.get('allow_restore') is True
            and profile.get('stage_plan') == 'manual_A_then_B'
            and all(type(profile.get(k)) in (int, float) and math.isfinite(profile[k])
                    and abs(profile[k]-v) <= 1e-12 for k, v in expected.items()))

    def precision_restore(self, payload):
        return self._precision_advance(payload,tracking=False)

    def precision_tracking(self, payload):
        return self._precision_advance(payload,tracking=True)

    def _precision_advance(self, payload, tracking):
        fields = {'epoch', 'run_id', 'reviewed_profile_id', 'physical_ready'}
        if (not isinstance(payload, dict) or set(payload) != fields
                or type(payload.get('epoch')) is not int or payload.get('physical_ready') is not True
                or any(not isinstance(payload.get(k), str) or not payload[k]
                       for k in ('run_id', 'reviewed_profile_id'))):
            raise ValueError('B需要本轮编号、操作序号、已审阅方案编号和现场确认')
        self._require_view()
        with self.lock:
            state = self.snapshot()
            profile = state.get('precision_profile') or {}
            exp = state.get('precision_experiment') or {}
            valid_profile=self._upper_profile(profile) if tracking else self._restore_profile(profile)
            if not valid_profile or profile.get('profile_id') != payload['reviewed_profile_id']:
                raise ValueError('板端未提供本次已审阅的恢复目标参数')
            ready_phase='ready_to_track' if tracking else 'ready_to_restore'
            if (self._precision_prepare_pending or self._precision_restore_pending or self._precision_begin_pending
                    or payload['epoch'] != state.get('epoch') or state.get('backend_state') != 'ARMED'
                    or state.get('feedback_fresh') is not True or state.get('operation') is not None
                    or state.get('owner') or state.get('lease') or state.get('status') != 'locked'
                    or exp.get('active') is not True or exp.get('requires_recovery') is True
                    or exp.get('phase') != ready_phase or exp.get('run_id') != payload['run_id']):
                raise ValueError('B需要同一轮A完成并保持，当前条件不满足')
            version = self._control_generation
            ticket = object()
            self._precision_restore_pending = ticket
            self.owns_session = True
            self._fault_stopped = False

        def current():
            return (version == self._control_generation and self.cached.get('epoch') == payload['epoch']
                and (self.cached.get('precision_experiment') or {}).get('run_id') == payload['run_id'])

        accepted = False
        try:
            self.client.request('/precision/tracking' if tracking else '/precision/restore', dict(payload))
            accepted = True
            with self.lock:
                if not current(): raise ValueError('B响应已过期，不会恢复或重试')
            started = self.clock()
            next_state = self.client.request('/state/live')
            with self.lock:
                if not current(): raise ValueError('B响应已过期，不会恢复或重试')
                self._receive(next_state, self.clock()-started)
                if not current(): raise ValueError('B响应所属轮次已改变')
                return self.snapshot()
        except Exception as exc:
            with self.lock:
                if current() and (accepted or not isinstance(exc, ValueError)):
                    try: self.stop('B请求结果未确认，停止本轮更新')
                    except Exception: pass
            raise ValueError(str(exc)) from exc
        finally:
            with self.lock:
                if self._precision_restore_pending is ticket:
                    self._precision_restore_pending = None

    def command(self,payload):
        if not isinstance(payload,dict):raise ValueError('命令必须是对象')
        action=payload.get('action')
        if action not in ('stop','halt'):
            self._require_view()
            with self.lock:
                if self._precision_locked():raise ValueError('承重试验或恢复流程占用控制，禁止点动与复位')
        else:
            with self.lock:self._control_generation+=1
        result=self._forward('/command',payload)
        if action=='enable' and result.get('owner')==payload.get('client_id'):
            self.owns_session=True;self._fault_stopped=False
        return result

    def arm(self,payload):
        self._require_view()
        result=self._forward('/arm',payload)
        self.owns_session=True;self._fault_stopped=False
        return result

    def disarm(self,payload):
        with self.lock:self._control_generation+=1
        return self._forward('/disarm',payload)

    def stop(self,reason='已停止输入'):
        with self.lock:self._control_generation+=1
        return self._forward('/command',{'action':'stop'})

    def close(self):
        self.done.set()
        if self.owns_session:
            try:self.stop('控制台关闭，停止输入并保留承重目标')
            except (ValueError,RuntimeError,OSError):pass
        for thread in self.threads:thread.join(timeout=3.)
        if not self.threads:self.scene.close()
        save_json(self.record,{'schema_version':1,'mode':'hardware','hardware_enabled':True,
                              'started_at':self.started_at,'ended_at':utc_now(),'model':self.metadata,
                              'events':self.events,'final_state':self.snapshot(),
                              'automatic_disarm':False})
