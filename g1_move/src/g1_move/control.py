"""Bounded kinematic jog control. No robot transport or hardware-enable path."""
from __future__ import annotations

import copy
import math
import secrets
import threading
import time


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} 必须是有限数值')
    return float(value)


class ControlSession:
    """One operator lease; stop invalidates queued inputs across re-enables."""
    def __init__(self, axes, initial, clock=time.monotonic):
        self.axes = {a['name']: copy.deepcopy(a) for a in axes}
        if len(self.axes) != len(axes) or not axes:
            raise ValueError('控制轴不能为空或重名')
        for a in self.axes.values():
            if not finite(a['min'],'min') <= finite(a['home'],'home') <= finite(a['max'],'max'):
                raise ValueError('初始姿态必须在模型限位内')
            if finite(a['velocity'],'velocity') <= 0: raise ValueError('速度必须大于零')
        if set(initial) != set(self.axes): raise ValueError('初始关节不完整')
        self.positions = {n:finite(v,n) for n,v in initial.items()}
        if any(not a['min'] <= self.positions[n] <= a['max'] for n,a in self.axes.items()):
            raise ValueError('初始姿态超限')
        self.clock, self.lock = clock, threading.RLock()
        self.status, self.reason = 'locked', '点击启用仿真控制后操作'
        self.owner = self.lease = None
        self.epoch, self.seq = 0, 0
        self.motion = None
        self.last_tick = self.last_seen = self.last_intent = clock()

    def _stop(self, reason):
        self.status, self.reason, self.motion = 'locked', reason, None
        self.owner = self.lease = None
        self.epoch += 1
        self.seq = 0

    def stop(self, reason='已停止并锁定'):
        with self.lock:
            self._stop(reason)
            return self.snapshot()

    def _advance(self, now):
        dt = now - self.last_tick
        self.last_tick = now
        if dt < 0 or (self.motion and dt > .15):
            self._stop('控制循环超时，已停止并锁定'); return
        if self.lease and now-self.last_seen > .6:
            self._stop('控制页面失联，已停止并锁定'); return
        if not self.motion: return
        if now-self.last_intent > .35:
            self._stop('操作指令超时，已停止并锁定'); return
        dt = min(dt,.05)
        kind, names, scale, direction = self.motion
        for name in names:
            a, q = self.axes[name], self.positions[name]
            step = a['velocity']*scale*dt
            if kind=='jog': q += direction*step
            else: q += max(-step,min(step,a['home']-q))
            self.positions[name] = max(a['min'],min(a['max'],q))
        if kind=='home' and all(abs(self.positions[n]-self.axes[n]['home'])<1e-10 for n in names):
            self.status, self.reason, self.motion = 'ready', '已返回所选组的仿真初始姿态', None

    def tick(self):
        with self.lock:
            self._advance(self.clock())
            return self.snapshot()

    def snapshot(self):
        with self.lock:
            return {'mode':'simulation','hardware_enabled':False,'status':self.status,
                    'reason':self.reason,'epoch':self.epoch,'owner':self.owner,'lease':self.lease,
                    'positions':dict(self.positions),'active_axis':self.motion[1][0] if self.motion and self.motion[0]=='jog' else None,
                    'active_group':self.motion[1] if self.motion and self.motion[0]=='home' else None,
                    'speed_scale':self.motion[2] if self.motion else None}

    def command(self, payload):
        with self.lock:
            now=self.clock()
            self._advance(now)
            if not isinstance(payload,dict): raise ValueError('命令必须是对象')
            if payload.get('mode','simulation') != 'simulation': raise ValueError('本入口仅提供仿真控制，真机尚未接入')
            action=payload.get('action')
            if action=='stop':
                self._stop('已停止并锁定'); return self.snapshot()
            client=payload.get('client_id')
            if not isinstance(client,str) or not 1<=len(client)<=96: raise ValueError('缺少有效操作页面标识')
            if action=='enable':
                if type(payload.get('epoch')) is not int or payload['epoch']!=self.epoch:
                    raise ValueError('启用请求已过期，请在当前停止状态下重新点击启用')
                if self.owner: raise ValueError('已有页面持有控制权；请先停止或等待失联释放')
                self.owner, self.lease = client,secrets.token_urlsafe(24)
                self.epoch+=1; self.seq=0; self.last_seen=now
                self.status,self.reason='ready','仿真控制已启用；按住操作才运动'
                return self.snapshot()
            if not self.lease or client!=self.owner or payload.get('lease')!=self.lease or type(payload.get('epoch')) is not int or payload['epoch']!=self.epoch:
                raise ValueError('控制权已失效，请明确重新启用；旧命令已拒绝')
            seq=payload.get('seq')
            if type(seq) is not int or seq<=self.seq: raise ValueError('过期或乱序命令已拒绝')
            self.seq=seq
            try:
                if action=='heartbeat': pass
                elif action=='halt':
                    self.motion=None; self.status,self.reason='ready','已松开操作，保持当前模型姿态'
                elif action in ('jog','home'):
                    scale=finite(payload.get('speed_scale',.5),'速度比例')
                    if not 0<scale<=1: raise ValueError('速度比例需在 (0,1] 内')
                    if action=='jog':
                        axis=payload.get('axis')
                        if not isinstance(axis,str) or axis not in self.axes: raise ValueError('该轴不在当前控制范围内')
                        direction=finite(payload.get('direction'),'方向')
                        if direction not in (-1,1): raise ValueError('方向必须为 -1 或 1')
                        self.motion=('jog',[axis],scale,direction)
                        self.status,self.reason='jogging','按住点动中'
                    else:
                        group=payload.get('group','all')
                        if group not in ('all','body','left','right'): raise ValueError('复位组无效')
                        names=[n for n,a in self.axes.items() if group=='all' or a['group']==group]
                        if not names: raise ValueError('复位组没有控制轴')
                        self.motion=('home',names,scale,0)
                        self.status,self.reason='homing','限速返回仿真初始姿态；松开即停'
                    self.last_intent=now
                else: raise ValueError('不支持的控制命令')
            except (ValueError,TypeError) as exc:
                self._stop('操作参数异常，已停止并锁定')
                raise ValueError(str(exc)) from exc
            self.last_seen=now
            return self.snapshot()
