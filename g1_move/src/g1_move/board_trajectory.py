"""Board trajectories run inside the existing jog lock and watchdog tick."""
import copy
import time
from uuid import UUID, uuid4
from .joints import GROUPS, MOTOR_INDICES, UPPER_JOINTS
from .execution import ExecutionManager, safety_model_snapshot


class BoardTrajectoryController:
    def __init__(self, board, models=None):
        self.board = board
        self.models = copy.deepcopy(models or {})
        self.active = None
        self.results = {}
        self.used_plans = set()
        self.instance = str(uuid4())

    def get_backend_policy(self):
        return dict(verified=True, endpoint_setpoint_compensation_enabled=False,
                    backend_instance=self.instance, source='unified board interpolator: no compensation',
                    age_sec=0., age_source='local_receive')

    def now(self): return self.board._clock()

    def get_state(self):
        b = self.board
        q,dq,machine,mode,age = b._cache.snapshot()
        # LowStateCache owns receipt identity; never use HTTP polling as samples.
        stamp = getattr(b._cache, '_receive_time', None)
        if hasattr(b._cache, '_lock') and hasattr(b._cache, '_q'):
            with b._cache._lock:
                q, dq = list(b._cache._q), list(b._cache._dq)
                stamp = b._cache._receive_time
                age = time.monotonic() - stamp
        stamp = None if stamp is None else repr(stamp)
        return dict(schema_version=1, provenance='live', source='board raw LowState',
                    source_verified=True, age_sec=age, age_source='local_receive',
                    sample_id=stamp, joint_positions={n:q[i] for n,i in MOTOR_INDICES.items()},
                    measured_joints=list(UPPER_JOINTS),
                    joint_velocities={n:dq[i] for n,i in MOTOR_INDICES.items()},
                    measured_velocity_joints=list(UPPER_JOINTS))

    def get_control(self):
        b = self.board
        _,_,machine,mode,age=b._cache.snapshot()
        return dict(state=b._state, epoch=b._control.epoch, lowcmd_active=b._writer_healthy(),
                    high_level_released=getattr(b,'_high_level_released',False),
                    active_goal_id=self.active['goal_id'] if self.active else None,
                    mode_machine=machine, mode_pr=mode, lowstate_age=age,
                    age_sec=0., age_source='local_receive',
                    holding=b._writer_healthy(), control_released=b._state=='DISARMED' and b._writer is None)

    def submit(self, payload):
        b=self.board
        b._check_epoch(payload)
        if b._precision_blocks_commands():
            raise ValueError('precision experiment owns the writer or requires control release')
        if self.active or b._control.lease or b._operation is not None:
            raise ValueError('another trajectory or jog session owns the writer')
        UUID(payload['goal_id'])
        if payload['goal_id'] in self.results: raise ValueError('goal already submitted')
        artifact=copy.deepcopy(payload['artifact'])
        if artifact['plan_id'] in self.used_plans: raise ValueError('plan already submitted')
        names=artifact.get('trajectory',{}).get('joint_names')
        group=next((g for g,v in GROUPS.items() if v==names),None)
        entry=self.models.get(group, {})
        candidates=[entry] if 'joint_names' in entry else list(entry.values())
        snapshot=artifact.get('model_snapshot')
        model=next((candidate for candidate in candidates
                    if isinstance(candidate,dict) and safety_model_snapshot(candidate)==snapshot),None)
        if model is None: raise ValueError('no exact trusted board model snapshot for this group and payload')
        manager=ExecutionManager(model,self)
        trajectory,_,fresh_until=manager._precheck(artifact,payload['current_scene'],payload.get('reviewed'))
        held=b._writer.get_targets()
        # Retain the explicit ARM session's conservative windows and speeds.
        for point in trajectory['points']:
            for n,q in zip(names,point['positions']):
                axis=b._control.axes[n]
                if not axis['min'] <= q <= axis['max']: raise ValueError('trajectory exceeds ARM session window')
        previous={n:held[MOTOR_INDICES[n]] for n in names}; previous_t=0.
        for point in trajectory['points']:
            dt=point['time_from_start']-previous_t
            for n,q in zip(names,point['positions']):
                delta=abs(q-previous[n])
                if dt==0 and delta>1e-9:
                    raise ValueError('zero-time measured start differs from held target: holding-precision and continuous-entry commissioning are required; no unreviewed blend is permitted')
                if dt>0 and delta/dt>b._control.axes[n]['velocity']+1e-12:
                    raise ValueError('trajectory exceeds board session speed bound')
                previous[n]=q
            previous_t=point['time_from_start']
        if self.now()>fresh_until: raise ValueError('state aged during board validation')
        self.active=dict(goal_id=payload['goal_id'], trajectory=trajectory, artifact=artifact,
                         manager=manager, started=self.now(), initial=held)
        self.used_plans.add(artifact['plan_id'])
        self.results[payload['goal_id']]=dict(goal_id=payload['goal_id'],state='accepted',arrival_verified=False)
        b._had_lease=False
        return self.status(payload)

    def status(self,payload):
        if payload['goal_id'] not in self.results: raise ValueError('unknown goal')
        return dict(self.results[payload['goal_id']], holding=self.board._writer_healthy(),
                    control_released=self.get_control()['control_released'], physical_stop_verified=False)

    def finish(self,state,reason=None):
        if not self.active: return
        goal=self.active['goal_id']
        self.results[goal]=dict(goal_id=goal,state=state,reason=reason,arrival_verified=False)
        self.active=None
        # Keep support, but never revive the earlier jog targets.
        self.board._control.stop('trajectory ended; explicit new jog enable required')
        held=self.board._writer.get_targets() if self.board._writer else {}
        self.board._control.positions.update({n:held[i] for n,i in MOTOR_INDICES.items() if i in held})
        self.board._had_lease=False

    def cancel(self,payload):
        if not self.active or self.active['goal_id']!=payload['goal_id']:
            return self.status(payload)
        self.finish('canceled','target updates canceled; support retained')
        return self.status(payload)

    def tick(self):
        active=self.active
        if not active: return
        if self.board._precision_blocks_commands():
            raise ValueError('precision experiment and trajectory cannot share the writer')
        active['manager']._monitor(active['artifact'])
        elapsed=self.now()-active['started']
        trajectory=active['trajectory']; names=trajectory['joint_names']
        before=[active['initial'][MOTOR_INDICES[n]] for n in names]; before_t=0.
        target=trajectory['points'][-1]['positions']
        for point in trajectory['points']:
            end=point['time_from_start']
            if elapsed < end:
                ratio=(elapsed-before_t)/(end-before_t)
                target=[a+(z-a)*ratio for a,z in zip(before,point['positions'])]
                break
            before,before_t=point['positions'],end
        self.board._writer.update_targets({MOTOR_INDICES[n]:q for n,q in zip(names,target)})
        self.results[active['goal_id']]['state']='executing'
        if elapsed>=trajectory['points'][-1]['time_from_start']: self.finish('succeeded','command interpolation finished; measured arrival separate')
