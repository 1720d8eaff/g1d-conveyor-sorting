"""Bounded, per-axis shadow evidence. No transport, sender, or execution gate.

All three capability/verification flags are permanently false. These features
are encoder/telemetry observations, never independent physical-stop evidence.
"""
from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Mapping

from .joints import UPPER_JOINTS


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _identifier(value):
    return (isinstance(value, str) and bool(value)) or (isinstance(value, int) and not isinstance(value, bool))


@dataclass(frozen=True)
class ObserverConfig:
    revision: str = 'shadow_observer_v1_fixed_20261019'
    max_age_s: float = .10
    max_gap_s: float = .05
    fast_window_s: float = .1
    short_window_s: float = 1.
    long_window_s: float = 3.
    history_s: float = 4.
    max_samples_per_axis: int = 4096
    position_span_reference_rad: float = .005
    slow_trend_reference_rad_s: float = .0005
    fast_trend_reference_rad_s: float = .005
    command_hold_tolerance_rad: float = 1e-6
    raw_velocity_reference_rad_s: float = .03
    dq_integral_consistency_budget_rad: float = .0015

    def validate(self):
        if not isinstance(self.revision,str) or not self.revision:raise ValueError('Configuration revision must be named')
        for key, value in asdict(self).items():
            if key in ('revision','max_samples_per_axis'):continue
            if not _finite(value) or value <= 0:raise ValueError('Observer budgets must be finite and positive')
        if not isinstance(self.max_samples_per_axis,int) or isinstance(self.max_samples_per_axis,bool) or self.max_samples_per_axis < 4:
            raise ValueError('At least four bounded samples are required')
        if not (self.fast_window_s < self.short_window_s <= self.long_window_s < self.history_s):
            raise ValueError('Observer windows must increase inside history bound')
        if self.max_gap_s > self.max_age_s:raise ValueError('Gap budget must not exceed freshness budget')


@dataclass(frozen=True)
class _Sample:
    t: float
    q: float
    dq: float
    target: object
    flag: object
    tick: object
    integrity_reasons: tuple


def _shadow_flags():
    return dict(execution_allowed=False,physical_stop_verified=False,compensation_enabled=False)


class MotionObserver:
    """Stateful diagnostic, with separately bounded histories for all 16 axes."""
    def __init__(self, config=None):
        self.config = config or ObserverConfig()
        self.config.validate()
        self._histories={j:deque() for j in UPPER_JOINTS}
        self._capacity_evictions={j:0 for j in UPPER_JOINTS}
        self._reset_counts={j:0 for j in UPPER_JOINTS}
        self._axis_resets={j:[] for j in UPPER_JOINTS}
        self._axis_unknown={j:[] for j in UPPER_JOINTS}
        self._availability={j:None for j in UPPER_JOINTS}
        self._last_sample=None;self._last_now=None;self._last_tick=None;self._context=None
        self._resets=[]
        self._emit=True
        self._last_reset_reason={j:None for j in UPPER_JOINTS}

    def _clear(self, reason, joints=None):
        for joint in UPPER_JOINTS if joints is None else joints:
            self._histories[joint].clear();self._reset_counts[joint]+=1
            self._axis_resets[joint].append(reason)
            self._last_reset_reason[joint]=reason
        if joints is None:self._resets.append(reason)

    def _window(self, samples, horizon):
        if not samples:return []
        cutoff=samples[-1].t-horizon;index=0
        while index+1<len(samples) and samples[index+1].t<=cutoff+1e-12:index+=1
        return samples[index:]

    def _features(self, samples, horizon):
        if not samples:return None
        duration=samples[-1].t-samples[0].t
        q=[s.q for s in samples];targets=[s.target for s in samples if s.target is not None]
        integral=math.fsum((b.t-a.t)*(a.dq+b.dq)/2 for a,b in zip(samples,samples[1:]))
        net=q[-1]-q[0];over=[abs(s.dq)>self.config.raw_velocity_reference_rad_s for s in samples]
        runs=[];run_start=None;last_over=None
        for s,high in zip(samples,over):
            if high:
                if run_start is None:run_start=s.t
                last_over=s.t
            elif run_start is not None:
                runs.append(last_over-run_start);run_start=None
        if run_start is not None:runs.append(last_over-run_start)
        fast_rates=[];start=0
        for i,s in enumerate(samples):
            cutoff=s.t-self.config.fast_window_s
            while start+1<=i and samples[start+1].t<=cutoff+1e-12:start+=1
            dt=s.t-samples[start].t
            if dt+1e-9>=self.config.fast_window_s:
                fast_rates.append((s.q-samples[start].q)/dt)
        tick_pairs=[(a,b) for a,b in zip(samples,samples[1:]) if a.tick is not None and b.tick is not None]
        result=dict(complete=duration+1e-9>=horizon,requested_window_s=horizon,
            sample_count=len(samples),observed_span_s=duration,
            position_span_rad=max(q)-min(q),position_mean_rad=math.fsum(q)/len(q),
            position_net_change_rad=net,position_endpoint_trend_rad_s=net/duration if duration else None,
            max_abs_fast_position_trend_rad_s=max((abs(x) for x in fast_rates),default=None),
            command_target_span_rad=max(targets)-min(targets) if len(targets)==len(samples) else None,
            missing_command_samples=len(samples)-len(targets),
            raw_dq_peak_abs_rad_s=max(abs(s.dq) for s in samples),
            raw_dq_mean_rad_s=math.fsum(s.dq for s in samples)/len(samples),
            raw_dq_reference_exceedances=sum(over),raw_dq_reference_exceedance_fraction=sum(over)/len(samples),
            raw_dq_reference_episode_count=len(runs),longest_raw_dq_reference_sample_run_s=max(runs,default=0.),
            integral_dq_rad=integral,integral_dq_minus_q_change_rad=integral-net,
            integral_consistency_budget_rad=self.config.dq_integral_consistency_budget_rad*duration/self.config.long_window_s,
            invalid_context_sample_count=sum(bool(s.integrity_reasons) for s in samples),
            window_integrity_reasons=sorted({reason for s in samples for reason in s.integrity_reasons}),
            tick_available_samples=sum(s.tick is not None for s in samples),
            repeated_tick_pairs=sum(a.tick==b.tick for a,b in tick_pairs),
            same_tick_changed_fields_pairs=sum(a.tick==b.tick and (a.q,a.dq,a.flag)!=(b.q,b.dq,b.flag) for a,b in tick_pairs),
            tick_semantics_verified=False)
        if any(isinstance(v,float) and not math.isfinite(v) for v in result.values()):
            raise ValueError('Nonfinite derived feature')
        return result

    def _joint_report(self, joint, forced_label=None, global_reasons=()):
        samples=list(self._histories[joint]);c=self.config
        try:
            features={'short':self._features(self._window(samples,c.short_window_s),c.short_window_s),
                      'long':self._features(self._window(samples,c.long_window_s),c.long_window_s)}
        except (OverflowError,ValueError):
            self._clear('invalid_derived_numeric',[joint]);self._axis_unknown[joint].append('invalid_derived_numeric')
            samples=[];features={'short':None,'long':None}
        long=features['long'];reasons=list(global_reasons)+self._axis_unknown[joint]
        kinematic='insufficient_history'
        if long and long['complete']:
            if long['command_target_span_rad'] is not None and long['command_target_span_rad']>c.command_hold_tolerance_rad:
                kinematic='commanded_motion'
            elif (long['position_span_rad']>c.position_span_reference_rad
                  or abs(long['position_endpoint_trend_rad_s'])>c.slow_trend_reference_rad_s
                  or (long['max_abs_fast_position_trend_rad_s'] is not None and long['max_abs_fast_position_trend_rad_s']>c.fast_trend_reference_rad_s)):
                kinematic='observed_motion'
            elif (abs(long['integral_dq_minus_q_change_rad'])>long['integral_consistency_budget_rad']
                  or long['raw_dq_reference_exceedances']):
                kinematic='encoder_quiet_velocity_inconsistent'
            else:kinematic='encoder_quiet_candidate'
        if long and long['window_integrity_reasons']:
            reasons+=long['window_integrity_reasons']
        label=forced_label or ('unknown_data' if reasons else kinematic)
        if self._context is not None and self._context[3]!='clear' and forced_label is None:
            label='unknown_contact';reasons.append('contact_not_explicitly_clear')
        trusted=[]
        for sample in reversed(samples):
            if sample.integrity_reasons:break
            trusted.append(sample)
        return dict(joint=joint,evidence_label=label,kinematic_evidence=kinematic,
            features_valid=bool(long and long['complete']),
            required_evidence_complete=bool(long and long['complete'] and not reasons and self._context is not None and self._context[3]=='clear'),
            reasons=sorted(set(reasons)),features=features,
            history_samples=len(samples),history_span_s=samples[-1].t-samples[0].t if samples else 0.,
            trusted_history_span_s=trusted[0].t-trusted[-1].t if len(trusted)>1 else 0.,
            reset_reasons=list(self._axis_resets[joint]),reset_count=self._reset_counts[joint],
            last_reset_reason=self._last_reset_reason[joint],
            capacity_evictions=self._capacity_evictions[joint],**_shadow_flags())

    def _report(self, age=None, forced_label=None, reasons=()):
        if not self._emit:return None
        return dict(schema='upper_motion_observer_shadow/v1',scope='read_only_shadow_evidence',
            configuration=asdict(self.config),sample_age_s=age,reset_reasons=list(self._resets),
            context_epoch=None if self._context is None else self._context[0],
            contact_status='unknown' if self._context is None else self._context[3],
            command_continuity='revision_observed' if self._context is not None and self._context[6] is not None else 'sampled_targets_only_intervening_changes_unknown',
            joints={j:self._joint_report(j,forced_label,reasons) for j in UPPER_JOINTS},
            whole_body_readiness_not_computed=True,raw_protection_changed=False,
            **_shadow_flags())

    def _unknown(self, reason, now=None, age=None):
        self._clear(reason);self._last_sample=None;self._last_tick=None;self._context=None
        self._last_now=now if _finite(now) else None
        return self._report(age,forced_label='unknown_context',reasons=[reason])

    def update(self, state, now, *, emit=True):
        if not isinstance(emit,bool):raise ValueError('emit must be boolean')
        self._emit=emit
        self._resets=[];self._axis_resets={j:[] for j in UPPER_JOINTS};self._axis_unknown={j:[] for j in UPPER_JOINTS}
        if not isinstance(state,Mapping) or not _finite(now):return self._unknown('invalid_state_or_now',now)
        t=state.get('sample_monotonic')
        if not _finite(t):return self._unknown('invalid_sample_time',now)
        age=now-t
        if not _finite(age):return self._unknown('invalid_derived_sample_age',now)
        if age<0:return self._unknown('sample_from_future',now,age)
        if age>self.config.max_age_s:return self._unknown('stale_sample',now,age)
        if self._last_now is not None and now<self._last_now:return self._unknown('now_time_reversal',now,age)
        if self._last_sample is not None and t<=self._last_sample:return self._unknown('sample_time_not_increasing',now,age)
        context=state.get('context')
        context_unknown=[]
        if not isinstance(context,Mapping):context={};context_unknown.append('missing_context')
        epoch=context.get('epoch')
        if not _identifier(epoch):epoch=None;context_unknown.append('missing_or_invalid_epoch')
        machine,pr=context.get('mode_machine'),context.get('mode_pr')
        if not _finite(machine):machine=None
        if not _finite(pr):pr=None
        if machine!=5 or pr!=0:context_unknown.append('missing_or_unexpected_mode')
        if state.get('feedback_fresh') is False:return self._unknown('feedback_marked_stale',now,age)
        contact=context.get('contact_status','unknown')
        if contact not in ('clear','unknown','contact'):contact='unknown'
        revision=context.get('command_revision')
        if revision is not None and not _identifier(revision):revision=None;context_unknown.append('invalid_command_revision')
        model=context.get('model_revision');payload=context.get('payload_revision')
        if model is not None and not _identifier(model):model=None;context_unknown.append('invalid_model_context')
        if payload is not None and not _identifier(payload):payload=None;context_unknown.append('invalid_payload_context')
        signature=(epoch,machine,pr,contact,model,payload,revision)
        if self._context is not None:
            names=('epoch_changed','mode_changed','mode_changed','contact_context_changed','model_context_changed','payload_context_changed','command_revision_changed')
            for i,(a,b) in enumerate(zip(self._context,signature)):
                if a!=b:self._clear(names[i])
        if self._last_sample is not None and t-self._last_sample>self.config.max_gap_s+1e-9:self._clear('sample_gap')
        tick=state.get('tick')
        if tick is not None and (not _finite(tick) or int(tick)!=tick or tick<0):return self._unknown('invalid_tick',now,age)
        tick_reset=tick is not None and self._last_tick is not None and tick<self._last_tick
        if tick_reset:self._clear('tick_reversal')
        self._context=signature;self._last_sample=t;self._last_now=now;self._last_tick=tick
        positions=state.get('positions');velocities=state.get('velocities');targets=state.get('commanded_positions');flags=state.get('motor_flags')
        for joint in UPPER_JOINTS:
            q=positions.get(joint) if isinstance(positions,Mapping) else None
            dq=velocities.get(joint) if isinstance(velocities,Mapping) else None
            if not _finite(q) or not _finite(dq):
                self._clear('missing_or_invalid_position_velocity',[joint]);self._axis_unknown[joint].append('missing_or_invalid_position_velocity');continue
            target=targets.get(joint) if isinstance(targets,Mapping) else None
            flag=flags.get(joint) if isinstance(flags,Mapping) else None
            integrity=list(context_unknown)
            if not _finite(target):target=None;integrity.append('missing_or_invalid_command')
            if not _finite(flag) or int(flag)!=flag or flag<0:flag=None;integrity.append('missing_or_invalid_motor_flag')
            availability=(target is not None,flag is not None)
            if self._availability[joint] is not None and availability!=self._availability[joint]:
                self._clear('metadata_availability_changed',[joint])
            self._availability[joint]=availability
            if flag is not None and flag!=0:
                integrity.append('motor_flag_nonzero');self._clear('motor_flag_nonzero',[joint])
            self._axis_unknown[joint]=list(integrity)
            history=self._histories[joint]
            while len(history)>1 and history[1].t<t-self.config.history_s:history.popleft()
            if len(history)>=self.config.max_samples_per_axis:
                history.popleft();self._capacity_evictions[joint]+=1
            history.append(_Sample(float(t),float(q),float(dq),target,flag,tick,tuple(integrity)))
        return self._report(age,forced_label='unknown_context' if tick_reset or context_unknown else None,
                            reasons=(["tick_reversal"] if tick_reset else [])+context_unknown)
