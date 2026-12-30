#!/usr/bin/env python3
"""Describe archived q/dq/tick consistency without changing any control gate.

Imports only the established offline reader, finite validator, mapping and stats.
No transport is imported; this tool never classifies physical stopping or enables
an observer. Receive-time integration and sampled exceedance runs are diagnostics.
"""
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_upper_hold_trace import rows, stats, finite, IDS, NAMES

REFERENCE_SPEED_RAD_S = .03
MAX_GAP_S = .05


def _load(path, indices):
    path=Path(path); before=path.stat(); frames=[]; complete=False; invalid_times=0
    for row in rows(path, False):
        if row.get('kind') in ('summary','capture_summary'):
            complete=True
        if row.get('kind')!='state':continue
        t=row.get('received')
        if not finite(t):
            invalid_times+=1;continue
        motors=row.get('motors'); axes=[]
        for i in indices:
            m=motors[i] if isinstance(motors,list) and i<len(motors) else None
            axes.append((m['q'],m['dq'],m.get('motorstate')) if isinstance(m,dict)
                        and finite(m.get('q'),m.get('dq')) else None)
        frames.append(dict(t=t,tick=row.get('tick'),axes=axes,
                           mode=(row.get('mode_machine'),row.get('mode_pr'))))
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Trace changed; require a completed local file')
    if not complete:raise ValueError('A complete capture summary is required')
    if not frames:raise ValueError('No finite state receive timestamps')
    return frames,invalid_times


def _segments(samples):
    result=[];current=[]
    for s in samples:
        if s is None:
            if current:result.append(current)
            current=[];continue
        if current and not 0<s[0]-current[-1][0]<=MAX_GAP_S:
            result.append(current);current=[]
        current.append(s)
    if current:result.append(current)
    return result


def _episodes(samples, predicate):
    runs=[];current=[]
    for s in samples:
        if s is None or not predicate(s):
            if current:runs.append(current)
            current=[];continue
        if current and not 0<s[0]-current[-1][0]<=MAX_GAP_S:
            runs.append(current);current=[]
        current.append(s)
    if current:runs.append(current)
    return dict(episode_count=len(runs),isolated_sample_episodes=sum(len(x)==1 for x in runs),
        longest_sample_run_s=max((x[-1][0]-x[0][0] for x in runs),default=0.),
        sample_run_durations_s=stats(x[-1][0]-x[0][0] for x in runs),
        episodes=[dict(start_received=x[0][0],end_received=x[-1][0],samples=len(x),
                       duration_s=x[-1][0]-x[0][0]) for x in runs])


def _rolling(samples, seconds):
    spans=[];slopes=[];durations=[]
    for segment in _segments(samples):
        low=0;qmin=deque();qmax=deque()
        for i,s in enumerate(segment):
            while qmin and segment[qmin[-1]][1]>=s[1]:qmin.pop()
            while qmax and segment[qmax[-1]][1]<=s[1]:qmax.pop()
            qmin.append(i);qmax.append(i)
            cutoff=s[0]-seconds
            while low+1<=i and segment[low+1][0]<=cutoff+1e-12:low+=1
            while qmin and qmin[0]<low:qmin.popleft()
            while qmax and qmax[0]<low:qmax.popleft()
            duration=s[0]-segment[low][0]
            if duration+1e-9<seconds:continue
            spans.append(segment[qmax[0]][1]-segment[qmin[0]][1])
            slopes.append((s[1]-segment[low][1])/duration)
            durations.append(duration)
    return dict(requested_duration_s=seconds,window_count=len(spans),
        span_rad=stats(spans),span_deg=stats(math.degrees(x) for x in spans),
        endpoint_slope_rad_s=stats(slopes),actual_sample_coverage_s=stats(durations),
        method='Trailing sampled window brackets its requested left boundary by at most one valid interval; resets on invalid samples, nonincreasing time or >50ms gaps.')


def _joint(samples):
    valid=[s for s in samples if s is not None]
    integrated=0.;elapsed=0.;qchange=0.;above_time=0.;gaps=0;backwards=0;intervals=0
    step_counts=Counter()
    for a,b in zip(samples,samples[1:]):
        if a is None or b is None:continue
        dt=b[0]-a[0]
        if dt<=0:backwards+=1;continue
        if dt>MAX_GAP_S:gaps+=1;continue
        intervals+=1;elapsed+=dt;integrated+=dt*(a[2]+b[2])/2;qchange+=b[1]-a[1]
        above_time+=dt*(int(abs(a[2])>REFERENCE_SPEED_RAD_S)+int(abs(b[2])>REFERENCE_SPEED_RAD_S))/2
        if b[1]!=a[1]:step_counts[round(abs(b[1]-a[1]),9)]+=1
    unique=sorted(set(s[1] for s in valid));unique_gaps=[b-a for a,b in zip(unique,unique[1:])]
    count=sum(abs(s[2])>REFERENCE_SPEED_RAD_S for s in valid)
    exceeds=_episodes(samples,lambda s:abs(s[2])>REFERENCE_SPEED_RAD_S)
    exceeds.update(reference_rad_s=REFERENCE_SPEED_RAD_S,samples=count,
        sample_fraction=count/len(valid) if valid else None,
        sampled_time_estimate_s=above_time,
        sampled_time_fraction=above_time/elapsed if elapsed else None,
        exceedance_values_rad_s=stats(s[2] for s in valid if abs(s[2])>REFERENCE_SPEED_RAD_S),
        note='Run duration is between sampled endpoints; isolated samples have zero endpoint span, not proven zero physical duration. Indicator interpolation is a receive-time estimate, not hardware overspeed exposure.')
    return dict(valid_joint_sample_count=len(valid),invalid_joint_sample_count=len(samples)-len(valid),
        position_rad=stats(s[1] for s in valid),reported_velocity_rad_s=stats(s[2] for s in valid),
        motor_flags=dict(Counter(str(s[3]) for s in valid)),
        integration=dict(valid_intervals=intervals,valid_elapsed_s=elapsed,integral_dq_rad=integrated,
            integral_dq_deg=math.degrees(integrated),valid_interval_q_change_rad=qchange,
            valid_interval_q_change_deg=math.degrees(qchange),integral_minus_q_change_rad=integrated-qchange,
            integral_minus_q_change_deg=math.degrees(integrated-qchange),
            receive_time_weighted_mean_dq_rad_s=integrated/elapsed if elapsed else None,
            first_to_last_q_change_rad=valid[-1][1]-valid[0][1] if len(valid)>1 else None,
            gap_intervals_skipped=gaps,nonpositive_intervals_skipped=backwards,
            method='Trapezoid of dq on adjacent valid raw states with 0<receive dt<=50ms; compare sum of q differences on exactly the same intervals.'),
        observed_q_steps=dict(unique_position_count=len(unique),positive_unique_gap_rad=stats(unique_gaps),
            most_common_nonzero_consecutive_abs_steps_rad=[dict(step_rad=k,count=v) for k,v in step_counts.most_common(8)],
            interpretation='Observed rounded float steps only; not an identified encoder resolution, calibration or accuracy.'),
        reported_speed_over_reference=exceeds,
        reported_speed_within_reference_runs=_episodes(samples,lambda s:abs(s[2])<=REFERENCE_SPEED_RAD_S),
        rolling_position={str(s):_rolling(samples,s) for s in (1.,3.)})


def _report(path, frames, names, invalid_times, start, end):
    if start is None:start=min(x['t'] for x in frames)
    if end is None:end=max(x['t'] for x in frames)
    if not finite(start,end) or end<start:raise ValueError('Invalid receive-time window')
    selected=[f for f in frames if start<=f['t']<=end]
    if not selected:raise ValueError('Window contains no states')
    deltas=[b['t']-a['t'] for a,b in zip(selected,selected[1:])]
    ticks=[f['tick'] for f in selected]
    tick_deltas=[];repeats=0;disagrees=0;invalid_ticks=0
    for tick in ticks:
        if not finite(tick) or int(tick)!=tick:invalid_ticks+=1
    for a,b in zip(selected,selected[1:]):
        if not finite(a['tick'],b['tick']) or int(a['tick'])!=a['tick'] or int(b['tick'])!=b['tick']:continue
        delta=int(b['tick']-a['tick']);tick_deltas.append(delta)
        if delta==0:
            repeats+=1;disagrees+=a['axes']!=b['axes']
    elapsed=selected[-1]['t']-selected[0]['t']
    tick_span=ticks[-1]-ticks[0] if finite(ticks[0],ticks[-1]) else None
    tick_report=dict(invalid_ticks=invalid_ticks,adjacent_deltas=stats(tick_deltas),
        adjacent_delta_counts=dict(Counter(str(x) for x in tick_deltas)),
        repeated_adjacent_tick_count=repeats,same_tick_selected_state_disagrees_count=disagrees,
        decreasing_tick_count=sum(x<0 for x in tick_deltas),
        increments_above_one=sum(x>1 for x in tick_deltas),
        tick_span=tick_span,empirical_ticks_per_receive_second=tick_span/elapsed if tick_span is not None and elapsed>0 else None,
        interpretation='Raw tick units, wrap/reset semantics and source sample cadence are unverified. Increments >1 can reflect callback subsampling; they are not automatically hardware packet loss. Negative ticks remain visible and are not unwrapped.')
    per_joint={}
    for i,name in enumerate(names):
        same_tick_q_changes=0; same_tick_dq_changes=0; tick_weight=0.; tick_velocity_sum=0.
        for a,b in zip(selected,selected[1:]):
            av,bv=a['axes'][i],b['axes'][i]
            if av is None or bv is None or not finite(a['tick'],b['tick']):continue
            delta=b['tick']-a['tick']
            if delta==0:
                same_tick_q_changes+=av[0]!=bv[0]
                same_tick_dq_changes+=av[1]!=bv[1]
            elif delta>0 and 0<b['t']-a['t']<=MAX_GAP_S:
                tick_weight+=delta;tick_velocity_sum+=delta*(av[1]+bv[1])/2
        samples=[None if f['axes'][i] is None else (f['t'],*f['axes'][i]) for f in selected]
        per_joint[name]=_joint(samples)
        per_joint[name]['tick_association']=dict(
            repeated_tick_pairs_with_q_change=same_tick_q_changes,
            repeated_tick_pairs_with_dq_change=same_tick_dq_changes,
            mean_dq_weighted_by_positive_tick_increments_rad_s=tick_velocity_sum/tick_weight if tick_weight else None,
            accumulated_positive_tick_weight=tick_weight,
            interpretation='Alternative weighting only, not tick-to-seconds conversion or a synchronized derivative. Repeated/reset tick pairs are not assigned positive weight.')
    all_axis_samples=[(f['t'],0.,max(abs(a[1]) for a in f['axes']),0) if all(a is not None for a in f['axes']) else None for f in selected]
    union=_joint(all_axis_samples)
    return dict(schema='offline_velocity_consistency/v1',trace=str(Path(path).resolve()),
        window=dict(start_received=start,end_received=end,observed_first_received=selected[0]['t'],observed_last_received=selected[-1]['t'],state_count=len(selected)),
        capture_complete_marker=True,invalid_received_records_in_entire_trace=invalid_times,
        mode_counts=dict(Counter(str(f['mode']) for f in selected)),
        receive_time_diagnostics=dict(intervals_s=stats(deltas),nonpositive_adjacent_intervals=sum(x<=0 for x in deltas),gaps_above_50ms=sum(x>MAX_GAP_S for x in deltas),file_receive_order_preserved=True),
        tick_diagnostics=tick_report,per_joint=per_joint,
        any_selected_axis_speed_over_reference=union['reported_speed_over_reference'],
        all_selected_axis_speed_within_reference_runs=union['reported_speed_within_reference_runs'],
        original_static_and_hard_protection_gates_changed=False,candidate_observer_enabled=False,
        physical_stop_verified=False,hardware_precision_verified=False,
        limitations=['Only archived telemetry is analyzed. No command ownership, external motion or hardware clock synchronization is established.',
            'This is descriptive q/dq/tick consistency, not a replacement for existing command/state/flag/timeout/collision protection or strict static qualification.',
            'Tick diagnostics alone do not identify firmware defects. Receive-time integration is sensitive to telemetry filtering and asynchronous sampling.',
            'Low encoder span can coexist with biased reported dq, quantization, compliance or unmeasured motion; physical static certification is not produced.',
            'No smoothing or threshold tuning is used to convert a rejected original static window into a pass.'])


def analyze(path, *, joints=None, start=None, end=None):
    names=NAMES if joints is None else list(joints)
    if not names or any(n not in NAMES for n in names) or len(set(names))!=len(names):raise ValueError('Unknown, empty or duplicate joint selection')
    indices=[IDS[NAMES.index(n)] for n in names]
    frames,invalid_times=_load(path,indices)
    return _report(path,frames,names,invalid_times,start,end)


def analyze_windows(path, windows, *, joints=None):
    names=NAMES if joints is None else list(joints)
    if not names or any(n not in NAMES for n in names) or len(set(names))!=len(names):raise ValueError('Unknown, empty or duplicate joint selection')
    frames,invalid_times=_load(path,[IDS[NAMES.index(n)] for n in names])
    return {name:_report(path,frames,names,invalid_times,w['start_received'],w['end_received']) for name,w in windows.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--joint',action='append',choices=NAMES)
    parser.add_argument('--start',type=float);parser.add_argument('--end',type=float)
    args=parser.parse_args();report=analyze(args.trace,joints=args.joint,start=args.start,end=args.end)
    with args.output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'output':str(args.output),'states':report['window']['state_count'],'physical_stop_verified':False}))


if __name__=='__main__':main()
