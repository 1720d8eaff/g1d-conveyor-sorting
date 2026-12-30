#!/usr/bin/env python3
"""Read an archived passive capture. Never imports robot transport or publishes.

Pairing is based on local reception timestamps, not synchronized device clocks.
A 3-second hold needs fresh commands, low speed and nearly constant actual and
commanded angles throughout. Numerical gravity remains unverified.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
IDS = [12, 14] + list(range(15, 29))
NAMES = ['torso_Joint', 'Yaw_Joint'] + [side+'_'+name+'_joint'
        for side in ('left', 'right') for name in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
MOTOR = 16
JOINT = 'left_shoulder_roll_joint'


def finite(*values):
    return all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def read_records(path, allow_partial):
    records, metadata, counts, errors = [], [], Counter(), 0
    complete = False
    with path.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if allow_partial and not line.endswith('\n'):
                    errors += 1
                    break
                raise
            kind = row.get('kind')
            counts[kind] += 1
            if kind in ('summary', 'capture_summary'):
                complete = True
                metadata.append(row)
            elif kind not in ('command','state'):
                metadata.append(row)
            else:
                keep = {k:row.get(k) for k in ('kind','received','unix','q','dq','mode','mode_machine','mode_pr')}
                for k in (('kp','kd','tau') if kind=='command' else ('tau_est','motorstate')):
                    keep[k] = row.get(k)
                motors = row.get('motors')
                if isinstance(motors,list) and len(motors)>28:
                    keep['axis_q'] = [motors[i].get('q') for i in IDS]
                    if kind=='state':
                        keep['axis_dq'] = [motors[i].get('dq') for i in IDS]
                        keep['motor_flags'] = [motors[i].get('motorstate') for i in IDS]
                records.append(keep)
    records.sort(key=lambda r:r['received'])
    return records, metadata, dict(counts), complete, errors


def analyze(path, legacy_root, allow_partial=False):
    old = legacy_root.resolve()
    sys.path.insert(0, str(old/'tools'))
    sys.path.insert(0, str(old/'onboard/trajectory_bridge'))
    from analyze_shoulder_trace import summarize
    from g1_d_trajectory_bridge.gravity_shadow import GravityModel, LEFT_JOINTS, origin, rotation
    import numpy as np

    events, metadata, counts, complete, partial_lines = read_records(path, allow_partial)
    cmd, paired, summary_events = None, [], []
    rejected = Counter()
    for row in events:
        if row['kind']=='command':
            cmd=row
            continue
        if cmd is None:
            rejected['no_prior_command']+=1
            continue
        age=row['received']-cmd['received']
        if not 0 <= age <= .020:
            rejected['command_age_over_20ms']+=1
            continue
        if not finite(row['q'],row['dq'],row['tau_est'],cmd['q'],cmd['dq'],cmd['kp'],cmd['kd'],cmd['tau']):
            rejected['invalid_numeric_fields']+=1
            continue
        if cmd['mode']!=1 or cmd['kp']<=0:
            rejected['not_position_control_command']+=1
            continue
        if row['mode_machine']!=5 or cmd['mode_machine']!=5 or row['mode_pr']!=0 or cmd['mode_pr']!=0:
            rejected['mode_mismatch']+=1
            continue
        item=dict(t=row['received'],unix=row['unix'],q=row['q'],dq=row['dq'],target=cmd['q'],
                  error=cmd['q']-row['q'],tau_est=row['tau_est'],ff=cmd['tau'],kp=cmd['kp'],kd=cmd['kd'],
                  ideal_pd=cmd['tau']+cmd['kp']*(cmd['q']-row['q'])+cmd['kd']*(cmd['dq']-row['dq']),
                  age=age,axis_q=row.get('axis_q'),axis_dq=row.get('axis_dq'),
                  commanded_axis_q=cmd.get('axis_q'),motor_flags=row.get('motor_flags'),motorstate=row['motorstate'])
        paired.append(item)
        # Original summarize allows 50ms. Pre-filter to <=20ms and insert the
        # exact source command, so every sample passed to it meets stricter policy.
        summary_events.extend((cmd,row))
    reused_summary=summarize(summary_events) if paired else None
    if reused_summary:
        reused_summary['additional_filter']='Every state was pre-paired to the immediately preceding command within 20ms, active mode5/PR0.'

    paths={'original_urdf':old/'data/gravity_model/official_sources/g1_d.urdf',
           'rh56h1_working_urdf':old/'data/gravity_model/rh56h1_working_model_20261014/g1d_rh56h1.urdf'}
    models, rotation_chains={},{}
    for key, file in paths.items():
        tree=ET.parse(file).getroot()
        assumed={j.get('name'):0. for j in tree.findall('joint') if j.get('name','').startswith('left_hand_') and j.get('type')!='fixed'}
        models[key]=GravityModel(file.read_text(),'torso_link',LEFT_JOINTS,assumed)
        parents={j.find('child').get('link'):j for j in tree.findall('joint')}
        chain=[];link='torso_link'
        while link in parents:
            joint=parents[link];chain.append(joint);link=joint.find('parent').get('link')
        rotation_chains[key]=list(reversed(chain))

    def gravity(key,q):
        orient=np.eye(3)
        for joint in rotation_chains[key]:
            orient=orient@origin(joint.find('origin'))[:3,:3]
            if joint.get('type') in ('revolute','continuous'):
                axis=[float(x) for x in joint.find('axis').get('xyz').split()]
                orient=orient@rotation(axis,q[joint.get('name')])
        return models[key].evaluate(q,orient.T@np.array([0.,0.,-9.80665]))['torque_nm'][JOINT]

    # Split whenever stationary evidence or a constant command is interrupted.
    groups=[];group=[]
    def flush():
        nonlocal group
        if group:groups.append(group)
        group=[]
    for item in paired:
        if abs(item['dq'])>.03 or item['motorstate']!=0:
            flush();continue
        if group and (item['t']-group[-1]['t']>.05 or abs(item['target']-group[0]['target'])>.002
                      or item['kp']!=group[0]['kp'] or item['kd']!=group[0]['kd'] or item['ff']!=group[0]['ff']):
            flush()
        group.append(item)
    flush()
    holds=[]
    for group in groups:
        # A constant command can begin with slow settling. Keep its longest
        # stable suffix instead of letting early creep invalidate a later hold.
        original_count=len(group)
        low=high=group[-1]['q']
        start=len(group)-1
        for index in range(len(group)-2,-1,-1):
            lo=min(low,group[index]['q']);hi=max(high,group[index]['q'])
            if hi-lo>.005:
                break
            low,high,start=lo,hi,index
        group=group[start:]
        duration=group[-1]['t']-group[0]['t']
        position_span=max(x['q'] for x in group)-min(x['q'] for x in group)
        target_span=max(x['target'] for x in group)-min(x['target'] for x in group)
        if duration<3. or position_span>.005 or target_span>.002:
            continue
        hold=dict(start_received=group[0]['t'],end_received=group[-1]['t'],duration_s=duration,samples=len(group),
                  actual_deg=math.degrees(median(x['q'] for x in group)),target_deg=math.degrees(median(x['target'] for x in group)),
                  error_deg=math.degrees(median(x['error'] for x in group)),
                  command_span_rad=target_span,position_span_rad=position_span,
                  peak_abs_dq_rad_s=max(abs(x['dq']) for x in group),
                  max_command_pair_age_s=max(x['age'] for x in group),
                  kp=group[0]['kp'],kd=group[0]['kd'],feedforward_nm=group[0]['ff'],
                  ideal_pd_median_nm=median(x['ideal_pd'] for x in group),tau_est_median_nm=median(x['tau_est'] for x in group),
                  motor16_status_nonzero=False,discarded_settling_prefix_samples=original_count-len(group),
                  control_mode_interpretation='Command/state agree on mode_machine5, PR0 and enabled shoulder; controller identity is not independently verified.')
        full=[x for x in group if x['axis_q'] is not None and finite(*x['axis_q'])]
        if full:
            # At most 101 evenly spaced measured poses per hold. This is explicit
            # diagnostic downsampling, not a claim that every hardware frame was checked.
            subset=[full[i] for i in sorted(set(round(i*(len(full)-1)/100) for i in range(101)))]
            predictions={k:[gravity(k,dict(zip(NAMES,x['axis_q']))) for x in subset] for k in models}
            hold.update(full_pose_samples=len(full),gravity_evaluation_samples=len(subset),
                median_positions_rad={j:median(x['axis_q'][i] for x in full) for i,j in enumerate(NAMES)},
                other_joint_span_deg={j:math.degrees(max(x['axis_q'][i] for x in full)-min(x['axis_q'][i] for x in full)) for i,j in enumerate(NAMES) if j!=JOINT},
                gravity_median_nm={k:median(v) for k,v in predictions.items()},
                ideal_pd_minus_gravity_median_nm={k:median(x['ideal_pd']-v for x,v in zip(subset,vs)) for k,vs in predictions.items()},
                tau_est_minus_gravity_median_nm={k:median(x['tau_est']-v for x,v in zip(subset,vs)) for k,vs in predictions.items()})
        else:
            hold['gravity_blocker']='No complete finite measured16-axis pose in this hold; do not fill missing axes with zero.'
        holds.append(hold)

    active_full=[x for x in paired if x['axis_q'] is not None and finite(*x['axis_q'])]
    other_span={j:math.degrees(max(x['axis_q'][i] for x in active_full)-min(x['axis_q'][i] for x in active_full))
                for i,j in enumerate(NAMES) if j!=JOINT} if active_full else None
    active_commands=[x for x in paired if x['commanded_axis_q'] is not None and finite(*x['commanded_axis_q'])]
    other_commands={j:math.degrees(max(x['commanded_axis_q'][i] for x in active_commands)-min(x['commanded_axis_q'][i] for x in active_commands))
                    for i,j in enumerate(NAMES) if j!=JOINT} if active_commands else None
    # Describe a complete constant-command capture even when its raw velocity
    # spikes break the stricter hold criterion. Do not silently relax that gate.
    constant_window=None
    if paired and max(x['target'] for x in paired)-min(x['target'] for x in paired)<=.002 and len({(x['kp'],x['kd'],x['ff']) for x in paired})==1:
        constant_window=dict(duration_s=paired[-1]['t']-paired[0]['t'],samples=len(paired),
            qualified_continuous_hold=bool(holds),
            actual_deg=math.degrees(median(x['q'] for x in paired)),target_deg=math.degrees(median(x['target'] for x in paired)),
            error_deg=math.degrees(median(x['error'] for x in paired)),
            actual_position_quantiles_deg={str(p):math.degrees(float(np.quantile([x['q'] for x in paired],p))) for p in (0.,.05,.5,.95,1.)},
            max_command_pair_age_s=max(x['age'] for x in paired),
            position_span_deg=math.degrees(max(x['q'] for x in paired)-min(x['q'] for x in paired)),
            position_net_change_deg=math.degrees(paired[-1]['q']-paired[0]['q']),
            target_span_deg=math.degrees(max(x['target'] for x in paired)-min(x['target'] for x in paired)),
            raw_velocity_threshold_exceeded_samples=sum(abs(x['dq'])>.03 for x in paired),
            raw_abs_velocity_quantiles_rad_s={str(p):float(np.quantile([abs(x['dq']) for x in paired],p)) for p in (.5,.95,.99,1.)},
            ideal_pd_median_nm=median(x['ideal_pd'] for x in paired),tau_est_median_nm=median(x['tau_est'] for x in paired),
            kp=paired[0]['kp'],kd=paired[0]['kd'],feedforward_nm=paired[0]['ff'],
            interpretation='Persistent position bias / quasi-static evidence can be assessed from the angle distribution; strict raw velocity criterion and physical stop confirmation remain separate. This does not establish gravity as the sole cause or confirm physical stop safety.')
        if active_full:
            subset=[active_full[i] for i in sorted(set(round(i*(len(active_full)-1)/100) for i in range(101)))]
            predictions={k:[gravity(k,dict(zip(NAMES,x['axis_q']))) for x in subset] for k in models}
            constant_window.update(gravity_evaluation_samples=len(subset),
                median_positions_rad={j:median(x['axis_q'][i] for x in active_full) for i,j in enumerate(NAMES)},
                gravity_median_nm={k:median(v) for k,v in predictions.items()},
                ideal_pd_minus_gravity_median_nm={k:median(x['ideal_pd']-v for x,v in zip(subset,vs)) for k,vs in predictions.items()},
                tau_est_minus_gravity_median_nm={k:median(x['tau_est']-v for x,v in zip(subset,vs)) for k,vs in predictions.items()},
                joint_motion_diagnostics={j:dict(span_deg=math.degrees(max(x['axis_q'][i] for x in active_full)-min(x['axis_q'][i] for x in active_full)),
                    net_change_deg=math.degrees(active_full[-1]['axis_q'][i]-active_full[0]['axis_q'][i]),
                    peak_abs_dq_rad_s=max(abs(x['axis_dq'][i]) for x in active_full if x['axis_dq'] is not None and finite(*x['axis_dq'])),
                    p99_abs_dq_rad_s=float(np.quantile([abs(x['axis_dq'][i]) for x in active_full if x['axis_dq'] is not None and finite(*x['axis_dq'])],.99)))
                    for i,j in enumerate(NAMES)})
    report=dict(schema='g1_move_manual_shoulder_analysis/v1',trace=str(path.resolve()),
        capture_end_marker_seen=complete,partial_line_ignored=partial_lines,record_counts=counts,
        mode='read_only_offline',model_verified=False,execution_allowed=False,precision_fixed=False,
        command_messages_sent_by_analysis=0,source_metadata=metadata,
        strict_pairing=dict(max_age_s=.020,accepted=len(paired),rejected=dict(rejected),
                            source_identity_verified=False,hardware_clock_synchronized=False),
        reused_analyzer=str(old/'tools/analyze_shoulder_trace.py'),reused_summary=reused_summary,
        held_pose_quality=dict(min_duration_s=3.,max_abs_dq_rad_s=.03,max_position_span_rad=.005,
                               max_command_span_rad=.002,max_record_gap_s=.05,
                               scope='Offline diagnostic data quality; not robot safety limits.'),
        stationary_holds=holds,constant_command_window=constant_window,all_active_other_joint_span_deg=other_span,
        all_active_other_command_span_deg=other_commands,
        active_shoulder_range_deg=[math.degrees(min(x['q'] for x in paired)),math.degrees(max(x['q'] for x in paired))] if paired else None,
        active_target_range_deg=[math.degrees(min(x['target'] for x in paired)),math.degrees(max(x['target'] for x in paired))] if paired else None,
        nonzero_motor_flags=sum(any(v not in (None,0) for v in x['motor_flags']) for x in paired if x['motor_flags'] is not None),
        model_sources={k:str(v) for k,v in paths.items()},
        conclusion='No fresh command/state pairs yet.' if not paired else ('Constant-command statistics available; strict continuous-low-velocity hold criterion did not pass. No physical stop safety claim.' if not holds and constant_window else ('No qualifying3-second stationary hold; no static support claim.' if not holds else 'Qualifying holds found; compare PD, torque estimate and gravity before proposing any compensation.')),
        limitations=['Reception-time pairing is not hardware synchronization or publisher identity proof.',
                     'Local100Hz stream, if used, can miss short peaks; prefer complete boardraw for protection diagnostics.',
                     'Gravity base assumed upright; existing motor14-to-Yaw_Joint mapping is unverified as physical waistpitch on this firmware.',
                     'RH56H1 mass/COM/mount model and finger posture remain uncalibrated; tau_est includes friction and is not calibrated pure gravity.',
                     'Temperature unavailable in reused recorder; no temperature condition is inferred.',
                     'Absence of a streamed sample does not establish absence of a hardware event.'])
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--legacy-root',type=Path,default=Path(__file__).resolve().parents[2]/'G1D_Grasp_Project')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    report=analyze(args.trace,args.legacy_root,args.allow_partial)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('capture_end_marker_seen','record_counts','strict_pairing','stationary_holds','conclusion')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
