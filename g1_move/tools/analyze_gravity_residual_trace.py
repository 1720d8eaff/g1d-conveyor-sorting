#!/usr/bin/env python3
"""Offline, every-frame full-pose gravity versus ideal PD+FF from archived traces.

No transport is imported. Reuses the existing trace parser and strict static
windows. Current candidate geometry is applied retrospectively, not calibrated
against the trace. tau_est is exported separately and is never the residual.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'tools'))
from analyze_upper_hold_trace import MAX_COMMAND_AGE_S, Pair, StaticWindows, compact, rows, stats
from analyze_manual_shoulder_capture import IDS, NAMES, finite

GATES = dict(max_speed_rad_s=.03, max_target_span_rad=.002,
             max_actual_span_rad=.005, min_duration_s=3.,
             max_sample_gap_s=.05, max_target_speed_rad_s=1e-6)
FIELDS = ('q_rad', 'dq_rad_s', 'qcmd_rad', 'dqcmd_rad_s', 'error_rad', 'kp', 'kd',
          'pd_nm', 'ff_nm', 'support_nm', 'gravity_nm', 'residual_nm',
          'tau_est_uncalibrated_nm', 'motorstate')


def analyze(path, gravity, *, allow_partial=False):
    """Return JSON-safe summary plus every valid full-pose sample in motor order."""
    path=Path(path)
    before=path.stat()
    counts, metadata, summaries, events = Counter(), [], [], []
    invalid_received=0
    for row in rows(path, allow_partial):
        kind=row.get('kind', 'unknown')
        counts[kind]+=1
        if kind in ('command', 'state'):
            if not finite(row.get('received')):
                invalid_received+=1
            else:
                events.append(compact(row))
        elif kind in ('metadata','capture_metadata'): metadata.append(row)
        elif kind in ('summary', 'capture_summary'): summaries.append(row)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Trace changed during analysis; use a completed local snapshot')
    events.sort(key=lambda item:item[0])  # Stable for ties: never use a later record.
    windows=[StaticWindows(dict(GATES)) for _ in IDS]
    sample_for_pair={}
    samples, rejected, gravity_errors = [], Counter(), Counter()
    current=None
    first_state=next((event[0] for event in events if event[1]=='state'),None)
    for event in events:
        t, kind, mode_machine, mode_pr, motors=event
        if kind=='command':
            current=event
            valid=(mode_machine==5 and mode_pr==0 and
                   all(m is not None and finite(*m) and m[5]==1 and m[2]>0 and m[3]>=0 for m in motors))
            for i,motor in enumerate(motors): windows[i].command(motor,valid)
            continue
        reason=None
        if current is None: reason='no_prior_command'
        elif not 0<=t-current[0]<=MAX_COMMAND_AGE_S: reason='command_age_over_20ms'
        elif mode_machine!=5 or mode_pr!=0 or current[2]!=5 or current[3]!=0: reason='mode_mismatch'
        elif any(m is None for m in motors+current[4]): reason='missing_motor'
        elif any(not finite(*m) for m in motors+current[4]): reason='invalid_numeric_fields'
        elif any(m[5]!=1 or m[2]<=0 or m[3]<0 for m in current[4]): reason='not_position_control_command'
        if reason:
            rejected[reason]+=1
            for window in windows: window.flush()
            continue
        pairs=[]
        for motor,cmd in zip(motors,current[4]):
            q,dq,tau_est,flag=motor
            target,target_dq,kp,kd,ff,_=cmd
            error=target-q
            pd=kp*error+kd*(target_dq-dq)
            pairs.append(Pair(t,q,dq,target,target_dq,kp,kd,ff,tau_est,error,pd,pd+ff,t-current[0],flag))
        if any(not finite(p.error,p.pd,p.total) for p in pairs):
            rejected['nonfinite_derived_value']+=1
            for window in windows: window.flush()
            continue
        # Every measured coordinate comes from this exact state record. No
        # default pose, interpolation, other state, or commanded q is substituted.
        try:
            predicted=gravity.gravity_only(dict(zip(NAMES,[p.q for p in pairs])))
        except ValueError as exc:
            rejected['gravity_input_or_result_invalid']+=1
            gravity_errors[str(exc)]+=1
            for window in windows: window.flush()
            continue
        if len(predicted)!=16 or not finite(*predicted):
            raise ValueError('Gravity backend must return 16 finite torques in NAMES order')
        sample=dict(frame=len(samples),received=t,time_s=t-first_state,
                    command_received=current[0],command_age_s=t-current[0],
                    static_joint=[False]*16,static_window_id=[None]*16,static_full_pose=False)
        pair_fields=('q','dq','target','target_dq','error','kp','kd','pd','ff','total')
        for field,pair_field in zip(FIELDS[:10],pair_fields):
            sample[field]=[getattr(p,pair_field) for p in pairs]
        sample['gravity_nm']=predicted
        sample['residual_nm']=[p.total-g for p,g in zip(pairs,predicted)]
        sample['tau_est_uncalibrated_nm']=[p.tau_est for p in pairs]
        sample['motorstate']=[p.flag for p in pairs]
        if not finite(*sample['residual_nm']):
            rejected['nonfinite_derived_value']+=1
            for window in windows: window.flush()
            continue
        samples.append(sample)
        for i,pair in enumerate(pairs):
            sample_for_pair[id(pair)]=len(samples)-1
            windows[i].add(pair)
    per_joint={}
    for i,name in enumerate(NAMES):
        windows[i].flush()
        accepted_windows=windows[i].windows if not invalid_received else []
        static_windows=[]
        for window_id,window in enumerate(accepted_windows):
            selected=[samples[sample_for_pair[id(pair)]] for pair in window]
            for sample in selected:
                sample['static_joint'][i]=True
                sample['static_window_id'][i]=window_id
            item=dict(start_received=window[0].t,end_received=window[-1].t,
                      duration_s=window[-1].t-window[0].t,frames=len(window))
            for field in ('q_rad','qcmd_rad','error_rad','pd_nm','ff_nm','gravity_nm','residual_nm','tau_est_uncalibrated_nm'):
                item[field]=stats(sample[field][i] for sample in selected)
            static_windows.append(item)
        static=[sample for sample in samples if sample['static_joint'][i]]
        per_joint[name]=dict(motor_index=IDS[i],frames=len(samples),static_frames=len(static),
                            static_windows=static_windows,
                            all_frames={field:stats(s[field][i] for s in samples) for field in FIELDS},
                            static={field:stats(s[field][i] for s in static) for field in FIELDS})
    # The intersection must itself span 3 seconds, not just overlap individually
    # accepted windows briefly. This is stronger than single-joint static status.
    full_windows=[]
    group=[]
    def flush_full():
        if group and group[-1]['received']-group[0]['received']>=GATES['min_duration_s']:
            for sample in group: sample['static_full_pose']=True
            full_windows.append(dict(start_received=group[0]['received'],end_received=group[-1]['received'],
                                     duration_s=group[-1]['received']-group[0]['received'],frames=len(group)))
        group.clear()
    for sample in samples:
        if not all(sample['static_joint']):
            flush_full()
            continue
        if group and (sample['received']-group[-1]['received']>GATES['max_sample_gap_s']
                      or sample['static_window_id']!=group[-1]['static_window_id']):
            flush_full()
        group.append(sample)
    flush_full()
    full=[sample for sample in samples if sample['static_full_pose']]
    for i,name in enumerate(NAMES):
        per_joint[name]['full_pose_static']={field:stats(s[field][i] for s in full) for field in FIELDS}
    limits=dict(hardware_clock_synchronized=False,publisher_identity_verified=False,
                torque_estimate_calibrated=False,gravity_model_calibrated=False,
                hardware_precision_verified=False,execution_allowed=False,
                notes=['PD+FF is an ideal command calculation, not measured delivered torque.',
                       'Moving residual includes dynamic terms; even static residual is not isolated friction or pure gravity error.',
                       'Single-joint static status does not establish that the other 15 joints are static; use static_full_pose for simultaneous strict evidence.',
                       'Reception timestamps do not prove synchronized actuator timing or command ownership.',
                       'Current candidate is applied retrospectively; historical mass, payload and base orientation are not independently measured.',
                       'Capture completion does not mean physical stop or control release.'])
    report=dict(schema='full_pose_gravity_residual_trace/v1',trace=str(path.resolve()),
                input_counts=dict(counts),input_size_bytes=before.st_size,
                invalid_received_records=invalid_received,accepted_frames=len(samples),
                gravity_evaluation_frames=len(samples),rejected_frames=dict(rejected),
                gravity_errors=dict(gravity_errors),joint_names=list(NAMES),motor_indices=list(IDS),
                first_state_received=first_state,
                last_state_received=next((e[0] for e in reversed(events) if e[1]=='state'),None),
                capture_complete_marker=bool(summaries),capture_metadata=metadata,capture_summaries=summaries,
                pairing=dict(rule='Immediately preceding locally received command; never future; all 16 axes from one state.',maximum_command_age_s=MAX_COMMAND_AGE_S),
                residual_definition='Kp*(qcmd-q)+Kd*(dqcmd-dq)+FF-G(full measured q)',
                static_quality_gates=dict(GATES),full_pose_static_frames=len(full),
                full_pose_static_windows=full_windows,per_joint=per_joint,evidence_limits=limits,
                static_suppressed_reason='unplaceable_records_with_invalid_received_time' if invalid_received else None)
    return report,samples


def provenance(root, model, gravity):
    mount=json.loads((root/'config/hand_mount.json').read_text())
    return dict(model_config=str((root/'config/model.json').resolve()),
                station_config=str((root/model['station_path']).resolve()),
                candidate_urdf=str((root/model['dynamics']['candidate_path']).resolve()),
                planning_urdf=str((root/model['urdf_path']).resolve()),
                hand_mount_config=str((root/'config/hand_mount.json').resolve()),
                model_id=model['model_id'],geometry_revision=model.get('geometry_revision'),
                mount_revision=mount.get('revision'),mount_basis=mount.get('basis'),
                fixed_station_joints=model['fixed_joint_defaults'],payload=model.get('payload'),
                gravity_frame='AGV_link',gravity_m_s2=[0.,0.,-9.80665],backend='Pinocchio',
                backend_version=gravity.pin.__version__,historical_configuration_identity_verified=False,
                source='Current local candidate configuration applied to every archived measured 16-axis pose.',
                limitations=['Historical 04/06 reports describe the corrected hand orientation, but this analysis does not prove identical historical inertial/configuration files.',
                             'Candidate CAD mass/COM, copied right-hand inertia assumption, fixed hand posture, mount hardware, station and gravity frame remain uncalibrated.'])


def write_outputs(report, samples, output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    with (output/'samples.jsonl').open('w') as stream:
        for sample in samples: stream.write(json.dumps(sample,allow_nan=False,separators=(',',':'))+'\n')
    with (output/'samples.csv').open('w',newline='') as stream:
        columns=['frame','received','time_s','command_received','command_age_s','joint','motor_index',*FIELDS,'static_joint','static_window_id','static_full_pose']
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        for sample in samples:
            for i,name in enumerate(NAMES):
                row={key:sample[key] for key in columns[:5]}
                row.update(joint=name,motor_index=IDS[i],static_joint=sample['static_joint'][i],static_window_id=sample['static_window_id'][i],static_full_pose=sample['static_full_pose'])
                row.update({key:sample[key][i] for key in FIELDS})
                writer.writerow(row)
    report['artifacts']={name:str((output/name).resolve()) for name in ('samples.jsonl','samples.csv','summary.json','summary.md')}
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    shoulder=report['per_joint']['left_shoulder_roll_joint']
    lines=['# Archived full-pose gravity residual', '',f"Source: `{report['trace']}`",'',
           f"Accepted full-pose frames: {report['accepted_frames']}; rejected: {report['rejected_frames']}; invalid timestamps: {report['invalid_received_records']}.",
           f"Strict left-shoulder static frames: {shoulder['static_frames']}; simultaneous full-pose static frames: {report['full_pose_static_frames']}.",
           '', 'Residual = Kp(qcmd-q) + Kd(dqcmd-dq) + FF - G(full measured q). tau_est remains a separate uncalibrated column.',
           '', '## Strict left-shoulder windows', '',
           '| Duration s | Frames | Target deg | Actual deg | Error deg | PD+FF Nm | Gravity Nm | Residual Nm |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for w in shoulder['static_windows']:
        lines.append(f"| {w['duration_s']:.3f} | {w['frames']} | {math.degrees(w['qcmd_rad']['mean']):.3f} | {math.degrees(w['q_rad']['mean']):.3f} | {math.degrees(w['error_rad']['mean']):.3f} | {w['pd_nm']['mean']+w['ff_nm']['mean']:.4f} | {w['gravity_nm']['mean']:.4f} | {w['residual_nm']['mean']:.4f} |")
    lines+=['','Strict gates: '+json.dumps(GATES), '', '## Model provenance', '',json.dumps(report.get('model_provenance',{}),ensure_ascii=False,indent=2),
            '', '## Evidence limits', '', *['- '+note for note in report['evidence_limits']['notes']]]
    (output/'summary.md').write_text('\n'.join(lines)+'\n')


def plot_existing(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    report=json.loads((output/'summary.json').read_text())
    samples=[json.loads(line) for line in (output/'samples.jsonl').open()]
    if not samples: return []
    i=NAMES.index('left_shoulder_roll_joint')
    t=[s['time_s'] for s in samples]
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True,constrained_layout=True)
    axes[0].plot(t,[math.degrees(s['qcmd_rad'][i]) for s in samples],label='command')
    axes[0].plot(t,[math.degrees(s['q_rad'][i]) for s in samples],label='measured')
    axes[0].set_ylabel('shoulder angle (deg)')
    for key,label in [('support_nm','ideal PD+FF'),('gravity_nm','candidate gravity'),('tau_est_uncalibrated_nm','tau_est (uncalibrated)')]:
        axes[1].plot(t,[s[key][i] for s in samples],label=label,linewidth=.8)
    axes[1].set_ylabel('torque terms (Nm)')
    axes[2].plot(t,[s['residual_nm'][i] for s in samples],label='residual; every paired frame',linewidth=.8,color='gray')
    selected=[s for s in samples if s['static_joint'][i]]
    axes[2].scatter([s['time_s'] for s in selected],[s['residual_nm'][i] for s in selected],s=3,label='strict shoulder static',color='tab:blue')
    full=[s for s in samples if s['static_full_pose']]
    axes[2].scatter([s['time_s'] for s in full],[s['residual_nm'][i] for s in full],s=5,label=f'strict all-16 static ({len(full)} frames)',color='tab:green')
    axes[2].set_ylabel('PD+FF - G (Nm)');axes[2].set_xlabel('seconds since first received state')
    for ax in axes: ax.grid(alpha=.25);ax.legend(loc='best')
    fig.suptitle(Path(report['trace']).name+'\nOffline diagnostic; candidate model and tau_est uncalibrated',fontsize=11)
    paths=[output/'shoulder_trace.png',output/'residual_vs_posture.png']
    fig.savefig(paths[0],dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6),constrained_layout=True)
    # Plot-only stride bounds image work; statistics and artifacts retain every frame.
    stride=max(1,len(samples)//12000)
    shown=samples[::stride]
    ax.scatter([math.degrees(s['q_rad'][i]) for s in shown],[s['residual_nm'][i] for s in shown],s=3,alpha=.3,color='gray',label=f'all paired; plot stride {stride}')
    ax.scatter([math.degrees(s['q_rad'][i]) for s in selected],[s['residual_nm'][i] for s in selected],s=3,alpha=.6,label='strict shoulder static')
    annotation_counts=Counter()
    for w in report['per_joint']['left_shoulder_roll_joint']['static_windows']:
        x=math.degrees(w['q_rad']['mean']);y=w['residual_nm']['mean']
        key=(round(x,1),round(y,1))
        offset=7+14*annotation_counts[key]
        annotation_counts[key]+=1
        ax.plot(x,y,'rx');ax.annotate(f"{w['duration_s']:.1f}s",(x,y),xytext=(4,offset),textcoords='offset points',fontsize=8)
    ax.set(xlabel='measured shoulder roll (deg)',ylabel='ideal PD+FF - candidate G (Nm)',title='Residual versus posture; moving samples are not pure friction')
    ax.grid(alpha=.25);ax.legend();fig.savefig(paths[1],dpi=150);plt.close(fig)
    report['plots']=[str(path.resolve()) for path in paths]
    report['plot_only_stride']=stride
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return report['plots']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path,nargs='?')
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--plot-existing',action='store_true',help='Render saved samples using an existing matplotlib runtime; does not import Pinocchio.')
    args=parser.parse_args()
    if args.plot_existing:
        print(json.dumps(dict(plots=plot_existing(args.output))))
        return
    if args.trace is None: parser.error('trace is required unless --plot-existing')
    if args.output.exists(): parser.error('output already exists; use a new directory')
    from g1_move.dynamics import GravityCandidate
    from g1_move.model import load_model
    from g1_move.joints import UPPER_JOINTS
    if list(UPPER_JOINTS)!=NAMES: raise ValueError('Trace motor order and gravity joint order differ')
    model=load_model(args.root,group='upper_body')
    gravity=GravityCandidate(model)
    report,samples=analyze(args.trace,gravity,allow_partial=args.allow_partial)
    report['model_provenance']=provenance(args.root,model,gravity)
    report['analysis_argv']=sys.argv
    write_outputs(report,samples,args.output)
    print(json.dumps(dict(output=str(args.output.resolve()),accepted_frames=report['accepted_frames'],
                          rejected_frames=report['rejected_frames'],full_pose_static_frames=report['full_pose_static_frames'],
                          shoulder_static_frames=report['per_joint']['left_shoulder_roll_joint']['static_frames'])))


if __name__=='__main__': main()
