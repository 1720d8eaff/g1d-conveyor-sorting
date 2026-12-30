"""Saved MoveIt combined path, offline CAD only; no transports or motion."""
import copy
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / 'config/hardware.json').is_file()
            and (parent / 'src/g1_move').is_dir())
RUN = Path(__file__).resolve().parent
BASE = RUN.parent / 'yesterday'
sys.path.insert(0, str(ROOT/'src'))
import numpy as np

def load(name, path):
    spec=importlib.util.spec_from_file_location(name, path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def scoped_departure_review(saved, trajectories, rows):
    """Audit a reference-bound outward prefix without altering any raw result."""
    meta=saved.get('outward_departure',{})
    pair=frozenset(('LZ_it_Link','left_rh56h1_collision_link'))
    reasons=[]
    count=meta.get('prefix_points')
    valid_count=isinstance(count,int) and not isinstance(count,bool) and count>=2
    shape_ok=valid_count and len(trajectories[0]['points'])>=count
    joint=meta.get('joint')
    meta_ok=(joint=='left_shoulder_roll_joint' and meta.get('current_model_discrepancy_operator_confirmed') is True
             and isinstance(meta.get('target_rad'),(int,float)) and math.isfinite(meta['target_rad']))
    names=trajectories[0]['joint_names']
    measured=saved['measured_state']
    prefix_ok=bool(shape_ok and meta_ok)
    if prefix_ok:
        prefix=[p['positions'] for p in trajectories[0]['points'][:count]]
        j=names.index(joint);start=[measured[n] for n in names]
        prefix_ok=(all(abs(a-b)<1e-10 for a,b in zip(prefix[0],start))
                   and abs(prefix[-1][j]-meta['target_rad'])<1e-10 and prefix[-1][j]>prefix[0][j])
        prefix_ok=prefix_ok and all(all(abs(q[k]-start[k])<1e-10 for k in range(len(names)) if k!=j) for q in prefix)
        prefix_ok=prefix_ok and all(b[j]>=a[j]-1e-12 for a,b in zip(prefix,prefix[1:]))
    if not prefix_ok:reasons.append('Departure prefix does not exactly match the measured single-roll outward segment.')
    distances=[];others_ok=[];all_ok=[];in_prefix=[]
    for row in rows:
        target=[v['distance_m'] for v in row['cad'] if frozenset(v['links'])==pair]
        distance=min(target) if target and all(v is not None and math.isfinite(v) for v in target) else None
        distances.append(distance)
        others_ok.append(all(v['above_2mm'] for v in row['cad'] if frozenset(v['links'])!=pair))
        all_ok.append(row['full_preaction_cad_queries_above_2mm'])
        in_prefix.append(bool(valid_count and row['trajectory_index']==0 and row['segment']+row['fraction']<=count-1+1e-12))
    complete_distances=bool(distances) and all(v is not None for v in distances)
    first_clear=next((i for i,v in enumerate(distances) if v is not None and v>.002),None)
    needs_exception=bool(distances and distances[0] is not None and distances[0]<=.002)
    if not needs_exception:
        # A fresh fully-clear starting pose needs no operator model exception.
        monotonic=True
        permitted_prefix=bool(first_clear==0)
    else:
        monotonic=bool(first_clear is not None and all(distances[i]>=distances[i-1]-1e-6 for i in range(1,first_clear+1)))
        permitted_prefix=bool(first_clear is not None and all(in_prefix[:first_clear+1]))
    all_other=bool(rows) and all(others_ok)
    all_post=bool(first_clear is not None and all(all_ok[first_clear:]))
    passed=bool(prefix_ok and complete_distances and permitted_prefix and monotonic and all_other and all_post)
    if not complete_distances:reasons.append('The scoped CAD pair was unavailable at one or more samples.')
    if not permitted_prefix:reasons.append('The hand-column pair did not become clear within the explicit outward prefix.')
    if not monotonic:reasons.append('The confirmed initial model discrepancy deepened before first clearance.')
    if not all_other:reasons.append('Another retained CAD pair did not exceed 2 mm.')
    if not all_post:reasons.append('One or more CAD queries did not exceed 2 mm after first clearance.')
    return dict(passed=passed,pair=['LZ_it_Link','left_rh56h1_collision_link'],
        clearance_monotonic=monotonic,all_other_queries_above_2mm=all_other,
        all_post_departure_queries_above_2mm=all_post,
        scope='operator_confirmed_current_pose_outward_departure_only',
        exception_required=needs_exception,exception_applied=bool(needs_exception and passed),
        exact_single_joint_prefix_verified=prefix_ok,prefix_points=count,
        first_clear_sample=first_clear,initial_distance_m=distances[0] if distances else None,
        first_clear_distance_m=distances[first_clear] if first_clear is not None else None,
        minimum_post_departure_distance_m=min((v['distance_m'] for r in rows[first_clear:] for v in r['cad'] if v['distance_m'] is not None),default=None) if first_clear is not None else None,
        checks_all_samples_after_first_clear=True,raw_collision_results_preserved=True,
        numerical_monotonic_tolerance_m=1e-6,execution_allowed=False,failures=reasons)

def main():
    global RUN, BASE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectories',type=Path,required=True)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--baseline',type=Path,default=BASE)
    args=parser.parse_args()
    RUN=args.run.resolve();BASE=args.baseline.resolve()
    started=time.monotonic()
    saved=json.loads((RUN/'moveit_preaction_plan.json').read_text())
    assert saved['phase']=='diagnostic_plan_available' and saved['execution_allowed'] is False
    audit=load('prior_audit',BASE.parent/'real_execution_preflight/audit_preaction_collision.py')
    recovered=load('g1_move.conveyor_sim',BASE/'src/g1_move/conveyor_sim.py')
    import g1_move.conveyor_sequence as seqmod
    from g1_move.conveyor_clearance import STRUCTURAL_SELF_PAIRS, COLUMN_LINKS, WORLD_BOXES, HAND_STRUCTURAL_SELF_PAIRS
    from g1_move.joints import LEFT_JOINTS, UPPER_JOINTS
    import mujoco
    seqmod.evaluate_collision_policy=audit.strict_collision_policy
    positions=saved['measured_state']
    generated=json.loads(args.trajectories.read_text())
    trajectories=generated['trajectories'] if isinstance(generated,dict) else generated
    names=[*LEFT_JOINTS,'torso_Joint','Yaw_Joint']
    assert isinstance(trajectories,list) and trajectories
    for traj in trajectories:assert traj['joint_names']==names
    reference=saved['operator_confirmed_stationary_baseline']['right_joint_reference']
    reference_tolerance=saved['operator_confirmed_stationary_baseline']['binding_tolerance_rad']
    assert math.isfinite(reference_tolerance) and 0 < reference_tolerance <= .008
    assert all(abs(positions[n]-v)<=reference_tolerance for n,v in reference.items())
    audit.save(RUN/'preaction_review.json',{'complete':False,'full_preaction_cad_queries_above_2mm':False,
        'execution_allowed':False,'status':'running','input_snapshot':str(RUN/'preaction_review_input_snapshot.json')})
    audit.save(RUN/'preaction_review_input_snapshot.json',{'plan':saved,'trajectories':trajectories})
    config=json.loads((BASE/'config/conveyor_web_preset.json').read_text())
    allowed=set(recovered.DEFAULT_CONFIG)|{'grasp_tcp_height_m','belt_height_offset_m'}
    config={k:v for k,v in config.items() if k in allowed}
    config.update(shoulder_gap_m=.23,column_raise_m=positions['LZ_mt_Joint']+positions['LZ_it_Joint'],belt_height_offset_m=0.)
    sequence=seqmod.ConveyorSequence(ROOT,config);m,d=sequence.model,sequence.data
    try:
        adr={n:int(m.joint(n).qposadr[0]) for n in UPPER_JOINTS}
        for name,value in positions.items():d.qpos[int(m.joint(name).qposadr[0])]=value
        for box in sequence.core.boxes:
            src=saved['scene_readback'][box['name']]
            assert src['header']['frame_id']=='AGV_link'
            assert all(abs(src['primitive_poses'][0]['position'][a])<1e-12 for a in 'xyz')
            box['position']=[src['pose']['position'][a] for a in 'xyz']
            box['quaternion_xyzw']=[src['pose']['orientation'][a] for a in ('x','y','z','w')]
            box['size']=src['primitives'][0]['dimensions']
            geom=m.geom('conveyor_'+box['name']);geom.pos[:]=box['position'];geom.size[:]=np.asarray(box['size'])/2
            x,y,z,w=box['quaternion_xyzw'];geom.quat[:]=[w,x,y,z]
        frozen=copy.deepcopy(sequence.core.boxes)
        fixed={n:positions[n] for n in UPPER_JOINTS if n not in names}
        rows=[];aggregate={};first_blocked=None
        static_exceptions={frozenset(('torso_link','right_shoulder_roll_link')),
                           frozenset(('torso_link','right_shoulder_yaw_link'))}
        def moving(pair):return frozenset(pair) not in static_exceptions
        geometry=json.loads((ROOT/'models/collision_geometry.json').read_text())
        exclusions={frozenset(v['links']) for v in geometry['self_collision_exclusions']}
        arms={n for n in geometry['links'] if n.startswith(('left_','right_'))}
        upper=arms|{'torso_link','head_link','logo_link'}
        direct_pairs={(a,b) for a in upper for b in WORLD_BOXES}
        direct_pairs.update((a,b) for a in arms for b in COLUMN_LINKS if frozenset((a,b)) not in exclusions)
        direct_pairs.update((a,b) for a in arms if a.startswith('left_') for b in arms
                            if b.startswith('right_') and frozenset((a,b)) not in exclusions)
        def supplemental(pair):
            geoms=[]
            for name in pair:
                if name.endswith('_rh56h1_collision_link'):gs=sequence._clearance._hand_geoms(name)
                elif name in COLUMN_LINKS:gs=sequence._clearance._column_geoms(name)
                elif name in WORLD_BOXES:gs=sequence._clearance._world_geom(d,name,sequence.core.boxes)
                else:gs=sequence._clearance._structural_geoms(name)
                geoms.append(gs)
            values=[float(mujoco.mj_geomDistance(m,d,a,b,.5,np.zeros(6))) for a in geoms[0] for b in geoms[1]]
            if not values or not all(math.isfinite(x) for x in values):raise ValueError('Missing/non-finite CAD')
            return min(values)
        def inspect(q,segment,fraction,original_index,trajectory_index):
            nonlocal first_blocked
            for name,value in zip(names,q):d.qpos[adr[name]]=value
            assert abs(q[-1]-positions['Yaw_Joint'])<1e-10
            sequence.core._forward()
            assert all(d.qpos[adr[n]]==v for n,v in fixed.items()) and frozen==sequence.core.boxes
            raw=sequence._check_collisions()
            left_self=[v for v in raw['motion_self_collisions'] if moving(v['links'])]
            left_world=[v for v in raw['motion_world_collisions'] if v['link'] in upper]
            left_mesh=[v for v in raw['mesh_blocking_collisions'] if moving(v.get('links',[v.get('hand',''),v.get('obstacle','')]))]
            pairs=set(direct_pairs)
            pairs.update(tuple(v) for v in STRUCTURAL_SELF_PAIRS.values() if moving(v))
            pairs.update(tuple(v['links']) for v in raw['self_collisions'] if moving(v['links']))
            pairs.update((v['link'],v['obstacle']) for v in raw['world_collisions'] if v['link'] in upper)
            pairs.update(HAND_STRUCTURAL_SELF_PAIRS)
            evidence=[]
            for pair in sorted(pairs):
                item={'links':list(pair),'distance_m':None,'diagnostic_only':True,'changes_existing_policy':False}
                try:item['distance_m']=supplemental(pair)
                except Exception as exc:item['error']=type(exc).__name__+': '+str(exc)
                item['above_2mm']=item['distance_m'] is not None and item['distance_m']>.002
                evidence.append(item)
                key=tuple(pair);entry=aggregate.setdefault(key,{'links':list(pair),'minimum_distance_m':None,'at_sample':None,'unavailable_samples':0,'below_or_equal_2mm_samples':0,'checked_samples':0})
                entry['checked_samples']+=1
                if item['distance_m'] is None:entry['unavailable_samples']+=1
                else:
                    if entry['minimum_distance_m'] is None or item['distance_m']<entry['minimum_distance_m']:
                        entry['minimum_distance_m']=item['distance_m'];entry['at_sample']=len(rows)
                    if item['distance_m']<=.002:entry['below_or_equal_2mm_samples']+=1
            row=dict(sample=len(rows),trajectory_index=trajectory_index,segment=segment,fraction=fraction,original_index=original_index,
                existing_unmodified_proxy_policy_passed=not(left_self or left_world or left_mesh),
                full_preaction_cad_queries_above_2mm=all(v['above_2mm'] for v in evidence),
                retained_self=left_self,retained_world=left_world,mesh_blocking=left_mesh,
                cad=evidence,execution_allowed=False)
            if not row['full_preaction_cad_queries_above_2mm'] and first_blocked is None:first_blocked=copy.deepcopy(row)
            rows.append(row)
        max_step=0.
        original_points=0;previous_last=None
        for ti,traj in enumerate(trajectories):
            path=np.array([p['positions'] for p in traj['points']],dtype=float)
            assert path.shape[1]==9 and np.isfinite(path).all()
            if previous_last is not None:assert np.array_equal(previous_last,path[0])
            original_points+=len(path)
            inspect(path[0],0,0.,0,ti)
            for i in range(1,len(path)):
                parts=max(1,math.ceil(float(np.max(np.abs(path[i]-path[i-1])))/.02))
                max_step=max(max_step,float(np.max(np.abs(path[i]-path[i-1])))/parts)
                for k in range(1,parts+1):inspect(path[i-1]+(path[i]-path[i-1])*k/parts,i-1,k/parts,i if k==parts else None,ti)
                if i%75==0:print(json.dumps({'trajectory':ti,'points':i+1,'samples':len(rows),'elapsed_s':time.monotonic()-started}),flush=True)
            previous_last=path[-1].copy()
        static=[]
        for pair in [('torso_link','right_shoulder_roll_link'),('torso_link','right_shoulder_yaw_link')]:
            static.append(dict(links=list(pair),distance_m=supplemental(pair),classification='operator_confirmed_static_baseline',
                claims_2mm_clearance=False,scope='fixed measured right arm; does not apply to moving left pairs'))
        minimum=min((v for v in aggregate.values() if v['minimum_distance_m'] is not None),key=lambda v:v['minimum_distance_m'],default=None)
        report=dict(kind='saved_MoveIt_arm_plus_waist_full_preaction_CAD_diagnostic',complete=True,
            execution_allowed=False,hardware_access=False,commands_sent=0,geometry_or_exclusion_changes=False,
            input_snapshot=str(RUN/'preaction_review_input_snapshot.json'),input_trajectory_count=len(trajectories),input_original_points=original_points,
            input_alignment_points=len(saved['alignment']['joint_trajectory']['points']),checked_samples=len(rows),
            maximum_interpolation_step_rad=max_step,initial_all_self_exemption=False,frozen_joints=fixed,
            static_right_baseline=static,full_preaction_cad_queries_above_2mm=all(r['full_preaction_cad_queries_above_2mm'] for r in rows),
            existing_unmodified_proxy_policy_passed=all(r['existing_unmodified_proxy_policy_passed'] for r in rows),
            minimum_query=minimum,first_cad_failure=first_blocked,pair_summary=list(aggregate.values()),
            existing_proxy_policy_blocked_samples=sum(not r['existing_unmodified_proxy_policy_passed'] for r in rows),
            scene=frozen,elapsed_s=time.monotonic()-started,
            limitations=['This checks the saved actual MoveIt alignment plus taught path, not a new executable plan.',
                'CAD scope: registered structural pairs and observed non-excepted proxy pairs; all left/right arm and articulated hand CAD versus frozen world boxes and column; every left-right arm/hand cross pair; torso/head/logo versus world.',
                'Other body pairs retain original MoveIt checks; this is not an exhaustive all-triangle distance certificate.',
                'Supplemental CAD does not register new exemptions or change existing left proxy decisions.',
                'Table slabs are the saved MoveIt scene; user onsite path confirmation is separate from model findings.',
                'Discrete samples do not prove continuous-time clearance; hand pose and metric model remain unverified.',
                'Static right shoulder findings do not assert 2mm clearance or physical collision.',
                'Path timing, execution backend, fresh state, and operator stop are separate gates.'])
        report['scoped_departure_review']=scoped_departure_review(saved,trajectories,rows)
        audit.save(RUN/'preaction_review.json',report);audit.save(RUN/'preaction_review_samples.json',rows)
        print(json.dumps({k:report[k] for k in ('input_original_points','checked_samples','full_preaction_cad_queries_above_2mm','existing_unmodified_proxy_policy_passed','minimum_query','static_right_baseline','scoped_departure_review','elapsed_s')},ensure_ascii=False),flush=True)
    finally:sequence.close()

if __name__=='__main__':main()
