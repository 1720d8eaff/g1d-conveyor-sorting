"""Re-estimate observed grasp envelope; no TCP targets, ROS, or hand commands."""
import argparse
import collections
import datetime as dt
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from .data import export_candidates, load_snapshot, sha256, validate_rows
from .shortlist import ROOT, BLOCKERS, read, save, row, policy, consensus


def refit_policy():
    cfg = read(ROOT/'config/graspnet_geometry_refit.json')
    if cfg.get('schema') != 'g1d_graspnet_geometry_refit_policy_v1' or cfg.get('execution_allowed') is not False:
        raise ValueError('unsupported refit policy')
    for key in ('per_side_clearance_m','max_lateral_shift_m','contact_band_m','sweep_width_step_m'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError('invalid refit threshold')
    for key in ('minimum_slab_points','minimum_boundary_points_per_side'):
        if type(cfg[key]) is not int or cfg[key] < 3:
            raise ValueError('invalid point support threshold')
    return cfg


def refit_envelope(original, target, cfg, aperture):
    """Keep orientation/x/z; bracket ALL observed target y, including outliers.

    The two boundary strips are observed support, not verified antipodal contacts.
    A partial visible target can underestimate the real width; never motion ready.
    """
    original = validate_rows(np.asarray(original)[None])[0]
    target = np.asarray(target,float)
    if target.ndim != 2 or target.shape[1] != 3 or not np.isfinite(target).all():
        raise ValueError('invalid target points')
    if len(target) < cfg['minimum_slab_points']:
        raise ValueError('insufficient_target_points')
    rotation = original[4:13].reshape(3,3)
    local = (target-original[13:16]) @ rotation
    # Do not take quantiles or a thin slice to hide a wide object.
    lo,hi = float(local[:,1].min()),float(local[:,1].max())
    shift = (lo+hi)/2
    width = hi-lo+2*cfg['per_side_clearance_m']
    if abs(shift) > cfg['max_lateral_shift_m']:
        raise ValueError('lateral_shift_too_large')
    if width < aperture['min_m'] or width > aperture['effective_max_m']:
        raise ValueError('observed_envelope_outside_aperture')
    slab = ((local[:,0] > original[3]-.06) & (local[:,0] < original[3]) &
            (np.abs(local[:,2]) < original[2]/2))
    if slab.sum() < cfg['minimum_slab_points']:
        raise ValueError('insufficient_finger_slab_points')
    bands = [slab & (local[:,1] <= lo+cfg['contact_band_m']),
             slab & (local[:,1] >= hi-cfg['contact_band_m'])]
    counts = [int(b.sum()) for b in bands]
    if min(counts) < cfg['minimum_boundary_points_per_side']:
        raise ValueError('missing_two_boundary_supports')
    updated = original.copy()
    updated[1] = width
    updated[13:16] += rotation[:,1]*shift
    # Dimensionless deterministic ranking heuristic, explicitly not a model score.
    updated[0] = min(1.,min(counts)/(3*cfg['minimum_boundary_points_per_side'])) / (1+abs(shift)/cfg['max_lateral_shift_m'])
    evidence = dict(original_width_m=float(original[1]),observed_projected_span_m=hi-lo,
        proposed_width_m=width,lateral_shift_m=shift,slab_points=int(slab.sum()),
        boundary_point_counts=counts,
        observed_boundary_centres_camera_m=[np.median(target[b],axis=0).tolist() for b in bands],
        contact_semantics='medians of observed boundary strips; not physical contact points',
        opposing_normals_verified=False,hidden_geometry_verified=False,
        geometry_heuristic=float(updated[0]),original_model_score=float(original[0]))
    return validate_rows(updated[None])[0], evidence


def recheck(rows, points, target, aperture, cfg):
    """Check refit, 70 mm preopen and <=2 mm width steps; no force closure claim."""
    from .evaluate import check_candidates
    rows=validate_rows(rows)
    endpoint=check_candidates(rows,points,target)
    sweep_rows, owner = [], []
    for i,r in enumerate(rows):
        n=max(1,int(np.ceil((aperture['preopen_m']-r[1])/cfg['sweep_width_step_m'])))
        for width in np.linspace(r[1],aperture['preopen_m'],n+1):
            s=r.copy();s[1]=width
            sweep_rows.append(s);owner.append(i)
    safe=np.ones(len(rows),bool)
    if sweep_rows:
        sweep=check_candidates(np.asarray(sweep_rows),points,target)
        for i,collision in zip(owner,sweep['observed_cloud_collision']):
            if collision:safe[i]=False
    endpoint['sampled_opening_sweep_clear']=safe
    endpoint['offline_usable'] &= safe
    return endpoint


def export_refits(rows, checks, evidence, ids):
    result=export_candidates(rows,'graspnet_observed_envelope_refit',checks)
    result['schema']='g1d_offline_refit_candidates_v1'
    result['ranking_semantics']='boundary-support/shift heuristic; original network score is provenance only'
    for i,c in enumerate(result['candidates']):
        c.update(original_candidate_id=ids[i],refit=evidence[i],
                 geometry_heuristic=evidence[i]['geometry_heuristic'],
                 left_grasp_tcp_pose=None,hand_commands=None,execution_allowed=False,rh56h1_adapted=False)
    return result


def process_case(case, out, screening, cfg):
    result=dict(snapshot=case['snapshot'],repeats=[],groups=[])
    if not case.get('repeats'):
        return dict(result,status='input_rejected',reason=case.get('error','no inference'))
    data=load_snapshot(case['snapshot'])
    if data['hashes'] != case['input_sha256']:
        raise ValueError('snapshot changed since original inference')
    mask_path=Path(case['output'])/'target_mask.png'
    mask=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != data['xyz'].shape[:2] or not set(np.unique(mask)).issubset({0,255}):
        raise ValueError('missing/invalid original target mask')
    target=data['xyz'][mask>0]
    if not len(target) or np.any((target[:,2]<.2)|(target[:,2]>1.2)):
        raise ValueError('invalid depth inside target mask')
    result['target_mask_sha256']=sha256(mask_path)
    result['candidate_sha256']={}
    by_seed={}
    all_accepted=[]
    for repeat in case['repeats']:
        seed=repeat['seed']
        if type(seed) is not int or seed<0 or seed in by_seed:
            raise ValueError('duplicate/invalid seed')
        file=Path(case['output'])/f'candidates_seed{seed}.json'
        source=read(file)
        # Reuse the original contract validation; screening here is reapplied AFTER refitting.
        from .shortlist import accepted
        accepted(source,seed,screening)
        result['candidate_sha256'][str(file)]=sha256(file)
        counts=collections.Counter()
        rows=[];evidence=[];ids=[]
        for c in source['candidates']:
            checks=c['checks']
            if not (checks.get('offline_usable') is True and checks.get('target_associated') is True and
                    checks.get('observed_cloud_collision') is False and checks.get('empty_closing_volume') is False):
                counts['original_offline_rejected']+=1
                continue
            counts['original_usable']+=1
            try:
                updated,details=refit_envelope(row(c),target,cfg,screening['aperture'])
            except ValueError as exc:
                counts[str(exc)]+=1
                continue
            rows.append(updated);evidence.append(details);ids.append(c['candidate_id'])
        array=np.asarray(rows).reshape(-1,17)
        checked=recheck(array,data['points'],target,screening['aperture'],cfg)
        output=export_refits(array,checked,evidence,ids)
        save(out/f'refit_seed{seed}.json',output)
        counts['refitted']=len(array)
        for key in ('observed_cloud_collision','empty_closing_volume'):
            counts[key]=int(checked[key].sum())
        counts['target_association_failed']=int((~checked['target_associated']).sum())
        counts['sampled_sweep_blocked']=int((~checked['sampled_opening_sweep_clear']).sum())
        counts['usable']=int(checked['offline_usable'].sum())
        by_seed[seed]=[dict(seed=seed,candidate_id=c['candidate_id'],row=array[i],candidate=c)
                      for i,c in enumerate(output['candidates']) if checked['offline_usable'][i]]
        all_accepted.extend(by_seed[seed])
        result['repeats'].append(dict(seed=seed,counts=dict(counts)))
    groups=consensus(by_seed,screening)
    for g in groups:
        result['groups'].append(dict(representative=g['representative']['candidate'],
            representative_seed=g['representative']['seed'],minimum_geometry_heuristic=float(g['minimum_score']),
            members=[dict(seed=m['seed'],candidate_id=m['candidate_id'],original_candidate_id=m['candidate']['original_candidate_id']) for m in g['members']],
            pairwise_spread=dict(zip(['position_m','rotation_deg','width_m','depth_m'],g['spread'].tolist()))))
    result['status']='refit_consensus_found' if groups else 'no_refit_consensus'
    from .evaluate import visualize
    shown=[g['representative'] for g in groups]
    rows=np.asarray([s['row'] for s in shown]).reshape(-1,17)
    visualize(out,data,rows,dict(offline_usable=np.ones(len(rows),bool)),mask>0,
              label='REFIT CONSENSUS; NOT TCP',score_label='geometry heuristic')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--report',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    from tools.graspnet_environment_manifest import fingerprint
    environment=read(args.runtime/'environment.lock.json')
    for name,expected in environment['sources'].items():
        if fingerprint(args.runtime/name) != expected['tracked_files_sha256']:
            raise ValueError('upstream source changed since build')
    sys.path.insert(0,str(args.runtime/'graspnet-baseline/utils'))
    screening,cfg=policy(),refit_policy()
    out=args.output or ROOT/'runs'/('graspnet-refit-'+dt.datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema='g1d_graspnet_refit_report_v1',execution_allowed=False,rh56h1_adapted=False,
        policy=cfg,screening_policy=screening,blocking_for_robot=BLOCKERS,source_reports=[],cases=[],
        fingerprints={str(p):sha256(p) for p in [Path(__file__),ROOT/'graspnet_offline/evaluate.py',ROOT/'graspnet_offline/shortlist.py',
            ROOT/'config/graspnet_geometry_refit.json',ROOT/'config/graspnet_rh56h1_screening.json',ROOT/'config/cube_grasp.json']},
        environment_lock=environment,limitations=[
            'Visible target envelope can underestimate hidden geometry, including unsegmented marker surfaces.',
            'Boundary strips are not verified opposed contact normals or force closure.',
            'Full observed point cloud collision uses parallel-jaw proxy, 5 mm voxel and 0.01 threshold.',
            'Width sweep sampled at <=2 mm; no continuous motion or full hand clearance guarantee.',
            'Consensus is repeated sampling of identical snapshots, not temporal stability.',
            'Original model score applies only to original geometry; refit ranks by geometric heuristic.'])
    for file in args.report:
        source=read(file)
        if source.get('schema')!='g1d_graspnet_offline_report_v1' or source.get('execution_allowed') is not False or not source.get('checkpoint') or source.get('status') not in ('completed','completed_with_failures'):
            raise ValueError('expected completed pretrained inference report')
        report['source_reports'].append(dict(path=str(file.resolve()),sha256=sha256(file),checkpoint=source['checkpoint']))
        for case in source['cases']:
            folder=out/f'{len(report["cases"]):02d}_{Path(case["snapshot"]).name}'
            folder.mkdir()
            try:result=process_case(case,folder,screening,cfg)
            except Exception as exc:
                result=dict(snapshot=case['snapshot'],status='failed',reason=f'{type(exc).__name__}: {exc}',groups=[],repeats=[])
            result['output']=str(folder)
            save(folder/'result.json',result);report['cases'].append(result)
            save(out/'report.json',report)
            print(json.dumps(dict(snapshot=Path(case['snapshot']).name,status=result['status'],groups=len(result['groups']),
                                  usable=[r['counts']['usable'] for r in result['repeats']]),ensure_ascii=False),flush=True)
    body=['<h1>目标点云夹持几何重估</h1><p>开口与横向中心重估；保留接近方向。修改后重新检查整帧观测点云碰撞、目标关联、空抓以及 70 mm 预张开至候选开口的采样状态。</p>',
          '<p>仅离线平行夹爪假设。无左手 TCP 或手指命令；原网络评分不用于修改后的候选排名。</p><p><a href="report.json">完整数据与来源</a></p>']
    for c in report['cases']:
        name=Path(c['output']).name
        body.append(f'<h2>{html.escape(Path(c["snapshot"]).name)}</h2><p>{html.escape(c["status"])}；三次一致组数：{len(c["groups"])}</p>')
        for r in c['repeats']:body.append('<p>seed '+str(r['seed'])+': '+html.escape(json.dumps(r['counts'],ensure_ascii=False))+'</p>')
        if 'reason' in c:body.append('<p>'+html.escape(c['reason'])+'</p>')
        if (Path(c['output'])/'overlay.png').exists():body.append(f'<a href="{name}/candidates.html">交互 3D</a><br><img width="640" src="{name}/overlay.png">')
    body.append('<h2>证据范围</h2><ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in report['limitations'])+'</ul>')
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>离线夹持几何重估</title><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;background:#f6f8fb;color:#263448;line-height:1.6}img{max-width:100%}</style>'+''.join(body))
    print('REPORT='+str(out/'report.html'),flush=True)
    return int(any(c['status']=='failed' for c in report['cases']))
