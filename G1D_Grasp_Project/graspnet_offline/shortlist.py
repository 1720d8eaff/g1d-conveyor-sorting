"""Offline repeated-sampling consensus and aperture screening, never robot targets."""
import argparse
import collections
import datetime as dt
import html
import itertools
import json
from pathlib import Path

import numpy as np

from .data import load_snapshot, sha256, validate_rows

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def policy(root=ROOT):
    cfg = read(root/'config/graspnet_rh56h1_screening.json')
    grasp = read(root/'config/cube_grasp.json')['grasp']
    if (cfg['schema'] != 'g1d_rh56h1_offline_screening_v1' or
            cfg['execution_allowed'] is not False or cfg['allow_parallel_jaw_flip'] is not False or
            cfg['require_all_repeats'] is not True or cfg['T_grasp_left_tcp'] is not None or
            cfg['tcp_mapping_status'] != 'unverified'):
        raise ValueError('unsupported screening policy; TCP mapping remains separate')
    for key in ('position_tolerance_m','rotation_tolerance_deg','width_tolerance_m','depth_tolerance_m'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError('invalid consensus threshold')
    if type(cfg['minimum_repeats']) is not int or cfg['minimum_repeats'] < 3:
        raise ValueError('at least three independent sampling seeds required')
    bounds = [grasp[k] for k in ('width_min_m','width_max_m','inherited_preopen_m','preopen_clearance_m')]
    if not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[2] <= bounds[1] or bounds[3] <= 0 or bounds[2]-bounds[3] < bounds[0]:
        raise ValueError('invalid inherited aperture limits')
    cfg['aperture'] = dict(min_m=bounds[0], max_m=bounds[1], preopen_m=bounds[2],
                           clearance_m=bounds[3], effective_max_m=min(bounds[1],bounds[2]-bounds[3]))
    return cfg


def row(candidate):
    r = np.asarray(candidate['rotation_matrix'],float)
    if r.shape != (3,3):
        raise ValueError('rotation must be 3x3')
    a = np.r_[candidate['model_score'],candidate['width_m'],candidate['height_m'],
              candidate['depth_m'],r.ravel(),candidate['position_m'],-1]
    return validate_rows(a[None])[0]


def accepted(bundle, seed, cfg):
    if (bundle.get('schema') != 'g1d_offline_parallel_jaw_candidates_v1' or
            bundle.get('frame_id') != 'color_optical_frame' or bundle.get('units') != 'metres' or
            bundle.get('execution_allowed') is not False or bundle.get('rh56h1_adapted') is not False or
            bundle.get('rotation_convention') != 'columns are gripper axes in camera frame' or
            bundle.get('gripper_axes') != '+x approach, y closing, z finger height' or
            bundle.get('position_semantics') != 'GraspNet gripper origin; not RH56H1 TCP or object centre'):
        raise ValueError('incompatible candidate contract')
    kept, reasons, seen = [], collections.Counter(), set()
    for candidate in bundle['candidates']:
        cid = candidate['candidate_id']
        if type(cid) is not int or cid in seen or candidate.get('source') != 'graspnet':
            raise ValueError('duplicate/invalid candidate identity or source')
        seen.add(cid)
        a = row(candidate)
        checks = candidate.get('checks',{})
        if not (checks.get('offline_usable') is True and checks.get('target_associated') is True and
                checks.get('observed_cloud_collision') is False and checks.get('empty_closing_volume') is False):
            reasons['failed_original_offline_checks'] += 1
            continue
        width = candidate['width_m']
        if not cfg['aperture']['min_m'] <= width <= cfg['aperture']['max_m']:
            reasons['outside_inherited_width_range'] += 1
        elif width > cfg['aperture']['effective_max_m']:
            reasons['insufficient_fixed_preopen_clearance'] += 1
        else:
            kept.append(dict(seed=seed, candidate_id=cid, row=a, candidate=candidate))
    return kept, dict(reasons)


def distances(a, b):
    # Full directed SO(3), deliberately no jaw-flip symmetry: RH56H1 has a thumb.
    angle = np.arccos(np.clip((np.trace(a[4:13].reshape(3,3).T @ b[4:13].reshape(3,3))-1)/2,-1,1))
    return np.array([np.linalg.norm(a[13:16]-b[13:16]),np.degrees(angle),abs(a[1]-b[1]),abs(a[3]-b[3])])


def consensus(by_seed, cfg):
    seeds = sorted(by_seed)
    if len(seeds) < cfg['minimum_repeats']:
        raise ValueError('insufficient independent sampling seeds')
    limits = np.array([cfg[k] for k in ('position_tolerance_m','rotation_tolerance_deg','width_tolerance_m','depth_tolerance_m')])
    groups = []
    # One candidate per seed; require all pairwise distances within tolerance.
    # Anchor enumeration plus deterministic greedy matching is conservative, not an exhaustive clique search.
    for anchor_seed in seeds:
        for anchor in by_seed[anchor_seed]:
            members = [anchor]
            for seed in seeds:
                if seed == anchor_seed:
                    continue
                options = []
                for c in by_seed[seed]:
                    ds = [distances(c['row'],m['row'])/limits for m in members]
                    if all(np.all(d <= 1+1e-7) for d in ds):
                        options.append((max(float(d.max()) for d in ds),-c['row'][0],c['candidate_id'],c))
                if not options:
                    break
                members.append(min(options,key=lambda v:v[:3])[-1])
            if len(members) != len(seeds):
                continue
            pairs = [distances(a['row'],b['row']) for a,b in itertools.combinations(members,2)]
            spread = np.max(pairs,axis=0)
            representative = min(members,key=lambda a:(sum(np.linalg.norm(distances(a['row'],b['row'])/limits)
                for b in members),-a['row'][0],a['seed'],a['candidate_id']))
            groups.append(dict(members=members, representative=representative, spread=spread,
                               minimum_score=min(m['row'][0] for m in members)))
    groups.sort(key=lambda g:(-g['minimum_score'],float(np.max(g['spread']/limits)),
        g['representative']['seed'],g['representative']['candidate_id']))
    chosen, used = [], set()
    for g in groups:
        ids = {(m['seed'],m['candidate_id']) for m in g['members']}
        if ids & used:
            continue
        if any(np.all(distances(g['representative']['row'],h['representative']['row']) <= limits)
               for h in chosen):
            continue
        used |= ids
        chosen.append(g)
    return chosen


BLOCKERS = ['measured GraspNet-origin to left_grasp_tcp mapping',
            'verified camera-to-torso calibration',
            'RH56H1 full hand collision geometry and thumb orientation',
            'left-arm IK, joint limits, full approach/lift path collision checks',
            'fresh multi-frame observation and execution-time scene recheck',
            'RViz review, explicit ARM and separate execution confirmation']


def process_case(case, output, cfg):
    if not case.get('repeats'):
        return dict(snapshot=case['snapshot'],status='input_rejected',reason=case.get('error','no inference'),
                    groups=[],repeats=[])
    by_seed, stats, hashes = {}, [], {}
    for repeat in case['repeats']:
        seed = repeat['seed']
        if type(seed) is not int or seed < 0 or seed in by_seed:
            raise ValueError('duplicate/invalid sampling seed')
        p = Path(case['output'])/f'candidates_seed{seed}.json'
        hashes[str(p)] = sha256(p)
        by_seed[seed], reasons = accepted(read(p),seed,cfg)
        stats.append(dict(seed=seed, aperture_pass=len(by_seed[seed]), rejected=reasons))
    groups = consensus(by_seed,cfg)
    payload = []
    for i,g in enumerate(groups):
        rep=g['representative']
        payload.append(dict(rank=i+1,representative=rep['candidate'],
            representative_seed=rep['seed'],members=[dict(seed=m['seed'],candidate_id=m['candidate_id']) for m in g['members']],
            support_count=len(g['members']),minimum_model_score=float(g['minimum_score']),
            pairwise_spread=dict(zip(['position_m','rotation_deg','width_m','depth_m'],g['spread'].tolist())),
            left_grasp_tcp_pose=None,hand_commands=None,rh56h1_adapted=False,execution_allowed=False))
    result = dict(snapshot=case['snapshot'],status='screened_candidates_found' if groups else 'no_consensus',
        groups=payload,repeats=stats,candidate_sha256=hashes,
        original_top_position_sampling_spread_m=case.get('top_position_sampling_spread_m'))
    data=load_snapshot(case['snapshot'])
    if data['hashes'] != case['input_sha256']:
        raise ValueError('snapshot changed since inference')
    from .evaluate import visualize
    rows=np.array([g['representative']['row'] for g in groups]).reshape(-1,17)
    visualize(output,data,rows,dict(offline_usable=np.ones(len(rows),bool)),
              label='APERTURE/REPEAT SCREEN; NOT RH56H1 TCP')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    cfg=policy()
    out=args.output or ROOT/'runs'/('graspnet-shortlist-'+dt.datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema='g1d_rh56h1_offline_shortlist_v1',execution_allowed=False,rh56h1_adapted=False,
        policy=cfg,policy_sha256=sha256(ROOT/'config/graspnet_rh56h1_screening.json'),
        cube_settings_sha256=sha256(ROOT/'config/cube_grasp.json'),
        algorithm_sha256=sha256(Path(__file__)),blocking_for_robot=BLOCKERS,
        evidence='Repeated random samples of the SAME RGB-D image; not temporal tracking.',
        aperture_semantics='Predicted parallel-jaw opening is only screened against inherited aperture; not measured object width or a hand command.',
        ranking='All seeds required; complete-link tolerances; rank by worst member score then spread; representative is an original collision-checked candidate.',
        limitations=['Greedy matching may miss valid groups.', 'Aperture alone does not validate thumb contacts or hand clearance.',
                     'No 180-degree jaw symmetry, no rotation/position averaging, no legacy centimetre offsets.'],
        source_reports=[],cases=[])
    for path in args.report:
        source=read(path)
        if source.get('schema') != 'g1d_graspnet_offline_report_v1' or source.get('execution_allowed') is not False or not source.get('checkpoint') or source.get('status') not in ('completed','completed_with_failures'):
            raise ValueError('expected completed pretrained offline report')
        report['source_reports'].append(dict(path=str(path.resolve()),sha256=sha256(path),checkpoint=source['checkpoint']))
        for case in source['cases']:
            folder=out/f'{len(report["cases"]):02d}_{Path(case["snapshot"]).name}'
            folder.mkdir()
            try:
                result=process_case(case,folder,cfg)
            except Exception as exc:
                result=dict(snapshot=case['snapshot'],status='failed',reason=f'{type(exc).__name__}: {exc}',groups=[],repeats=[])
            result['output']=str(folder)
            save(folder/'shortlist.json',result)
            report['cases'].append(result)
            print(json.dumps(dict(snapshot=Path(case['snapshot']).name,status=result['status'],groups=len(result['groups'])),ensure_ascii=False),flush=True)
    save(out/'report.json',report)
    body=['<h1>RH56H1 离线候选预筛选</h1><p>仅检查张开范围与同一快照的采样重复性。未生成 TCP 目标或手指命令。</p>',
          '<p>保留原有 25–78 mm 范围、70 mm 预张开与 4 mm 余量：本轮预测开口上限 66 mm。阈值尚未经真机验收。</p>',
          '<p>三次采样都必须出现相近候选；位置≤10 mm、完整姿态≤20°、宽度与插入深度差≤10 mm。左手不采用平行夹爪翻转对称。</p>',
          '<p>这些是固定输入的重复性阈值，不是机器人的执行误差容限。代表姿态保留原始碰撞检查过的预测，不作平均。</p>',
          '<p><a href="report.json">完整数据与来源哈希</a></p>']
    for c in report['cases']:
        name=Path(c['output']).name
        body.append(f'<h2>{html.escape(Path(c["snapshot"]).name)}</h2><p>{html.escape(c["status"])}；一致候选组：{len(c["groups"])}</p>')
        if c['repeats']:
            body.append('<p>各次张开范围通过数：'+str([r['aperture_pass'] for r in c['repeats']])+'</p>')
            body.append('<p>超出 25–78 mm：'+str([r['rejected'].get('outside_inherited_width_range',0) for r in c['repeats']])+ 
                        '；70 mm 预张开余量不足：'+str([r['rejected'].get('insufficient_fixed_preopen_clearance',0) for r in c['repeats']])+'</p>')
        if 'reason' in c: body.append('<p>'+html.escape(c['reason'])+'</p>')
        if (Path(c['output'])/'overlay.png').exists():
            body.append(f'<a href="{name}/candidates.html">查看 3D</a><br><img src="{name}/overlay.png" width="640">')
        if c['groups']:
            g=c['groups'][0]
            body.append(f'<p>首选组：开口 {g["representative"]["width_m"]*1000:.1f} mm；组内最大位置差 '
                        f'{g["pairwise_spread"]["position_m"]*1000:.1f} mm，姿态差 {g["pairwise_spread"]["rotation_deg"]:.1f}°。</p>')
    body.append('<h2>尚待完成</h2><p>实测 TCP 映射、相机标定确认、手部碰撞模型、左臂可达性及完整路径、多帧与执行前复核；保持人工审核、显式 ARM 和单独执行确认。</p>')
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>RH56H1 离线筛选</title><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;line-height:1.7;background:#f6f8fb;color:#263448}img{max-width:100%}</style>'+''.join(body))
    print('REPORT='+str(out/'report.html'),flush=True)
    return int(any(c['status']=='failed' for c in report['cases']))
