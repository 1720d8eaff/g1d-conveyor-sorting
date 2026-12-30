#!/usr/bin/env python3
"""Compare predecessor ROI input with scene context using saved RGB-D only."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspnet_offline.data import load_snapshot, validate_rows
from tools.replay_anygrasp_snapshot import build_request, validate_response


def comparison_inputs(data, bbox, max_context_points=12000):
    """Preserve exact legacy target points; sample only non-target context."""
    if type(max_context_points) is not int or max_context_points < 1:
        raise ValueError('max_context_points must be a positive integer')
    target, target_colors = build_request(data, bbox)
    xyz = np.ascontiguousarray(data['xyz'][::2, ::2], dtype=np.float32)
    valid = np.isfinite(xyz).all(axis=2) & (xyz[...,2] > .2) & (xyz[...,2] < 1.2)
    points = np.ascontiguousarray(xyz[valid])
    colors = data['bgr'][::2,::2][valid,::-1].astype(np.float32)/255.
    # Exact row identity, so context cannot duplicate a selected target point.
    selected = np.isin(points.view('V12').ravel(), target.view('V12').ravel())
    context, context_colors = points[~selected], colors[~selected]
    if len(context) > max_context_points:
        index = np.linspace(0, len(context)-1, max_context_points, dtype=int)
        context, context_colors = context[index], context_colors[index]
    return (np.ascontiguousarray(np.concatenate((target, context))),
            np.ascontiguousarray(np.concatenate((target_colors, context_colors))),
            np.r_[np.ones(len(target), dtype=bool), np.zeros(len(context), dtype=bool)])


def select_initial(rows, torso_camera_rotation):
    """Original top-30 tilt/score policy with no previous tracking state."""
    stats = {'tilt_eligible_top30': 0, 'selection_policy': 'legacy_initial_no_tracking_history'}
    if len(rows) == 0:
        return None, stats
    approach = rows[:,4:13].reshape(-1,3,3)[:,:,0] @ np.asarray(torso_camera_rotation).T
    approach /= np.linalg.norm(approach, axis=1)[:,None]
    tilts = np.degrees(np.arccos(np.clip(-approach[:,2], -1, 1)))
    choices = np.flatnonzero((tilts[:30] >= 20) & (tilts[:30] <= 55))
    stats['tilt_eligible_top30'] = len(choices)
    if not len(choices):
        return None, stats
    quality = 2*rows[choices,0] + 1.15*np.exp(-.5*((tilts[choices]-35)/10)**2)
    index = int(choices[np.argmax(quality)])
    stats.update(selected_index=index, selected_score=float(rows[index,0]),
                 selected_tilt_deg=float(tilts[index]), selected_width_m=float(rows[index,1]))
    return index, stats


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True, help='JSON cases with id, snapshot, bbox, roi_source')
    p.add_argument('--output', type=Path, required=True, help='new output directory')
    p.add_argument('--context-points', type=int, default=12000)
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--collision-utils', type=Path,
                   default=Path.home()/'.local/share/g1d-graspnet/graspnet-baseline/utils')
    args = p.parse_args(argv)
    if args.context_points < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error('positive context-points and distinct seeds required')
    cases = json.loads(args.manifest.read_text())['cases']
    if (not cases or any(not re.fullmatch(r'[a-zA-Z0-9_-]+', x['id']) for x in cases)
            or len({x['id'] for x in cases}) != len(cases)):
        p.error('manifest requires distinct safe case ids')
    # Resolve against the invoking directory before SDK license lookup changes cwd.
    cases = [dict(case, snapshot=str(Path(case['snapshot']).expanduser().resolve())) for case in cases]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output/'manifest.json', {'cases':cases})
    import torch
    from tools.anygrasp_runtime import load_paths
    paths = load_paths()
    sys.path.insert(0, str(paths['anygrasp_sdk_root']))
    sys.path.insert(0, str(args.collision_utils.resolve()))
    os.chdir(paths['anygrasp_sdk_root'])
    from gsnet import create_detector
    from graspnet_offline.evaluate import check_candidates
    detector = create_detector(argparse.Namespace(checkpoint_path=str(paths['anygrasp_checkpoint']),
                                                max_gripper_width=.1, gripper_height=.03))
    if detector is None:
        raise RuntimeError('licensed detector initialization failed')
    rotation = np.asarray(json.loads((ROOT/'config/cube_grasp.json').read_text())['T_torso_color_optical'])[:3,:3]
    summary = {'schema':'anygrasp_offline_comparison_v1', 'execution_allowed':False,
               'physical_grasp_verified':False, 'camera_to_torso_status':'inherited_unverified',
               'model_checkpoint':str(paths['anygrasp_checkpoint']), 'max_context_points':args.context_points,
               'seeds':args.seeds, 'records':[],
               'limitations':['Same-frame seeds measure sampling variation, not live temporal tracking.',
                              'Full observed-cloud collision audit is a parallel-jaw proxy, not RH56H1 validation.',
                              'Context is sampled for GPU memory; unobserved geometry remains unknown.',
                              'Target association uses the original cropped ROI, not object segmentation ground truth.',
                              'Original live service input and selection policy are unchanged.']}
    for case in cases:
        data = load_snapshot(case['snapshot'], verify_artifacts=False)
        target, target_colors = build_request(data, case['bbox'])
        context, context_colors, region = comparison_inputs(data, case['bbox'], args.context_points)
        for mode, points, colors, mask in [
            ('legacy_roi',target,target_colors,np.ones(len(target),bool)),
            ('scene_context',context,context_colors,region),
        ]:
            for seed in args.seeds:
                dest = output/case['id']/f'{mode}-seed{seed}'
                dest.mkdir(parents=True)
                np.savez_compressed(dest/'request.npz', points=points, colors=colors, region=mask)
                report = dict(mode='offline_sdk_comparison', case_id=case['id'], input_mode=mode,
                              snapshot=str(Path(case['snapshot']).resolve()), bbox=case['bbox'],
                              roi_source=case['roi_source'], seed=seed, point_count=len(points),
                              region_points=int(mask.sum()), frame='color_optical_frame', units='metres',
                              execution_allowed=False, service_response_received=False,
                              model_inference_verified=False, response_validated=False, grasp_returned=False,
                              response={'success':False, 'msg':'No suitable slanted grasp'})
                try:
                    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    torch.cuda.reset_peak_memory_stats()
                    started = time.monotonic()
                    grasps = detector.get_grasp(points, {'region_steering':mask,
                        'dense_grasp':False, 'collision_detection':True})
                    torch.cuda.synchronize()
                    report.update(model_inference_verified=True, inference_sec=time.monotonic()-started,
                                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                                  sdk_count=0 if grasps is None else len(grasps))
                    rows = (np.empty((0,17)) if grasps is None or not len(grasps)
                            else grasps.nms().sort_by_score().grasp_group_array)
                    rows = validate_rows(rows)
                    np.save(dest/'candidates.npy', rows)
                    report.update(nms_count=len(rows), model_top1_score=float(rows[0,0]) if len(rows) else None)
                    index, stats = select_initial(rows, rotation)
                    report.update(stats)
                    checks = (check_candidates(rows, data['points'], target) if len(rows) else
                              {k:np.empty(0,bool) for k in ('target_associated','observed_cloud_collision',
                                                          'empty_closing_volume','offline_usable')})
                    save(dest/'candidate_checks.json', {k:v.tolist() for k,v in checks.items()})
                    report['full_observed_cloud_audit_counts'] = {k:int(v.sum()) for k,v in checks.items()}
                    if index is not None:
                        row = rows[index]; pose = np.eye(4)
                        pose[:3,:3] = row[4:13].reshape(3,3); pose[:3,3] = row[13:16]
                        report.update(grasp_returned=True, selected_observed_cloud_checks={k:bool(v[index]) for k,v in checks.items()},
                                      response={'success':True,'score':float(row[0]),'pose':pose.tolist(),
                                                'tilt_deg':stats['selected_tilt_deg'],'tracked':False,
                                                'width_m':float(row[1]),'depth_m':float(row[3])})
                    validate_response(report['response'])
                    report['response_validated'] = True
                except Exception as exc:
                    report['error'] = f'{type(exc).__name__}: {exc}'
                finally:
                    save(dest/'report.json', report)
                    summary['records'].append(dict(report, report_path=str(dest/'report.json')))
                    save(output/'summary.json', summary)
                    print(json.dumps({k:report.get(k) for k in ('case_id','input_mode','seed','point_count',
                          'model_top1_score','selected_score','full_observed_cloud_audit_counts','error')}), flush=True)
                    gc.collect(); torch.cuda.empty_cache()
    return 1 if any('error' in r for r in summary['records']) else 0


if __name__ == '__main__':
    raise SystemExit(main())
