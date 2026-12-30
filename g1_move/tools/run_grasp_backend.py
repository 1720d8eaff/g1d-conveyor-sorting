#!/usr/bin/env python3
"""File-only GraspNet/GraspGenX worker. No camera, ROS, DDS, SSH or motor calls.

Run using the selected model's own interpreter; the g1_move environment does
not import model dependencies. Poses are returned in each model's native grasp
frame. In particular, no RH56H1 TCP transform is inferred here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def input_metadata(data):
    if 'metadata' not in data:
        return {}
    info = json.loads(str(data['metadata'].item()))
    if not isinstance(info, dict):
        raise ValueError('input metadata must be an object')
    if info.get('frame', 'color_optical_frame') != 'color_optical_frame':
        raise ValueError('input frame must be color_optical_frame')
    if info.get('units', 'metres') != 'metres':
        raise ValueError('input units must be metres')
    # Re-encoding rejects NaN/Infinity even inside unused provenance fields.
    json.dumps(info, allow_nan=False)
    return info


def validate_output_paths(source, output, config):
    source, output, config = (Path(p).resolve() for p in (source, output, config))
    if output.suffix.lower() != '.json':
        raise ValueError('output must be a JSON file')
    protected = {source, config}
    if any(path in protected for path in (output, output.with_suffix('.raw.npz'),
                                          output.with_suffix(output.suffix + '.tmp'))):
        raise ValueError('output paths would overwrite input or runtime configuration')


def load_input(path):
    with np.load(path, allow_pickle=False) as data:
        if 'points' not in data or 'colors' not in data:
            raise ValueError('NPZ requires points and colors')
        input_metadata(data)
        points = np.asarray(data['points'], dtype=np.float32)
        colors = np.asarray(data['colors'], dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100:
        raise ValueError('points must be N x 3 with at least 100 points')
    if colors.shape != points.shape:
        raise ValueError('colors must match points N x 3')
    if not np.isfinite(points).all() or not np.isfinite(colors).all():
        raise ValueError('points and colors must be finite')
    if np.any(colors < 0) or np.any(colors > 1):
        raise ValueError('colors must be in [0, 1]')
    return points, colors


def validate_poses(poses):
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError('poses must be finite N x 4 x 4 matrices')
    if not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-5):
        raise ValueError('poses have invalid homogeneous rows')
    rot = poses[:, :3, :3]
    if (not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=2e-3)
            or not np.allclose(np.linalg.det(rot), 1, atol=2e-3)):
        raise ValueError('poses have invalid rotation matrices')
    return poses


def serialize_graspnet(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 17 or not np.isfinite(rows).all():
        raise ValueError('GraspNet rows must be finite N x 17')
    if np.any(rows[:, 1:4] <= 0) or np.any(rows[:, 1] > .1001):
        raise ValueError('invalid GraspNet dimensions')
    poses = np.repeat(np.eye(4)[None], len(rows), axis=0)
    poses[:, :3, :3] = rows[:, 4:13].reshape(-1, 3, 3)
    poses[:, :3, 3] = rows[:, 13:16]
    validate_poses(poses)
    return [dict(id=i, score=float(row[0]), T_camera_grasp=pose.tolist(),
                 width_m=float(row[1]), depth_m=float(row[3]))
            for i, (row, pose) in enumerate(zip(rows, poses))]


def serialize_graspgenx(poses, scores):
    poses = validate_poses(poses)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(poses),) or not np.isfinite(scores).all():
        raise ValueError('scores must be finite and match poses')
    return [dict(id=i, score=float(score), T_camera_grasp=pose.tolist(),
                 width_m=None, depth_m=None)
            for i, (pose, score) in enumerate(zip(poses, scores))]


def convention_for_backend(backend):
    if backend not in {'graspnet', 'graspgenx'}:
        raise ValueError('unknown backend')
    return dict(approach_axis='+X' if backend == 'graspnet' else '+Z',
                closing_axis='+Y' if backend == 'graspnet' else '+X',
                position_semantics='native model grasp origin, not RH56H1 TCP')


def _runtime_path(cfg, key, *, directory=False):
    path = Path(cfg[key]).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f'{key}: {path}')
    return path


def _cuda(seed):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('offline inference requires a CUDA GPU')
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch


def _metrics(torch, start, load_done, inference_done):
    return dict(timing=dict(model_load_s=load_done-start,
                            inference_s=inference_done-load_done,
                            total_s=inference_done-start),
                resources=dict(gpu=torch.cuda.get_device_name(0),
                               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20),
                versions=dict(python=sys.version.split()[0], torch=torch.__version__,
                              cuda=torch.version.cuda, numpy=np.__version__))


def infer_graspnet(points, cfg, num_grasps, seed):
    repo = _runtime_path(cfg, 'repo', directory=True)
    checkpoint = _runtime_path(cfg, 'checkpoint')
    for subdir in ('models', 'dataset', 'utils', ''):
        sys.path.insert(0, str(repo / subdir))
    torch = _cuda(seed)
    from graspnet import GraspNet, pred_decode
    start = time.perf_counter()
    net = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
                   cylinder_radius=.05, hmin=-.02,
                   hmax_list=[.01, .02, .03, .04], is_training=False).cuda()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net.load_state_dict(state['model_state_dict'])
    epoch = int(state.get('epoch', -1))
    net.eval()
    del state
    count = int(cfg.get('num_points', 20000))
    if count < 1024 or count > 20000:
        raise ValueError('GraspNet num_points must be 1024..20000')
    idx = np.random.default_rng(seed).choice(len(points), count, replace=len(points) < count)
    cloud = torch.from_numpy(points[idx][None]).cuda()
    torch.cuda.synchronize()
    load_done = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        rows = pred_decode(net({'point_clouds': cloud}))[0].cpu().numpy()
    torch.cuda.synchronize()
    inference_done = time.perf_counter()
    valid = np.isfinite(rows).all(axis=1) & (rows[:, 1:4] > 0).all(axis=1) & (rows[:, 1] <= .1001)
    usable = rows[valid]
    chosen = usable[np.argsort(-usable[:, 0], kind='stable')[:num_grasps]]
    info = _metrics(torch, start, load_done, inference_done)
    info.update(input_points=len(points), sampled_points=count, raw_count=len(rows),
                invalid_rows_removed=int((~valid).sum()), checkpoint=str(checkpoint),
                checkpoint_epoch=epoch, repo=str(repo))
    return serialize_graspnet(chosen), dict(rows=rows, sampled_points=points[idx]), info


def infer_graspgenx(points, cfg, num_grasps, seed):
    repo = _runtime_path(cfg, 'repo', directory=True)
    checkpoint_dir = _runtime_path(cfg, 'checkpoint_dir', directory=True)
    assets_root = _runtime_path(cfg, 'gripper_assets_root', directory=True)
    # Set both explicit roots before import so upstream's convenience hooks
    # cannot clone additional assets or checkpoints during replay.
    os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(checkpoint_dir)
    os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(assets_root)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path.insert(0, str(repo))
    if cfg.get('gripper_name', 'inspire_hand') != 'inspire_hand':
        raise ValueError('this comparison adapter is explicitly for official inspire_hand')
    hand_dir = assets_root / 'gripper_descriptions/assets/x_grippers/inspire_hand'
    for name in ('config.json', 'points.json', 'tsdf.npy',
                 'proc_gripper_only_pointnet_vae_repr.json', 'coll_mesh.obj', 'vis_mesh.obj'):
        if not (hand_dir / name).is_file():
            raise FileNotFoundError(hand_dir / name)
    for subdir, filename in (('gen', 'epoch_736.pth'), ('dis', 'epoch_1056.pth')):
        if not (checkpoint_dir / 'release' / subdir / filename).is_file():
            raise FileNotFoundError(checkpoint_dir / 'release' / subdir / filename)
    torch = _cuda(seed)
    from graspgenx.utils.checkpoint_io import load_model_cfg
    from graspgenx.grasp_server import GraspGenXSampler
    start = time.perf_counter()
    model_cfg = load_model_cfg(checkpoint_dir / 'release/gen', checkpoint_dir / 'release/dis')
    sampler = GraspGenXSampler(model_cfg, 'inspire_hand',
                              assets_dir=str(assets_root / 'gripper_descriptions/assets'))
    max_points = int(cfg.get('max_input_points', 3500))
    if max_points < 100 or max_points > 10000:
        raise ValueError('GraspGenX max_input_points must be 100..10000')
    idx = np.random.default_rng(seed).choice(len(points), min(len(points), max_points), replace=False)
    torch.cuda.synchronize()
    load_done = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    poses, scores = GraspGenXSampler.run_inference(
        points[idx], sampler, grasp_threshold=-1.0, num_grasps=num_grasps,
        topk_num_grasps=num_grasps, min_grasps=1, max_tries=1,
        remove_outliers=False)
    torch.cuda.synchronize()
    inference_done = time.perf_counter()
    poses, scores = poses.cpu().numpy(), scores.cpu().numpy()
    if not len(poses):
        poses = np.empty((0, 4, 4), dtype=np.float32)
    order = np.argsort(-scores, kind='stable')
    info = _metrics(torch, start, load_done, inference_done)
    info.update(input_points=len(points), sampled_points=len(idx), raw_count=len(poses),
                checkpoint_dir=str(checkpoint_dir), repo=str(repo),
                gripper_name='inspire_hand', gripper_config=str(hand_dir / 'config.json'),
                conditioning='official inspire_hand sweep_volume_v2',
                rh56h1_calibrated=False, max_tries=1,
                generator_steps=int(model_cfg.diffusion.num_diffusion_iters_eval))
    return serialize_graspgenx(poses[order], scores[order]), dict(poses=poses, scores=scores,
                                                               sampled_points=points[idx]), info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('graspnet', 'graspgenx'), required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime-config', type=Path, required=True)
    parser.add_argument('--num-grasps', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if not 1 <= args.num_grasps <= 512:
        parser.error('--num-grasps must be 1..512')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be 0..4294967295')
    validate_output_paths(args.input, args.output, args.runtime_config)
    cfg = json.loads(args.runtime_config.read_text())['backends'][args.backend]
    points, _ = load_input(args.input)
    with np.load(args.input, allow_pickle=False) as data:
        source_metadata = input_metadata(data)
    infer = infer_graspnet if args.backend == 'graspnet' else infer_graspgenx
    candidates, raw, info = infer(points, cfg, args.num_grasps, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_path = args.output.with_suffix('.raw.npz')
    np.savez_compressed(raw_path, **raw)
    result = dict(schema_version=1, backend=args.backend, frame='color_optical_frame',
                  grasp_frame=('graspnet_parallel_jaw' if args.backend == 'graspnet'
                               else 'graspgenx_inspire'),
                  candidates=candidates,
                  convention=convention_for_backend(args.backend),
                  provenance='offline_inference', execution_allowed=False,
                  input_file=str(args.input.resolve()), input_metadata=source_metadata,
                  raw_file=str(raw_path.resolve()),
                  seed=args.seed, num_grasps_requested=args.num_grasps,
                  timing=info.pop('timing'), resources=info.pop('resources'),
                  runtime=dict(python=sys.executable, **info),
                  limitations=['Single-view object cloud; unseen surfaces are unobserved.',
                               'Model confidence is not a calibrated physical success probability.',
                               'No RH56H1 TCP mapping, arm reachability, or physical grasp validation.',
                               'Raw proposals have no scene or full-hand collision acceptance.'])
    temp = args.output.with_suffix(args.output.suffix + '.tmp')
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(args.output)
    print(json.dumps(dict(output=str(args.output), backend=args.backend, candidates=len(candidates),
                          execution_allowed=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
