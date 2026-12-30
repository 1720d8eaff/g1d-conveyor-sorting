#!/usr/bin/env python3
"""Audit actual network proposals against one saved MuJoCo RGB-D observation.

Reuses the existing GraspNet parallel-jaw point-cloud collision audit and
visualizer. Does not create a simulator, connect devices, or command a hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def bound_cloud(path, rgbd, intrinsic, transform):
    """Reject another capture or mismatched camera arrays before auditing poses."""
    with np.load(path, allow_pickle=False) as archive:
        cloud = {key: archive[key].copy() for key in
                 ('points', 'colors', 'pixel_uv', 'region', 'K', 'T_world_camera', 'frame', 'sim_timestamp_s')}
        metadata = json.loads(str(archive['metadata'].item()))
    if (Path(metadata['source_rgbd']).resolve() != Path(rgbd).resolve()
            or metadata.get('frame') != 'color_optical_frame'
            or str(cloud['frame'].item()) != 'color_optical_frame'
            or metadata.get('units') != 'metres'
            or metadata.get('sim_timestamp_s') != float(cloud['sim_timestamp_s'])
            or not np.allclose(cloud['K'], intrinsic, atol=1e-9, rtol=0)
            or not np.allclose(metadata.get('K'), intrinsic, atol=1e-9, rtol=0)
            or not np.allclose(cloud['T_world_camera'], transform, atol=1e-9, rtol=0)
            or not np.allclose(metadata.get('T_world_camera'), transform, atol=1e-9, rtol=0)):
        raise ValueError('Point cloud is not bound to this RGB-D capture and camera pose')
    return cloud, metadata


def validate_target_membership(scene, target):
    """The target pixels and points must be exactly the recorded scene region."""
    region = scene['region']
    if region.dtype != np.dtype(bool) or region.shape != (len(scene['points']),):
        raise ValueError('Invalid scene target region')
    def ordered(pixels):
        return np.lexsort((pixels[:, 0], pixels[:, 1]))
    expected_pixels = scene['pixel_uv'][region]
    first, second = ordered(expected_pixels), ordered(target['pixel_uv'])
    if (not np.array_equal(expected_pixels[first], target['pixel_uv'][second])
            or not np.array_equal(scene['points'][region][first], target['points'][second])
            or not np.array_equal(scene['colors'][region][first], target['colors'][second])):
        raise ValueError('Object points do not match the target pixels in this scene')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rgbd', type=Path, required=True)
    parser.add_argument('--cloud-dir', type=Path, required=True)
    parser.add_argument('--result', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--legacy-project', type=Path,
                        default=Path(__file__).resolve().parents[2]/'G1D_Grasp_Project')
    parser.add_argument('--graspnet-repo', type=Path,
                        default=Path.home()/'.local/share/g1d-graspnet/graspnet-baseline')
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy_project.resolve()))
    sys.path.insert(0, str(args.graspnet_repo.resolve()/'utils'))
    from graspnet_offline.evaluate import check_candidates, visualize
    from graspnetAPI import GraspGroup

    with np.load(args.rgbd, allow_pickle=False) as archive:
        rgb = archive['rgb']
        fovy = float(archive['fovy_deg'])
        transform = np.eye(4)
        transform[:3, :3] = archive['camera_rotation'] @ np.diag([1., -1., -1.])
        transform[:3, 3] = archive['camera_position']
    height, width = rgb.shape[:2]
    focal = height/2/np.tan(np.radians(fovy)/2)
    intrinsic = np.array([[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]])
    scene_cloud, source_metadata = bound_cloud(args.cloud_dir/'scene_camera.npz', args.rgbd, intrinsic, transform)
    target_cloud, target_metadata = bound_cloud(args.cloud_dir/'object_camera.npz', args.rgbd, intrinsic, transform)
    if target_metadata['sim_timestamp_s'] != source_metadata['sim_timestamp_s']:
        raise ValueError('Object and scene capture times differ')
    validate_target_membership(scene_cloud, target_cloud)
    scene, colors, target = scene_cloud['points'], scene_cloud['colors'], target_cloud['points']
    data = dict(points=scene, colors=colors, bgr=rgb[:, :, ::-1].copy(),
                intrinsics=dict(fx=focal, fy=focal, ppx=(width-1)/2, ppy=(height-1)/2))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=1, provenance='actual_network_on_saved_mujoco_rgbd',
                  input_rgbd=str(args.rgbd.resolve()), scene_points=len(scene), target_points=len(target),
                  execution_allowed=False, physical_grasp_verified=False,
                  rh56h1_collision_checked=False, closed_loop_simulation_executed=False,
                  T_world_camera_optical=transform.tolist(), backends=[],
                  limitations=['Single saved ideal rendered RGB-D frame; not a real-camera reflection test.',
                               'Scores from different models are not comparable success probabilities.',
                               'Common collision audit uses observed points and a parallel-jaw proxy.',
                               'No candidate-to-RH56H1 TCP conversion, IK, or hand contact validation.'])
    for path in args.result:
        result = json.loads(path.read_text())
        backend = result['backend']
        if backend not in ('graspnet', 'anygrasp') or result.get('execution_allowed') is not False:
            raise ValueError('Only offline AnyGrasp/GraspNet result files are accepted')
        observed = result.get('input_metadata', {})
        if (observed.get('source_rgbd') != source_metadata['source_rgbd']
                or observed.get('sim_timestamp_s') != source_metadata['sim_timestamp_s']
                or observed.get('frame') != 'color_optical_frame'
                or not np.allclose(observed.get('T_world_camera'), transform, atol=1e-9, rtol=0)):
            raise ValueError('Network result is not bound to this RGB-D capture and camera pose')
        with np.load(result['raw_file'], allow_pickle=False) as archive:
            raw = archive['rows']
        if raw.ndim != 2 or raw.shape[1] != 17:
            raise ValueError('Raw proposals must have shape N x 17')
        finite = np.isfinite(raw).all(1)
        valid = finite & (raw[:, 1:4] > 0).all(1) & (raw[:, 1] <= .1001)
        rows = raw[valid]
        checks = check_candidates(rows, scene, target)
        usable = rows[checks['offline_usable']]
        distinct = GraspGroup(usable).nms().sort_by_score().grasp_group_array if len(usable) else usable
        out = args.output/backend
        out.mkdir(exist_ok=False)
        np.save(out/'accepted_parallel_jaw_rows.npy', distinct)
        (out/'checks.json').write_text(json.dumps(dict(raw_indices=np.flatnonzero(valid).tolist(),
            checks={key: value.tolist() for key, value in checks.items()}), indent=2)+'\n')
        visualize(out, data, rows, checks, label=backend.upper()+' SIM')
        # The reused desktop visualizer's single-line caption is wider than
        # this 320 px camera image. Keep the simulation/proxy labels readable.
        import cv2
        overlay = cv2.imread(str(out/'overlay.png'))
        cv2.rectangle(overlay, (0, 0), (width, 32), (25, 25, 25), -1)
        cv2.putText(overlay, f'{backend.upper()} | SIM RGB-D | model proposals', (6, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(overlay, f'Parallel-jaw screen: {len(distinct)} poses | not RH56H1', (6, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, .33, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out/'overlay.png'), overlay)
        poses = []
        for row in distinct:
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = row[4:13].reshape(3, 3), row[13:16]
            poses.append(dict(T_camera_grasp=pose.tolist(), T_world_grasp=(transform@pose).tolist(),
                              width_m=float(row[1]), score=float(row[0]), execution_allowed=False))
        entry = dict(backend=backend, model_result=str(path.resolve()), raw_rows=len(raw),
                     raw_rows_stage=result.get('runtime', {}).get('raw_rows_stage', 'network_decoded'),
                     valid_rows=len(rows), checks={key: int(value.sum()) for key, value in checks.items()},
                     distinct_usable=len(distinct), timing=result.get('timing'),
                     inference_input=result.get('input_file'), candidates=poses,
                     review_html=str((out/'candidates.html').resolve()),
                     overlay=str((out/'overlay.png').resolve()))
        report['backends'].append(entry)
    output = args.output/'summary.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(output.resolve()), backends=[{k: item[k] for k in
        ('backend', 'raw_rows', 'valid_rows', 'checks', 'distinct_usable', 'timing')}
        for item in report['backends']], execution_allowed=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
