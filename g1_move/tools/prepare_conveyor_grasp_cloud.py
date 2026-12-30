#!/usr/bin/env python3
"""Export observed optical-frame clouds from one saved MuJoCo RGB-D capture.

No simulator state, object geometry, object pose, inferred hidden surfaces, or
grasp scores are consumed.  This tool does not load a grasp network or open I/O.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


FRAME = 'color_optical_frame'


def largest_component(mask):
    """The existing conveyor detector's 8-connected component rule, NumPy only."""
    mask = np.asarray(mask, dtype=bool)
    visited = np.zeros(mask.shape, dtype=bool)
    best = []
    height, width = mask.shape
    for row, col in zip(*np.nonzero(mask)):
        if visited[row, col]:
            continue
        stack = [(int(row), int(col))]
        visited[row, col] = True
        component = []
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for yy in range(max(0, y-1), min(height, y+2)):
                for xx in range(max(0, x-1), min(width, x+2)):
                    if mask[yy, xx] and not visited[yy, xx]:
                        visited[yy, xx] = True
                        stack.append((yy, xx))
        if len(component) > len(best):
            best = component
    return np.asarray(best, dtype=np.int32).reshape(-1, 2)


def prepare_arrays(rgb, depth, camera_position, camera_rotation, fovy_deg):
    """Project measured pixels into x-right/y-down/z-forward optical coordinates."""
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    position, rotation = np.asarray(camera_position, dtype=float), np.asarray(camera_rotation, dtype=float)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('rgb must be an H x W x 3 uint8 array')
    if depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError('depth must be an H x W floating array in metres')
    height, width = depth.shape
    if height < 2 or width < 2:
        raise ValueError('RGB-D dimensions must be at least 2 x 2')
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('camera_position must contain three finite world coordinates')
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6, rtol=0)):
        raise ValueError('camera_rotation must be a proper orthonormal world-from-OpenGL rotation')
    fovy = np.asarray(fovy_deg)
    if (fovy.shape != () or fovy.dtype.kind not in 'fiu'
            or not math.isfinite(float(fovy)) or not 0 < float(fovy) < 180):
        raise ValueError('fovy_deg must be a finite scalar strictly between 0 and 180')
    focal = .5*height/math.tan(math.radians(float(fovy))/2)
    # Integer pixel centres: u-cx == u+0.5-width/2, matching conveyor_vision.
    intrinsic = np.array([[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]])
    transform = np.eye(4)
    transform[:3, :3] = rotation @ np.diag([1., -1., -1.])
    transform[:3, 3] = position
    valid = np.isfinite(depth) & (depth > .05) & (depth < 3.)
    red, green, blue = (rgb[..., channel].astype(float) for channel in range(3))
    orange = ((red > 55) & (green > 20) & (red > 1.35*green)
              & (green > 1.35*blue) & (green > .24*red) & valid)
    object_pixels = largest_component(orange)
    if len(object_pixels) < 18:
        raise ValueError('No observed orange component with at least 18 valid depth pixels')
    scene_pixels = np.column_stack(np.nonzero(valid)).astype(np.int32)
    target_mask = np.zeros(depth.shape, dtype=bool)
    target_mask[object_pixels[:, 0], object_pixels[:, 1]] = True

    def cloud(pixels):
        rows, cols = pixels.T
        z = depth[rows, cols].astype(np.float64)
        points = np.column_stack(((cols-intrinsic[0, 2])*z/focal,
                                  (rows-intrinsic[1, 2])*z/focal, z)).astype(np.float32)
        return dict(points=points, colors=(rgb[rows, cols].astype(np.float32)/255.),
                    pixel_uv=pixels[:, ::-1].copy(), region=target_mask[rows, cols].copy(), K=intrinsic.copy(),
                    T_world_camera=transform.copy(), frame=np.array(FRAME),
                    input_pixels_count=np.array(len(pixels)), execution_allowed=np.array(False))

    clouds = {'object_camera': cloud(object_pixels), 'scene_camera': cloud(scene_pixels)}
    # Keep every observed target point; select background uniformly by index.
    # This controls model cost without geometry/ground-truth cropping.
    scene = clouds['scene_camera']
    target_indices = np.flatnonzero(scene['region'])
    background_indices = np.flatnonzero(~scene['region'])
    count = min(max(0, 12000-len(target_indices)), len(background_indices))
    selected_background = np.sort(np.random.default_rng(42).choice(background_indices, size=count, replace=False))
    indices = np.r_[target_indices, selected_background]
    context = {key: value[indices].copy() if key in ('points', 'colors', 'pixel_uv', 'region') else value.copy()
               for key, value in scene.items()}
    context['input_pixels_count'] = np.array(len(indices))
    clouds['context_camera'] = context
    metadata = dict(frame=FRAME, units='metres', image_size_wh=[width, height],
                    K=intrinsic.tolist(), T_world_camera=transform.tolist(),
                    camera_axes='x right, y down, z forward',
                    source_camera_axes='MuJoCo OpenGL x right, y up, z backward',
                    input_pixels_count=int(height*width),
                    valid_depth_pixels_count=int(valid.sum()),
                    object_pixels_count=int(len(object_pixels)),
                    scene_pixels_count=int(len(scene_pixels)),
                    context_pixels_count=int(len(indices)),
                    context_sampling=dict(target_points='all observed target points',
                                          background='uniform without replacement',
                                          total_point_budget=12000, random_seed=42,
                                          target_may_exceed_budget=True),
                    depth_filter_m=[.05, 3.],
                    object_selection='Existing orange RGB thresholds and largest 8-connected component',
                    surface_completion=False, object_ground_truth_consumed=False,
                    frame_selected_by_grasp_score=False, execution_allowed=False)
    return clouds, metadata


def export_capture(input_path, output_dir):
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite existing output directory: {output_dir}')
    # Existing recorder stores the timestamp in the filename, rounded to 0.01 s.
    # Read only the capture whitelist; never episode diagnostics or object state.
    required = ('rgb', 'depth', 'camera_position', 'camera_rotation', 'fovy_deg')
    with np.load(input_path, allow_pickle=False) as saved:
        missing = [name for name in required if name not in saved.files]
        if missing:
            raise ValueError(f'Missing RGB-D capture fields: {missing}')
        arrays = {name: saved[name] for name in required}
        if 'capture_time_s' in saved.files:
            timestamp = saved['capture_time_s']
            timestamp_source = 'capture_time_s_field'
        else:
            try:
                timestamp = np.array(float(input_path.stem))
            except ValueError as exc:
                raise ValueError('Capture needs capture_time_s or a numeric simulation-time filename') from exc
            timestamp_source = 'input_filename_sim_time_rounded_0.01s'
    timestamp = np.asarray(timestamp)
    if (timestamp.shape != () or timestamp.dtype.kind not in 'fiu'
            or not math.isfinite(float(timestamp)) or float(timestamp) < 0):
        raise ValueError('Simulation capture time must be a finite nonnegative scalar')
    clouds, metadata = prepare_arrays(**arrays)
    metadata.update(source_rgbd=str(input_path), sim_timestamp_s=float(timestamp),
                    timestamp_source=timestamp_source, inference_performed=False,
                    files={name: f'{name}.npz' for name in clouds})
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, cloud in clouds.items():
        cloud['sim_timestamp_s'] = np.array(float(timestamp))
        # Shared model workers consume the JSON metadata field, not the
        # convenient top-level arrays. Keep provenance with every input file.
        cloud['metadata'] = np.array(json.dumps({**metadata, 'selection': name,
            'selected_points_count': len(cloud['points'])}, allow_nan=False))
        with (output_dir/f'{name}.npz').open('xb') as handle:
            np.savez_compressed(handle, **cloud)
    with (output_dir/'metadata.json').open('x') as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    metadata = export_capture(args.input, args.output)
    print(json.dumps(dict(output=str(args.output.resolve()),
                         sim_timestamp_s=metadata['sim_timestamp_s'],
                         object_points=metadata['object_pixels_count'],
                         scene_points=metadata['scene_pixels_count'],
                         execution_allowed=False), allow_nan=False))


if __name__ == '__main__':
    main()
