#!/usr/bin/env python3
"""Compare saved same-frame grasp anchors without devices, inference or planning.

Examples:
  PYTHONPATH=src python3 tools/replay_conveyor_grasp_consistency.py RUN_A RUN_B --output report.json
  ... --outcomes user_labels.json --recompute-geometry --format text

Saved fixed-hand candidates and geometry are authoritative historical inputs.
Optional geometry recomputation reuses the predecessor fitter on saved RGB-D;
it never overwrites an original artifact or activates a calibration.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from g1_move.conveyor_precision_report import compare_runs

IDENTITY_FIELDS = ('source_session', 'camera_serial', 'seq')


def _read(path, warnings):
    try:
        data = json.loads(Path(path).read_text(), parse_constant=lambda token:
            (_ for _ in ()).throw(ValueError('nonfinite JSON')))
        if not isinstance(data, dict):
            raise ValueError('expected object')
        return data
    except (OSError, ValueError) as exc:
        warnings.append(f'{path}: {type(exc).__name__}: {exc}')
        return {}


def _identity(data):
    if not isinstance(data, dict):
        return None
    values = tuple(data.get(key) for key in IDENTITY_FIELDS)
    if (not all(isinstance(value, str) and value for value in values[:2])
            or type(values[2]) is not int or values[2] < 0):
        return None
    return values


def _vector(value):
    try:
        result = np.asarray(value, dtype=float)
        return result if result.shape == (3,) and np.isfinite(result).all() else None
    except (TypeError, ValueError):
        return None


def _transform(value):
    try:
        result = np.asarray(value, dtype=float)
        if (result.shape != (4, 4) or not np.isfinite(result).all()
                or not np.allclose(result[3], [0, 0, 0, 1], atol=1e-8, rtol=0.)
                or not np.allclose(result[:3, :3].T@result[:3, :3], np.eye(3), atol=1e-6, rtol=0.)
                or abs(np.linalg.det(result[:3, :3])-1.) > 1e-6):
            return None
        return result
    except (TypeError, ValueError):
        return None


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _point(matrix, vector):
    return matrix[:3, :3]@vector+matrix[:3, 3] if matrix is not None and vector is not None else None


def _list(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


def _within(path, directory):
    try:
        candidate = Path(path).expanduser().resolve()
        return candidate if candidate.is_relative_to(directory.resolve()) else None
    except (TypeError, ValueError):
        return None


def _saved_request(observation, target, warnings):
    wanted = _identity(target)
    direct = _within(target.get('request_path'), observation)
    choices = ([direct] if direct is not None and direct.is_file() else [])
    choices += [path for path in sorted(observation.rglob('request.json')) if path not in choices]
    for path in choices:
        data = _read(path, warnings)
        if wanted is not None and _identity(data) == wanted and data.get('input_npz_path'):
            return path, data
    warnings.append('No saved network request with complete matching frame identity.')
    return None, {}


def _geometry(request, identity, warnings):
    shadow = (request.get('region_observation') or {}).get('cube_geometry_shadow')
    if not isinstance(shadow, dict):
        return dict(status='unavailable', reason='saved_same_frame_geometry_missing')
    result = dict(shadow)
    # Do not infer missing shadow frame identity from a nearby request.
    if _identity(shadow) is None or _identity(shadow) != identity:
        warnings.append('Saved geometry lacks complete matching frame identity.')
        return dict(status='unavailable', reason='saved_geometry_identity_missing_or_mismatch',
                    original_status=shadow.get('status'), original_reason=shadow.get('reason'))
    return result


def _offset(tcp, center, direction):
    if tcp is None or center is None:
        return None
    delta = (tcp-center)*1000.
    along = cross = None
    if direction is not None:
        along = float(delta@direction)
        cross = float(delta@np.array([-direction[1], direction[0], 0.]))
    return dict(agv_mm=delta.tolist(), along_belt_mm=along, cross_belt_mm=cross,
                vertical_mm=float(delta[2]), reference='TCP_minus_center_not_contact_error')


def replay_observation(run, observation, attempts, *, recompute_geometry=False):
    warnings = []
    target = _read(observation/'real_target.json', warnings)
    identity = _identity(target)
    request_path, request = _saved_request(observation, target, warnings)
    network = _read(observation/'network.json', warnings)
    track = _read(observation/'predictive_track.json', warnings)
    fixed_path = observation/'motion/taught_grasp_height_applied.json'
    fixed = _read(fixed_path, warnings) if fixed_path.is_file() else {}
    if not fixed:
        warnings.append('Saved fixed-pose evidence unavailable; current taught-height configuration is not used.')
    capture = _within(request.get('snapshot_path'), observation)
    if (capture is None or not capture.is_dir()) and request_path is not None:
        capture = request_path.parent/'capture'
    metadata = _read(capture/'metadata.json', warnings) if capture is not None else {}
    identities = {'target': identity, 'request': _identity(request),
                  'network_input': _identity(network.get('input_metadata') or {}),
                  'capture': _identity(metadata)}
    verified = identity is not None and all(value == identity for value in identities.values())
    if not verified:
        warnings.append('Same-frame identity incomplete or inconsistent; all cross-artifact offsets unavailable.')
    samples = [row for row in track.get('samples', []) if isinstance(row, dict)
               and identity is not None and _identity(row) == identity]
    torso = _transform(samples[0].get('T_base_torso_at_frame')) if len(samples) == 1 else None
    camera_mount = _transform(request.get('T_torso_camera'))
    camera_to_agv = torso@camera_mount if verified and torso is not None and camera_mount is not None else None
    if camera_to_agv is None:
        warnings.append('Exact-frame saved camera-to-AGV transform unavailable; current calibration is not used.')
    visible_camera = _vector(request.get('observed_object_center_camera_m')) if verified else None
    visible_agv = _point(camera_to_agv, visible_camera)
    geometry = _geometry(request, identity, warnings) if verified else dict(
        status='unavailable', reason='source_identity_missing_or_mismatch')
    geometry_camera = (_vector(geometry.get('geometric_center_camera_m'))
                       if geometry.get('status') == 'available' else None)
    geometry_agv = _point(camera_to_agv, geometry_camera)
    recomputed = None
    if recompute_geometry and verified and capture is not None:
        try:
            from g1_move.conveyor_real_anygrasp import _read_target_region
            roi = (request.get('recognition_roi') or {}).get('roi')
            measured = _read_target_region(capture, color=request.get('color', 'yellow'),
                                          placement_roi=roi, live_fast=True)
            replay_identity = _identity(measured)
            if replay_identity != identity:
                raise ValueError('recomputed_frame_identity_mismatch')
            shadow = (measured.get('region_observation') or {}).get('cube_geometry_shadow')
            recomputed = dict(observation_status=measured.get('status'), reason=measured.get('reason'),
                geometry=shadow, visible_centroid_camera_m=measured.get('target_camera_m'),
                source='current_existing_fitter_on_saved_RGBD_not_original_runtime_result',
                historical_roi=request.get('recognition_roi'), original_geometry_unchanged=True)
        except Exception as exc:
            recomputed = dict(status='unavailable', reason=f'{type(exc).__name__}: {exc}')
    direction = _vector((track.get('confirmation') or {}).get('direction'))
    if direction is not None:
        direction[2] = 0.
        norm = np.linalg.norm(direction)
        direction = direction/norm if norm > 1e-9 else None
    row_attempts = [dict(attempt_id=row['attempt_id'],
        locked_candidate_id=row.get('candidate', {}).get('candidate_id'),
        close_command_candidate_id=(row.get('candidate', {}).get('candidate_id')
                                     if row['close_command_sent'] else None),
        close_command_sent=row['close_command_sent'], execution_completed=row['execution_completed'],
        physical_outcome=row['physical_outcome'], outcome_source=row['outcome_source'],
        outcome_note=row.get('outcome_note')) for row in attempts]
    close_ids = {json.dumps(row['close_command_candidate_id']) for row in row_attempts
                 if row['close_command_sent'] and row['close_command_candidate_id'] is not None}
    planning = {json.dumps(row.get('id')): row for row in target.get('planning_candidates', [])}
    fixed_rows = {json.dumps(row.get('id')): row for row in fixed.get('candidates', [])}
    rejected = {json.dumps(row.get('id')): row.get('reason') for row in target.get('candidate_rejections', [])}
    raw_candidates = network.get('candidates', [])
    if not isinstance(raw_candidates, list):
        warnings.append('Network candidates are not a list.')
        raw_candidates = []
    candidates = []
    for raw in raw_candidates:
        if not isinstance(raw, dict):
            continue
        key = json.dumps(raw.get('id'))
        saved = fixed_rows.get(key, {})
        tcp = _vector(saved.get('position_m')) if verified else None
        raw_pose = _transform(raw.get('T_camera_grasp'))
        candidates.append(dict(id=raw.get('id'), network_score=_number(raw.get('score')),
            network_grasp_camera_m=_list(raw_pose[:3, 3]) if raw_pose is not None else None,
            planning_candidate=key in planning, rank=_number(planning.get(key, {}).get('rank')),
            rejection_reason=rejected.get(key), fixed_tcp_agv_m=_list(tcp),
            fixed_rotation=saved.get('rotation') if verified else None,
            fixed_pose_source=str(fixed_path) if saved else None,
            tcp_minus_visible_centroid=_offset(tcp, visible_agv, direction),
            tcp_minus_geometry_center=_offset(tcp, geometry_agv, direction),
            close_command_used_this_candidate=key in close_ids))
    valid_offsets = [row['tcp_minus_visible_centroid']['agv_mm'] for row in candidates
                     if row['tcp_minus_visible_centroid'] is not None]
    spread = (np.ptp(np.asarray(valid_offsets), axis=0).tolist() if valid_offsets else None)
    return dict(run=run.name, run_dir=str(run), observation=observation.name,
        diagnostic_only=True, execution_allowed=False, physical_grasp_verified=False,
        identity=dict(zip(IDENTITY_FIELDS, identity)) if identity is not None else None,
        same_frame_identity_verified=verified,
        artifact_identities={key: list(value) if value is not None else None for key, value in identities.items()},
        request_path=str(request_path) if request_path else None, capture_path=str(capture) if capture else None,
        camera_pose_source='saved_exact_frame_T_base_torso_at_frame' if camera_to_agv is not None else None,
        pose_time_semantics=(samples[0].get('camera_pose_evidence') if len(samples) == 1 else None),
        T_agv_camera=_list(camera_to_agv), visible_centroid_camera_m=_list(visible_camera),
        visible_centroid_agv_m=_list(visible_agv),
        visible_definition=request.get('observed_object_position_definition'),
        cube_geometry=geometry, geometric_center_camera_m=_list(geometry_camera),
        geometric_center_agv_m=_list(geometry_agv), recomputed_geometry=recomputed,
        input_point_count=request.get('input_points'), target_region_point_count=request.get('target_region_points'),
        network_candidate_count=len(raw_candidates), planning_candidate_count=len(planning),
        saved_fixed_candidate_count=len(fixed_rows), network_selected_candidate_id=(target.get('selected_candidate') or {}).get('id'),
        fixed_pose_profile=fixed.get('profile'), configured_bias=fixed.get('grasp_bias'),
        candidates=candidates, candidate_offset_axis_range_mm=spread,
        attempts=row_attempts, warnings=warnings)


def replay_runs(paths, outcomes=None, *, recompute_geometry=False):
    roots = [Path(path).expanduser().resolve() for path in paths]
    for root in roots:
        if not root.is_dir():
            raise ValueError(f'Run directory does not exist: {root}')
    precision = compare_runs(roots, outcomes)
    observations = []
    for root in roots:
        for target in sorted(root.glob('observation_*/real_target.json')):
            observation = target.parent
            attempts = [row for row in precision['attempts'] if row['run_dir'] == str(root)
                        and row['attempt_id'].split('/')[0] == observation.name]
            observations.append(replay_observation(root, observation, attempts,
                                                  recompute_geometry=recompute_geometry))
    return dict(schema_version=1, artifact_type='conveyor_grasp_consistency_replay',
        diagnostic_only=True, execution_allowed=False, hardware_commands_sent=0,
        physical_grasp_verified=False, active_calibration_written=False,
        network_inference_performed=False, planning_or_dynamics_performed=False,
        limitations=['TCP offsets are not finger-contact errors or verified physical object errors.',
                     'Visible centroid and geometric center are different references; unsupported geometry stays unavailable.',
                     'Only exact saved frame identity and pose are joined; no current calibration is substituted.',
                     'Completed motion does not establish a physical grasp; only explicit user labels are attached.',
                     'Reports never derive or activate calibration from successful examples.'],
        summary=dict(run_count=len(roots), observation_count=len(observations),
            identity_verified_count=sum(row['same_frame_identity_verified'] for row in observations),
            saved_geometry_available_count=sum(row['cube_geometry'].get('status') == 'available' for row in observations),
            physical_outcome_counts=dict(Counter(attempt['physical_outcome'] for row in observations
                                                 for attempt in row['attempts']))),
        observations=observations)


def format_text(report):
    lines = ['离线抓点一致性核对（仅诊断；不推理网络、不规划、不修改标定）',
             '下列 TCP 相对中心偏移及轮间变化均不是现场物理总误差；用户现场观测单独列出。']
    for row in report['observations']:
        used = [candidate for candidate in row['candidates'] if candidate['close_command_used_this_candidate']]
        outcomes = ','.join(attempt['physical_outcome'] for attempt in row['attempts']) or 'unknown'
        lines.append(f"{row['run']}/{row['observation']}: identity={row['same_frame_identity_verified']}, "
                     f"points={row['target_region_point_count']}, candidates={row['network_candidate_count']}/"
                     f"{row['planning_candidate_count']}, geometry={row['cube_geometry'].get('status')}, outcome={outcomes}")
        for candidate in used:
            offset = candidate['tcp_minus_visible_centroid']
            lines.append(f"  CLOSE candidate={candidate['id']}, score={candidate['network_score']}, "
                         f"TCP-visible(mm)={offset['agv_mm'] if offset else None}, "
                         f"along(mm)={offset['along_belt_mm'] if offset else None}")
        for attempt in row['attempts']:
            if attempt.get('outcome_note'):
                lines.append('  用户明确观测：'+attempt['outcome_note'])
        if row['cube_geometry'].get('status') != 'available':
            lines.append('  geometry: '+str(row['cube_geometry'].get('diagnostic_error', row['cube_geometry'].get('reason'))))
        lines.extend('  warning: '+warning for warning in row['warnings'])
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--outcomes', type=Path)
    parser.add_argument('--recompute-geometry', action='store_true')
    parser.add_argument('--format', choices=('json', 'text'), default='json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        outcomes = json.loads(args.outcomes.read_text()) if args.outcomes else None
        report = replay_runs(args.runs, outcomes, recompute_geometry=args.recompute_geometry)
        rendered = format_text(report) if args.format == 'text' else json.dumps(
            report, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
        if args.output:
            if any(args.output.resolve().is_relative_to(path.expanduser().resolve()) for path in args.runs):
                raise ValueError('Output must be outside source run directories.')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x') as stream:
                stream.write(rendered)
        else:
            print(rendered, end='')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
