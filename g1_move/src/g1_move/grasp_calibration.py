"""Pure offline fitting of explicitly bound, independently split hand evidence.

T_A_B maps B coordinates into A. No fitted candidate activates a configuration
or establishes physical calibration, even when synthetic residuals are zero.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .grasp_hand import ANGLE_LIMITS, SOURCE_CONVENTIONS
from .perception_io import validate_transform


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f'{name} must be finite numeric data')
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must be finite numeric data') from error
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite numeric data')
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} requires a nonempty string')
    return value


def _offline(payload: dict) -> None:
    if not isinstance(payload, dict) or payload.get('schema_version') != 1:
        raise ValueError('schema_version must be 1')
    if payload.get('execution_allowed', False) is not False:
        raise ValueError('execution must remain disabled')


def _samples(payload: dict) -> tuple[dict, list[dict], list[dict]]:
    _offline(payload)
    binding = {key: _text(payload.get(key), key) for key in ('hand', 'profile_id', 'grasp_frame')}
    if binding['hand'] not in {'left_RH56H1', 'right_RH56H1'}:
        raise ValueError('hand must explicitly identify left_RH56H1 or right_RH56H1')
    if binding['grasp_frame'] not in {value[0] for value in SOURCE_CONVENTIONS.values()}:
        raise ValueError('unsupported grasp_frame')
    train, holdout = [], []
    ids = {key: set() for key in ('sample_id', 'evidence_id')}
    acquisitions = [set(), set()]
    for split_index, name in enumerate(('training_samples', 'holdout_samples')):
        samples = payload.get(name)
        if not isinstance(samples, list) or len(samples) < (3 if split_index == 0 else 1):
            raise ValueError('at least 3 training samples and 1 independent holdout sample are required')
        for raw in samples:
            if not isinstance(raw, dict):
                raise ValueError('sample must be an object')
            sample = copy.deepcopy(raw)
            if sample.get('execution_allowed', False) is not False:
                raise ValueError('sample execution must remain disabled')
            for key, value in binding.items():
                if sample.get(key) != value:
                    raise ValueError(f'sample {key} must match the explicit binding')
            for key in ids:
                value = _text(sample.get(key), key)
                if value in ids[key]:
                    raise ValueError(f'duplicate {key}; holdout evidence must be independent')
                ids[key].add(value)
            acquisitions[split_index].add(_text(sample.get('acquisition_id'), 'acquisition_id'))
            if sample.get('provenance') not in {'synthetic', 'measured', 'recorded_measurement'}:
                raise ValueError('sample provenance must be synthetic, measured or recorded_measurement; references are not calibration')
            for key in ('aperture_m', 'depth_m'):
                sample[key] = _number(sample.get(key), key)
                if sample[key] < 0 or (key == 'aperture_m' and sample[key] == 0):
                    raise ValueError(f'{key} must be nonnegative, with positive aperture')
            (train if split_index == 0 else holdout).append(sample)
    if acquisitions[0] & acquisitions[1]:
        raise ValueError('holdout acquisitions must be independent from training acquisitions')
    return binding, train, holdout


def _ranges(samples: list[dict]) -> dict:
    return {key: [min(row[key] for row in samples), max(row[key] for row in samples)]
            for key in ('aperture_m', 'depth_m')}


def _in_range(row: dict, bounds: dict) -> bool:
    return all(lo <= row[key] <= hi for key, (lo, hi) in bounds.items())


def _evidence(row: dict) -> dict:
    return {key: row[key] for key in ('sample_id', 'evidence_id', 'acquisition_id', 'provenance')}


def _candidate(binding: dict, ranges: dict) -> dict:
    return dict(status='inferred', verified=False, execution_allowed=False,
                binding=binding, applicable_range=ranges,
                active_for_offline_preview=False)


def _angular_error(left: np.ndarray, right: np.ndarray) -> float:
    cosine = np.clip((np.trace(left.T @ right) - 1) / 2, -1., 1.)
    return float(np.degrees(np.arccos(cosine)))


def fit_tcp_calibration(payload: dict) -> dict:
    """Fit fixed T_grasp_tcp using training only; report independent holdout.

    For each sample X_i = inverse(T_torso_camera @ T_camera_grasp_i)
    @ T_torso_tcp_i. Translation is averaged in the common grasp frame;
    rotation is the chordal SO(3) mean projected with determinant +1.
    """
    binding, train, holdout = _samples(payload)
    camera = validate_transform(payload.get('T_torso_camera'))
    camera_status = _text(payload.get('camera_status'), 'camera_status')
    camera_evidence = _text(payload.get('camera_evidence_id'), 'camera_evidence_id')
    for sample in train + holdout:
        sample['_grasp'] = validate_transform(sample.get('T_camera_grasp'))
        sample['_tcp'] = validate_transform(sample.get('T_torso_tcp'))
    for test in holdout:
        for fit in train:
            if (np.allclose(test['_grasp'], fit['_grasp'], atol=1e-12, rtol=0)
                    and np.allclose(test['_tcp'], fit['_tcp'], atol=1e-12, rtol=0)):
                raise ValueError('duplicate observation leaks training evidence into holdout')
    estimates = [np.linalg.inv(camera @ row['_grasp']) @ row['_tcp'] for row in train]
    rotation_sum = sum((matrix[:3, :3] for matrix in estimates), np.zeros((3, 3)))
    u, singular, vt = np.linalg.svd(rotation_sum)
    orientation = 1. if np.linalg.det(u @ vt) >= 0 else -1.
    if (singular[-1] < 1e-10
            or (orientation < 0 and np.isclose(singular[-2], singular[-1], rtol=1e-8, atol=1e-10))):
        # For an improper polar factor, the determinant correction flips a
        # least-singular direction. A tied least singular value makes this
        # choice nonunique, even for full-rank sums such as Rx(pi)+Ry(pi)+Rz(pi).
        raise ValueError('rotation evidence has an ambiguous proper-rotation mean; collect consistent samples')
    fitted = np.eye(4)
    fitted[:3, :3] = u @ np.diag([1., 1., orientation]) @ vt
    fitted[:3, 3] = np.mean([matrix[:3, 3] for matrix in estimates], axis=0)
    validate_transform(fitted)
    ranges = _ranges(train)

    def residuals(samples):
        rows = []
        for sample in samples:
            prediction = camera @ sample['_grasp'] @ fitted
            rows.append(dict(**_evidence(sample),
                             position_error_m=float(np.linalg.norm(prediction[:3, 3] - sample['_tcp'][:3, 3])),
                             angular_error_deg=_angular_error(prediction[:3, :3], sample['_tcp'][:3, :3]),
                             within_training_range=_in_range(sample, ranges)))
        return dict(count=len(rows), evaluated_count=len(rows),
                    position_rmse_m=float(np.sqrt(np.mean([r['position_error_m']**2 for r in rows]))),
                    position_max_m=max(r['position_error_m'] for r in rows),
                    angular_rmse_deg=float(np.sqrt(np.mean([r['angular_error_deg']**2 for r in rows]))),
                    angular_max_deg=max(r['angular_error_deg'] for r in rows),
                    within_training_range=all(r['within_training_range'] for r in rows), samples=rows)

    candidate = _candidate(binding, ranges)
    candidate.update(T_grasp_tcp=fitted.tolist(), tcp_source_frame=binding['grasp_frame'],
                     tcp_target_frame=binding['hand'].split('_')[0] + '_grasp_tcp')
    blockers = ['offline_only', 'physical_tcp_unverified', 'independent_physical_validation_required']
    if camera_status != 'verified':
        blockers.append('camera_transform_unverified')
    if any(row['provenance'] == 'synthetic' for row in train + holdout):
        blockers.append('contains_synthetic_evidence')
    return dict(schema_version=1, kind='tcp_calibration_candidate', candidate=candidate,
                camera_status=camera_status, camera_evidence_id=camera_evidence,
                T_torso_camera=camera.tolist(), training=residuals(train), holdout=residuals(holdout),
                method='grasp_frame_translation_mean_and_SO3_chordal_rotation_mean',
                transform_convention='T_A_B maps B into A', blockers=blockers, execution_allowed=False)


def _isotonic(values: np.ndarray, weights: np.ndarray, direction: str) -> np.ndarray:
    """Weighted pool-adjacent-violators fit without an optional dependency."""
    if direction == 'constant':
        return np.full(len(values), np.average(values, weights=weights))
    sign = 1 if direction == 'increasing' else -1
    blocks = []
    for index, (value, weight) in enumerate(zip(values * sign, weights)):
        blocks.append([index, index + 1, float(value * weight), float(weight)])
        while len(blocks) > 1 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
            right = blocks.pop(); left = blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    result = np.empty(len(values))
    for start, end, total, weight in blocks:
        result[start:end] = sign * total / weight
    return result


def fit_hand_profile(payload: dict) -> dict:
    """Fit monotone piecewise angle curves only within sampled aperture/depth.

    Samples are RH56H1 deci-degrees, never AnyDex normalized values. Omitted
    channels remain unchanged. Returns a candidate, never edits active profiles.
    """
    binding, train, holdout = _samples(payload)
    if payload.get('angle_unit') != '0.1_degree' or payload.get('command_domain') != 'rh56h1_angle_0_1_degree':
        raise ValueError('only RH56H1 0.1_degree samples are supported; AnyDex reference values are not calibrated')
    unchanged = payload.get('unchanged_channels')
    if (not isinstance(unchanged, list) or any(type(c) is not int or c not in range(1, 7) for c in unchanged)
            or len(set(unchanged)) != len(unchanged)):
        raise ValueError('unchanged_channels must be distinct integers from 1 to 6')
    if binding['profile_id'] == 'legacy_two_finger' and sorted(unchanged) != [1, 2]:
        raise ValueError('legacy_two_finger must preserve unchanged channels 1 and 2')
    channels = [str(c) for c in range(1, 7) if c not in unchanged]
    directions = payload.get('channel_directions')
    if not channels or not isinstance(directions, dict) or set(directions) != set(channels):
        raise ValueError('channel_directions must specify every controlled channel')
    if any(value not in {'increasing', 'decreasing', 'constant'} for value in directions.values()):
        raise ValueError('channel direction must be increasing, decreasing or constant')
    for row in train + holdout:
        for key in ('angle_unit', 'command_domain'):
            if key in row and row[key] != payload[key]:
                raise ValueError(f'sample {key} conflicts with top-level RH56H1 unit/domain; AnyDex is not calibrated')
        angles = row.get('angles')
        if not isinstance(angles, dict) or set(angles) != set(channels):
            raise ValueError('angles must contain exactly controlled channels; preserve unchanged channels')
        for channel in channels:
            angle = _number(angles[channel], 'angle')
            low, high = ANGLE_LIMITS[int(channel) - 1]
            if not low <= angle <= high:
                raise ValueError('sample angle outside safe driver/manual intersection range')
            angles[channel] = angle
    for test in holdout:
        for fit in train:
            if (test['aperture_m'] == fit['aperture_m'] and test['depth_m'] == fit['depth_m']
                    and test['angles'] == fit['angles']):
                raise ValueError('duplicate hand observation leaks training evidence into holdout')
    widths = np.array(sorted({row['aperture_m'] for row in train}))
    if len(widths) < 3:
        raise ValueError('hand profile needs at least 3 distinct training apertures')
    counts = np.array([sum(row['aperture_m'] == w for row in train) for w in widths])
    knots = {}
    for channel in channels:
        means = np.array([np.mean([row['angles'][channel] for row in train if row['aperture_m'] == w]) for w in widths])
        knots[channel] = _isotonic(means, counts, directions[channel]).tolist()
    ranges = _ranges(train)

    def predict(width):
        width = _number(width, 'query aperture')
        if not widths[0] <= width <= widths[-1]:
            raise ValueError('aperture extrapolation is prohibited')
        return {channel: float(np.interp(width, widths, knots[channel])) for channel in channels}

    def residuals(samples):
        rows, errors = [], []
        for sample in samples:
            within = _in_range(sample, ranges)
            error = None
            if within:
                prediction = predict(sample['aperture_m'])
                error = {channel: prediction[channel] - sample['angles'][channel] for channel in channels}
                errors.extend(error.values())
            rows.append(dict(**_evidence(sample), within_training_range=within, angle_residuals_deci_degree=error))
        return dict(count=len(samples), evaluated_count=sum(row['within_training_range'] for row in rows),
                    within_training_range=all(row['within_training_range'] for row in rows),
                    angle_rmse_deci_degree=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                    angle_max_abs_deci_degree=max(map(abs, errors)) if errors else None, samples=rows)

    candidate = _candidate(binding, ranges)
    candidate.update(aperture_knots_m=widths.tolist(), angle_knots=knots, channel_directions=copy.deepcopy(directions),
                     unchanged_channels=sorted(unchanged), angle_unit='0.1_degree',
                     command_domain='rh56h1_angle_0_1_degree', interpolation='piecewise_linear_no_extrapolation',
                     safe_intersection_deci_degree=[list(pair) for pair in ANGLE_LIMITS])
    query_depth = payload.get('query_depth_m')
    if query_depth is not None:
        query_depth = _number(query_depth, 'query depth')
        if not ranges['depth_m'][0] <= query_depth <= ranges['depth_m'][1]:
            raise ValueError('query depth outside trained applicability range')
    queries = [dict(aperture_m=_number(width, 'query aperture'), angles=predict(width),
                    depth_m=query_depth, depth_applicability='unspecified' if query_depth is None else 'within_training_range',
                    unchanged_channels=sorted(unchanged), execution_allowed=False)
               for width in payload.get('query_apertures_m', [])]
    blockers = ['offline_only', 'physical_aperture_contact_unverified', 'independent_physical_validation_required']
    if any(row['provenance'] == 'synthetic' for row in train + holdout):
        blockers.append('contains_synthetic_evidence')
    return dict(schema_version=1, kind='hand_profile_candidate', candidate=candidate,
                training=residuals(train), holdout=residuals(holdout), queries=queries,
                method='weighted_isotonic_piecewise_linear', blockers=blockers, execution_allowed=False)
