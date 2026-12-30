"""Offline, review-only cube-to-TCP XY reference calculations.

There is no device, filesystem, configuration or execution interface here. A
draft remains disabled even when its observations are consistent. Operator
confirmation and URDF FK are evidence inputs, not independent measurements of
the physical enclosure centre or a general camera/tool calibration.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math

import numpy as np


CENTER_DEFINITION = 'cube_geometric_center'
MAX_SAMPLE_AGE_S = .7  # Existing vision freshness ceiling; offline evidence only.
MIN_STATIC_SPAN_S = .35
_IDENTITY = ('frame_id', 'tcp_link', 'center_definition', 'camera_serial',
             'source_session', 'board_clock_id', 'recognition_roi', 'object_width_m')


def _json_copy(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError('Evidence must contain JSON values')
    try:
        return json.loads(json.dumps(value, default=convert, allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Evidence must be finite JSON data') from exc


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name+' must be finite')
    return float(value)


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name+' must be nonempty')
    return value


def _vector(value, size, name):
    result = np.asarray(value)
    if result.shape != (size,) or result.dtype.kind not in 'iuf':
        raise ValueError(name+' has invalid shape or numeric type')
    result = result.astype(float)
    if not np.isfinite(result).all():
        raise ValueError(name+' must be finite')
    return result


def _rotation(value):
    result = np.asarray(value)
    if (result.shape != (3, 3) or result.dtype.kind not in 'iuf'
            or not np.isfinite(result).all()
            or not np.allclose(result.T@result, np.eye(3), atol=1e-6, rtol=0.)
            or abs(float(np.linalg.det(result))-1.) > 1e-6):
        raise ValueError('tcp_rotation_agv must be SO(3)')
    return result.astype(float)


def _context(value):
    result = _json_copy(value)
    if not isinstance(result, dict):
        raise ValueError('context must be an object')
    for key, expected in (('frame_id', 'AGV_link'), ('tcp_link', 'left_grasp_tcp'),
                          ('center_definition', CENTER_DEFINITION)):
        if result.get(key) != expected:
            raise ValueError('context '+key+' mismatch')
    for key in ('camera_serial', 'source_session', 'board_clock_id',
                'camera_mount_reference', 'urdf_reference', 'taught_profile_reference'):
        _text(result.get(key), key)
    if not isinstance(result.get('recognition_roi'), dict) or not result['recognition_roi']:
        raise ValueError('recognition_roi must explicitly identify the observation region')
    if _number(result.get('object_width_m'), 'object_width_m') <= 0.:
        raise ValueError('object_width_m must be positive')
    _vector(result.get('recorded_bias_agv_xy_m'), 2, 'recorded_bias_agv_xy_m')
    taught = result.get('taught_profile')
    if not isinstance(taught, dict):
        raise ValueError('taught_profile snapshot is required')
    for key in ('frame_id', 'tcp_link'):
        if key in taught and taught[key] != result[key]:
            raise ValueError('taught_profile '+key+' mismatch')
    _number(taught.get('height_m'), 'taught height')
    _rotation(taught.get('rotation'))
    return result


def _review_sample(sample, context):
    reasons = []
    if not isinstance(sample, dict):
        return ['sample must be an object']
    for key in _IDENTITY:
        if sample.get(key) != context[key]:
            reasons.append(key+'_mismatch')
    for key in ('operator_static_confirmed', 'operator_enclosure_center_confirmed'):
        if sample.get(key) is not True:
            reasons.append(key+'_missing')
    try:
        _text(sample.get('placement_id'), 'placement_id')
        if sample.get('workspace_zone') not in ('near', 'middle', 'far'):
            raise ValueError('workspace_zone must be near, middle or far')
        if type(sample.get('seq')) is not int or sample['seq'] < 0:
            raise ValueError('seq must be a nonnegative integer')
        if sample.get('sample_id') != f"{sample.get('source_session')}:{sample['seq']}":
            raise ValueError('sample_id mismatch')
        age = _number(sample.get('source_frame_age_s'), 'source_frame_age_s')
        stamp = _number(sample.get('board_received_monotonic_s'), 'board_received_monotonic_s')
        feedback = _number(sample.get('tcp_feedback_monotonic_s'), 'tcp_feedback_monotonic_s')
        if not 0. <= age <= MAX_SAMPLE_AGE_S:
            raise ValueError('source_frame_stale_or_future')
        if stamp < 0. or not 0. <= feedback-stamp <= MAX_SAMPLE_AGE_S:
            raise ValueError('tcp_feedback_not_freshly_paired')
        _vector(sample.get('object_center_agv_m'), 3, 'object_center_agv_m')
        _vector(sample.get('tcp_position_agv_m'), 3, 'tcp_position_agv_m')
        _rotation(sample.get('tcp_rotation_agv'))
        evidence = sample.get('evidence_paths')
        if not isinstance(evidence, list) or not evidence:
            raise ValueError('evidence_paths are required')
        for path in evidence:
            _text(path, 'evidence path')
    except (ValueError, TypeError) as exc:
        reasons.append(str(exc))
    return reasons


def _spread(values):
    values = np.asarray(values, dtype=float)
    median = np.median(values, axis=0)
    residual = values-median
    return dict(median_m=median.tolist(), range_m=np.ptp(values, axis=0).tolist(),
                mad_m=np.median(np.abs(residual), axis=0).tolist(),
                max_norm_residual_m=float(np.max(np.linalg.norm(residual, axis=1))))


def build_reference_draft(samples, context):
    """Review recorded static placements without reading or approving hardware.

    Each sample explicitly binds its camera, session, board boot, ROI, width,
    centre definition, timestamps and operator confirmations to ``context``.
    Input must be finite JSON data. Invalid/mismatched/unconfirmed samples stay
    in the draft with exclusion reasons and never contribute to the estimate.
    An independent ``placement_id`` is an operator label, not verified truth.
    Within each placement the median offset gets ONE vote, regardless of frame
    count; near/far comparison is diagnostic and has no new motion threshold.

    Samples contain the context identity fields plus placement_id,
    workspace_zone, seq, sample_id, source_frame_age_s,
    board_received_monotonic_s, tcp_feedback_monotonic_s,
    operator_static_confirmed, operator_enclosure_center_confirmed,
    object_center_agv_m, tcp_position_agv_m, tcp_rotation_agv, evidence_paths.
    Context additionally names camera_mount_reference, urdf_reference,
    taught_profile_reference, a taught_profile snapshot, and
    recorded_bias_agv_xy_m (X forward, Y left). A zero software speed NEVER
    confirms that the operator has physically paused the conveyor.
    """
    context = _context(context)
    samples = _json_copy(samples)
    if not isinstance(samples, list):
        raise ValueError('samples must be a list')
    reviews, groups, seen = [], {}, set()
    for index, sample in enumerate(samples):
        reasons = _review_sample(sample, context)
        if not reasons:
            key = (sample['source_session'], sample['camera_serial'], sample['seq'])
            if key in seen:
                reasons.append('duplicate_source_frame')
            seen.add(key)
        review = dict(sample_index=index, included_in_draft_estimate=not reasons,
                      calibration_verified=False, reasons=reasons)
        reviews.append(review)
        if not reasons:
            groups.setdefault(sample['placement_id'], []).append((index, sample))

    placements = []
    for placement_id, entries in groups.items():
        if len({row['workspace_zone'] for _, row in entries}) != 1:
            for index, _ in entries:
                reviews[index].update(included_in_draft_estimate=False,
                                      reasons=['placement_zone_conflict'])
            continue
        ordered = sorted(entries, key=lambda item: item[1]['board_received_monotonic_s'])
        kept, last_stamp, last_seq = [], -float('inf'), -1
        for index, row in ordered:
            if row['board_received_monotonic_s'] <= last_stamp or row['seq'] <= last_seq:
                reviews[index].update(included_in_draft_estimate=False,
                                      reasons=['nonadvancing_source_frame'])
                continue
            kept.append(row)
            last_stamp, last_seq = row['board_received_monotonic_s'], row['seq']
        centers = np.array([row['object_center_agv_m'] for row in kept])
        positions = np.array([row['tcp_position_agv_m'] for row in kept])
        offsets = positions[:, :2]-centers[:, :2]
        span = kept[-1]['board_received_monotonic_s']-kept[0]['board_received_monotonic_s']
        taught = np.asarray(context['taught_profile']['rotation'])
        angle = [math.acos(float(np.clip((np.trace(taught.T@np.asarray(row['tcp_rotation_agv']))-1.)/2., -1., 1.)))
                 for row in kept]
        placements.append(dict(placement_id=placement_id, workspace_zone=kept[0]['workspace_zone'],
            sample_count=len(kept), observation_span_s=span,
            three_fresh_frames_over_static_span=len(kept) >= 3 and span >= MIN_STATIC_SPAN_S-1e-9,
            object_center=_spread(centers), tcp_position=_spread(positions),
            tcp_minus_object_xy=_spread(offsets),
            max_taught_rotation_difference_rad=max(angle),
            max_taught_height_difference_m=float(np.max(np.abs(
                positions[:, 2]-context['taught_profile']['height_m'])))))

    aggregate = _spread([row['tcp_minus_object_xy']['median_m'] for row in placements]) if placements else None
    zones = {}
    for zone in ('near', 'middle', 'far'):
        selected = [row for row in placements if row['workspace_zone'] == zone]
        zones[zone] = dict(independent_placement_count=len(selected),
            offset_xy=_spread([row['tcp_minus_object_xy']['median_m'] for row in selected]) if selected else None,
            median_object_x_m=float(np.median([row['object_center']['median_m'][0] for row in selected])) if selected else None)
    near_far = dict(available=False, far_minus_near_offset_xy_m=None,
                    far_minus_near_object_x_m=None, labels_consistent_with_agv_x=False)
    if zones['near']['offset_xy'] and zones['far']['offset_xy']:
        separation = zones['far']['median_object_x_m']-zones['near']['median_object_x_m']
        near_far.update(available=True, labels_consistent_with_agv_x=separation > 0.,
            far_minus_near_object_x_m=separation,
            far_minus_near_offset_xy_m=(np.array(zones['far']['offset_xy']['median_m'])
                                      -np.array(zones['near']['offset_xy']['median_m'])).tolist())
    return dict(schema_version=1, artifact_type='offline_cube_xy_reference_draft',
        enabled=False, status='draft', execution_allowed=False, hardware_commands_sent=0,
        physical_calibration_verified=False, context=context, samples=samples,
        sample_review=reviews, placements=placements,
        estimate_tcp_minus_object_xy_m=aggregate['median_m'] if aggregate else None,
        summary=dict(included_sample_count=sum(row['included_in_draft_estimate'] for row in reviews),
            excluded_sample_count=sum(not row['included_in_draft_estimate'] for row in reviews),
            independent_placement_count=len(placements), equal_weight_per_placement=True,
            three_independent_placements_available=len(placements) >= 3,
            all_placements_have_temporal_support=bool(placements) and all(
                row['three_fresh_frames_over_static_span'] for row in placements),
            offset_xy_between_placements=aggregate, zones=zones, near_far=near_far),
        evidence_limits=dict(tcp_pose_source='URDF_FK_not_independent_pose_measurement',
            object_center_source='operator_supplied_geometric_estimate_not_ground_truth',
            placement_independence='operator_label_not_independently_verified',
            timestamps='board_receipt_not_exposure', evidence_paths_opened=False,
            physical_enclosure_center_verified=False, general_T_grasp_tcp=False,
            requires_independent_static_review=True, automatic_enable_supported=False))


def validate_reference_draft(draft):
    """Recompute the entire draft; reject activation flags or edited estimates."""
    value = _json_copy(draft)
    if (not isinstance(value, dict) or type(value.get('schema_version')) is not int
            or value.get('schema_version') != 1 or value.get('enabled') is not False
            or value.get('status') != 'draft' or value.get('execution_allowed') is not False
            or value.get('physical_calibration_verified') is not False):
        raise ValueError('Only disabled, unverified reference drafts are supported')
    rebuilt = build_reference_draft(value.get('samples'), value.get('context'))
    if value != rebuilt:
        raise ValueError('Draft statistics or evidence changed; rebuild from samples')
    return rebuilt


def preview_reference_xy(candidates, draft, *, object_center_agv_m,
                         center_definition, current_bias_agv_xy_m):
    """Return a detached offline XY preview; preserve each input Z and rotation.

    The estimated offset already includes the bias in effect during recording.
    Only the CHANGE in bias is added, so that correction cannot be doubled.
    This function accepts a geometric centre explicitly, never a visible
    surface centroid, and provides no active-profile or execution interface.
    """
    record = validate_reference_draft(draft)
    if center_definition != CENTER_DEFINITION:
        raise ValueError('Preview requires the same cube_geometric_center definition')
    if record['estimate_tcp_minus_object_xy_m'] is None:
        raise ValueError('No confirmed static placement is available for preview')
    center = _vector(object_center_agv_m, 3, 'object_center_agv_m')
    bias = _vector(current_bias_agv_xy_m, 2, 'current_bias_agv_xy_m')
    recorded = np.asarray(record['context']['recorded_bias_agv_xy_m'])
    offset = np.asarray(record['estimate_tcp_minus_object_xy_m'])
    target_xy = center[:2]+offset+bias-recorded
    if not isinstance(candidates, list):
        raise ValueError('candidates must be a list')
    output = deepcopy(candidates)
    for row in output:
        if not isinstance(row, dict):
            raise ValueError('candidate must be an object')
        position = _vector(row.get('position_m'), 3, 'candidate position_m')
        _rotation(row.get('rotation'))
        position[:2] = target_xy
        row['position_m'] = position if isinstance(row['position_m'], np.ndarray) else position.tolist()
    return dict(candidates=output, execution_allowed=False, hardware_commands_sent=0,
        physical_calibration_verified=False, preview_only=True,
        applied_xy_m=target_xy.tolist(), bias_delta_agv_xy_m=(bias-recorded).tolist(),
        z_rotation_velocity_unchanged=True, source_status='draft',
        evidence_limits=deepcopy(record['evidence_limits']))
