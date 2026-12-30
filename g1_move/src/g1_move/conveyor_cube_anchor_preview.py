"""Pure, non-executable comparison of network origins and a same-frame cube.

Inputs are historical/runtime snapshots supplied by the caller. This module
never loads calibration, fits geometry, reads devices, or authorizes motion.
The existing candidate already includes its tool mapping, bias and taught pose;
those corrections are inferred once, never applied for a second time.
"""
from __future__ import annotations

import json
import math

import numpy as np


class _Unavailable(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def _require(condition, code, message):
    if not condition:
        raise _Unavailable(code, message)


def _array(value, shape, name):
    try:
        result = np.asarray(value)
        if result.shape != shape or result.dtype.kind not in 'iuf':
            raise ValueError('shape or numeric type')
        result = result.astype(float, copy=True)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite values')
        return result
    except (TypeError, ValueError, OverflowError) as exc:
        raise _Unavailable('invalid_'+name, name+' must contain finite numeric values') from exc


def _rotation(value, name):
    result = _array(value, (3, 3), name)
    _require(np.allclose(result.T@result, np.eye(3), atol=1e-6, rtol=0.)
             and abs(float(np.linalg.det(result))-1.) <= 1e-6,
             'invalid_'+name, name+' must be a proper rotation')
    return result


def _transform(value, name):
    result = _array(value, (4, 4), name)
    _rotation(result[:3, :3], name+'_rotation')
    _require(np.allclose(result[3], [0., 0., 0., 1.], atol=1e-9, rtol=0.),
             'invalid_'+name, name+' must be a homogeneous rigid transform')
    return result


def _identity(value, name):
    _require(isinstance(value, dict), 'invalid_'+name, name+' must be an object')
    session, camera, seq = (value.get(k) for k in ('source_session', 'camera_serial', 'seq'))
    _require(all(isinstance(v, str) and v.strip() for v in (session, camera))
             and type(seq) is int and seq >= 0,
             'invalid_'+name+'_identity', name+' requires camera/session/nonnegative integer seq')
    if 'sample_id' in value:
        _require(value['sample_id'] == f'{session}:{seq}', 'sample_id_mismatch',
                 name+' sample_id does not match its source identity')
    return session, camera, seq


def _copy_evidence(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError('Evidence must be JSON data')
    return json.loads(json.dumps(value, default=convert, allow_nan=False))


def _point(transform, position):
    return transform[:3, :3]@position+transform[:3, 3]


def build_cube_anchor_preview(target, request, *, T_agv_torso,
                              transform_evidence, candidates,
                              candidate_T_agv_torso=None):
    """Compare fixed-pose candidates with a cube anchor, without returning plans.

    ``target``/``request`` use the saved real AnyGrasp schemas. Geometry is read
    ONLY from request.region_observation.cube_geometry_shadow. Frame identity
    must agree with target and geometry. ``transform_evidence`` must bind that
    same identity with same_frame_bound=True and explicitly declare
    time_semantics='board_receipt_not_exposure'. This verifies the declared
    binding, not the calibration or the actual camera exposure timestamp.

    ``candidates`` are already mapped AGV TCP candidates AFTER bias and taught
    R/Z. Their original origins come from target.planning_candidates[id].
    pose_adaptation.T_torso_effective_grasp. Their inferred XY offset and fixed
    R/Z must agree; Z offsets need not agree because network heights vary.

    ``candidate_T_agv_torso`` is the transform that actually produced active
    candidates (e.g. the legacy static held-pose transform). If omitted it is
    T_agv_torso. Cube geometry always uses the paired T_agv_torso. The output
    splits the preview change into center-definition and transform differences.
    No timestamps, identity, geometry, calibration, or offsets are filled from
    another frame. Missing or inconsistent evidence returns unavailable.
    """
    result = dict(schema_version=1, artifact_type='cube_anchor_preview',
        status='unavailable', diagnostic_only=True, execution_allowed=False,
        applied_to_motion=False, active_target_unchanged=True,
        physical_calibration_verified=False, physical_grasp_verified=False,
        hardware_commands_sent=0, frame_id='AGV_link', tcp_link='left_grasp_tcp',
        comparisons=[])
    try:
        identity = _identity(request, 'request')
        _require(_identity(target, 'target') == identity, 'frame_identity_mismatch',
                 'Target and request must identify the same frame')
        _require(target.get('status') == request.get('status') == 'ready',
                 'source_not_ready', 'Target and request must both be ready')
        if target.get('request_id') is not None and request.get('request_id') is not None:
            _require(target['request_id'] == request['request_id'], 'request_id_mismatch',
                     'Target and request refer to different requests')
        _require(target.get('pose_mapping_strategy') == 'taught_reference_se3',
                 'unsupported_pose_mapping', 'Preview requires the saved effective grasp-origin mapping')
        _require(_identity(transform_evidence, 'transform_evidence') == identity,
                 'transform_frame_identity_mismatch', 'Transform must bind the geometry source frame')
        _require(transform_evidence.get('same_frame_bound') is True,
                 'transform_not_frame_bound', 'A held/current pose cannot imply a paired frame pose')
        _require(transform_evidence.get('time_semantics') == 'board_receipt_not_exposure',
                 'unsupported_transform_time_semantics', 'Declare board receipt timing, not exposure synchronization')
        evidence = _copy_evidence(transform_evidence)
        paired = _transform(T_agv_torso, 'T_agv_torso')
        active = (paired.copy() if candidate_T_agv_torso is None else
                  _transform(candidate_T_agv_torso, 'candidate_T_agv_torso'))
        mount = _transform(request.get('T_torso_camera'), 'T_torso_camera')
        region = request.get('region_observation')
        _require(isinstance(region, dict) and region.get('accepted') is True,
                 'region_not_accepted', 'Same-frame target-local support must be accepted')
        geometry = region.get('cube_geometry_shadow')
        _require(isinstance(geometry, dict), 'geometry_missing', 'Request has no same-frame cube geometry')
        _require(_identity(geometry, 'geometry') == identity, 'geometry_frame_identity_mismatch',
                 'Cube geometry must identify the same source frame')
        _require(geometry.get('status') == 'available', 'geometry_unavailable',
                 'Cube fit is unavailable; no visible-centroid fallback is supported')
        from .conveyor_cube_shadow import support_evidence_accepted
        _require(support_evidence_accepted(geometry),
                 'geometry_support_unverified', 'Cube requires observed or bounded local support evidence')
        _require(geometry.get('frame_id') == 'color_optical_frame'
                 and geometry.get('position_definition') == 'cube_geometric_center_shadow_not_active_target',
                 'geometry_definition_mismatch', 'Expected the saved camera-frame geometric cube center')
        center_camera = _array(geometry.get('geometric_center_camera_m'), (3,), 'geometry_center')
        _require(center_camera[2] > 0., 'geometry_behind_camera', 'Camera-frame cube depth must be positive')
        # When the target carries a copied geometry record, it cannot contradict
        # the authoritative request. Never use that copy to fill a missing fit.
        target_region = target.get('region_observation')
        if target_region is not None:
            _require(isinstance(target_region, dict) and target_region.get('accepted') is True,
                     'target_region_not_accepted', 'Target-local support contradicts request')
            copied = target_region.get('cube_geometry_shadow')
            if copied is not None:
                _require(_identity(copied, 'target_geometry') == identity,
                         'target_geometry_identity_mismatch', 'Copied target geometry identifies another frame')
                _require(copied.get('status') == 'available'
                         and support_evidence_accepted(copied)
                         and copied.get('frame_id') == geometry['frame_id']
                         and copied.get('position_definition') == geometry['position_definition']
                         and np.allclose(_array(copied.get('geometric_center_camera_m'), (3,),
                                                'target_geometry_center'), center_camera, atol=1e-9, rtol=0.),
                         'target_geometry_mismatch', 'Copied target geometry contradicts request')
        center_agv = _point(paired@mount, center_camera)
        source_rows = target.get('planning_candidates')
        _require(isinstance(source_rows, list) and source_rows,
                 'source_candidates_missing', 'Saved effective grasp origins are required')
        by_id = {}
        for row in source_rows:
            _require(isinstance(row, dict) and type(row.get('id')) is int,
                     'invalid_source_candidate', 'Source candidates need integer IDs')
            _require(row['id'] not in by_id, 'duplicate_source_candidate_id', 'Source candidate IDs must be unique')
            by_id[row['id']] = row
        _require(isinstance(candidates, list) and candidates, 'active_candidates_missing',
                 'Already mapped and fixed-pose candidates are required')
        comparisons, ids, reference = [], set(), None
        for row in candidates:
            _require(isinstance(row, dict) and type(row.get('id')) is int,
                     'invalid_active_candidate', 'Active candidates need integer IDs')
            candidate_id = row['id']
            _require(candidate_id not in ids, 'duplicate_active_candidate_id', 'Active candidate IDs must be unique')
            ids.add(candidate_id)
            _require(candidate_id in by_id, 'source_candidate_missing', 'Active candidate has no matching origin')
            adaptation = by_id[candidate_id].get('pose_adaptation')
            _require(isinstance(adaptation, dict), 'effective_grasp_missing', 'Saved effective grasp pose is required')
            effective = _transform(adaptation.get('T_torso_effective_grasp'), 'effective_grasp')
            position = _array(row.get('position_m'), (3,), 'active_tcp')
            rotation = _rotation(row.get('rotation'), 'active_tcp_rotation')
            raw_active = _point(active, effective[:3, 3])
            raw_paired = _point(paired, effective[:3, 3])
            offset_xy = position[:2]-raw_active[:2]
            if reference is None:
                reference = (offset_xy.copy(), position[2], rotation.copy())
            else:
                _require(np.allclose(offset_xy, reference[0], atol=1e-6, rtol=0.),
                         'inconsistent_active_xy_offset', 'Candidates do not share a fixed effective XY offset')
                _require(abs(float(position[2]-reference[1])) <= 1e-9
                         and np.allclose(rotation, reference[2], atol=1e-6, rtol=0.),
                         'inconsistent_fixed_pose', 'Candidates must already share taught R and Z')
            preview = position.copy()
            preview[:2] = center_agv[:2]+offset_xy
            comparisons.append(dict(candidate_id=candidate_id,
                active_tcp_agv_m=position.tolist(), cube_preview_tcp_agv_m=preview.tolist(),
                retained_rotation_agv=rotation.tolist(), retained_tcp_z_m=float(position[2]),
                active_network_origin_agv_m=raw_active.tolist(), paired_network_origin_agv_m=raw_paired.tolist(),
                inferred_active_offset_agv_xy_m=offset_xy.tolist(),
                center_definition_delta_agv_m=(center_agv-raw_paired).tolist(),
                transform_delta_agv_m=(raw_paired-raw_active).tolist(),
                preview_minus_active_tcp_agv_m=(preview-position).tolist()))
        relative = paired[:3, :3]@active[:3, :3].T
        result.update(status='available', reason_code='same_frame_cube_anchor_preview',
            reason='Uncalibrated comparison only; active motion target unchanged',
            source_identity=dict(zip(('source_session', 'camera_serial', 'seq'), identity)),
            request_id=request.get('request_id'), transform_evidence=evidence,
            T_agv_torso=paired.tolist(), candidate_T_agv_torso=active.tolist(),
            T_agv_camera=(paired@mount).tolist(), cube_center_camera_m=center_camera.tolist(),
            cube_center_agv_m=center_agv.tolist(), active_offset_agv_xy_m=reference[0].tolist(),
            offset_semantics='existing_candidate_tool_mapping_and_bias_included_once_not_calibrated',
            transform_comparison=dict(same_transform=bool(np.allclose(paired, active, atol=1e-9, rtol=0.)),
                translation_delta_m=(paired[:3, 3]-active[:3, 3]).tolist(),
                rotation_delta_rad=math.acos(float(np.clip((np.trace(relative)-1.)/2., -1., 1.)))),
            delta_semantics='Preview XY change includes center-definition and transform changes; Z and R are retained',
            source_binding_verified=True, physical_frame_pose_verified=False,
            comparisons=comparisons)
    except _Unavailable as exc:
        result.update(reason_code=exc.code, reason=str(exc))
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        result.update(reason_code='invalid_preview_input', reason=str(exc))
    return result
