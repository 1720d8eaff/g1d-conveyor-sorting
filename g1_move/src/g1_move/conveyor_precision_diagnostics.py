"""After-motion analysis of optional conveyor precision evidence.

Visible centroids, fitted geometric centers and physical contact are different
references. Nothing in this module produces a motion target or authorizes a
grasp. Camera times retain the existing board-receipt semantics.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math

import numpy as np

from .conveyor_camera_pose import camera_pose_for_frame
from .conveyor_cube_localization import NETWORK_MODE, CUBE_MODE
from .conveyor_online_visual import LockedVisualCorrection, observe_latest_locked_frame


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return point if point.shape == (3,) and np.isfinite(point).all() else None


def _geometry(shadow, identity, transform):
    """Only transform an independently supported, exactly same-frame fit."""
    if not isinstance(shadow, dict) or shadow.get('status') != 'available':
        return None, 'geometry_unavailable'
    if any(shadow.get(key) != value for key, value in identity.items()):
        return None, 'geometry_frame_identity_mismatch'
    if (shadow.get('diagnostic_only') is not True
            or shadow.get('full_footprint_within_observed_hull') is not True
            or shadow.get('frame_id') != 'color_optical_frame'):
        return None, 'unsupported_geometry_evidence'
    center = _point(shadow.get('geometric_center_camera_m'))
    if center is None:
        return None, 'invalid_geometry_center'
    return transform[:3, :3]@center+transform[:3, 3], 'available'


def _geometry_anchor(events, locked):
    """Never substitute a nearby frame or a visible centroid for this anchor."""
    identity = {key: locked[key] for key in ('source_session', 'camera_serial')}
    identity['seq'] = locked['latest_seq']
    for event in reversed(events):
        if (event.get('event') != 'planning_vision_update'
                or event.get('seq') != identity['seq']
                or event.get('source_board_s') != locked['source_board_s']):
            continue
        try:
            from .conveyor_camera_pose import rigid_transform
            transform = rigid_transform(event.get('T_agv_camera'))
        except (TypeError, ValueError):
            continue
        center, reason = _geometry(event.get('cube_geometry_shadow'), identity, transform)
        if center is not None:
            return dict(center_agv_m=center.tolist(), source_board_s=locked['source_board_s'],
                        seq=identity['seq'], reference='same_lock_frame_fitted_geometric_center')
    return None


def analyze_precision_shadow(frames, *, stats, locked, events, model, mount):
    """Analyze already captured JSON/feedback after the writer has ended.

    Results are camera-based diagnostic estimates, not independent ground truth.
    In particular, geometry-minus-centroid is a definition difference; only a
    geometric anchor from the very same lock frame permits a geometry drift.
    """
    correction = LockedVisualCorrection(
        session=locked['source_session'], camera_serial=locked['camera_serial'],
        locked_center_agv_m=locked['center_agv_m'],
        locked_velocity_agv_m_s=locked['velocity_agv_m_s'],
        locked_source_board_s=locked['source_board_s'], locked_seq=locked['latest_seq'],
        localization_mode=locked.get('localization_mode', NETWORK_MODE))
    if locked.get('center_definition', correction.center_definition) != correction.center_definition:
        raise ValueError('Locked center definition does not match its localization mode')
    anchor = _geometry_anchor(events, locked)
    closes = [row for row in events if row.get('event') == 'close_sent']
    close = closes[-1] if closes else {}
    close_s = close.get('close_precommand_board_sample_s')
    if not _number(close_s):
        close_s = None
    close_host_s = close.get('close_command_invoked_host_monotonic_s')
    rows, reasons = [], Counter()
    last_before_close = None
    for packet, live in frames:
        row = dict(observe_latest_locked_frame(packet, live=live, model=model,
                                               mount=mount, correction=correction))
        row.update(applied_to_motion=False, physical_geometry_verified=False,
                   persistent_object_identity_verified=False,
                   visible_reference=('visible_centroid_minus_locked_visible_centroid'
                       if correction.localization_mode == NETWORK_MODE else None),
                   active_reference=('cube_geometric_center_minus_locked_cube_geometric_center'
                       if correction.localization_mode == CUBE_MODE
                       else 'visible_centroid_minus_locked_visible_centroid'),
                   board_sample_s=live.get('sample_monotonic'))
        stamp = row.get('source_board_s')
        row['relative_to_close_s'] = (stamp-close_s if _number(stamp) and close_s is not None else None)
        row['geometry_status'] = 'not_evaluated_without_valid_visual_association'
        if row.get('accepted'):
            try:
                camera, _, _ = camera_pose_for_frame(model, live, stamp, mount)
                metadata, measurement = packet['metadata'], packet['measurement']
                identity = {key: metadata[key] for key in ('source_session', 'camera_serial', 'seq')}
                shadow = (measurement.get('region_observation') or {}).get('cube_geometry_shadow')
                center, reason = _geometry(shadow, identity, camera)
                row['geometry_status'] = reason
                if center is not None:
                    row['geometric_center_agv_m'] = center.tolist()
                    if correction.localization_mode == NETWORK_MODE:
                        visible = np.asarray(row['center_agv_m'])
                    else:
                        visible_camera = _point(measurement.get('target_camera_m'))
                        visible = (camera[:3, :3]@visible_camera+camera[:3, 3]
                                   if visible_camera is not None else None)
                    if visible is not None:
                        row['visible_centroid_agv_m'] = visible.tolist()
                        row['geometric_minus_visible_m'] = (center-visible).tolist()
                        row['geometry_difference_semantics'] = 'different_position_definitions_not_tracking_error'
                    if anchor is not None:
                        predicted = np.asarray(anchor['center_agv_m'])+correction.velocity*(stamp-anchor['source_board_s'])
                        drift = center-predicted
                        row.update(geometric_anchor_residual_agv_m=drift.tolist(),
                                   geometric_anchor_along_residual_m=float(drift[:2]@correction.direction),
                                   geometric_anchor_reference='same_definition_at_lock_with_locked_velocity')
                else:
                    reasons['geometry:'+reason] += 1
            except Exception as exc:
                row.update(geometry_status='analysis_error', geometry_error=f'{type(exc).__name__}: {exc}')
                reasons['geometry:analysis_error'] += 1
            # A post-CLOSE image must never masquerade as online evidence that
            # was available for deciding CLOSE. Require both clock domains.
            received = packet.get('received_local_monotonic_s')
            sampled = (packet.get('precision_shadow') or {}).get('sampled_host_monotonic_s')
            paired = live.get('sample_monotonic')
            before = (close_s is not None and _number(paired) and stamp <= paired <= close_s
                      and _number(received) and _number(sampled) and _number(close_host_s)
                      and received <= close_host_s and sampled <= close_host_s)
            row['paired_and_received_before_close'] = before
            if before:
                last_before_close = deepcopy(row)
        else:
            reasons['visual:'+str(row.get('reason', 'unknown'))] += 1
        rows.append(row)
    last_age = (close_s-last_before_close['source_board_s'] if last_before_close is not None else None)
    return dict(schema_version=1, status='recorded' if rows else 'no_paired_frames',
                applied_to_motion=False, physical_grasp_verified=False,
                physical_contact_position_available=False,
                persistent_object_identity_verified=False,
                time_semantics='board_receipt_not_exposure',
                localization_mode=correction.localization_mode,
                active_target_definition=correction.center_definition,
                locked_trajectory=deepcopy(locked), sampler=deepcopy(stats),
                geometric_anchor=anchor, geometry_anchor_available=anchor is not None,
                close_precommand_board_sample_s=close_s,
                last_observation_paired_before_close=last_before_close,
                last_observation_age_at_close_s=last_age,
                observation_covers_close=last_age is not None and 0. <= last_age <= .7,
                close_reference='board_sample_before_CLOSE_not_finger_contact',
                analysis_reasons=dict(reasons), observations=rows)
