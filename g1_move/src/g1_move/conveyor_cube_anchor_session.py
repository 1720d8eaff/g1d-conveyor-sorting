"""Bind the optional cube-anchor preview to one saved confirmation frame.

This reads no devices and never edits a track, candidate, or execution setting.
The held-pose transform used by the existing static route remains separate
from the frame-paired transform collected only for the alignment experiment.
"""
from __future__ import annotations

from .conveyor_cube_anchor_preview import build_cube_anchor_preview


def confirmed_cube_anchor_preview(target, request, track, *, candidates, T_agv_torso):
    """Select exact-frame evidence; missing evidence does not reject a grasp."""
    def unavailable(reason):
        return dict(schema_version=1, status='unavailable', reason=reason,
                    applied_to_motion=False, execution_allowed=False,
                    physical_calibration_verified=False)

    if not all(isinstance(value, dict) for value in (target, request, track)):
        return unavailable('invalid_confirmation_records')
    identity = {key: request.get(key) for key in ('source_session', 'camera_serial', 'seq')}
    if any(track.get(key) != identity[key] for key in ('source_session', 'camera_serial')):
        return unavailable('confirmation_session_mismatch')
    samples = track.get('samples')
    if not isinstance(samples, list):
        return unavailable('confirmation_samples_missing')
    matched = [row for row in samples if isinstance(row, dict)
               and all(row.get(key) == value for key, value in identity.items())]
    if len(matched) != 1:
        return unavailable('confirmation_frame_not_unique')
    sample = matched[0]
    paired = sample.get('diagnostic_frame_pose')
    if not isinstance(paired, dict) or paired.get('status') != 'available':
        return unavailable('confirmation_frame_pose_unavailable')
    evidence = paired.get('camera_pose_evidence')
    if not isinstance(evidence, dict):
        return unavailable('confirmation_pose_evidence_missing')
    # Do not manufacture a same-frame claim from a neighbouring frame or from
    # the static held pose. The collector must supply the explicit binding.
    if (evidence.get('same_frame_bound') is not True
            or any(evidence.get(key) != value for key, value in identity.items())
            or evidence.get('frame_receipt_monotonic_s') != sample.get('board_received_monotonic_s')
            or evidence.get('time_semantics') != 'board_receipt_not_exposure'):
        return unavailable('confirmation_pose_binding_mismatch')
    return build_cube_anchor_preview(target, request,
        T_agv_torso=paired.get('T_base_torso_at_frame'),
        transform_evidence=evidence, candidates=candidates,
        candidate_T_agv_torso=T_agv_torso)
