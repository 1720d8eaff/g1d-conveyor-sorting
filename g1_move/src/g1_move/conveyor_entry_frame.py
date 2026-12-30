"""Resolve a network frame's saved torso pose without reading devices.

Moving confirmation saves this pose before inference can outlive the measured
waist-history window. A later watch heading must not rotate an earlier image.
Older offline replay artifacts do not acquire a same-frame pose by fallback.
"""
import math

from .conveyor_camera_pose import rigid_transform


def resolve_confirmation_torso(track_input, request, current_torso, moving):
    """Return capture-frame AGV->torso for moving, retain static behavior."""
    if not moving:
        return rigid_transform(current_torso)
    if not isinstance(track_input, dict) or not isinstance(request, dict):
        raise ValueError('Moving network frame requires saved confirmation data')
    identity = ('source_session', 'camera_serial')
    if (any(not isinstance(request.get(key), str) or not request[key]
            or track_input.get(key) != request[key] for key in identity)
            or type(request.get('seq')) is not int or request['seq'] < 0
            or track_input.get('confirmation_frame_id') != 'AGV_link'):
        raise ValueError('Moving network frame identity does not match AGV confirmation')
    samples = track_input.get('samples')
    if not isinstance(samples, list):
        raise ValueError('Moving network frame has no saved confirmation samples')
    matches = [row for row in samples if isinstance(row, dict)
               and all(row.get(key) == request[key] for key in identity)
               and type(row.get('seq')) is int and row['seq'] == request['seq']]
    if len(matches) != 1:
        raise ValueError('Moving network frame requires one unique same-frame torso pose')
    sample = matches[0]
    stamp = sample.get('board_received_monotonic_s')
    evidence = sample.get('camera_pose_evidence')
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not isinstance(evidence, dict)
            or evidence.get('frame_receipt_monotonic_s') != stamp
            or evidence.get('method') not in ('measured_receipt', 'interpolated_measured_receipts',
                                             'nearest_measured_receipt')
            or evidence.get('time_semantics') != 'board_receipt_not_exposure'
            or not isinstance(evidence.get('board_clock_id'), str) or not evidence['board_clock_id']):
        raise ValueError('Moving network frame is missing same-frame waist-pose evidence')
    try:
        return rigid_transform(sample['T_base_torso_at_frame'])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('Moving network frame is missing a valid saved torso pose') from exc
