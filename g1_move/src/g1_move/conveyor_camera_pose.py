"""Match camera receipt time to measured waist history in the same board clock.

The camera remains rigidly mounted on torso_link. Only the base-to-torso
transform changes. These are receipt timestamps, not exposure calibration.
No device access or command generation occurs here.
"""
from __future__ import annotations

import math
import numpy as np

from .joints import WAIST_JOINTS


class FramePoseUnavailable(ValueError):
    """A frame cannot yet be paired with measured waist feedback."""


def rigid_transform(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-7)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-6)):
        raise ValueError('Invalid rigid camera transform')
    return matrix.copy()


def waist_at_frame(live, stamp, *, max_gap_s=.10, nearest_tolerance_s=.02):
    if type(stamp) not in (float, int) or not math.isfinite(stamp):
        raise ValueError('Frame has no finite board receipt timestamp')
    if live.get('waist_feedback_history_available') is not True:
        raise FramePoseUnavailable('waist_feedback_history_unavailable')
    samples = live.get('waist_feedback_history')
    if not isinstance(samples, list) or not samples:
        raise FramePoseUnavailable('waist_feedback_history_empty')
    rows = []
    previous = -float('inf')
    for sample in samples:
        at = sample.get('received_monotonic_s')
        positions = sample.get('positions', {})
        if (type(at) not in (int, float) or not math.isfinite(at) or at <= previous
                or any(type(positions.get(n)) not in (float, int)
                       or not math.isfinite(positions[n]) for n in WAIST_JOINTS)):
            raise ValueError('Invalid measured waist history')
        rows.append((float(at), np.array([positions[n] for n in WAIST_JOINTS])))
        previous = at
    stamps = np.array([row[0] for row in rows])
    after = int(np.searchsorted(stamps, stamp))
    if after < len(rows) and abs(rows[after][0]-stamp) < 1e-9:
        q, method, error = rows[after][1], 'measured_receipt', 0.
    elif 0 < after < len(rows) and rows[after][0]-rows[after-1][0] <= max_gap_s+1e-9:
        left, right = rows[after-1], rows[after]
        fraction = (stamp-left[0])/(right[0]-left[0])
        q = left[1]+fraction*(right[1]-left[1])
        method, error = 'interpolated_measured_receipts', 0.
    else:
        # A camera receipt can be a few milliseconds newer than the last DDS
        # receipt. Bound this sampling mismatch; never extrapolate old poses.
        nearest = min(rows, key=lambda row: abs(row[0]-stamp))
        error = abs(nearest[0]-stamp)
        if error > nearest_tolerance_s+1e-9:
            raise FramePoseUnavailable('camera_frame_outside_measured_waist_history')
        q, method = nearest[1], 'nearest_measured_receipt'
    return dict(zip(WAIST_JOINTS, map(float, q))), dict(
        method=method, frame_receipt_monotonic_s=stamp, receipt_mismatch_s=error,
        time_semantics='board_receipt_not_exposure')


def camera_pose_for_frame(model, live, stamp, mount):
    waist, evidence = waist_at_frame(live, stamp)
    # LowState only contains upper-body joints. Resolve the stationary,
    # measured column reference before FK, or its missing joints become zero.
    positions = {**model._resolve(live['positions']), **waist}
    torso = rigid_transform(model._fk(model._torso_chain, positions))
    camera = torso @ rigid_transform(mount)
    return camera, torso, evidence
