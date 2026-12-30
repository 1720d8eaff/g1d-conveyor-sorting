"""Display-only optical/torso directions from the existing camera mounting.

This is a corner orientation guide, not an object overlay or AGV base pose.
It never reads joint feedback, and never changes calibration or control data.
"""
from pathlib import Path

from .conveyor_camera_pose import rigid_transform
from .perception_io import read_calibration


def read_display_calibration():
    return read_calibration(Path(__file__).resolve().parents[2]/'config/grasp_calibration.json')


def coordinate_axes_view(observation, calibration=None, base_torso=None):
    """Bind a direction basis to the image identity without inferring base pose."""
    current = observation.get('available') is True and observation.get('current') is True
    result = dict(available=current, sample_id=observation.get('sample_id'),
        camera_serial=observation.get('camera_serial'), projection_frame='camera_optical_frame',
        torso_frame='torso_link', torso_available=False, rotation_camera_from_torso=None,
        base_frame='AGV_link', base_available=False, rotation_camera_from_base=None,
        calibration_status=None, display_only=True, direction_guide=True,
        reason='calibration_unavailable' if current else 'frame_unavailable')
    if not current or not isinstance(calibration, dict):
        return result
    serial = calibration.get('camera_serial')
    if not isinstance(serial, str) or not serial or serial != result['camera_serial']:
        result['reason'] = 'camera_serial_mismatch'
        return result
    try:
        mounting = rigid_transform(calibration['T_torso_camera'])
    except (ValueError, TypeError, KeyError):
        result['reason'] = 'invalid_camera_mount'
        return result
    status = calibration.get('camera_status')
    result.update(torso_available=True, rotation_camera_from_torso=mounting[:3, :3].T.tolist(),
        calibration_status=status if isinstance(status, str) else 'unverified', reason='ready')
    if base_torso is not None:
        try:
            pose, evidence = base_torso
            torso = rigid_transform(pose)
            if evidence.get('time_semantics') != 'board_receipt_not_exposure':
                raise ValueError('Unmatched base orientation')
            result.update(base_available=True,
                rotation_camera_from_base=(torso[:3, :3]@mounting[:3, :3]).T.tolist(),
                base_pose_evidence=dict(evidence))
        except (ValueError, TypeError, KeyError, AttributeError):
            result['base_reason'] = 'base_pose_unavailable'
    return result
