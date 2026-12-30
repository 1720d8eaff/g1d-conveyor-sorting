"""One-time rigid camera-to-torso calibration from measured 3-D correspondences."""
import numpy as np

from .core import finite


def solve_camera_to_torso(camera_points, torso_points):
    camera = finite(camera_points)
    torso = finite(torso_points)
    if camera.shape != torso.shape or camera.ndim != 2 or camera.shape[1] != 3 or len(camera) < 6:
        raise ValueError("at least six paired 3-D calibration points are required")
    centered_camera, centered_torso = camera-camera.mean(axis=0), torso-torso.mean(axis=0)
    singular = np.linalg.svd(centered_camera, compute_uv=False)
    if singular[1] < .04 or singular[0]/singular[1] > 20:
        raise ValueError("calibration points do not span two independent directions")
    u, _, vt = np.linalg.svd(centered_camera.T @ centered_torso)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = torso.mean(axis=0)-rotation @ camera.mean(axis=0)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    errors = np.linalg.norm(camera @ rotation.T+translation-torso, axis=1)
    return matrix, {"points": int(len(camera)),
                    "rms_m": float(np.sqrt(np.mean(errors**2))),
                    "max_error_m": float(np.max(errors)),
                    "point_errors_m": errors.tolist()}
