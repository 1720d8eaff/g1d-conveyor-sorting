"""Shared fixed hand attachment correction; no robot control or encoder offsets."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_mount_correction(root):
    config = json.loads((Path(root) / 'config/hand_mount.json').read_text())
    if config.get('schema_version') != 1 or not config.get('revision'):
        raise ValueError('Invalid hand mount correction version')
    if set(config.get('sides', {})) != {'left', 'right'}:
        raise ValueError('Hand mount correction must specify both sides')
    for side in config['sides']:
        correction_transform(config, side)
    return config


def correction_transform(config, side):
    """Rotate about the wrist flange center, NOT the displaced CAD origin."""
    spec = config['sides'][side]
    if spec.get('parent') != side + '_wrist_yaw_link' or spec.get('axis') != 'x':
        raise ValueError('Hand correction must be about its own wrist X axis')
    angle = spec.get('angle_deg')
    if isinstance(angle, bool) or not isinstance(angle, (float, int)) or not math.isfinite(angle):
        raise ValueError('Invalid hand mount angle')
    pivot = np.asarray(spec['pivot_m'], dtype=float)
    if pivot.shape != (3,) or not np.isfinite(pivot).all():
        raise ValueError('Invalid hand mount pivot')
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    result = np.eye(4)
    result[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
    result[:3, 3] = pivot - result[:3, :3] @ pivot
    return result


def correct_transform(matrix, config, side):
    return correction_transform(config, side) @ np.asarray(matrix, dtype=float)
