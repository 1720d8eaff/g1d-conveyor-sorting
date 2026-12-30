"""Pure offline projection onto an explicitly recorded AGV-frame TCP pose.

No record is loaded or enabled by default. Callers supply the measured profile;
this module never reads devices, writes a profile, or authorizes execution.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real

import numpy as np


def _array(value, shape, name):
    try:
        result = np.asarray(value)
        if result.shape != shape or result.dtype.kind not in 'iuf':
            raise ValueError
        result = result.astype(float, copy=True)
        if not np.isfinite(result).all():
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must contain finite numeric values with shape {shape}') from exc
    return result


def _rotation(value, name):
    result = _array(value, (3, 3), name)
    if (not np.allclose(result.T@result, np.eye(3), atol=1e-6, rtol=0.)
            or abs(float(np.linalg.det(result))-1.) > 1e-6):
        raise ValueError(f'{name} must be a proper SO(3) rotation')
    return result


def validate_profile(profile):
    """Return a detached, validated profile, or ``None`` for absent configuration.

    Required fields: integer ``schema_version=1``, ``enabled=True``,
    ``frame_id='AGV_link'``, ``tcp_link='left_grasp_tcp'``, finite ``height_m``,
    3-by-3 ``rotation`` (AGV-from-TCP), and a ``provenance`` dict containing a
    nonempty string ``source``. Additional provenance/record fields are retained.
    Invalid or incomplete supplied records raise ValueError, never fall back.
    """
    if profile is None:
        return None
    if (not isinstance(profile, dict)
            or type(profile.get('schema_version')) is not int
            or profile['schema_version'] != 1 or profile.get('enabled') is not True
            or profile.get('frame_id') != 'AGV_link'
            or profile.get('tcp_link') != 'left_grasp_tcp'):
        raise ValueError('Invalid taught-height schema, enabled flag, frame or TCP')
    height = profile.get('height_m')
    if isinstance(height, bool) or not isinstance(height, Real) or not math.isfinite(height):
        raise ValueError('Taught height_m must be finite')
    rotation = _rotation(profile.get('rotation'), 'Taught rotation')
    provenance = profile.get('provenance')
    if (not isinstance(provenance, dict)
            or not isinstance(provenance.get('source'), str)
            or not provenance['source'].strip()):
        raise ValueError('Taught profile requires provenance with a nonempty source')
    result = deepcopy(profile)
    result.update(height_m=float(height), rotation=rotation.tolist())
    return result


def apply_taught_height(candidates, profile, T_grasp_tcp):
    """Copy AGV-frame TCP candidates, fixing their rotation and taught height.

    Candidates follow ``mapped_candidates``: dicts with ``position_m`` and
    ``rotation``; other fields are retained. Active output poses are NumPy arrays.
    ``T_grasp_tcp`` maps TCP coordinates into the original network grasp frame.
    The grasp origin's TCP coordinates are ``-R_grasp_tcp.T @ t_grasp_tcp``.
    Rotate around that origin before replacing world Z, preserving its XY.
    Height replacement deliberately supersedes the network grasp's Z.

    With profile=None, return a deep copy unchanged and do not inspect the tool
    transform. This keeps callers' original unconfigured behavior available.
    """
    record = validate_profile(profile)
    result = deepcopy(candidates)
    if record is None:
        return result
    transform = _array(T_grasp_tcp, (4, 4), 'T_grasp_tcp')
    tool_rotation = _rotation(transform[:3, :3], 'T_grasp_tcp rotation')
    if not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-9, rtol=0.):
        raise ValueError('T_grasp_tcp must be a homogeneous rigid transform')
    grasp_origin_in_tcp = -tool_rotation.T@transform[:3, 3]
    taught_rotation = np.asarray(record['rotation'], dtype=float)
    for row in result:
        if not isinstance(row, dict):
            raise ValueError('Taught-height candidate must be a dict')
        position = _array(row.get('position_m'), (3,), 'Candidate position_m')
        rotation = _rotation(row.get('rotation'), 'Candidate rotation')
        position += (rotation-taught_rotation)@grasp_origin_in_tcp
        position[2] = record['height_m']
        row.update(position_m=position, rotation=taught_rotation.copy())
    # The upstream order prefers the September reference's approach cone.
    # That orientation is replaced above: use the existing network rank for
    # this fixed-pose mode, retaining every candidate for full-path checking.
    # Older replay inputs without rank retain their original order.
    ranks = [row.get('rank') for row in result]
    if all(isinstance(rank, Real) and not isinstance(rank, bool) and math.isfinite(rank)
           for rank in ranks):
        result.sort(key=lambda row: row['rank'], reverse=True)
    return result


def project_fixed_height(position_m, profile):
    """Copy a locked target position and replace only AGV Z when configured.

    Apply to target positions, not velocity vectors or the later lift target.
    Callers must separately keep vertical tracking velocity at zero if needed.
    """
    record = validate_profile(profile)
    position = _array(position_m, (3,), 'Locked position_m')
    if record is not None:
        position[2] = record['height_m']
    return position
