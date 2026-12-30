"""Network SE(3) to original real TCP using one historical taught anchor.

The recorded network reference is predecessor candidate A (raw grasp @ Rx(-90)),
not the raw parallel-jaw frame. This module undoes that convention before deriving
the rigid map. It reads no devices, imports no simulator and claims no physical
multi-pose calibration. Simulation control-site/table offsets are never used.
"""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .conveyor_grasp_adapter import _angle, _axis_angle, _transform
from .joints import LEFT_JOINTS
from .model import _joint_transform, quaternion_xyzw


STRATEGY = 'taught_reference_se3'
SOURCE_MODE = 'real_rgbd_anygrasp_taught_reference_se3'
# anygrasp_left_auto_selector.py MAP_A = rx(-90.0).
RAW_TO_CANDIDATE_A = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
JAW_SYMMETRIES = (np.eye(3), np.diag([1., -1., -1.]))


def rotation_from_quaternion(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.) > 1e-6:
        raise ValueError('Reference quaternion must contain four finite unit xyzw values')
    x, y, z, w = q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _pose(position, quaternion):
    position = np.asarray(position, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('Reference position must contain three finite values')
    result = np.eye(4)
    result[:3, 3] = position
    result[:3, :3] = rotation_from_quaternion(quaternion)
    return _transform(result, 'reference pose')


class TaughtReferencePoseMapping:
    """Reference-exact rigid map, with optional approach-cone restriction.

    Parallel-jaw half-turn symmetry is resolved toward the historical reference.
    Full orientation error is diagnostic/ranking information; it is not reduced
    to a fixed taught rotation. Robot IK and full-hand CAD still choose feasibility.
    """
    def __init__(self, reference, urdf_path, *, max_approach_deviation_deg=None):
        if (reference.get('artifact_type') != 'g1_left_grasp_manual_teach_calibration'
                or reference.get('frame_id') != 'torso_link' or reference.get('tcp_link') != 'left_grasp_tcp'):
            raise ValueError('Unsupported taught reference frame or TCP')
        if (max_approach_deviation_deg is not None and
                (not math.isfinite(max_approach_deviation_deg) or not 0 < max_approach_deviation_deg <= 90.)):
            raise ValueError('Invalid reference approach deviation')
        self.max_approach_deviation_deg = (None if max_approach_deviation_deg is None else
                                         float(max_approach_deviation_deg))
        self.reference_tcp = _pose(reference['endpoint_tcp_position_m_diagnostic'],
                                   reference['endpoint_tcp_quaternion_xyzw'])
        self.reference_raw_grasp = _pose(reference['source_anygrasp_position_m'],
                                         reference['source_anygrasp_quaternion_xyzw'])
        self.reference_raw_grasp[:3, :3] = self.reference_raw_grasp[:3, :3] @ RAW_TO_CANDIDATE_A.T
        offset = np.asarray(reference['world_tcp_position_offset_m'], dtype=float)
        if (offset.shape != (3,) or not np.isfinite(offset).all() or
                not np.allclose(self.reference_tcp[:3, 3]-self.reference_raw_grasp[:3, 3], offset, atol=1e-9, rtol=0)):
            raise ValueError('Taught reference position anchor is inconsistent')
        self.T_grasp_tcp = np.linalg.inv(self.reference_raw_grasp) @ self.reference_tcp
        self.urdf_path = Path(urdf_path).resolve()
        joints = ET.parse(self.urdf_path).findall('joint')
        by_child = {joint.find('child').get('link'): joint for joint in joints}
        q = np.asarray(reference['endpoint_positions_rad'], dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('Invalid taught joint reference')
        positions = dict(zip(LEFT_JOINTS, q))
        child, chain, seen = 'left_grasp_tcp', [], set()
        while child != 'torso_link':
            if child in seen or child not in by_child:
                raise ValueError('Real URDF has no torso-to-left_grasp_tcp chain')
            seen.add(child)
            joint = by_child[child]
            if joint.get('type') != 'fixed' and joint.get('name') not in positions:
                raise ValueError('Unexpected movable joint in real TCP reference chain')
            chain.append(joint)
            child = joint.find('parent').get('link')
        fk = np.eye(4)
        for joint in reversed(chain):
            name = joint.get('name')
            value = positions.get(name, 0.)
            if name in positions:
                limit = joint.find('limit')
                if limit is None or not float(limit.get('lower')) <= value <= float(limit.get('upper')):
                    raise ValueError('Taught reference exceeds real URDF joint limit')
            fk = fk @ _joint_transform(joint, value)
        self.fk_position_error_m = float(np.linalg.norm(fk[:3, 3]-self.reference_tcp[:3, 3]))
        self.fk_rotation_error_deg = _angle(fk[:3, :3].T @ self.reference_tcp[:3, :3])
        if self.fk_position_error_m > .0001 or self.fk_rotation_error_deg > .05:
            raise ValueError('Taught TCP anchor does not match original real URDF')

    def metadata(self):
        return dict(type='network_pose_with_single_taught_rigid_reference', strategy=STRATEGY,
            frame_id='torso_link', tcp_link='left_grasp_tcp',
            T_grasp_tcp_derived=self.T_grasp_tcp.tolist(),
            T_torso_raw_grasp_reference=self.reference_raw_grasp.tolist(),
            T_torso_tcp_reference=self.reference_tcp.tolist(),
            recorded_reference_convention='predecessor_candidate_a_raw_grasp_times_Rx_minus90',
            R_raw_grasp_to_candidate_a=RAW_TO_CANDIDATE_A.tolist(),
            reference_urdf_path=str(self.urdf_path),
            reference_fk_position_error_m=self.fk_position_error_m,
            reference_fk_rotation_error_deg=self.fk_rotation_error_deg,
            max_approach_deviation_deg=self.max_approach_deviation_deg,
            preferred_approach_deviation_deg=35.,
            reference_cone_is_rejection_gate=self.max_approach_deviation_deg is not None,
            orientation_policy='network_full_rotation_with_nearest_parallel_jaw_half_turn',
            full_orientation_deviation_is_rejection_gate=False,
            translation_policy='network_translation_plus_rotated_reference_tool_offset',
            single_reference_derived=True, general_T_grasp_tcp=False,
            physical_mapping_revalidated=False, hardware_calibrated=False,
            simulated_control_site_used=False, simulation_table_offset_m=0.,
            execution_allowed=False, physical_grasp_verified=False)

    def apply(self, T_torso_raw_grasp):
        raw = _transform(T_torso_raw_grasp, 'network torso grasp')
        approach_error = _axis_angle(self.reference_raw_grasp[:3, 0], raw[:3, 0])
        if self.max_approach_deviation_deg is not None and approach_error > self.max_approach_deviation_deg+1e-8:
            raise ValueError('candidate_approach_outside_taught_reference_cone')
        rotations = [raw[:3, :3] @ symmetry for symmetry in JAW_SYMMETRIES]
        errors = [_angle(self.reference_raw_grasp[:3, :3].T @ rotation) for rotation in rotations]
        branch = int(np.argmin(errors))
        effective = raw.copy()
        effective[:3, :3] = rotations[branch]
        tcp = effective @ self.T_grasp_tcp
        return dict(tcp_target_torso=dict(frame_id='torso_link', tcp_link='left_grasp_tcp',
                        position_m=tcp[:3, 3].tolist(), quaternion_xyzw=quaternion_xyzw(tcp[:3, :3])),
                    T_torso_effective_grasp=effective.tolist(),
                    approach_deviation_deg=approach_error,
                    full_orientation_deviation_deg=errors[branch],
                    jaw_symmetry_flipped=bool(branch), pose_mapping_strategy=STRATEGY,
                    position_offset_torso_m=(tcp[:3, 3]-raw[:3, 3]).tolist())
