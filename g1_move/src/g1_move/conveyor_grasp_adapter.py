"""Numerical parallel-jaw to RH56H1 adaptation for this simulation only.

The reference is the existing three-finger CAD grasp, not a calibrated physical
TCP. Network X is the approach axis; Y is the jaw-opening axis. Candidate X/Y/Z
orientations remain operative. Only the axial grasp depth is refined against a
separately observed target centre, since a finger-tip surface grasp is not the
same reference as the existing hand's enclosing grasp centre.

This module does not import MuJoCo, read object state, write hardware calibration,
or convert network widths into motor angles. Collision/IK/contact checks remain
the responsibility of the simulation controller.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np


def _array(value, shape, label):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{label} must have finite shape {shape}')
    return result.copy()


def _rotation(value, label):
    result = _array(value, (3, 3), label)
    if not np.allclose(result.T @ result, np.eye(3), atol=2e-4, rtol=0) or abs(np.linalg.det(result)-1.) > 2e-4:
        raise ValueError(f'{label} must be a proper rotation')
    return result


def _transform(value, label):
    result = _array(value, (4, 4), label)
    _rotation(result[:3, :3], label+' rotation')
    if not np.allclose(result[3], [0., 0., 0., 1.], atol=1e-8, rtol=0):
        raise ValueError(f'{label} must be a rigid homogeneous transform')
    return result


def _unit(value, label):
    length = float(np.linalg.norm(value))
    if length < 1e-8:
        raise ValueError(f'{label} has no direction')
    return value/length


def _angle(rotation):
    return math.degrees(math.acos(float(np.clip((np.trace(rotation)-1.)/2., -1., 1.))))


def _axis_angle(first, second):
    return math.degrees(math.acos(float(np.clip(np.dot(first, second), -1., 1.))))


def closed_fingertips_local(physics_config):
    """CAD landmarks at the declared approximate closed pose, via array-only FK.

    Coordinates match ``conveyor_hand_model.TIP_SITES``. The explicit landmarks
    keep this adapter free of that module's MuJoCo import. Parent order and the
    supplied physics configuration determine the complete thumb/finger chains.
    """
    landmarks = {
        'index': ('index_distal', [.0243, -.1625, -.067]),
        'middle': ('middle_distal', [.04457, -.1625, -.0695]),
        'thumb': ('thumb_flexion', [.001, -.084, .024]),
    }
    transforms, pivots = {}, {}
    for spec in physics_config['joints']:
        name, parent = spec['name'], spec['parent']
        if name in transforms or (parent is not None and parent not in transforms):
            raise ValueError('Finger joints must be unique and ordered by parent')
        pivot = _array(spec['pivot'], (3,), name+' pivot')
        axis = _unit(_array(spec['axis'], (3,), name+' axis'), name+' axis')
        angle = float(spec['closed'])
        if not math.isfinite(angle):
            raise ValueError('Closed finger angle must be finite')
        x, y, z = axis
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        local = np.eye(4)
        local[:3, :3] = np.eye(3)+math.sin(angle)*skew+(1.-math.cos(angle))*(skew@skew)
        local[:3, 3] = pivot-(np.zeros(3) if parent is None else pivots[parent])
        transforms[name] = local if parent is None else transforms[parent]@local
        pivots[name] = pivot
    return {finger: transforms[joint][:3, :3]@(np.asarray(point)-pivots[joint])+transforms[joint][:3, 3]
            for finger, (joint, point) in landmarks.items()}


@dataclass(frozen=True)
class AdapterLimits:
    max_orientation_deg: float = 35.
    min_width_m: float = .035
    max_width_m: float = .1001
    max_depth_m: float = .06
    max_axial_refinement_m: float = .05
    max_center_offset_m: float = .025
    max_surface_distance_m: float = .025
    min_target_points: int = 10

    def __post_init__(self):
        values = (self.max_orientation_deg, self.min_width_m, self.max_width_m,
                  self.max_depth_m, self.max_axial_refinement_m,
                  self.max_center_offset_m, self.max_surface_distance_m)
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Adapter limits must be finite and positive')
        if self.min_width_m >= self.max_width_m or self.max_orientation_deg > 90.:
            raise ValueError('Invalid width or orientation range')
        if isinstance(self.min_target_points, bool) or not isinstance(self.min_target_points, int) or self.min_target_points < 3:
            raise ValueError('At least three target points are required')


class SimGraspAdapter:
    """Fixed local mapping derived solely from the existing hand reference pose."""

    def __init__(self, reference_grasp_rotation_world, grasp_to_tcp, limits=None):
        self.reference_grasp_rotation_world = _rotation(reference_grasp_rotation_world, 'reference grasp rotation')
        self.grasp_to_tcp = _transform(grasp_to_tcp, 'simulation grasp to control site')
        self.limits = AdapterLimits() if limits is None else limits
        if not isinstance(self.limits, AdapterLimits):
            raise TypeError('limits must be AdapterLimits')

    @classmethod
    def from_reference(cls, tcp_rotation_world, tcp_position_world, grasp_center_world, fingertips_world, *, limits=None):
        """Build a mapping from endpoint FK and closed CAD tip landmarks only.

        The existing control site is 8 cm above the CAD grasp centre at the
        reference pose. Its opposite defines top-down approach. Thumb-to-paired
        fingers defines closing Y after projection perpendicular to approach.
        """
        rotation = _rotation(tcp_rotation_world, 'reference TCP rotation')
        position = _array(tcp_position_world, (3,), 'reference TCP position')
        center = _array(grasp_center_world, (3,), 'reference CAD grasp centre')
        tips = {name: _array(fingertips_world[name], (3,), name+' fingertip')
                for name in ('index', 'middle', 'thumb')}
        approach = _unit(center-position, 'reference approach')
        closing = (tips['index']+tips['middle'])/2.-tips['thumb']
        closing = _unit(closing-approach*np.dot(approach, closing), 'projected closing axis')
        frame = np.column_stack((approach, closing, np.cross(approach, closing)))
        local = np.eye(4)
        local[:3, :3] = frame.T@rotation
        local[:3, 3] = frame.T@(position-center)
        return cls(frame, local, limits)

    def metadata(self):
        return dict(simulation_only=True, hardware_calibrated=False, execution_allowed=False,
                    physical_grasp_verified=False, hand_collision_checked=False, ik_checked=False,
                    fixed_grasp_profile='existing_three_finger_50mm_cube',
                    width_is_network_opening_not_motor_command=True,
                    reference_basis='authentic arm endpoint FK and approximate closed CAD finger geometry',
                    T_simulation_grasp_control_site=self.grasp_to_tcp.tolist(),
                    reference_grasp_rotation_world=self.reference_grasp_rotation_world.tolist(),
                    depth_refinement='observed centre projected along network approach; transverse candidate coordinates preserved',
                    remaining_checks=['full_hand_collision', 'robot_ik_and_limits', 'contact_hold_and_lift'])

    def select(self, rows, T_world_camera, target_points_world, observed_center_world):
        """Screen N x 17 GraspNet/AnyGrasp rows against this observed target.

        Inputs are bound by the caller to one RGB-D timestamp. ``observed_center``
        must come from that capture's localization, never the MuJoCo object pose.
        The returned TCP offset includes the control-site offset and can be
        translated by a subsequent visual estimate without replacing its pose.
        """
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != 17:
            raise ValueError('Network rows must have shape N x 17')
        camera = _transform(T_world_camera, 'capture camera transform')
        center = _array(observed_center_world, (3,), 'observed target centre')
        points = np.asarray(target_points_world, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Observed target points must have finite shape N x 3')
        rejected, candidates = Counter(), []
        if len(points) < self.limits.min_target_points:
            return dict(accepted=False, reason='insufficient_observed_target_points', selected=None,
                        candidates=[], rejections={'insufficient_observed_target_points': len(rows)}, adapter=self.metadata())
        symmetric = (np.eye(3), np.diag([1., -1., -1.]))
        for index, row in enumerate(rows):
            if not np.isfinite(row).all():
                rejected['non_finite_candidate'] += 1
                continue
            score, width, height, depth = map(float, row[:4])
            if not self.limits.min_width_m <= width <= self.limits.max_width_m:
                rejected['opening_width_outside_profile'] += 1
                continue
            if not 0. < depth <= self.limits.max_depth_m or not 0. < height <= .1:
                rejected['invalid_depth_or_height'] += 1
                continue
            try:
                raw_rotation = _rotation(row[4:13].reshape(3, 3), 'network rotation')
            except ValueError:
                rejected['invalid_rotation'] += 1
                continue
            original = np.eye(4)
            original[:3, :3] = camera[:3, :3]@raw_rotation
            original[:3, 3] = camera[:3, :3]@row[13:16]+camera[:3, 3]
            alternatives = [original[:3, :3]@flip for flip in symmetric]
            errors = [_angle(self.reference_grasp_rotation_world.T@r) for r in alternatives]
            branch = int(np.argmin(errors))
            rotation = alternatives[branch]
            if errors[branch] > self.limits.max_orientation_deg:
                rejected['orientation_incompatible_with_hand_profile'] += 1
                continue
            local_points = (points-original[:3, 3])@rotation
            nearest = float(np.min(np.linalg.norm(local_points, axis=1)))
            supported = ((np.abs(local_points[:, 1]) <= width/2.+.005)
                         & (np.abs(local_points[:, 2]) <= height/2.+.01)
                         & (local_points[:, 0] >= -.015)
                         & (local_points[:, 0] <= depth+.015))
            if nearest > self.limits.max_surface_distance_m or np.count_nonzero(supported) < 3:
                rejected['not_associated_with_observed_surface'] += 1
                continue
            # Network depths describe the parallel finger volume [0, depth].
            # Start from its midpoint, then shift only along X to place the
            # enclosing hand's centre at the observed target centre depth.
            raw_center = original[:3, 3]+rotation[:, 0]*depth/2.
            refinement = float(np.dot(center-raw_center, rotation[:, 0]))
            if abs(refinement) > self.limits.max_axial_refinement_m:
                rejected['axial_refinement_too_large'] += 1
                continue
            effective_center = raw_center+rotation[:, 0]*refinement
            residual = float(np.linalg.norm(effective_center-center))
            if residual > self.limits.max_center_offset_m:
                rejected['transverse_center_offset_too_large'] += 1
                continue
            effective = np.eye(4)
            effective[:3, :3], effective[:3, 3] = rotation, effective_center
            tcp = effective@self.grasp_to_tcp
            candidates.append(dict(candidate_id=int(index), score=score, width_m=width, depth_m=depth,
                height_m=height, T_world_grasp=original.tolist(), T_world_effective_grasp=effective.tolist(),
                T_world_tcp=tcp.tolist(), offset_from_observed_center_world=(tcp[:3, 3]-center).tolist(),
                grasp_center_offset_world=(effective_center-center).tolist(),
                orientation_error_deg=errors[branch],
                approach_angle_deg=_axis_angle(rotation[:, 0], self.reference_grasp_rotation_world[:, 0]),
                closing_angle_deg=_axis_angle(rotation[:, 1], self.reference_grasp_rotation_world[:, 1]),
                jaw_symmetry_flipped=bool(branch), axial_refinement_m=refinement,
                transverse_center_offset_m=residual, observed_surface_distance_m=nearest,
                supporting_target_points=int(np.count_nonzero(supported)),
                execution_allowed=False, simulation_only=True, hand_collision_checked=False, ik_checked=False))
        # Prefer reference-compatible orientations and centred grasps. Scores
        # only break these geometric preferences within this single backend.
        candidates.sort(key=lambda item: (item['orientation_error_deg']+500.*item['transverse_center_offset_m'], -item['score']))
        return dict(accepted=bool(candidates), reason=None if candidates else 'no_compatible_network_grasp',
                    selected=candidates[0] if candidates else None, candidates=candidates,
                    rejections=dict(rejected), adapter=self.metadata())
