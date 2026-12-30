"""Measured waist/arm tracking model; no transports, simulation truth or motion.

The predecessor URDF defines the real controller TCP. ConveyorSequence supplies
the existing articulated CAD and distance policy only; its fitted virtual TCP,
cube state and 85 mm table offset are never consumed by the controller.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS, UPPER_JOINTS
from .model import _joint_transform, _origin, _xyz
from .conveyor_tracking_profile import resolve_tracking_limits, tracking_motion_scale


LIFT_JOINTS = ['LZ_mt_Joint', 'LZ_it_Joint']
STREAM_JOINTS = LEFT_JOINTS + WAIST_JOINTS
# Keep the exact query beyond both the 2 mm collision margin and the 10 mm
# servo warning range. Farther pairs do not need half-metre mesh distances on
# every control tick; MuJoCo returns this cap when the pair lies outside it.
CAD_DISTANCE_QUERY_M = .020
# The parked right shoulder pitch can sag under waist/arm motion while the
# robot still reports a fresh measured pose for its collision geometry.
RIGHT_SHOULDER_PITCH_FEEDBACK_TOLERANCE_RAD = .020
# The stationary binding remains the preparation-time 0.008 rad reference.
# During left-hand motion, allow the explicitly approved small passive drift
# of the parked right arm without rebinding that reference.
RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD = .012
STATIC_RIGHT_PAIRS = frozenset((
    frozenset(('torso_link', 'right_shoulder_roll_link')),
    frozenset(('torso_link', 'right_shoulder_yaw_link')),
    # The parked right hand is operator-verified to clear the physical column.
    # Its simplified CAD proxy overlaps these two links during waist turns.
    frozenset(('right_rh56h1_collision_link', 'LZ_mt_Link')),
    frozenset(('right_rh56h1_collision_link', 'LZ_it_Link')),
))


def _vector(value, count, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must contain {count} finite values')
    return result


class DynamicRobotModel:
    def __init__(self, root, prepared_plan, hardware_config=None):
        from .conveyor_sequence import ConveyorSequence
        from .conveyor_clearance import (STRUCTURAL_SELF_PAIRS, COLUMN_LINKS,
                                         WORLD_BOXES, HAND_STRUCTURAL_SELF_PAIRS)
        from .control_model import mujoco

        self.root = Path(root).resolve()
        self.plan = (json.loads(Path(prepared_plan).read_text())
                     if isinstance(prepared_plan, (str, Path)) else copy.deepcopy(prepared_plan))
        self.hardware_config = dict(hardware_config or {})
        self._saved_positions = self.plan['measured_state']
        baseline = self.plan['operator_confirmed_stationary_baseline']
        self.right_reference = dict(baseline['right_joint_reference'])
        self.right_tolerance = float(baseline['binding_tolerance_rad'])
        # Normal grasp keeps the held-right reference bound. The sorting
        # instance may separately ignore only passive right-shoulder roll;
        # measured URDF joint limits and the remaining CAD checks still run.
        self.sorting_right_roll_tolerance_rad = RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD
        self.ignore_sorting_right_roll_held = False
        if set(self.right_reference) != set(RIGHT_JOINTS) or not 0 < self.right_tolerance <= .008:
            raise ValueError('Prepared stationary right-arm reference is incomplete')
        self.waist_reference = None
        self._held_waist_command = None
        self._watch_arm_reference = None
        self.waist_tolerance = .008
        self.control_mode = self.hardware_config.get('conveyor_grasp_control_mode', 'coordinated')
        if self.control_mode not in ('coordinated', 'fixed'):
            raise ValueError('Conveyor grasp control mode must be coordinated or fixed')
        self.waist_held = self.control_mode == 'fixed'
        # Match the simulation's actual redundancy: torso_Joint is yaw;
        # Yaw_Joint is pitch and remains measured/held in either mode.
        self.joint_names = list(LEFT_JOINTS) + ([] if self.waist_held else ['torso_Joint'])
        self._held_waist_names = list(WAIST_JOINTS) if self.waist_held else ['Yaw_Joint']
        limits = resolve_tracking_limits(self.hardware_config)
        self.speed_profile = limits['speed_profile']
        self.motion_speed_scale = tracking_motion_scale(self.speed_profile)
        self.arm_speed = limits['arm_speed_rad_s']
        self.waist_speed = limits['waist_speed_rad_s']
        self.speed_caps = np.array([self.arm_speed if n in LEFT_JOINTS else self.waist_speed
                                    for n in self.joint_names])
        self.urdf_path = (self.root.parent/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime'
                          '/laptop/ros_packages/g1_d_description/g1_d_ros.urdf')
        tree = ET.parse(self.urdf_path)
        self._parent_joints = {j.find('child').get('link'): j for j in tree.findall('joint')}
        by_name = {j.get('name'): j for j in tree.findall('joint')}
        self.lower = np.array([float(by_name[n].find('limit').get('lower')) for n in self.joint_names])
        self.upper = np.array([float(by_name[n].find('limit').get('upper')) for n in self.joint_names])
        self._limits = {n: (float(by_name[n].find('limit').get('lower')),
                           float(by_name[n].find('limit').get('upper')))
                        for n in UPPER_JOINTS + LIFT_JOINTS}
        self._tcp_chain = self._chain('left_grasp_tcp')
        self._torso_chain = self._chain('torso_link')
        # URDF geometry is immutable for this model. Compile its constants
        # once; IK must only evaluate the NEW joint values on each call.
        self._fk_chains = {tuple(chain): self._compile_fk_chain(chain)
                           for chain in (self._tcp_chain, self._torso_chain)}
        lift = sum(float(self._saved_positions[n]) for n in LIFT_JOINTS)
        self.sequence = ConveyorSequence(self.root, dict(mode='fixed', profile='geometric',
            shoulder_gap_m=.23, column_raise_m=lift, belt_height_offset_m=0.))
        self.model, self.data = self.sequence.model, self.sequence.data
        self._mujoco = mujoco
        self._addresses = {n: int(self.model.joint(n).qposadr[0]) for n in UPPER_JOINTS + LIFT_JOINTS}
        self._dofs = np.array([int(self.model.joint(n).dofadr[0]) for n in self.joint_names])
        self._column_links, self._world_boxes = COLUMN_LINKS, WORLD_BOXES
        self._geom_cache = {}
        self._distance_cache = {}
        self._proxy_cache = None
        self._cad_report_cache = OrderedDict()
        self._cad_report_cache_limit = 512
        self._cad_report_context = None
        self._closure_fraction = 0.
        self._install_fixed_scene()
        geometry = json.loads((self.root/'models/collision_geometry.json').read_text())
        exclusions = {frozenset(v['links']) for v in geometry['self_collision_exclusions']}
        arms = {n for n in geometry['links'] if n.startswith(('left_', 'right_'))}
        self._upper_links = arms | {'torso_link', 'head_link', 'logo_link'}
        pairs = {(a, b) for a in self._upper_links for b in WORLD_BOXES}
        pairs.update((a, b) for a in arms for b in COLUMN_LINKS if frozenset((a, b)) not in exclusions)
        pairs.update((a, b) for a in arms if a.startswith('left_')
                     for b in arms if b.startswith('right_') and frozenset((a, b)) not in exclusions)
        pairs.update(tuple(v) for v in STRUCTURAL_SELF_PAIRS.values())
        pairs.update(HAND_STRUCTURAL_SELF_PAIRS)
        self._pairs = pairs

    def _chain(self, child):
        chain, seen = [], set()
        while child != 'AGV_link':
            if child in seen or child not in self._parent_joints:
                raise ValueError('Predecessor URDF has no connected AGV-to-TCP chain')
            seen.add(child)
            joint = self._parent_joints[child]
            chain.append(joint)
            child = joint.find('parent').get('link')
        return list(reversed(chain))

    def _compile_fk_chain(self, chain):
        rows = []
        for joint in chain:
            name, kind = joint.get('name'), joint.get('type')
            origin = _origin(joint.find('origin'))
            axis = skew = skew_squared = None
            if kind != 'fixed':
                if kind not in ('revolute', 'continuous', 'prismatic'):
                    raise ValueError('Unsupported joint type: '+str(kind))
                node = joint.find('axis')
                axis = _xyz(node.get('xyz') if node is not None else '1 0 0')
                axis /= np.linalg.norm(axis)
                if kind in ('revolute', 'continuous'):
                    x, y, z = axis
                    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                    skew_squared = skew@skew
            for value in (origin, axis, skew, skew_squared):
                if value is not None:
                    value.setflags(write=False)
            index = self.joint_names.index(name) if name in self.joint_names else None
            rows.append((name, kind, origin, axis, skew, skew_squared, index))
        return tuple(rows)

    def _fk(self, chain, positions, *, jacobian=False):
        key = tuple(chain)
        if key not in self._fk_chains:
            self._fk_chains[key] = self._compile_fk_chain(chain)
        transform = np.eye(4)
        if jacobian:
            points, axes = np.zeros((len(self.joint_names), 3)), np.zeros((len(self.joint_names), 3))
        for name, kind, origin, axis, skew, skew_squared, index in self._fk_chains[key]:
            if jacobian and index is not None:
                before_rotation = transform@origin
                points[index] = before_rotation[:3, 3]
                axes[index] = before_rotation[:3, :3]@axis
            if kind == 'fixed':
                transform = transform@origin
                continue
            value = positions.get(name, 0.)
            delta = np.eye(4)
            if kind == 'prismatic':
                delta[:3, 3] = axis*value
            else:
                delta[:3, :3] += math.sin(value)*skew+(1.-math.cos(value))*skew_squared
            # Keep the original multiplication grouping for reproducibility.
            transform = transform@(origin@delta)
        if not jacobian:
            return transform
        jac = np.zeros((6, len(self.joint_names)))
        jac[:3] = np.cross(axes, transform[:3, 3]-points).T
        jac[3:] = axes.T
        return transform, jac

    def _resolve(self, positions):
        if not isinstance(positions, dict):
            raise ValueError('Measured joint positions must be a dictionary')
        values = dict(positions)
        # Column height is a stationary, previously measured reference. Arms
        # and waist must always be present in the new measurement.
        for name in LIFT_JOINTS:
            values.setdefault(name, self._saved_positions[name])
        for name in UPPER_JOINTS + LIFT_JOINTS:
            value = values.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
                raise ValueError('Missing/non-finite measured joint: '+name)
            lower, upper = self._limits[name]
            if not lower-1e-7 <= value <= upper+1e-7:
                raise ValueError('Measured joint exceeds predecessor URDF: '+name)
            values[name] = float(value)
        def right_limit(name):
            return (max(self.right_tolerance, RIGHT_SHOULDER_PITCH_FEEDBACK_TOLERANCE_RAD)
                    if name == 'right_shoulder_pitch_joint'
                    else max(self.right_tolerance, self.sorting_right_roll_tolerance_rad)
                    if name == 'right_shoulder_roll_joint'
                    else max(self.right_tolerance, RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD))
        changed_right = [n for n in RIGHT_JOINTS
                         if not (self.ignore_sorting_right_roll_held
                                 and n == 'right_shoulder_roll_joint')
                         if abs(values[n]-self.right_reference[n]) > right_limit(n)]
        if changed_right:
            details = '; '.join(
                f'joint={n}, ref={self.right_reference[n]:.9f}, measured={values[n]:.9f}, '
                f'delta={values[n]-self.right_reference[n]:+.9f}, tolerance={right_limit(n):.9f} rad'
                for n in changed_right)
            raise ValueError('Stationary right-arm reference changed; old shoulder exception does not apply: '+details)
        if self.waist_reference is None:
            self.waist_reference = {n: values[n] for n in WAIST_JOINTS}
        else:
            nominal = self._held_waist_command or self.waist_reference
            if any(not min(self.waist_reference[n], nominal[n])-self.waist_tolerance
                       <= values[n] <= max(self.waist_reference[n], nominal[n])+self.waist_tolerance
                   for n in self._held_waist_names):
                raise ValueError('Held measured waist joint changed during dynamic grasp')
        return values

    def _install_fixed_scene(self):
        source = self.plan['scene_readback']
        if set(source) != set(self._world_boxes):
            raise ValueError('Prepared scene must contain the two original table boxes')
        for box in self.sequence.core.boxes:
            row = source[box['name']]
            if row['header']['frame_id'] != 'AGV_link' or len(row['primitives']) != 1 or row['primitives'][0]['type'] != 1:
                raise ValueError('Prepared table is not one AGV-frame box')
            primitive = row['primitive_poses'][0]
            if any(abs(float(primitive['position'][a])) > 1e-12 for a in 'xyz'):
                raise ValueError('Unexpected nonzero table primitive offset')
            pquat = [primitive['orientation'][a] for a in ('x', 'y', 'z', 'w')]
            if not np.allclose(pquat, [0, 0, 0, 1], atol=1e-12, rtol=0.):
                raise ValueError('Unexpected table primitive rotation')
            position = _vector([row['pose']['position'][a] for a in 'xyz'], 3, 'Table position')
            quat = _vector([row['pose']['orientation'][a] for a in ('x', 'y', 'z', 'w')], 4, 'Table rotation')
            size = _vector(row['primitives'][0]['dimensions'], 3, 'Table size')
            if np.min(size) <= 0 or abs(np.linalg.norm(quat)-1.) > 1e-6:
                raise ValueError('Invalid prepared table geometry')
            box.update(position=position.tolist(), quaternion_xyzw=quat.tolist(), size=size.tolist())
            geom = self.model.geom('conveyor_'+box['name'])
            geom.pos[:], geom.size[:], geom.quat[:] = position, size/2., quat[[3, 0, 1, 2]]
        self._frozen_boxes = copy.deepcopy(self.sequence.core.boxes)

    def _apply(self, positions):
        if self.sequence.core.boxes != self._frozen_boxes:
            raise ValueError('Prepared world boxes changed during dynamic grasp')
        for name, address in self._addresses.items():
            self.data.qpos[address] = positions[name]
        self.sequence.hand_model.apply(self.data, self._closure_fraction)
        self.sequence.core._forward()
        base = self.model.body('AGV_link').id
        if not np.allclose(self.data.xpos[base], 0., atol=1e-10) or not np.allclose(self.data.xmat[base], np.eye(3).ravel(), atol=1e-10):
            raise ValueError('CAD world no longer matches the fixed AGV frame')

    def set_hand_closure(self, fraction):
        value = float(fraction)
        if not math.isfinite(value) or not 0. <= value <= 1.:
            raise ValueError('Hand closure fraction outside [0,1]')
        self._closure_fraction = value

    def _command(self, command_positions):
        command = {n: float(command_positions[n]) for n in STREAM_JOINTS}
        for name, value in command.items():
            if not math.isfinite(value) or not self._limits[name][0] <= value <= self._limits[name][1]:
                raise ValueError('Previous command violates real joint limits: '+name)
        if self._held_waist_command is None:
            # Bind once to the previous writer's held command, allowing its
            # already-existing measured lag to settle. Neither endpoint slides
            # with new feedback; every measured-to-nominal seam is CAD checked.
            self._held_waist_command = {n: command[n] for n in self._held_waist_names}
        elif any(abs(command[n]-self._held_waist_command[n]) > 1e-9 for n in self._held_waist_names):
            raise ValueError('Held waist command changed during dynamic grasp')
        return command

    def _command_seam(self, measured, command, active_candidate):
        """Include held pitch (and fixed-mode yaw) in actual writer seam."""
        result = dict(command)
        result.update(zip(self.joint_names, map(float, active_candidate)))
        actual = np.array([measured[n] for n in STREAM_JOINTS])
        delta = np.array([result[n] for n in STREAM_JOINTS])-actual
        steps = max(1, math.ceil(float(np.max(np.abs(delta)))/.02))
        return result, actual, delta, steps

    def observe(self, positions):
        values = self._resolve(positions)
        self._apply(values)
        tcp, jacobian = self._fk(self._tcp_chain, values, jacobian=True)
        return dict(position_m=tcp[:3, 3].copy(), rotation=tcp[:3, :3].copy(),
            jacobian=jacobian, lower=self.lower.copy(), upper=self.upper.copy(),
            joint_names=list(self.joint_names), control_mode=self.control_mode, waist_held=self.waist_held,
            T_base_torso=self._fk(self._torso_chain, values),
            frame_id='AGV_link', tcp_link='left_grasp_tcp', urdf_path=str(self.urdf_path))

    def _target_heading(self, values, target_position, target_velocity):
        from .conveyor_heading import waist_heading_target
        transform = np.eye(4)
        for joint in self._torso_chain:
            if joint.get('name') == 'torso_Joint':
                origin = transform@_origin(joint.find('origin'))
                low, high = self._limits['torso_Joint']
                return waist_heading_target(origin, _xyz(joint.find('axis').get('xyz')),
                    target_position, target_velocity, values['torso_Joint'], low, high)
            transform = transform@_joint_transform(joint, values.get(joint.get('name'), 0.))
        raise ValueError('Original URDF chain has no torso yaw joint')

    def propose_watch_heading(self, positions, target_position, target_velocity, dt, command_positions,
                              *, held_arm_positions=None):
        """Yaw-only watch proposal retaining the prepared arm joint commands.

        Both arms stay fixed relative to the torso. Their world poses and all
        torso-mounted camera transforms still move with yaw through the full
        original URDF/CAD; world tables remain fixed in AGV_link.
        """
        if self.waist_held:
            return dict(blocked=True, positions=None,
                        report=dict(reason='watch_heading_requires_coordinated_model'))
        if isinstance(dt, bool) or not math.isfinite(dt) or not 0. < dt <= .2:
            raise ValueError('Watch period must be between zero and 0.2 seconds')
        values = self._resolve(positions)
        command = self._command(command_positions)
        supplied = command if held_arm_positions is None else held_arm_positions
        if not isinstance(supplied, dict):
            raise ValueError('Held watch arm positions must be a joint dictionary')
        reference = {n: supplied.get(n) for n in LEFT_JOINTS}
        for name, value in reference.items():
            low, high = self._limits[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float, np.number))
                    or not math.isfinite(value) or not low <= value <= high):
                raise ValueError('Invalid held watch arm joint: '+name)
        if self._watch_arm_reference is None:
            self._watch_arm_reference = dict(reference)
        if (any(abs(reference[n]-self._watch_arm_reference[n]) > 1e-9 for n in LEFT_JOINTS)
                or any(abs(command[n]-self._watch_arm_reference[n]) > 1e-9 for n in LEFT_JOINTS)):
            raise ValueError('Watch arm commands must stay at the original prepared joint positions')
        try:
            heading = self._target_heading(values, _vector(target_position, 3, 'Watch target position'),
                _vector(target_velocity, 3, 'Watch target velocity'))
        except ValueError as exc:
            return dict(blocked=True, positions=None,
                        report=dict(reason='watch_heading_unavailable', error=str(exc)))
        if not heading['heading_controllable']:
            return dict(blocked=True, positions=None,
                        report=dict(reason='watch_heading_uncontrollable', heading=heading))
        index = self.joint_names.index('torso_Joint')
        previous = np.asarray([command[n] for n in self.joint_names])
        lower = max(-self.speed_caps[index], (self.lower[index]-previous[index])/dt)
        upper = min(self.speed_caps[index], (self.upper[index]-previous[index])/dt)
        # Integrate from the last writer reference, as the joint follower does.
        # A persistent measured PD lag must not keep integrating beyond the
        # target bearing while the arm and torso are still catching up.
        rate = float(np.clip(1.5*self.motion_speed_scale*(heading['target_joint_rad']-previous[index])
                            +heading['joint_feedforward_rad_s'], lower, upper))
        waypoint = previous.copy()
        waypoint[index] = float(np.clip(previous[index]+rate*dt, self.lower[index], self.upper[index]))
        result = self.propose_joint_step(values, waypoint, dt, command)
        result['report'].update(heading=heading, watch_yaw_velocity_rad_s=rate,
            watch_joint_target_rad=heading['target_joint_rad'], watch_arm_reference=dict(self._watch_arm_reference),
            watch_target_position_agv_m=np.asarray(target_position, dtype=float).tolist())
        if not result['blocked']:
            result['report']['reason'] = 'watch_heading_step'
        return result

    def _geoms(self, name):
        if name not in self._geom_cache:
            clearance = self.sequence._clearance
            if name.endswith('_rh56h1_collision_link'):
                geoms = clearance._hand_geoms(name)
            elif name in self._column_links:
                geoms = clearance._column_geoms(name)
            elif name in self._world_boxes:
                geoms = clearance._world_geom(self.data, name, self.sequence.core.boxes)
            else:
                geoms = clearance._structural_geoms(name)
            self._geom_cache[name] = geoms
        return self._geom_cache[name]

    def _refresh_cad_cache_context(self):
        # Compiled model topology and mesh buffers belong to this instance and
        # are immutable. Replacing a model/mesh requires a new DynamicRobotModel
        # (as scene configuration already does). Small mutable geometry and
        # collision-policy inputs are checked exactly; never quantize poses.
        collision = self.sequence.core._collision
        context = (
            id(self.model), id(collision), id(self.sequence._clearance),
            tuple(getattr(self.model, name).tobytes() for name in (
                'geom_type', 'geom_dataid', 'geom_bodyid', 'geom_group',
                'geom_contype', 'geom_conaffinity', 'geom_size', 'geom_pos',
                'geom_quat', 'mesh_scale', 'mesh_pos', 'mesh_quat')),
            json.dumps(self.sequence.core.boxes, sort_keys=True),
            tuple(sorted(self._pairs)), tuple(sorted(self._upper_links)),
            tuple(self._column_links), tuple(self._world_boxes), STATIC_RIGHT_PAIRS,
            CAD_DISTANCE_QUERY_M, self.right_tolerance,
            tuple((name, bid, local.tobytes(), radii.tobytes())
                  for name, (bid, local, radii) in collision.groups.items()),
            tuple(collision.pairs), tuple(collision._group_names),
            collision._pair_indices.tobytes(),
        )
        if context != self._cad_report_context:
            self._cad_report_context = context
            self._cad_report_cache.clear()
            self._distance_cache.clear()
            self._geom_cache.clear()
            self._proxy_cache = None

    def _cad(self, *, constraints=False):
        self._refresh_cad_cache_context()
        # Servo Jacobians/constraints are always calculated by the original
        # query. Only planning reports with exactly identical full state reuse
        # a bounded per-model entry, including all arm, waist and hand joints.
        if constraints or self._cad_report_cache_limit <= 0:
            return self._cad_uncached(constraints=constraints)
        key = (self.data.qpos.tobytes(), float(self._closure_fraction).hex(),
               self.data.geom_xpos.tobytes(), self.data.geom_xmat.tobytes(),
               self.data.xpos.tobytes(), self.data.xmat.tobytes())
        if key in self._cad_report_cache:
            self._cad_report_cache.move_to_end(key)
            return copy.deepcopy(self._cad_report_cache[key])
        result = self._cad_uncached(constraints=False)
        self._cad_report_cache[key] = copy.deepcopy(result)
        while len(self._cad_report_cache) > self._cad_report_cache_limit:
            self._cad_report_cache.popitem(last=False)
        return result

    def _cad_uncached(self, *, constraints=False):
        from .conveyor_motion_constraints import WARNING_DISTANCE_M, TARGET_DISTANCE_M, DISTANCE_GAIN_S_INV
        # The audit consumes raw proxy pairs, then directly checks their CAD.
        # Calling refine first would repeat the same expensive mesh queries.
        proxy_key = (self.data.qpos.tobytes(), self.data.xpos.tobytes(), self.data.xmat.tobytes())
        if self._proxy_cache is None or self._proxy_cache[0] != proxy_key:
            self._proxy_cache = (proxy_key, self.sequence.core._collision.check(
                self.data, self.sequence.core.boxes))
        raw = self._proxy_cache[1]
        pairs = set(self._pairs)
        pairs.update(tuple(v['links']) for v in raw['self_collisions'])
        pairs.update((v['link'], v['obstacle']) for v in raw['world_collisions'] if v['link'] in self._upper_links)
        pairs = sorted(pair for pair in pairs if frozenset(pair) not in STATIC_RIGHT_PAIRS)
        minimum, minimum_pair, count = float('inf'), None, 0
        failures, gradients, rates = [], [], []
        # Exact-pose reuse, particularly the fixed right arm while testing a
        # left-arm step. No distance threshold or angular quantization is used.
        signatures = {}
        def signature(geom):
            if geom not in signatures:
                signatures[geom] = (self.data.geom_xpos[geom].tobytes(),
                                    self.data.geom_xmat[geom].tobytes())
            return signatures[geom]
        for first, second in pairs:
            for a in self._geoms(first):
                for b in self._geoms(second):
                    key, pose = (a, b), (signature(a), signature(b))
                    cached = self._distance_cache.get(key)
                    if cached is not None and cached[0] == pose:
                        gap, segment = cached[1:]
                    else:
                        segment = np.zeros(6)
                        gap = float(self._mujoco.mj_geomDistance(
                            self.model, self.data, a, b, CAD_DISTANCE_QUERY_M, segment))
                        self._distance_cache[key] = (pose, gap, segment)
                    if not math.isfinite(gap):
                        raise ValueError('Non-finite CAD distance')
                    count += 1
                    if gap < minimum:
                        minimum, minimum_pair = gap, [first, second]
                    if gap <= .002:
                        failures.append(dict(links=[first, second], distance_m=gap))
                    if constraints and .002 < gap < WARNING_DISTANCE_M:
                        delta = segment[3:]-segment[:3]
                        norm = np.linalg.norm(delta)
                        if norm <= 1e-12:
                            raise ValueError('Degenerate CAD nearest points')
                        ja, jb = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
                        self._mujoco.mj_jac(self.model, self.data, ja, None, segment[:3], int(self.model.geom_bodyid[a]))
                        self._mujoco.mj_jac(self.model, self.data, jb, None, segment[3:], int(self.model.geom_bodyid[b]))
                        gradient = (delta/norm) @ (jb-ja)[:, self._dofs]
                        gradients.append(gradient)
                        rates.append(-DISTANCE_GAIN_S_INV*(gap-TARGET_DISTANCE_M))
        report = dict(passed=not failures, margin_m=.002, minimum_distance_m=minimum,
            minimum_pair=minimum_pair if minimum < CAD_DISTANCE_QUERY_M else None,
            minimum_distance_is_lower_bound=minimum >= CAD_DISTANCE_QUERY_M,
            distance_query_limit_m=CAD_DISTANCE_QUERY_M,
            checked_geom_pairs=count, failures=failures[:8],
            stationary_right_exceptions=[sorted(p) for p in STATIC_RIGHT_PAIRS],
            stationary_right_binding_tolerance_rad=self.right_tolerance,
            stationary_right_held_feedback_tolerance_rad=RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD,
            stationary_right_shoulder_pitch_feedback_tolerance_rad=RIGHT_SHOULDER_PITCH_FEEDBACK_TOLERANCE_RAD,
            hand_closure_fraction=self._closure_fraction, raw_proxy_findings_preserved=True,
            proxy_self_count=len(raw['self_collisions']), proxy_world_count=len(raw['world_collisions']),
            raw_proxy_self_collisions=raw['self_collisions'], raw_proxy_world_collisions=raw['world_collisions'])
        return report, gradients, rates

    def propose(self, positions, target_position, target_rotation, target_velocity, dt, command_positions,
                *, captured=False, face_target=False, face_target_position=None):
        from .conveyor_sim import _rotation_error
        from .conveyor_motion_constraints import solve_tracking_velocity
        values = self._resolve(positions)
        observation = self.observe(values)
        desired_position = _vector(target_position, 3, 'Target position')
        feedforward = _vector(target_velocity, 3, 'Target velocity')
        rotation = np.asarray(target_rotation, dtype=float)
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5)
                or np.linalg.det(rotation) < .99999):
            raise ValueError('Target rotation must be an SO(3) matrix')
        if isinstance(dt, bool) or not math.isfinite(dt) or not 0 < dt <= .2:
            raise ValueError('Tracking period must be between zero and 0.2 seconds')
        command = self._command(command_positions)
        q_command = _vector([command[n] for n in self.joint_names], len(self.joint_names), 'Previous command')
        initial_qpos = self.data.qpos.copy()
        attempts = []
        try:
            cad, gradients, rates = self._cad(constraints=True)
            if not cad['passed']:
                return dict(blocked=True, positions=None, report=dict(reason='measured_pose_cad', cad=cad))
            error = desired_position-observation['position_m']
            rotation_error = _rotation_error(rotation, observation['rotation'])
            jac = observation['jacobian'].copy()
            jac[3:] *= .16
            # A late cycle must still integrate the conveyor feedforward over
            # its full elapsed time. Feedback corrects a delayed measured pose,
            # though: multiplying that correction by a 200 ms catch-up step
            # amplified real PD lag and CAD seam cost in the 16:11 trace.
            # Keep one nominal 20 Hz correction, while leaving feedforward,
            # joint speed limits and all measured-to-command checks intact.
            feedback_correction_period = min(dt, .05)
            feedback_fraction = feedback_correction_period/dt
            feedback_gain = 3.*self.motion_speed_scale*feedback_fraction
            twist = np.r_[feedback_gain*error+feedforward, .16*feedback_gain*rotation_error]
            low = np.maximum(-self.speed_caps, (self.lower-q_command)/dt)
            high = np.minimum(self.speed_caps, (self.upper-q_command)/dt)
            waist_preference = 0.
            heading = None
            if not self.waist_held and not captured:
                # Same weak heading objective as coordinated simulation. Use
                # the measured torso origin and an AGV-frame visual target.
                relative = desired_position-observation['T_base_torso'][:3, 3]
                desired = np.clip(math.atan2(relative[1], relative[0]), self.lower[-1], self.upper[-1])
                angular_feedforward = ((relative[0]*feedforward[1]-relative[1]*feedforward[0])
                                       / max(.001, float(relative[:2]@relative[:2])))
                waist_preference = float(np.clip(.8*self.motion_speed_scale*feedback_fraction*(desired-values['torso_Joint'])+angular_feedforward,
                                                  low[-1], high[-1]))
                if face_target:
                    facing_point = (desired_position if face_target_position is None else
                                    _vector(face_target_position, 3, 'Facing target position'))
                    heading = self._target_heading(values, facing_point, feedforward)
                    waist_preference = float(np.clip(.8*self.motion_speed_scale*feedback_fraction*
                        (heading['target_joint_rad']-values['torso_Joint'])+heading['joint_feedforward_rad_s'],
                        low[-1], high[-1]))
            for scale in (1., .5, .25, .125):
                heading_options = (dict(waist_weight=1., preserve_task_for_waist=True)
                                   if face_target and not self.waist_held and not captured else {})
                velocity, solver = solve_tracking_velocity(jac, twist,
                    np.maximum(low, -self.speed_caps*scale), np.minimum(high, self.speed_caps*scale), gradients, rates,
                    waist_index=None if self.waist_held else len(self.joint_names)-1,
                    waist_preference=waist_preference, **heading_options)
                attempts.append(dict(scale=scale, solver=solver))
                if velocity is None:
                    continue
                candidate = q_command+velocity*dt
                # Review the measured-to-command seam as well as the target;
                # command integration stays based on the last writer setpoint.
                result, measured, seam_delta, steps = self._command_seam(values, command, candidate)
                worst, passed = cad, True
                for i in range(1, steps+1):
                    trial = dict(values)
                    trial.update(zip(STREAM_JOINTS, measured+seam_delta*i/steps))
                    self._apply(trial)
                    checked, _, _ = self._cad()
                    if checked['minimum_distance_m'] < worst['minimum_distance_m']:
                        worst = checked
                    if not checked['passed']:
                        passed = False
                        attempts[-1]['cad'] = checked
                        break
                if passed:
                    return dict(blocked=False, positions=result, report=dict(
                        reason='accepted', frame_id='AGV_link', tcp_link='left_grasp_tcp',
                        control_dofs=len(self.joint_names), control_mode=self.control_mode,
                        joint_names=list(self.joint_names), waist_held=self.waist_held, simulated_object_used=False,
                        simulation_height_offset_m=0., virtual_simulation_tcp_used=False,
                        position_error_m=float(np.linalg.norm(error)),
                        rotation_error_rad=float(np.linalg.norm(rotation_error)),
                        control_period_s=dt,
                        feedback_correction_period_s=feedback_correction_period,
                        **(dict(heading=heading, face_target=True) if heading is not None else {}),
                        cad=worst, seam_samples=steps, attempts=attempts))
                self._apply(values)
            return dict(blocked=True, positions=None, report=dict(reason='no_feasible_tracking_step',
                cad=cad, attempts=attempts))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return dict(blocked=True, positions=None, report=dict(reason='model_query_failed', error=str(exc), attempts=attempts))
        finally:
            self.data.qpos[:] = initial_qpos
            self.sequence.core._forward()

    def propose_joint_step(self, positions, waypoint, dt, command_positions):
        """Rate-limited global-path step with the SAME measured CAD seam audit."""
        values = self._resolve(positions)
        self._apply(values)
        initial = self.data.qpos.copy()
        waypoint = _vector(waypoint, len(self.joint_names), 'Joint waypoint')
        command = self._command(command_positions)
        previous = _vector([command[n] for n in self.joint_names], len(self.joint_names), 'Previous command')
        if (isinstance(dt, bool) or not math.isfinite(dt) or not 0 < dt <= .2
                or np.any(waypoint < self.lower) or np.any(waypoint > self.upper)
                or np.any(previous < self.lower) or np.any(previous > self.upper)):
            raise ValueError('Invalid global path step')
        delta = waypoint-previous
        delta *= min(1., 1./max(1e-12, float(np.max(np.abs(delta)/(self.speed_caps*dt)))))
        candidate = previous+delta
        result, measured, seam_delta, steps = self._command_seam(values, command, candidate)
        worst = None
        try:
            for index in range(steps+1):
                trial = {**values, **dict(zip(STREAM_JOINTS, measured+seam_delta*index/steps))}
                self._apply(trial)
                checked, _, _ = self._cad()
                if worst is None or checked['minimum_distance_m'] < worst['minimum_distance_m']:
                    worst = checked
                if not checked['passed']:
                    return dict(blocked=True, positions=None, report=dict(reason='global_path_measured_seam_cad', cad=checked))
            return dict(blocked=False, positions=result, report=dict(reason='global_path_step',
                cad=worst, seam_samples=steps, waist_held=self.waist_held,
                control_mode=self.control_mode, joint_names=list(self.joint_names), control_dofs=len(self.joint_names),
                waypoint_error_rad=float(np.max(np.abs(np.array([values[n] for n in self.joint_names])-waypoint)))))
        finally:
            self.data.qpos[:] = initial
            self.sequence.core._forward()

    def close(self):
        self.sequence.close()
