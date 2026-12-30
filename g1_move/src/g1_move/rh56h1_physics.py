"""Offline RH56H1 six-channel contact simulation using the supplied CAD.

The interface range is documented by the manufacturer. Linkage, motor response,
friction, component inertia and angle-to-CAD mapping are explicitly estimates.
Only the palm is constrained to a motion target. The object is always a free
body and can slip or fall; no cube attachment, pose replay or grasp weld exists.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from .control_model import mujoco
from .conveyor_hand_model import GRASP_CENTER_LOCAL, TIP_SITES


def _text(values):
    return ' '.join(format(float(value), '.12g') for value in values)


def load_physics_config(root):
    return json.loads((Path(root) / 'config/rh56h1_physics.json').read_text())


def _vector(value, length, label):
    values = np.asarray(value, dtype=float)
    if values.shape != (length,) or not np.all(np.isfinite(values)):
        raise ValueError(f'{label} must contain {length} finite values')
    return values


def _quaternion(value):
    value = _vector(value, 4, 'wxyz quaternion')
    norm = float(np.linalg.norm(value))
    if norm < 1e-8:
        raise ValueError('Quaternion has zero norm')
    return value / norm


def augment_contact_hand(xml, root, *, dynamics=False):
    """Replace original left whole mesh with the same 22 CAD parts/10 hinges.

    Shared by the robot renderer and this separate dynamics world. Names of the
    previous five hinges are preserved. ``dynamics=False`` disables contacts and
    adds no actuators; the caller copies the actual physics joint positions.
    """
    root = Path(root)
    config = load_physics_config(root)
    hand = xml.find(".//body[@name='left_rh56h1_visual']")
    asset = xml.find('asset')
    if hand is None or asset is None:
        raise ValueError('Missing original left RH56H1 attachment/asset')
    if hand.findall('body') or len(hand.findall('geom')) != 1:
        raise ValueError('Expected the original unsplit RH56H1 CAD attachment')
    old = hand.find('geom')
    if old.get('mesh') != 'rh56h1_left':
        raise ValueError('Expected original RH56H1 left mesh')
    appearance = {key: old.get(key, default) for key, default in [('rgba', '.65 .65 .68 1'), ('group', '1')]}
    hand.remove(old)
    bodies, pivots = {}, {}
    for spec in config['joints']:
        pivot = np.asarray(spec['pivot'])
        parent = hand if spec['parent'] is None else bodies[spec['parent']]
        parent_pivot = np.zeros(3) if spec['parent'] is None else pivots[spec['parent']]
        body = ET.SubElement(parent, 'body', name='left_h1_' + spec['name'] + '_body', pos=_text(pivot - parent_pivot))
        # The fused CAD lacks a separate abduction bearing. Allocate 2 g of the
        # total hand mass to this virtual bearing, with estimated box inertia.
        if spec['name'] == 'thumb_abduction':
            ET.SubElement(body, 'inertial', pos='0 0 0', mass='.002', diaginertia='1.333333333e-7 1.333333333e-7 1.333333333e-7')
        ET.SubElement(body, 'joint', name='left_h1_' + spec['name'], type='hinge', axis=_text(spec['axis']),
                      range=_text(spec['range']), limited='true', damping=str(config['joint_damping']), armature=str(config['joint_armature']))
        bodies[spec['name']], pivots[spec['name']] = body, pivot
    assignment = {i: spec['name'] for spec in config['joints'] for i in spec['solids']}
    volumes = {part['index']: part['volume_mm3'] for part in config['parts']}
    total_volume = sum(volumes.values())
    for i in range(22):
        path = root / 'models/conveyor_rh56h1' / f'solid_{i:02d}.stl'
        if not path.is_file():
            raise FileNotFoundError(path)
        name = f'left_h1_cad_part_{i:02d}'
        ET.SubElement(asset, 'mesh', name=name, file=str(path.resolve()), scale='.001 .001 .001')
        part = assignment.get(i)
        body = hand if part is None else bodies[part]
        pos = np.zeros(3) if part is None else -pivots[part]
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, pos=_text(pos),
                      mass=str((config['total_hand_mass_kg'] - .002) * volumes[i] / total_volume),
                      contype='1' if dynamics else '0', conaffinity='7' if dynamics else '0',
                      friction=_text(config['friction']), condim='6', solref='.01 1', **appearance)
    # Inertia is computed from actual closed STEP solids, not their convex
    # collision hulls. Material densities remain unknown, so one uniform density
    # is scaled to the approximate manufacturer total mass (minus virtual bearing).
    for part_name in [None, *bodies]:
        indices = [i for i in range(22) if assignment.get(i) == part_name]
        if not indices:
            continue
        parts = [config['parts'][i] for i in indices]
        density = (config['total_hand_mass_kg'] - .002) / total_volume
        masses = np.asarray([density * part['volume_mm3'] for part in parts])
        centers = np.asarray([part['center_of_mass_mm'] for part in parts]) * .001
        mass = float(sum(masses))
        center = np.sum(masses[:, None] * centers, axis=0) / mass
        inertia = np.zeros((3, 3))
        for part, part_mass, part_center in zip(parts, masses, centers):
            xx, yy, zz, xy, xz, yz = part['inertia_volume_mm5']
            tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) * density * 1e-6
            offset = part_center - center
            inertia += tensor + part_mass * (np.eye(3) * np.dot(offset, offset) - np.outer(offset, offset))
        parent = hand if part_name is None else bodies[part_name]
        pivot = np.zeros(3) if part_name is None else pivots[part_name]
        ET.SubElement(parent, 'inertial', pos=_text(center - pivot), mass=str(mass),
                      fullinertia=_text([inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]))
    ET.SubElement(hand, 'site', name='left_h1_grasp_center', pos=_text(GRASP_CENTER_LOCAL), size='.001', rgba='0 0 0 0', group='5')
    for name, (body_name, point) in TIP_SITES.items():
        ET.SubElement(bodies[body_name], 'site', name='left_h1_' + name + '_tip',
                      pos=_text(np.asarray(point) - pivots[body_name]), size='.001', rgba='0 0 0 0', group='5')
    if dynamics:
        equality = xml.find('equality')
        if equality is None:
            equality = ET.SubElement(xml, 'equality')
        actuator = xml.find('actuator')
        if actuator is None:
            actuator = ET.SubElement(xml, 'actuator')
        contact = xml.find('contact')
        if contact is None:
            contact = ET.SubElement(xml, 'contact')
        # Thumb base is fused into the supplied palm CAD. The extra estimated
        # abduction frame makes it a grandchild, so explicitly retain the usual
        # structural parent-child collision exclusion for this bearing pair.
        ET.SubElement(contact, 'exclude', body1='left_rh56h1_visual', body2='left_h1_thumb_flexion_body')
        specs = {spec['name']: spec for spec in config['joints']}
        for finger in ('index', 'middle', 'ring', 'little'):
            ratio = specs[finger + '_distal']['closed'] / specs[finger + '_proximal']['closed']
            ET.SubElement(equality, 'joint', name='estimated_' + finger + '_coupling',
                          joint1='left_h1_' + finger + '_distal', joint2='left_h1_' + finger + '_proximal',
                          polycoef=_text([0, ratio, 0, 0, 0]), solref='.002 1', solimp='.99 .999 .001')
        for channel, joint in zip(config['channel_order'], ('little_proximal', 'ring_proximal', 'middle_proximal', 'index_proximal', 'thumb_flexion', 'thumb_abduction')):
            ET.SubElement(actuator, 'position', name='drive_' + channel, joint='left_h1_' + joint,
                          kp=str(config['servo_kp']), kv=str(config['servo_kv']),
                          forcerange='-.5 .5', forcelimited='true')
    return config


class Rh56H1Physics:
    """Six actuator channels, simulated sensors and one unconstrained cube.

    Call reset once with world poses, then set_command and step. Quaternion
    arguments are wxyz. There is no socket, serial or hardware transport.
    """
    def __init__(self, root):
        self.root = Path(root)
        self.config = load_physics_config(root)
        self.model = self.data = None
        self.metadata = {key: copy.deepcopy(value) for key, value in self.config.items() if key not in ('parts', 'joints')}
        self.metadata.update(contact_dynamics=True, physical_grasp_verified=False, hardware_enabled=False,
                             cube_attachment=False, modeled_joint_count=10, manufacturer_joint_count=None, manufacturer_joint_count_sources=copy.deepcopy(self.config['manufacturer_joint_count_sources']),
                             measured_feedback=False, feedback_source='MuJoCo state/contact solver')

    def reset(self, *, palm_position, palm_quaternion, cube_position, cube_quaternion,
              belt_geometry, belt_velocity=(0., 0., 0.), angles=None):
        palm_position = _vector(palm_position, 3, 'palm_position')
        palm_quaternion = _quaternion(palm_quaternion)
        cube_position = _vector(cube_position, 3, 'cube_position')
        cube_quaternion = _quaternion(cube_quaternion)
        velocity = _vector(belt_velocity, 3, 'belt_velocity')
        boxes = copy.deepcopy(belt_geometry)
        belt = next((box for box in boxes if box['name'] == 'work_table'), None)
        if belt is None:
            raise ValueError('belt_geometry must include work_table')
        axis = velocity / np.linalg.norm(velocity) if np.linalg.norm(velocity) > 1e-9 else np.array([0., 1., 0.])
        xml = ET.fromstring('<mujoco><compiler angle="radian"/><option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="10"/><asset/><worldbody/><equality/><actuator/></mujoco>')
        xml.find('option').set('timestep', str(self.config['physics_timestep_s']))
        world = xml.find('worldbody')
        hand = ET.SubElement(world, 'body', name='left_rh56h1_visual', pos=_text(palm_position), quat=_text(palm_quaternion))
        ET.SubElement(hand, 'freejoint', name='palm_free')
        ET.SubElement(hand, 'geom', mesh='rh56h1_left')
        augment_contact_hand(xml, self.root, dynamics=True)
        ET.SubElement(world, 'body', name='palm_target', mocap='true', pos=_text(palm_position), quat=_text(palm_quaternion))
        ET.SubElement(xml.find('equality'), 'weld', name='palm_motion_constraint', body1='palm_target', body2='left_rh56h1_visual', solref='.002 1', solimp='.99 .999 .001')
        # A prescribed slide speed represents material flow through a stationary
        # conveyor envelope. Only this belt coordinate is wrapped every substep.
        material = ET.SubElement(world, 'body', name='belt_material', pos='0 0 0')
        ET.SubElement(material, 'joint', name='belt_flow', type='slide', axis=_text(axis), damping='0')
        for box in boxes:
            parent = material if box['name'] == 'work_table' else world
            quat = _quaternion([box['quaternion_xyzw'][3], *box['quaternion_xyzw'][:3]])
            ET.SubElement(parent, 'geom', name='surface_' + box['name'], type='box',
                          pos=_text(box['position']), quat=_text(quat), size=_text(np.asarray(box['size']) / 2.),
                          mass='1000', contype='4', conaffinity='2', friction=_text(self.config['friction']), condim='6')
        cube = ET.SubElement(world, 'body', name='cube', pos=_text(cube_position), quat=_text(cube_quaternion))
        ET.SubElement(cube, 'freejoint', name='cube_free')
        ET.SubElement(cube, 'geom', name='cube_geom', type='box', size='.025 .025 .025', mass=str(self.config['cube_mass_kg']),
                      contype='2', conaffinity='5', condim='6', friction=_text(self.config['friction']), solref='.01 1')
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.joint_names = ['left_h1_' + spec['name'] for spec in self.config['joints']]
        self._joint_qpos = np.array([int(self.model.joint(name).qposadr[0]) for name in self.joint_names])
        self._actuator_joint_names = ['left_h1_' + name for name in ('little_proximal', 'ring_proximal', 'middle_proximal', 'index_proximal', 'thumb_flexion', 'thumb_abduction')]
        self._drive_qpos = np.array([int(self.model.joint(name).qposadr[0]) for name in self._actuator_joint_names])
        self._cube_body = int(self.model.body('cube').id)
        self._cube_geom = int(self.model.geom('cube_geom').id)
        self._cube_qpos = int(self.model.joint('cube_free').qposadr[0])
        self._cube_dof = int(self.model.joint('cube_free').dofadr[0])
        self._palm_body = int(self.model.body('left_rh56h1_visual').id)
        self._belt_qpos = int(self.model.joint('belt_flow').qposadr[0])
        self._belt_dof = int(self.model.joint('belt_flow').dofadr[0])
        self._belt_axis = axis
        self._previous_palm_position = palm_position.copy()
        self._previous_palm_quaternion = palm_quaternion.copy()
        self._initial_cube_position = cube_position.copy()
        self._angles_command = np.asarray(self.config['default_open_angles'], dtype=float)
        self._angles_setpoint = self._angles_command.copy()
        self._speeds = np.asarray(self.config['default_speeds'], dtype=float)
        self._forces_g = np.asarray([*self.config['default_force_g'][:5], 0.], dtype=float)
        self.set_command(angles=angles if angles is not None else self._angles_command)
        self._angles_setpoint = self._angles_command.copy()
        self._geometry_saturated = [False] * 6
        targets = self._angle_targets(self._angles_setpoint)
        self.data.qpos[self._drive_qpos] = targets
        specs = {spec['name']: spec for spec in self.config['joints']}
        for finger in ('index', 'middle', 'ring', 'little'):
            proximal = self.model.joint('left_h1_' + finger + '_proximal').qposadr[0]
            distal = self.model.joint('left_h1_' + finger + '_distal').qposadr[0]
            self.data.qpos[distal] = self.data.qpos[proximal] * specs[finger + '_distal']['closed'] / specs[finger + '_proximal']['closed']
        self.data.ctrl[:] = targets
        self.data.qvel[self._cube_dof:self._cube_dof + 3] = velocity
        self.data.qvel[self._belt_dof] = float(np.dot(velocity, axis))
        self.numerical_fault = None
        self._last_contacts, self._force_feedback_g = [], np.zeros(6)
        self._self_contacts, self._environment_contacts = [], []
        self._supported_by_belt = False
        self._grasp_reference_local = None
        self._slip_m = None
        self._contact_hold_s = 0.
        self._last_contact_channels = set()
        mujoco.mj_forward(self.model, self.data)
        return self.snapshot()

    def set_command(self, *, angles=None, speeds=None, forces=None):
        """Atomic six-channel commands; -1 leaves a channel unchanged."""
        proposed = []
        for values, current, lower, upper, label in (
            (angles, self._angles_command, self.config['device_min'], self.config['device_max'], 'angles'),
            (speeds, self._speeds, [0] * 6, [3000] * 5 + [20], 'speeds'),
            (forces, self._forces_g, [0] * 6, [900] * 6, 'forces')):
            updated = current.copy()
            if values is not None:
                raw = list(values)
                if label == 'forces' and len(raw) == 6:
                    if raw[5] not in (None, -1):
                        raise ValueError('Thumb abduction has no manufacturer force threshold; use None or -1')
                    raw[5] = -1
                if len(raw) != 6 or any(isinstance(v, (bool, str)) or not isinstance(v, (int, float, np.number)) or not math.isfinite(v) or float(v) != int(v) for v in raw):
                    raise ValueError(f'{label} requires six integer values')
                for i, value in enumerate(raw):
                    if value == -1:
                        continue
                    if not lower[i] <= value <= upper[i]:
                        raise ValueError(f'{label}[{i}] outside [{lower[i]}, {upper[i]}]')
                    updated[i] = value
            proposed.append(updated)
        self._angles_command, self._speeds, self._forces_g = proposed

    def _angle_targets(self, angles):
        specs = {spec['name']: spec for spec in self.config['joints']}
        targets = []
        saturated = []
        for i, joint in enumerate(self._actuator_joint_names):
            spec = specs[joint.removeprefix('left_h1_')]
            if i == 5:
                target = (angles[i] - self.config['cad_open_angles'][i]) * math.pi / 1800.
            else:
                denominator = self.config['fit_closed_angles'][i] - self.config['cad_open_angles'][i]
                target = (angles[i] - self.config['cad_open_angles'][i]) / denominator * spec['closed']
            low, high = spec['range']
            if i < 4:
                ratio = specs[spec['name'].replace('proximal', 'distal')]['closed'] / spec['closed']
                distal_low, distal_high = specs[spec['name'].replace('proximal', 'distal')]['range']
                low, high = max(low, distal_low / ratio), min(high, distal_high / ratio)
            bounded = float(np.clip(target, low, high))
            saturated.append(bool(abs(bounded - target) > 1e-10))
            targets.append(bounded)
        self._geometry_saturated = saturated
        return np.asarray(targets)

    def _actual_angles(self):
        specs = {spec['name']: spec for spec in self.config['joints']}
        values = []
        for i, joint in enumerate(self._actuator_joint_names):
            q = float(self.data.qpos[self._drive_qpos[i]])
            if i == 5:
                value = self.config['cad_open_angles'][i] + q * 1800. / math.pi
            else:
                value = self.config['cad_open_angles'][i] + q / specs[joint.removeprefix('left_h1_')]['closed'] * (self.config['fit_closed_angles'][i] - self.config['cad_open_angles'][i])
            values.append(value)
        return values

    def _check_numerics(self, stage, before=None):
        if self.numerical_fault is not None:
            raise RuntimeError('MuJoCo numerical fault latched: ' + json.dumps(self.numerical_fault))
        bad_arrays = [name for name in ('qpos', 'qvel', 'qacc', 'ctrl') if not np.all(np.isfinite(getattr(self.data, name)))]
        warnings = {}
        for label in ('BADQPOS', 'BADQVEL', 'BADQACC', 'BADCTRL'):
            code = int(getattr(mujoco.mjtWarning, 'mjWARN_' + label))
            current = int(self.data.warning[code].number)
            previous = 0 if before is None else before[label]
            if current > previous:
                warnings[label] = dict(code=code, count=current, last_info=int(self.data.warning[code].lastinfo))
        if bad_arrays or warnings:
            self.numerical_fault = dict(stage=stage, simulation_time_s=float(self.data.time),
                                        nonfinite_arrays=bad_arrays, warnings=warnings,
                                        manufacturer_error_bits=None)
            raise RuntimeError('MuJoCo numerical fault: ' + json.dumps(self.numerical_fault))
        return {label: int(self.data.warning[int(getattr(mujoco.mjtWarning, 'mjWARN_' + label))].number)
                for label in ('BADQPOS', 'BADQVEL', 'BADQACC', 'BADCTRL')}

    def step(self, dt, *, palm_position, palm_quaternion, belt_velocity=(0., 0., 0.)):
        if self.model is None:
            raise RuntimeError('Call reset before stepping')
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError('dt must be finite in (0, .1] seconds')
        self._check_numerics('before_step')
        target_pos = _vector(palm_position, 3, 'palm_position')
        target_quat = _quaternion(palm_quaternion)
        velocity = _vector(belt_velocity, 3, 'belt_velocity')
        perpendicular = velocity - self._belt_axis * np.dot(velocity, self._belt_axis)
        if np.linalg.norm(perpendicular) > 1e-8:
            raise ValueError('Belt direction cannot change after reset')
        n = max(1, int(math.ceil(dt / self.config['physics_timestep_s'])))
        h = dt / n
        self.model.opt.timestep = h
        begin_pos = self._previous_palm_position.copy()
        begin_quat = self._previous_palm_quaternion.copy()
        if np.dot(begin_quat, target_quat) < 0:
            target_quat = -target_quat
        for i in range(n):
            fraction = (i + 1) / n
            self.data.mocap_pos[0] = begin_pos + fraction * (target_pos - begin_pos)
            self.data.mocap_quat[0] = _quaternion(begin_quat + fraction * (target_quat - begin_quat))
            # This prescribed conveyor material velocity is the only coordinate
            # reset during stepping. The cube's qpos/qvel are never overwritten.
            self.data.qpos[self._belt_qpos] = 0.
            self.data.qvel[self._belt_dof] = float(np.dot(velocity, self._belt_axis))
            ranges = np.asarray(self.config['device_max']) - self.config['device_min']
            normalized_speed = np.r_[self._speeds[:5] / 2000., self._speeds[5] / 20.]
            delta = self._angles_command - self._angles_setpoint
            max_delta = ranges * normalized_speed * h
            # Estimated force-control threshold freezes further closing target
            # motion after sensed object contact, while retaining servo effort.
            closing = delta < 0
            blocked = closing & (self._force_feedback_g >= self._forces_g)
            blocked[5] = False
            self._angles_setpoint += np.where(blocked, 0., np.clip(delta, -max_delta, max_delta))
            self.data.ctrl[:] = self._angle_targets(self._angles_setpoint)
            effort = np.minimum(.55, self._forces_g * .00980665 * self.config['force_lever_arm_m'])
            effort[5] = self.config['thumb_abduction_torque_limit_nm']
            self.model.actuator_forcerange[:, 0] = -effort
            self.model.actuator_forcerange[:, 1] = effort
            warnings_before = self._check_numerics('before_substep')
            mujoco.mj_step(self.model, self.data)
            self._check_numerics('after_substep', warnings_before)
            self._read_contacts(h)
        # Forward updates xpose to the just-integrated qpos for renderer transfer.
        mujoco.mj_forward(self.model, self.data)
        self._previous_palm_position, self._previous_palm_quaternion = target_pos.copy(), target_quat.copy()
        if self._grasp_reference_local is not None:
            local = self.data.xmat[self._palm_body].reshape(3, 3).T @ (self.data.xpos[self._cube_body] - self.data.xpos[self._palm_body])
            self._slip_m = float(np.linalg.norm(local - self._grasp_reference_local))
        return self.snapshot()

    def _read_contacts(self, dt):
        rows, forces = [], np.zeros(6)
        self_contacts, environment_contacts = [], []
        channels = set()
        self._supported_by_belt = False
        part_channels = {part: channel for channel, finger in enumerate(('little', 'ring', 'middle', 'index', 'thumb', 'thumb'))
                         for spec in self.config['joints'] if spec['name'].startswith(finger + '_') for part in spec['solids']}
        # Thumb contact measures bending load; no independent abduction sensor
        # model exists, so the abduction channel remains zero rather than copied.
        for spec in self.config['joints']:
            if spec['name'].startswith('thumb_'):
                for part in spec['solids']:
                    part_channels[part] = 4
        for k in range(self.data.ncon):
            contact = self.data.contact[k]
            if self._cube_geom not in contact.geom:
                names = [self.model.geom(int(g)).name for g in contact.geom]
                hands = [name.startswith('left_h1_cad_part_') for name in names]
                if any(hands):
                    vector = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, k, vector)
                    row = dict(geoms=names, normal_force_n=max(0., float(vector[0])), penetration_m=max(0., -float(contact.dist)))
                    if all(hands):
                        self_contacts.append(row)
                    else:
                        environment_contacts.append(row)
                continue
            other = int(contact.geom[0] if contact.geom[1] == self._cube_geom else contact.geom[1])
            name = self.model.geom(other).name
            vector = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, k, vector)
            normal_force = max(0., float(vector[0]))
            if name == 'surface_work_table' and normal_force > .01:
                self._supported_by_belt = True
            if not name.startswith('left_h1_cad_part_'):
                continue
            part = int(name.rsplit('_', 1)[1])
            channel = part_channels.get(part)
            if channel is not None and normal_force > .01:
                channels.add(channel)
                forces[channel] += normal_force / .00980665
            rows.append(dict(part=name, channel=None if channel is None else self.config['channel_order'][channel],
                             normal_force_n=normal_force, tangential_force_n=vector[1:3].tolist(),
                             torque_nm=vector[3:].tolist(), position_m=contact.pos.tolist(), penetration_m=max(0., -float(contact.dist))))
        opposed = 4 in channels and bool(channels & {0, 1, 2, 3})
        palm_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self._palm_body, palm_velocity, 0)
        offset = self.data.xpos[self._cube_body] - self.data.xpos[self._palm_body]
        relative_velocity = self.data.qvel[self._cube_dof:self._cube_dof + 3] - palm_velocity[3:] - np.cross(palm_velocity[:3], offset)
        stable = opposed and float(np.linalg.norm(relative_velocity)) <= .02
        self._contact_hold_s = self._contact_hold_s + dt if stable else 0.
        if opposed and self._grasp_reference_local is None:
            self._grasp_reference_local = self.data.xmat[self._palm_body].reshape(3, 3).T @ (self.data.xpos[self._cube_body] - self.data.xpos[self._palm_body])
        self._last_contacts, self._force_feedback_g, self._last_contact_channels = rows, forces, channels
        self._self_contacts, self._environment_contacts = self_contacts, environment_contacts

    def joint_positions(self):
        return {name: float(self.data.qpos[address]) for name, address in zip(self.joint_names, self._joint_qpos)}

    def snapshot(self):
        if self.model is None:
            raise RuntimeError('Call reset before snapshot')
        self._check_numerics('snapshot')
        pose = self.data.xpos[self._cube_body].copy()
        palm = self.data.xpos[self._palm_body].copy()
        qvel = self.data.qvel[self._cube_dof:self._cube_dof + 6].copy()
        palm_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self._palm_body, palm_velocity, 0)
        relative_velocity = qvel[:3] - palm_velocity[3:] - np.cross(palm_velocity[:3], pose - palm)
        relative_speed = float(np.linalg.norm(relative_velocity))
        actual_angles = self._actual_angles()
        statuses = []
        for i, (actual, target) in enumerate(zip(actual_angles, self._angles_command)):
            if i < 5 and self._force_feedback_g[i] >= self._forces_g[i] and self._forces_g[i] > 0:
                statuses.append(3)
            elif abs(actual - target) <= 5:
                statuses.append(2)
            else:
                statuses.append(1 if target < actual else 0)
        return dict(time_s=float(self.data.time), cube_position_m=pose.tolist(), cube_quaternion_wxyz=self.data.xquat[self._cube_body].tolist(),
                    cube_velocity_m_s=qvel[:3].tolist(), relative_velocity_m_s=relative_velocity.tolist(), relative_speed_m_s=relative_speed, cube_angular_velocity_rad_s=qvel[3:].tolist(),
                    joint_positions=self.joint_positions(), angles_command=self._angles_command.tolist(),
                    angles_setpoint=self._angles_setpoint.tolist(), angles_actual=np.rint(np.clip(self._actual_angles(), self.config['device_min'], self.config['device_max'])).astype(int).tolist(),
                    angles_actual_unclamped=self._actual_angles(),
                    speeds_command=self._speeds.tolist(), forces_command_g=[*self._forces_g[:5].tolist(), None],
                    forces_actual_g=[*self._force_feedback_g[:5].tolist(), None], force_g=[*self._force_feedback_g[:5].tolist(), None],
                    status_codes=statuses, error_codes=[0]*6, current_ma=[None]*6, temperature_c=[None]*6,
                    force_threshold_reached=[*(self._force_feedback_g[:5] >= self._forces_g[:5]).tolist(), None],
                    actuator_force_nm=self.data.actuator_force.tolist(), contacts=copy.deepcopy(self._last_contacts),
                    self_contacts=copy.deepcopy(self._self_contacts), environment_contacts=copy.deepcopy(self._environment_contacts),
                    contacting_channels=[self.config['channel_order'][i] for i in sorted(self._last_contact_channels)],
                    contact_hold_s=self._contact_hold_s, opposed_finger_contact=4 in self._last_contact_channels and bool(self._last_contact_channels & {0, 1, 2, 3}),
                    contact_hold_ready=self._contact_hold_s >= .25 and relative_speed <= .02, supported_by_belt=self._supported_by_belt,
                    cube_lift_m=float(pose[2] - self._initial_cube_position[2]),
                    relative_slip_m=self._slip_m, relative_slip_reference='Palm-relative cube centre at first opposed finger contact after reset', palm_actual_position_m=palm.tolist(),
                    palm_actual_quaternion_wxyz=self.data.xquat[self._palm_body].tolist(),
                    palm_desired_position_m=self._previous_palm_position.tolist(),
                    palm_tracking_error_m=float(np.linalg.norm(palm - self._previous_palm_position)),
                    geometry_mapping_saturated=self._geometry_saturated[:],
                    contact_dynamics_enabled=True, cube_attachment=False, physical_grasp_verified=False,
                    hardware_enabled=False, model_joint_count=10, manufacturer_joint_count=None, manufacturer_joint_count_sources=copy.deepcopy(self.config['manufacturer_joint_count_sources']),
                    actuator_count=int(self.model.nu), force_feedback_basis='Simulated cube-contact normal load summed by CAD finger; not calibrated device sensor',
                    metadata=copy.deepcopy(self.metadata))
