"""Pure gravity diagnostics. No ROS, DDS, motor writer, or active control mode."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

LEFT_JOINTS = [
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
    'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint',
    'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
]


def vector(value, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError('invalid finite vector')
    return a


def rotation(axis, angle):
    axis = vector(axis, 3)
    norm = np.linalg.norm(axis)
    if norm < 1e-12 or not math.isfinite(angle):
        raise ValueError('invalid rotation')
    x, y, z = axis / norm
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + math.sin(angle)*k + (1-math.cos(angle))*(k@k)


def origin(element):
    t = np.eye(4)
    if element is not None:
        xyz = vector([float(v) for v in element.get('xyz', '0 0 0').split()], 3)
        r, p, y = vector([float(v) for v in element.get('rpy', '0 0 0').split()], 3)
        t[:3, :3] = rotation([0, 0, 1], y) @ rotation([0, 1, 0], p) @ rotation([1, 0, 0], r)
        t[:3, 3] = xyz
    return t


class GravityModel:
    """Static compensation torque = derivative of potential energy.

    Only branches containing requested joints and their descendants contribute.
    Unmeasured movable descendants must have explicitly declared assumptions.
    """
    def __init__(self, xml, root_link, controlled_joints, assumed_positions):
        if '<!DOCTYPE' in xml or '<!ENTITY' in xml:
            raise ValueError('URDF entities are not accepted')
        robot = ET.fromstring(xml)
        links = {x.get('name'): x for x in robot.findall('link')}
        joints = {x.get('name'): x for x in robot.findall('joint')}
        if len(links) != len(robot.findall('link')) or len(joints) != len(robot.findall('joint')):
            raise ValueError('duplicate URDF names')
        self.controlled_joints = tuple(controlled_joints)
        if not self.controlled_joints or len(set(self.controlled_joints)) != len(self.controlled_joints):
            raise ValueError('invalid controlled joints')
        if root_link not in links or not set(self.controlled_joints) <= set(joints):
            raise ValueError('missing root or controlled joint')
        self.assumed_positions = dict(assumed_positions)
        if set(self.assumed_positions) & set(self.controlled_joints):
            raise ValueError('measured joints cannot use assumed positions')
        if not all(math.isfinite(float(v)) for v in self.assumed_positions.values()):
            raise ValueError('nonfinite assumed position')
        parents, children = {}, {}
        for name, j in joints.items():
            parent = j.find('parent').get('link'); child = j.find('child').get('link')
            if parent not in links or child not in links or child in parents:
                raise ValueError('invalid URDF tree')
            parents[child] = (parent, name)
            children.setdefault(parent, []).append((name, child, j))
        needed = {root_link}
        for name in self.controlled_joints:
            link = joints[name].find('child').get('link'); seen = set()
            while link != root_link:
                if link in seen or link not in parents:
                    raise ValueError('controlled joint not rooted in requested frame')
                seen.add(link); needed.add(link); link = parents[link][0]
        self.entries = []
        visited = set()
        def walk(link, parent_index, joint, inside, ancestors):
            if link in visited:
                raise ValueError('cycle in URDF')
            visited.add(link)
            name, element = joint if joint else (None, None)
            kind = element.get('type') if element is not None else 'fixed'
            if kind not in ('fixed', 'revolute', 'continuous'):
                raise ValueError('unsupported gravity subtree joint type')
            moving = kind != 'fixed'
            if name in self.controlled_joints and not moving:
                raise ValueError('controlled joint must be revolute')
            if moving and name not in self.controlled_joints and name not in self.assumed_positions:
                raise ValueError('unmeasured joint needs explicit position: '+name)
            axis_element = element.find('axis') if element is not None else None
            axis = vector([float(v) for v in (axis_element.get('xyz') if axis_element is not None else '1 0 0').split()], 3)
            if np.linalg.norm(axis) < 1e-12:
                raise ValueError('zero joint axis')
            axis /= np.linalg.norm(axis)
            inertial = links[link].find('inertial')
            mass = float(inertial.find('mass').get('value')) if inertial is not None else 0.
            if not math.isfinite(mass) or mass < 0:
                raise ValueError('invalid mass')
            index = len(self.entries)
            ancestors = ancestors + ((name,) if name in self.controlled_joints else ())
            self.entries.append(dict(link=link, parent=parent_index, name=name, moving=moving,
                origin=origin(element.find('origin') if element is not None else None), axis=axis,
                mass=mass, com=origin(inertial.find('origin') if inertial is not None else None)[:3, 3],
                ancestors=ancestors, missing_inertial=inertial is None))
            inside = inside or name in self.controlled_joints
            for child_name, child, child_joint in children.get(link, []):
                if inside or child in needed:
                    walk(child, index, (child_name, child_joint), inside, ancestors)
        walk(root_link, None, None, False, ())
        self.total_mass_kg = sum(e['mass'] for e in self.entries if e['parent'] is not None)
        self.missing_inertial_links = [e['link'] for e in self.entries if e['missing_inertial'] and e['parent'] is not None]

    def evaluate(self, positions, gravity):
        g = vector(gravity, 3)
        if not 0 < np.linalg.norm(g) <= 20:
            raise ValueError('invalid gravity acceleration')
        q = dict(self.assumed_positions)
        for name in self.controlled_joints:
            if name not in positions or not math.isfinite(float(positions[name])):
                raise ValueError('missing/nonfinite measured joint: '+name)
            q[name] = float(positions[name])
        transforms, axes = [], {}
        torques = {j: 0. for j in self.controlled_joints}; potential = 0.
        for e in self.entries:
            t = (transforms[e['parent']] if e['parent'] is not None else np.eye(4)) @ e['origin']
            if e['moving']:
                if e['name'] in torques:
                    axes[e['name']] = (t[:3, :3]@e['axis'], t[:3, 3].copy())
                turn = np.eye(4); turn[:3, :3] = rotation(e['axis'], q[e['name']]); t = t@turn
            transforms.append(t)
            com = t[:3, :3]@e['com'] + t[:3, 3]
            force = e['mass']*g; potential -= float(force@com)
            for name in e['ancestors']:
                axis, anchor = axes[name]
                torques[name] -= float(axis@np.cross(com-anchor, force))
        return {'torque_nm': torques, 'potential_j': potential}


class ShadowLimiter:
    """Limits simulated torque only. Reset/rejection is NOT a hardware stop policy."""
    def __init__(self, caps, rate, max_dt=.1):
        self.caps = {k: float(v) for k, v in caps.items()}
        if not self.caps or any(not math.isfinite(v) or v <= 0 for v in self.caps.values()):
            raise ValueError('invalid shadow caps')
        if not all(math.isfinite(v) and v > 0 for v in (rate, max_dt)):
            raise ValueError('invalid rate/time step')
        self.rate, self.max_dt = rate, max_dt
        self.values = {k: 0. for k in self.caps}; self.last_time = None

    def step(self, raw, now):
        if set(raw) != set(self.caps) or not math.isfinite(now) or any(not math.isfinite(float(v)) for v in raw.values()):
            raise ValueError('invalid shadow input')
        if self.last_time is not None and now < self.last_time:
            raise ValueError('nonmonotonic time')
        dt = 0. if self.last_time is None else min(now-self.last_time, self.max_dt)
        result = {}
        for name, cap in self.caps.items():
            target = max(-cap, min(cap, float(raw[name])))
            delta = max(-self.rate*dt, min(self.rate*dt, target-self.values[name]))
            result[name] = self.values[name]+delta
        self.values, self.last_time = result, now
        return dict(result)


def decode_snapshot(data, age):
    if not math.isfinite(age) or not 0 <= age <= .10:
        raise ValueError('LowState file stale or invalid timestamp')
    arrays = {name: vector(data[name], 14) for name in ('position', 'velocity', 'effort') if name in data}
    if len(arrays) != 3:
        raise ValueError('position/velocity/effort arrays required')
    return {
        'q': dict(zip(LEFT_JOINTS, map(float, arrays['position'][:7]))),
        'dq': dict(zip(LEFT_JOINTS, map(float, arrays['velocity'][:7]))),
        'effort_nm': dict(zip(LEFT_JOINTS, map(float, arrays['effort'][:7]))),
        'stationary': bool(np.max(np.abs(arrays['velocity'][:7])) <= .03),
    }


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg.get('schema') != 'g1d_gravity_shadow_v1' or cfg.get('mode') not in ('disabled', 'shadow'):
        raise ValueError('only disabled/shadow mode is implemented')
    if cfg.get('execution_allowed') is not False or cfg.get('model_verified') is not False:
        raise ValueError('this diagnostic cannot authorize or verify live compensation')
    if set(cfg['shadow_abs_torque_caps_nm']) != set(LEFT_JOINTS):
        raise ValueError('shadow caps must specify the seven left joints')
    ShadowLimiter(cfg['shadow_abs_torque_caps_nm'], cfg['shadow_rate_nm_s'])
    vector(cfg['gravity_torso_m_s2'], 3)
    return cfg
