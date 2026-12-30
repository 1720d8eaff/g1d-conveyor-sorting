"""Offline fixed-step conveyor tracking, using FK only; never commands hardware.

Collision proxies are the existing model.py conservative sphere covers and its
declared mechanical exclusions. Neither their clearance nor IK is certification.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
import io
import itertools
import json
import math
import numbers
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from .control_model import MujocoScene, mujoco
from .joints import LEFT_JOINTS
from .model import _origin, quaternion_xyzw


DEFAULT_CONFIG = dict(shoulder_gap_m=.25, column_raise_m=.15,
                      belt_speed_m_s=.04, direction=1, lane_offset_m=0.,
                      mode='coordinated', profile='constrained', phase='follow', motion_speed_scale=1,
                      waist_speed_scale=1)
DT = .01
BELT_SPEED_RANGE_M_S = (.02, .20)
MOTION_SPEED_SCALES = (1, 3, 5)


def motion_speed_limits(config):
    """Arm/waist velocity caps only; joint ranges and hand drives stay separate."""
    scale = config['motion_speed_scale']
    return .15 * scale, .075 * scale * config.get('waist_speed_scale', 1)


def _quat_rotation(xyzw):
    x, y, z, w = xyzw
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, np.array([w, x, y, z], dtype=float))
    return out.reshape(3, 3)


def _rotation_error(target, actual):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, (target @ actual.T).ravel())
    if quat[0] < 0:
        quat *= -1
    result = np.empty(3)
    mujoco.mju_quat2Vel(result, quat, 1.)
    return result


class _ConveyorScene(MujocoScene):
    def __init__(self, root):
        super().__init__(root)
        # These world geoms are moved/rotated at runtime. MuJoCo's compiled
        # BODYROT shortcut assumes their initial identity rotation never changes.
        for name in ('work_table', 'support_table', 'conveyor_cube', 'target'):
            geom = self.model.geom('conveyor_' + name)
            self.model.geom_sameframe[geom.id] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE

    def render(self, camera=None):
        """Render the FK scene with a movable observation point on its owner thread."""
        thread_id = threading.get_ident()
        if self._render_thread is not None and self._render_thread != thread_id:
            raise RuntimeError('MuJoCo render context belongs to another thread')
        limits = {'azimuth': (-360., 360.), 'elevation': (-89., 89.),
                  'distance': (.35, 6.)}
        proposed = copy.deepcopy(self._camera)
        proposed.setdefault('lookat', [.1, 0., .63])
        if camera is not None:
            if not isinstance(camera, Mapping) or set(camera) - (set(limits) | {'lookat'}):
                raise ValueError('Unsupported camera fields')
            for key, value in camera.items():
                if key == 'lookat':
                    if not isinstance(value, (list, tuple)) or len(value) != 3:
                        raise ValueError('Camera lookat needs three finite coordinates')
                    values, lower, upper = value, -3., 3.
                else:
                    values = [value]
                    lower, upper = limits[key]
                for component in values:
                    if (isinstance(component, bool) or not isinstance(component, numbers.Real)
                            or not math.isfinite(component)):
                        raise ValueError(f'Invalid camera value: {key}')
                    if not lower <= component <= upper:
                        raise ValueError(f'Camera value out of range: {key}')
                proposed[key] = [float(v) for v in values] if key == 'lookat' else float(value)
        with self._lock:
            if self._closed:
                raise RuntimeError('MuJoCo scene is closed')
            positions = dict(self._positions)
        self._camera = proposed
        if self._renderer is None:
            self._render_thread = thread_id
            self._renderer = mujoco.Renderer(self.model, height=720, width=960)
        self._data.qpos[:] = self.model.qpos0
        for name, value in positions.items():
            if name == 'lift':
                self._data.qpos[self._addresses['LZ_mt_Joint']] = value / 2
                self._data.qpos[self._addresses['LZ_it_Joint']] = value / 2
            else:
                self._data.qpos[self._addresses[name]] = value
        self._data.qvel[:] = 0
        mujoco.mj_forward(self.model, self._data)
        view = mujoco.MjvCamera()
        view.type = mujoco.mjtCamera.mjCAMERA_FREE
        view.lookat[:] = proposed['lookat']
        for key in limits:
            setattr(view, key, proposed[key])
        options = mujoco.MjvOption()
        options.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self._renderer.update_scene(self._data, camera=view, scene_option=options)
        output = io.BytesIO()
        Image.fromarray(self._renderer.render()).save(output, format='JPEG', quality=88)
        return output.getvalue()

    def _scene_xml(self, source):
        xml = ET.fromstring(super()._scene_xml(source))
        # Add the actual URDF fixed TCP/palm frames, independent of visual CAD.
        tree = ET.parse(self.root / 'models/g1_move.urdf')
        bodies = {b.get('name'): b for b in xml.findall('.//body')}
        pending = [j for j in tree.findall('joint') if j.get('type') == 'fixed']
        for _ in range(len(pending)):
            added = False
            for joint in pending:
                parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
                if child in bodies or parent not in bodies:
                    continue
                transform = _origin(joint.find('origin'))
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, transform[:3, :3].ravel())
                bodies[child] = ET.SubElement(bodies[parent], 'body', name=child,
                    pos=' '.join(map(str, transform[:3, 3])), quat=' '.join(map(str, quat)))
                added = True
            if not added:
                break
        ET.SubElement(bodies['left_grasp_tcp'], 'site', name='conveyor_tcp', size='.008', rgba='0 .7 .3 1')
        from .conveyor_vision import add_robot_camera
        add_robot_camera(xml)
        world = xml.find('worldbody')
        for name, size, color in [('work_table', '.1 .5 .035', '.08 .42 .23 1'),
                                   ('support_table', '.35 .5 .05', '.50 .55 .60 1'),
                                   ('conveyor_cube', '.025 .025 .025', '.95 .45 .08 1')]:
            ET.SubElement(world, 'geom', name='conveyor_' + name, type='box',
                          pos='2 0 0', size=size, rgba=color, group='2', contype='0', conaffinity='0')
        ET.SubElement(world, 'geom', name='conveyor_target', type='sphere', size='.012',
                      pos='2 0 0', rgba='.1 .85 .5 .65', group='2', contype='0', conaffinity='0')
        return ET.tostring(xml, encoding='unicode')


class _CollisionEnvelopes:
    """Cache model.py geometry; identical sphere math, accelerated by AABBs."""
    def __init__(self, root, model):
        self.model = model
        cfg = json.loads((root / 'config/model.json').read_text())
        raw = json.loads((root / cfg['collision_geometry_path']).read_text())
        self.groups = {}
        for name, item in raw['links'].items():
            spheres = item['spheres']
            self.groups[name] = (model.body(name).id,
                np.array([s['center'] for s in spheres]),
                np.array([s['radius'] for s in spheres]))
        excluded = {tuple(sorted(p['links'])) for p in raw['self_collision_exclusions']}
        self.pairs = [(a, b) for a, b in itertools.combinations(self.groups, 2)
                      if tuple(sorted((a, b))) not in excluded]
        self._group_names = tuple(self.groups)
        indices = {name: index for index, name in enumerate(self._group_names)}
        self._pair_indices = np.asarray([(indices[a], indices[b]) for a, b in self.pairs],
                                       dtype=np.intp).reshape(-1, 2)

    def check(self, data, boxes):
        packed = []
        for name, (bid, local, radii) in self.groups.items():
            points = local @ data.xmat[bid].reshape(3, 3).T + data.xpos[bid]
            packed.append((points, radii, (points - radii[:, None]).min(0),
                           (points + radii[:, None]).max(0)))
        lows = np.asarray([value[2] for value in packed])
        highs = np.asarray([value[3] for value in packed])
        first, second = self._pair_indices.T
        # Batch only the existing AABB rejection. Surviving pairs keep their
        # declared order and the exact sphere-distance computation below.
        candidates = ~((lows[first] > highs[second]).any(axis=1)
                       | (lows[second] > highs[first]).any(axis=1))
        self_hits, world_hits = [], []
        for index in np.flatnonzero(candidates):
            a, b = self.pairs[index]
            pa, ra, la, ha = packed[first[index]]
            pb, rb, lb, hb = packed[second[index]]
            gap = float((np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
                         - ra[:, None] - rb[None, :]).min())
            if gap < 0:
                self_hits.append({'links': [a, b], 'penetration_m': -gap})
        for box in boxes:
            rotation = _quat_rotation(box['quaternion_xyzw'])
            center, half = np.array(box['position']), np.array(box['size']) / 2
            extent = np.abs(rotation) @ half
            candidates = ~((lows > center + extent).any(axis=1)
                           | (highs < center - extent).any(axis=1))
            for index in np.flatnonzero(candidates):
                name = self._group_names[index]
                points, radii, low, high = packed[index]
                local = (points - center) @ rotation
                delta = np.abs(local) - half
                gap = float((np.linalg.norm(np.maximum(delta, 0), axis=-1)
                            + np.minimum(delta.max(axis=-1), 0) - radii).min())
                if gap < 0:
                    world_hits.append({'link': name, 'obstacle': box['name'], 'penetration_m': -gap})
        return dict(passed=not self_hits and not world_hits, self_collisions=self_hits,
                    world_collisions=world_hits, execution_clearance=False, model_verified=False,
                    method='model.py conservative sphere covers, declared mechanical exclusions; cube excluded')

    def velocity_barriers(self, data, boxes, dofs):
        """Closest-proxy separation gradients; overlap check remains authoritative."""
        packed = {}
        for name, (bid, local, radii) in self.groups.items():
            points = local @ data.xmat[bid].reshape(3, 3).T + data.xpos[bid]
            packed[name] = (bid, points, radii, (points-radii[:, None]).min(0),
                            (points+radii[:, None]).max(0))
        constraints = []
        def jac(bid, point):
            jp = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, data, jp, None, point, bid)
            return jp[:, dofs]
        def append(gap, gradient):
            if gap < .02 and np.linalg.norm(gradient) > 1e-9:
                # Exponentially approach a 1 mm proxy clearance, never penetrate.
                constraints.append((gradient, -2. * (gap - .001)))
        for a, b in self.pairs:
            ia, pa, ra, la, ha = packed[a]
            ib, pb, rb, lb, hb = packed[b]
            if np.any(la > hb+.02) or np.any(lb > ha+.02):
                continue
            delta = pa[:, None, :] - pb[None, :, :]
            norms = np.linalg.norm(delta, axis=-1)
            gaps = norms - ra[:, None] - rb[None, :]
            aa, bb = np.unravel_index(np.argmin(gaps), gaps.shape)
            gap = float(gaps[aa, bb])
            if gap < .02 and norms[aa, bb] > 1e-9:
                normal = delta[aa, bb] / norms[aa, bb]
                append(gap, normal @ (jac(ia, pa[aa]) - jac(ib, pb[bb])))
        for box in boxes:
            rotation = _quat_rotation(box['quaternion_xyzw'])
            center, half = np.array(box['position']), np.array(box['size']) / 2
            extent = np.abs(rotation) @ half
            for bid, points, radii, low, high in packed.values():
                if np.any(low > center+extent+.02) or np.any(high < center-extent-.02):
                    continue
                local = (points-center) @ rotation
                delta = np.abs(local)-half
                gaps = np.linalg.norm(np.maximum(delta, 0), axis=-1)+np.minimum(delta.max(-1),0)-radii
                i = int(np.argmin(gaps))
                if gaps[i] < .02:
                    normal = local[i] - np.clip(local[i], -half, half)
                    norm = np.linalg.norm(normal)
                    if norm > 1e-9:
                        append(float(gaps[i]), (rotation @ (normal/norm)) @ jac(bid, points[i]))
        return constraints


class ConveyorSimulation:
    """Single-owner simulation. Rendering/close must use the same owner thread."""
    def __init__(self, root, config=None, *, scene_factory=_ConveyorScene):
        self.root = Path(root).resolve()
        self.scene = scene_factory(self.root)
        self.model = self.scene.model
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site('conveyor_tcp').id
        self.arm_ids = [self.model.joint(n).id for n in LEFT_JOINTS]
        self.arm_qpos = np.array([self.model.jnt_qposadr[i] for i in self.arm_ids])
        self.arm_dofs = np.array([self.model.jnt_dofadr[i] for i in self.arm_ids])
        self.waist_id = self.model.joint('torso_Joint').id
        self.waist_qpos = int(self.model.jnt_qposadr[self.waist_id])
        self.waist_dof = int(self.model.jnt_dofadr[self.waist_id])
        self._collision = _CollisionEnvelopes(self.root, self.model)
        self._closed = False
        self.config = dict(DEFAULT_CONFIG)
        self.reset(config)

    def _validate(self, config):
        if config is not None and not isinstance(config, dict):
            raise ValueError('Configuration must be an object')
        config = {} if config is None else config
        if set(config) - set(DEFAULT_CONFIG):
            raise ValueError('Unknown conveyor configuration field')
        result = {**self.config, **config}
        scale = result['motion_speed_scale']
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale not in MOTION_SPEED_SCALES:
            raise ValueError('motion_speed_scale must be 1, 3 or 5')
        result['motion_speed_scale'] = int(scale)
        waist_scale = result['waist_speed_scale']
        if (isinstance(waist_scale, bool) or not isinstance(waist_scale, (int, float))
                or waist_scale not in (1, 2)):
            raise ValueError('waist_speed_scale must be 1 or 2')
        result['waist_speed_scale'] = int(waist_scale)
        for key, lo, hi in [('shoulder_gap_m', .1, .8), ('column_raise_m', 0., .5),
                            ('belt_speed_m_s', *BELT_SPEED_RANGE_M_S), ('lane_offset_m', -.075, .075)]:
            value = result[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'Invalid {key}; expected {lo} to {hi}')
        if isinstance(result['direction'], bool) or result['direction'] not in (-1, 1):
            raise ValueError('direction must be -1 or 1')
        for key, allowed in [('mode', ('fixed', 'coordinated')), ('profile', ('constrained', 'geometric')),
                             ('phase', ('follow', 'approach', 'lift'))]:
            if result[key] not in allowed:
                raise ValueError(f'Invalid {key}')
        lift = self.scene._axis_by_name['lift']
        if not lift['min'] <= result['column_raise_m'] <= lift['max']:
            raise ValueError('Column height exceeds the model range')
        return result

    def _forward(self):
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def reset(self, config=None):
        if self._closed:
            raise RuntimeError('Simulation is closed')
        proposed = self._validate(config)  # Reject before changing the active episode.
        self.config = proposed
        saved = json.loads((self.root / 'config/offline_state.json').read_text())['joint_positions']
        self.data.qpos[:] = self.model.qpos0
        for name, value in saved.items():
            self.data.qpos[self.model.jnt_qposadr[self.model.joint(name).id]] = value
        for name in ('LZ_mt_Joint', 'LZ_it_Joint'):
            self.data.qpos[self.model.jnt_qposadr[self.model.joint(name).id]] = proposed['column_raise_m'] / 2
        self._forward()
        torso = self.model.body('torso_link').id
        origin, rotation = self.data.xpos[torso].copy(), self.data.xmat[torso].reshape(3, 3).copy()
        self.initial_torso_origin = origin
        self.initial_waist = float(self.data.qpos[self.waist_qpos])
        shoulder = self.data.xanchor[self.model.joint('left_shoulder_pitch_joint').id].copy()
        # Keep the simulated tables fixed at the current preset's nominal
        # 150 mm column height. The source scene uses the torso frame, so use
        # its nominal world pose for placement and restore the requested robot
        # height afterward. Otherwise both robot and tables move together.
        station_origin, station_rotation = origin, rotation
        if proposed['column_raise_m'] != DEFAULT_CONFIG['column_raise_m']:
            for name in ('LZ_mt_Joint', 'LZ_it_Joint'):
                self.data.qpos[self.model.jnt_qposadr[self.model.joint(name).id]] = (
                    DEFAULT_CONFIG['column_raise_m'] / 2)
            self._forward()
            station_origin = self.data.xpos[torso].copy()
            station_rotation = self.data.xmat[torso].reshape(3, 3).copy()
            for name in ('LZ_mt_Joint', 'LZ_it_Joint'):
                self.data.qpos[self.model.jnt_qposadr[self.model.joint(name).id]] = proposed['column_raise_m'] / 2
            self._forward()
        scene = json.loads((self.root / 'config/scene.json').read_text())
        if scene['frame'] != 'torso_link':
            raise ValueError('Conveyor source scene must be torso_link')
        self.boxes = copy.deepcopy(scene['boxes'])
        for box in self.boxes:
            box['position'] = (station_origin + station_rotation @ np.array(box['position'])).tolist()
            box['quaternion_xyzw'] = quaternion_xyzw(station_rotation @ _quat_rotation(box['quaternion_xyzw']))
        belt = next(b for b in self.boxes if b['name'] == 'work_table')
        belt_rotation = _quat_rotation(belt['quaternion_xyzw'])
        self.normal = belt_rotation[:, 0]
        # Positive direction moves from the robot's left toward its right.
        self.long_axis = -belt_rotation[:, 1]
        near = np.array(belt['position']) - self.normal * belt['size'][0] / 2
        delta = (proposed['shoulder_gap_m'] - (near - shoulder) @ self.normal) * self.normal
        for box in self.boxes:
            box['position'] = (np.array(box['position']) + delta).tolist()
        self.belt_center = np.array(belt['position'])
        self.surface_z = float(self.belt_center[2] + belt['size'][2] / 2)
        self.geometry = dict(frame='AGV/world (frozen at reset)', boxes=copy.deepcopy(self.boxes),
            belt_dimensions_m=belt['size'], belt_center_m=self.belt_center.tolist(),
            belt_normal_world=self.normal.tolist(), belt_long_axis_world=self.long_axis.tolist(),
            belt_near_edge_position_m=(self.belt_center-self.normal*belt['size'][0]/2).tolist(),
            initial_shoulder_position_m=shoulder.tolist(), shoulder_gap_m=float(proposed['shoulder_gap_m']),
            belt_surface_height_m=self.surface_z, initial_torso_position_m=origin.tolist(),
            table_translation_world_m=delta.tolist(), cube_side_m=.05)
        for box in self.boxes:
            geom = self.model.geom('conveyor_' + box['name'])
            geom.pos[:] = box['position']
            geom.size[:] = np.array(box['size']) / 2
            x, y, z, w = box['quaternion_xyzw']
            geom.quat[:] = [w, x, y, z]
        self.time_s, self.ticks, self.status = 0., 0, 'ready'
        # Begin at the left-front working window, with both modes sharing the same
        # target/pose. Reverse starts at the same physical point and reverses speed.
        self.start_longitudinal = -.25
        self.passage_duration_s = ((.475 - self.start_longitudinal) if proposed['direction'] == 1
                                  else (.475 + self.start_longitudinal)) / proposed['belt_speed_m_s']
        self.duration_s = min(25., self.passage_duration_s)
        self._update_target()
        legacy = self.root.parent / 'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/data/references/left_grasp_manual_teach_calibration_20260909.json'
        if not legacy.is_file():
            legacy = self.root.parent / 'G1D_Grasp_Project/data/references/left_grasp_manual_teach_calibration_20260909.json'
        taught = json.loads(legacy.read_text())
        self.target_rotation = rotation @ _quat_rotation(taught['endpoint_tcp_quaternion_xyzw'])
        reference = taught['endpoint_tcp_position_m_diagnostic']
        self.comfort_bearing = math.atan2(reference[1], reference[0])
        self.data.qpos[self.arm_qpos] = taught['endpoint_positions_rad']
        self.arm_min = self.model.jnt_range[self.arm_ids, 0].copy()
        self.arm_max = self.model.jnt_range[self.arm_ids, 1].copy()
        # Offline IK initialization is not an animated/executed preparation path.
        for _ in range(180):
            self._forward()
            pos, rot = self._errors()
            if np.linalg.norm(pos) < .001 and np.linalg.norm(rot) < .02:
                break
            velocity = self._solve(pos * 3, rot * 3)
            self.data.qpos[self.arm_qpos] = np.clip(self.data.qpos[self.arm_qpos] + np.clip(velocity * .12, -.08, .08), self.arm_min, self.arm_max)
        self._forward()
        self.anchor = self.data.qpos.copy()
        if proposed['profile'] == 'constrained':
            self.arm_min = np.maximum(self.arm_min, self.anchor[self.arm_qpos] - .6)
            self.arm_max = np.minimum(self.arm_max, self.anchor[self.arm_qpos] + .6)
        self.waist_min, self.waist_max = self.model.jnt_range[self.waist_id].copy()
        if proposed['profile'] == 'constrained':
            self.waist_min = max(self.waist_min, self.initial_waist - .25)
            self.waist_max = min(self.waist_max, self.initial_waist + .25)
        self.collision = self._collision.check(self.data, self.boxes)
        self.preparation = dict(method='offline IK initialization from legacy taught seed; belt stopped',
            source=str(legacy), path_verified=False, completed_before_time_zero=True,
            position_error_m=float(np.linalg.norm(self._errors()[0])), collision=copy.deepcopy(self.collision))
        self.preparation['target_reached'] = bool(self.preparation['position_error_m'] <= .03
                                              and np.linalg.norm(self._errors()[1]) <= math.radians(10.))
        self.block_reason = self.terminal_reason = None
        if not self.collision['passed']:
            self.status, self.block_reason = 'blocked', 'Initial conservative collision envelopes overlap'
        elif not self.preparation['target_reached']:
            self.status, self.block_reason = 'blocked', 'Initial IK target is unreachable within position/orientation thresholds'
        self.saturation = []
        self.trace = []
        self.error_sum_sq = self.error_max = self.orientation_sum_sq = 0.
        self.tracking_ticks = self.saturated_ticks = self.collision_avoidance_ticks = 0
        self._sync_visuals()
        return self.snapshot()

    def _update_target(self):
        distance = self.start_longitudinal + self.config['direction'] * self.config['belt_speed_m_s'] * self.time_s
        self.cube = self.belt_center + self.normal * self.config['lane_offset_m'] + self.long_axis * distance
        self.cube[2] = self.surface_z + .025
        self.target = self.cube.copy()
        self.target[2] += {'follow': .10, 'approach': 0., 'lift': .20}[self.config['phase']]

    def _errors(self):
        return (self.target - self.data.site_xpos[self.site],
                _rotation_error(self.target_rotation, self.data.site_xmat[self.site].reshape(3, 3)))

    def _jacobian(self):
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.site)
        return jp, jr

    def _solve(self, pos_velocity, rot_velocity, waist_velocity=0., bounded=False):
        jp, jr = self._jacobian()
        weight = .16
        jac = np.vstack((jp[:, self.arm_dofs], weight * jr[:, self.arm_dofs]))
        rhs = np.concatenate((pos_velocity - jp[:, self.waist_dof] * waist_velocity,
                              weight * (rot_velocity - jr[:, self.waist_dof] * waist_velocity)))
        velocity = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * .0001, rhs)
        if not bounded:
            return velocity
        arm_speed, _ = motion_speed_limits(self.config)
        low = np.maximum(-arm_speed, (self.arm_min-self.data.qpos[self.arm_qpos])/DT)
        high = np.minimum(arm_speed, (self.arm_max-self.data.qpos[self.arm_qpos])/DT)
        self.saturation += [n+':speed' for n, v in zip(LEFT_JOINTS, velocity) if abs(v) > arm_speed]
        self.saturation += [n+':position' for n, v, lo, hi in zip(LEFT_JOINTS, velocity, low, high)
                            if (v < lo and lo > -arm_speed) or (v > hi and hi < arm_speed)]
        constraints = self._collision.velocity_barriers(self.data, self.boxes,
                                                       np.r_[self.arm_dofs, self.waist_dof])
        barriers = [(g[:7], rhs-g[7]*waist_velocity) for g, rhs in constraints]
        hessian = jac.T @ jac + np.eye(7)*.0001
        linear = jac.T @ rhs
        velocity = np.clip(velocity, low, high)
        avoiding = False
        # Seven-dimensional bounded quadratic objective, with halfspace projection.
        # The subsequent complete collision check rejects any nonlinear residual.
        for _ in range(20):
            for i in range(7):
                velocity[i] = np.clip(velocity[i] + (linear[i]-hessian[i]@velocity)/hessian[i,i], low[i], high[i])
            for gradient, minimum in barriers:
                violation = minimum-gradient@velocity
                if violation > 0:
                    avoiding = True
                    velocity += gradient * violation / max(1e-12, gradient@gradient)
                    velocity = np.clip(velocity, low, high)
        if avoiding:
            self.collision_avoidance_ticks += 1
            self.saturation.append('collision_clearance_barrier')
        return velocity

    def _sync_visuals(self):
        positions = {name: float(self.data.qpos[address]) for name, address in self.scene._addresses.items()
                     if name in self.scene._axis_by_name}
        positions['lift'] = float(self.config['column_raise_m'])
        self.scene.set_positions(positions)
        if hasattr(self.scene, 'sync_hand_positions'):
            self.scene.sync_hand_positions(self.data)
        self.model.geom('conveyor_conveyor_cube').pos[:] = self.cube
        self.model.geom('conveyor_conveyor_cube').quat[:] = self.model.geom('conveyor_work_table').quat
        self.model.geom('conveyor_target').pos[:] = self.target

    def step(self, dt=DT):
        if self._closed:
            raise RuntimeError('Simulation is closed')
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or abs(dt - DT) > 1e-12:
            raise ValueError('Conveyor algorithm requires fixed dt=0.01 seconds')
        if self.status in ('blocked', 'finished'):
            return self.snapshot()
        self.status = 'running'
        if (self.ticks+1)*DT > self.passage_duration_s + 1e-12:
            # End on the last complete tick whose entire cube is still on belt.
            self.status, self.terminal_reason = 'finished', 'belt_end'
            if self.trace:
                self.trace[-1]['status'] = 'finished'
            return self.snapshot()
        self.ticks += 1
        self.time_s = self.ticks * DT
        self._update_target()
        pos, rot = self._errors()
        waist_velocity = 0.
        arm_speed, waist_speed = motion_speed_limits(self.config)
        self.saturation = []
        if self.config['mode'] == 'coordinated':
            relative = self.target - self.initial_torso_origin
            desired = math.atan2(relative[1], relative[0]) - self.comfort_bearing
            if not self.waist_min <= desired <= self.waist_max:
                self.saturation.append('torso_Joint:position')
            desired = np.clip(desired, self.waist_min, self.waist_max)
            target_velocity = self.long_axis * self.config['direction'] * self.config['belt_speed_m_s']
            bearing_rate = (relative[0]*target_velocity[1]-relative[1]*target_velocity[0]) / max(.001, relative[:2]@relative[:2])
            raw_speed = (desired - self.data.qpos[self.waist_qpos]) * .8 + bearing_rate
            if abs(raw_speed) > waist_speed:
                self.saturation.append('torso_Joint:speed')
            # Arm compensation must use the realizable waist velocity at its stop.
            waist_velocity = float(np.clip(raw_speed,
                max(-waist_speed, (self.waist_min-self.data.qpos[self.waist_qpos])/DT),
                min(waist_speed, (self.waist_max-self.data.qpos[self.waist_qpos])/DT)))
        feedforward = self.long_axis * self.config['direction'] * self.config['belt_speed_m_s']
        velocity = self._solve(pos * 3 + feedforward, rot * 3, waist_velocity, bounded=True)
        clipped_velocity = np.clip(velocity, -arm_speed, arm_speed)
        old = self.data.qpos.copy()
        arm = old[self.arm_qpos] + clipped_velocity * DT
        clipped_arm = np.clip(arm, self.arm_min, self.arm_max)
        self.saturation += [n + ':position' for n, a, b in zip(LEFT_JOINTS, arm, clipped_arm) if abs(a-b) > 1e-9]
        self.data.qpos[self.arm_qpos] = clipped_arm
        self.data.qpos[self.waist_qpos] = np.clip(old[self.waist_qpos] + waist_velocity * DT, self.waist_min, self.waist_max)
        self._forward()
        attempted_collision = self._collision.check(self.data, self.boxes)
        if not attempted_collision['passed']:
            self.data.qpos[:] = old
            self._forward()
            self.status, self.block_reason = 'blocked', 'Proposed step intersects conservative collision envelopes; arm and belt stopped'
            self.collision = {**attempted_collision, 'rejected_proposal': True}
        else:
            self.collision = attempted_collision
        self._sync_visuals()
        error, orientation = self._errors()
        magnitude, angle = float(np.linalg.norm(error)), float(np.linalg.norm(orientation) * 180 / math.pi)
        self.error_sum_sq += magnitude ** 2
        self.orientation_sum_sq += angle ** 2
        self.error_max = max(self.error_max, magnitude)
        self.tracking_ticks += int(magnitude <= .03 and angle <= 10.)
        self.saturated_ticks += bool(self.saturation)
        if self.time_s >= self.duration_s and self.status != 'blocked':
            self.status = 'finished'
            self.terminal_reason = 'belt_end' if self.time_s >= self.passage_duration_s else 'time_limit'
        self.trace.append(dict(time_s=self.time_s, position_error_m=magnitude, orientation_error_deg=angle,
                               waist_angle_rad=float(self.data.qpos[self.waist_qpos]), status=self.status))
        return self.snapshot()

    def snapshot(self):
        error, rotation = self._errors()
        joints = {self.model.joint(i).name: float(self.data.qpos[self.model.jnt_qposadr[i]])
                  for i in range(self.model.njnt)}
        summary = dict(samples=self.ticks, duration_s=self.time_s,
            planned_duration_s=self.duration_s,
            rms_position_error_m=math.sqrt(self.error_sum_sq / max(1, self.ticks)),
            max_position_error_m=self.error_max,
            rms_orientation_error_deg=math.sqrt(self.orientation_sum_sq / max(1, self.ticks)),
            tracking_fraction=self.tracking_ticks / max(1, self.ticks),
            tracking_threshold_m=.03, orientation_threshold_deg=10.,
            saturation_fraction=self.saturated_ticks / max(1, self.ticks),
            collision_avoidance_ticks=self.collision_avoidance_ticks,
            tracking_duration_s=self.tracking_ticks*DT,
            tracking_distance_m=self.tracking_ticks*DT*self.config['belt_speed_m_s'],
            completion_fraction=1. if self.status == 'finished' else min(1., self.time_s/self.duration_s),
            passage_fraction=1. if self.terminal_reason == 'belt_end' else min(1., self.time_s/self.passage_duration_s),
            completed_passage=self.terminal_reason == 'belt_end')
        return dict(config=dict(self.config), status=self.status, time_s=self.time_s,
            mode=self.config['mode'], profile=self.config['profile'],
            cube_position_m=self.cube.tolist(), tcp_position_m=self.data.site_xpos[self.site].tolist(),
            target_position_m=self.target.tolist(), position_error_m=float(np.linalg.norm(error)),
            orientation_error_deg=float(np.linalg.norm(rotation) * 180 / math.pi),
            waist_angle_rad=float(self.data.qpos[self.waist_qpos]), joint_positions=joints,
            limits=dict(arm_speed_rad_s=motion_speed_limits(self.config)[0],
                        waist_speed_rad_s=motion_speed_limits(self.config)[1],
                        motion_speed_scale=self.config['motion_speed_scale'], arm_min_rad=self.arm_min.tolist(),
                        arm_max_rad=self.arm_max.tolist(), waist_range_rad=[float(self.waist_min), float(self.waist_max)],
                        session_anchor={n: float(self.anchor[a]) for n, a in zip(LEFT_JOINTS, self.arm_qpos)}),
            saturation=list(self.saturation), collision=copy.deepcopy(self.collision),
            summary=summary, geometry=copy.deepcopy(self.geometry), preparation=copy.deepcopy(self.preparation),
            block_reason=self.block_reason, terminal_reason=self.terminal_reason,
            hardware_enabled=False, physical_grasp_verified=False,
            limitations=['仅运动学跟踪：mj_forward，无动力学、接触、手指闭合或抓取验证。',
                '沿用前任 TCP 与示教手姿；当前仿真布置和碰撞代理未经实物复核，方块排除碰撞筛查。',
                '预定位是启动前离线 IK 初始化，未规划或执行从离线姿态到初始姿态的路径。',
                '升降两级等分；腰俯仰、右臂、轮子固定。几何范围不代表真实动态能力。',
                '跟随/接近/抬升仅改变 TCP 目标高度；方块始终留在传送带上。'])

    def render(self, camera=None):
        return self.scene.render(camera)

    def close(self):
        if not self._closed:
            self.scene.close()
            self._closed = True
