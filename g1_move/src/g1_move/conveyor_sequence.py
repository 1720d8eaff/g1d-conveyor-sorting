"""Offline preparation, articulated RH56H1 closure, capture proxy, and lift.

Finger axes are CAD-derived approximations. Object retention remains geometric,
never a contact-dynamics or real-grasp claim.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from .conveyor_sim import ConveyorSimulation, DT, _quat_rotation, _rotation_error, mujoco, motion_speed_limits
from .joints import LEFT_JOINTS
from .conveyor_clearance import HandMeshClearance
from .conveyor_hand_action import HandAction
from .conveyor_hand_scene import ArticulatedConveyorScene


STAGE_LABELS = {'natural': '双臂自然下垂', 'preparing': '左臂重放前任预抓取示教',
                'planning_grasp': '生成并筛选网络抓取候选',
                'awaiting_approval': '预抓取到位，等待批准第二步',
                'tracking': '跟踪并尝试左手抓取', 'closing': '左手指节闭合与保持',
                'lifting': '几何捕获后抬升 5 cm', 'holding': '保持抬升结果',
                'done': '本轮结束', 'orienting': '转腰观察来料入口',
                'watching': '相机观察中，等待发现目标', 'vision_lost': '视觉失效，停止目标跟随',
                'planning_transfer': '检查持物搬运路径', 'transferring': '搬运到对应颜色区域上方',
                'releasing': '到位后张手释放'}
BASELINE_TOLERANCE_M = .0001


class CaptureGate:
    """Continuous geometry/relative-speed gate; a timer alone cannot capture."""
    position_m = .01
    orientation_deg = 10.
    relative_speed_m_s = .02
    alignment_hold_s = .25
    closing_dwell_s = .5

    def __init__(self):
        self.reset()

    def reset(self):
        self.elapsed_s = 0.
        self.state = 'attempting'
        self.gate_passed = False

    def advance(self, dt, position_error, orientation_error, relative_speed, clearance, *, hand_ready=True):
        self.gate_passed = bool(clearance and position_error <= self.position_m
            and orientation_error <= self.orientation_deg
            and relative_speed <= self.relative_speed_m_s)
        if self.state == 'captured_proxy':
            return True
        if not self.gate_passed:
            self.elapsed_s = 0.
            self.state = 'attempting'
            return False
        self.elapsed_s += dt
        if hand_ready and self.elapsed_s + 1e-10 >= self.alignment_hold_s + self.closing_dwell_s:
            self.state = 'captured_proxy'
            return True
        self.state = 'closing' if self.elapsed_s + 1e-10 >= self.alignment_hold_s else 'attempting'
        return False

    def snapshot(self):
        return dict(position_threshold_m=self.position_m,
            orientation_threshold_deg=self.orientation_deg,
            relative_speed_threshold_m_s=self.relative_speed_m_s,
            alignment_hold_s=self.alignment_hold_s, closing_dwell_s=self.closing_dwell_s,
            continuous_gate_time_s=self.elapsed_s, gate_passed=self.gate_passed)


def evaluate_collision_policy(raw, baseline):
    """Expose raw intersections, allowing only bounded initial self-proxy pairs."""
    report = copy.deepcopy(raw)
    exceeded = []
    for hit in raw.get('motion_self_collisions', raw['self_collisions']):
        pair = tuple(sorted(hit['links']))
        if pair not in baseline or hit['penetration_m'] > baseline[pair] + BASELINE_TOLERANCE_M:
            exceeded.append(hit)
    report['motion_blocked'] = bool(raw.get('motion_world_collisions', raw['world_collisions']) or exceeded or raw.get('mesh_blocking_collisions'))
    report['new_or_worsened_self_collisions'] = exceeded
    report['baseline_allowance'] = dict(
        policy='Offline display only: original self-pairs bounded by initial penetration; all world collisions block',
        tolerance_m=BASELINE_TOLERANCE_M,
        pairs=[dict(links=list(pair), maximum_initial_penetration_m=depth)
               for pair, depth in sorted(baseline.items())])
    # Do not rewrite raw `passed`, even when the display policy allows motion.
    return report


def held_cube_world_collisions(center, rotation, boxes, side=.05):
    """Exact separating-axis test for the held cube and existing oriented boxes."""
    collisions = []
    half = np.full(3, side/2.)
    for box in boxes:
        other = _quat_rotation(box['quaternion_xyzw'])
        other_half = np.asarray(box['size'])/2.
        delta = np.asarray(center)-np.asarray(box['position'])
        axes = [*rotation.T, *other.T]
        axes += [np.cross(a,b) for a in rotation.T for b in other.T]
        overlap = float('inf')
        separated = False
        for axis in axes:
            norm = np.linalg.norm(axis)
            if norm < 1e-10:
                continue
            axis = axis/norm
            extent = np.abs(rotation.T@axis)@half + np.abs(other.T@axis)@other_half
            penetration = float(extent-abs(delta@axis))
            if penetration <= 1e-8:  # Exact surface contact is allowed, penetration is not.
                separated = True
                break
            overlap = min(overlap, penetration)
        if not separated:
            collisions.append(dict(obstacle=box['name'], penetration_m=overlap))
    return collisions


class ConveyorSequence:
    """Single-owner kinematic episode; no robot transport imports or commands."""
    def __init__(self, root, config=None, *, scene_factory=ArticulatedConveyorScene):
        self.root = Path(root).resolve()
        self._closed = False
        self._height = .08
        self._belt_height_offset = .085
        self._trajectory_file = self.root / 'config/conveyor_taught_trajectory.json'
        self.taught = json.loads(self._trajectory_file.read_text())
        if self.taught['joint_names'] != list(LEFT_JOINTS) or len(self.taught['points']) != 245:
            raise ValueError('Expected the original 245-point left-arm taught path')
        self._q_path = np.array([p['positions_rad'] for p in self.taught['points']], dtype=float)
        original_times = np.array([p['time_relay_s'] for p in self.taught['points']], dtype=float)
        if (self._q_path.shape != (245, 7) or not np.all(np.isfinite(self._q_path))
                or not np.all(np.isfinite(original_times)) or original_times[0] != 0.
                or np.any(np.diff(original_times) <= 0.)):
            raise ValueError('Invalid packaged taught trajectory')
        peak = float(np.max(np.abs(np.diff(self._q_path, axis=0)) / np.diff(original_times)[:, None]))
        # Five times the previous retimed preparation, independently of the
        # selectable tracking/lift caps. Preserve every taught waypoint.
        self._preparation_speed_scale = 5
        self._preparation_arm_speed = .15 * self._preparation_speed_scale
        self._time_scale = max(1., peak / .15) / self._preparation_speed_scale
        self._path_times = original_times * self._time_scale
        self.preparation_duration_s = float(self._path_times[-1])
        # This is a simulation clock, independent of wall-clock rendering.
        self.preparation_ticks = int(math.ceil(self.preparation_duration_s / DT))
        self.gate = CaptureGate()
        if not isinstance(config, (dict, type(None))):
            raise ValueError('Configuration must be an object')
        initial = dict(config or {})
        initial.pop('grasp_tcp_height_m', None)
        initial.pop('belt_height_offset_m', None)
        self.hand_action = HandAction()
        self.core = ConveyorSimulation(self.root, initial, scene_factory=scene_factory)
        self.model, self.data = self.core.model, self.core.data
        self.scene = self.core.scene
        self.hand_model = self.scene.hand
        self._clearance = HandMeshClearance(self.model)
        self.reset(config)

    def reset(self, config=None):
        if self._closed:
            raise RuntimeError('Simulation is closed')
        if config is not None and not isinstance(config, dict):
            raise ValueError('Configuration must be an object')
        update = dict(config or {})
        height = update.pop('grasp_tcp_height_m', self._height)
        belt_offset = update.pop('belt_height_offset_m', self._belt_height_offset)
        if isinstance(belt_offset, bool) or not isinstance(belt_offset, (int,float)) or not math.isfinite(belt_offset) or not -.2 <= belt_offset <= .2:
            raise ValueError('belt_height_offset_m must be between -.20 and .20 metres')
        if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height) or not .02 <= height <= .2:
            raise ValueError('grasp_tcp_height_m must be between .02 and .2 metres')
        self.core._validate(update)  # Reject invalid inputs before resetting state.
        self.core.reset(update)
        c = self.core
        self.hand_action.reset()
        self.hand_model.apply(self.data, 0.)
        self.hand_geometry = dict(geometry_ready=False, reason='Fingers have not closed yet')
        if np.any(self._q_path < self.model.jnt_range[c.arm_ids, 0]) or np.any(self._q_path > self.model.jnt_range[c.arm_ids, 1]):
            raise ValueError('Packaged taught path exceeds model joint limits')
        self._height = float(height)
        self._belt_height_offset = float(belt_offset)
        self.config = {**c.config, 'grasp_tcp_height_m': self._height, 'belt_height_offset_m': self._belt_height_offset}
        for box in c.boxes:
            box['position'][2] += self._belt_height_offset
            self.model.geom('conveyor_'+box['name']).pos[:] = box['position']
        c.belt_center[2] += self._belt_height_offset
        c.surface_z += self._belt_height_offset
        c.geometry['boxes'] = copy.deepcopy(c.boxes)
        c.geometry['belt_center_m'] = c.belt_center.tolist()
        c.geometry['belt_surface_height_m'] = c.surface_z
        c.geometry['belt_near_edge_position_m'][2] += self._belt_height_offset
        c.geometry['table_translation_world_m'][2] += self._belt_height_offset
        c.geometry['belt_height_offset_m'] = self._belt_height_offset
        c.geometry['placement_basis'] = 'Simulation-only table placement; default +85 mm for the articulated H1 grasp centre, not calibration'
        c.geometry['layout_provenance'] = dict(default_belt_height_offset_m=.085,
            chosen_in='2026-10-23 offline conveyor sequence trials',
            rationale='Match the articulated H1 CAD grasp centre while preserving the original taught preparation; +30 mm from the former static-hand scene',
            original_scene_unchanged=True, physical_layout_verified=False,
            restore_original_height_value_m=0.)
        self.data.qpos[c.arm_qpos] = self._q_path[0]
        self.data.qpos[c.waist_qpos] = 0.
        for name, q, sign in zip(LEFT_JOINTS, self._q_path[0], [1,-1,-1,1,-1,1,-1]):
            self.data.qpos[self.model.joint(name.replace('left_', 'right_')).qposadr[0]] = q * sign
        c._forward()
        # The archived TCP quaternion predates the corrected hand mount. Recover
        # the accepted physical hand orientation by FK of its authentic joint
        # endpoint in the current model, then restore the natural initial pose.
        # This rotation stays fixed in world coordinates throughout the episode.
        orientation_source = Path(c.preparation['source'])
        manual = json.loads(orientation_source.read_text())
        endpoint = np.asarray(manual['endpoint_positions_rad'], dtype=float)
        if endpoint.shape != (7,) or not np.all(np.isfinite(endpoint)):
            raise ValueError('Invalid authentic manual grasp joint endpoint')
        initial_q = self.data.qpos.copy()
        historical_rotation = c.target_rotation.copy()
        self.data.qpos[c.arm_qpos] = endpoint
        c._forward()
        c.target_rotation = self.data.site_xmat[c.site].reshape(3,3).copy()
        # Preserve the inherited TCP frame. Only the conveyor's virtual control
        # site is shifted so the closed CAD fingers surround the target centre.
        # The +8 cm reference keeps the existing UI height-offset convention.
        grasp_center = self.hand_model.grasp_center(self.data)
        tcp_body = self.model.body('left_grasp_tcp').id
        reference = grasp_center + np.array([0., 0., .08])
        self.model.site('conveyor_tcp').pos[:] = self.data.xmat[tcp_body].reshape(3,3).T @ (reference-self.data.xpos[tcp_body])
        self.model.site_sameframe[c.site] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        c._forward()
        self.orientation_reference = dict(source=str(orientation_source),
            method='FK of authentic endpoint_positions_rad in current corrected hand/TCP model',
            tcp_frame='left_grasp_tcp', world_rotation_frozen=True,
            historical_quaternion_used=False,
            historical_frame_difference_deg=float(np.linalg.norm(_rotation_error(
                historical_rotation,c.target_rotation))*180/math.pi),
            rotation_world=c.target_rotation.tolist())
        self.orientation_reference['control_site'] = dict(
            name='conveyor_tcp', parent='left_grasp_tcp', inherited_tcp_unchanged=True,
            local_position_m=self.model.site('conveyor_tcp').pos.tolist(),
            basis='CAD closed-hand grasp centre plus 8 cm world-Z at the authentic arm endpoint; simulation fit only')
        self.data.qpos[:] = initial_q
        c._forward()
        c.arm_min = self.model.jnt_range[c.arm_ids, 0].copy()
        c.arm_max = self.model.jnt_range[c.arm_ids, 1].copy()
        c.anchor = self.data.qpos.copy()
        self._right_initial = {self.model.joint(i).name: float(self.data.qpos[self.model.jnt_qposadr[i]])
                              for i in range(self.model.njnt) if self.model.joint(i).name.startswith('right_')}
        raw = self._check_collisions()
        self.baseline = {tuple(sorted(hit['links'])): hit['penetration_m'] for hit in raw['self_collisions']}
        self.collision = evaluate_collision_policy(raw, self.baseline)
        self.ticks = 0
        self.time_s = self.tracking_time_s = 0.
        self._active_ticks = 0
        self.status = 'blocked' if self.collision['motion_blocked'] else 'ready'
        self.stage = 'natural'
        self.cube_visible = False
        self.approval = dict(required=True, pending=False, approved=False)
        self.events = []
        self._event_id = 0
        self._constraint_states = set()
        self._terminal_event_emitted = False
        self.block_reason = 'Initial pose intersects world geometry' if self.status == 'blocked' else None
        self.terminal_reason = None
        self.saturation = []
        self.gate.reset()
        self._captured = self._lift_completed = False
        self._capture_time = None
        self._capture_cube = self._capture_tcp = self._object_in_tcp = self._object_rotation_in_tcp = None
        self._lift_elapsed = self._hold_elapsed = 0.
        self._relative_speed = 0.
        self._capture_position_error = self._capture_orientation_error = None
        self._cube_rotation = _quat_rotation(next(b for b in c.boxes if b['name'] == 'work_table')['quaternion_xyzw'])
        self.trace = []
        self._error_sum_sq = self._orientation_sum_sq = self._error_max = 0.
        self._metric_ticks = self._good_ticks = self._saturated_ticks = 0
        self._collision_limited_ticks = 0
        belt_half_length = c.geometry['belt_dimensions_m'][1]/2.
        center_limit = belt_half_length-c.geometry['cube_side_m']/2.
        c.start_longitudinal = -center_limit*self.config['direction']
        c.passage_duration_s = 2.*center_limit/self.config['belt_speed_m_s']
        # Let the slowest supported speed traverse the complete belt (47.5 s
        # at 2 cm/s); the episode budget below still bounds preparation/lift.
        c.duration_s = c.passage_duration_s
        self._tracking_duration = c.duration_s
        self.spawn = dict(entry_side='robot_left' if self.config['direction']==1 else 'robot_right',
            frame='initial robot/world; robot left is +Y, never screen left',
            center_longitudinal_m=c.start_longitudinal,
            center_clearance_from_belt_end_m=c.geometry['cube_side_m']/2.,
            direction_world=(c.long_axis*self.config['direction']).tolist(),
            passage_duration_s=c.passage_duration_s,
            visible_after='preparation completed; remains stationary until explicit approval')
        self.planned_duration_s = self.preparation_ticks*DT + self._tracking_duration + 12. + .5
        self.max_episode_steps = int(math.ceil(self.planned_duration_s/DT)) + 2
        self._update_belt()
        self.spawn['position_world_m'] = c.cube.tolist()
        self._emit('info', 'reset', '已重置：双臂自然下垂，完成预抓取后再显示方块并等待批准。',
                   {'approval_cancelled':True, 'initial_self_proxy_overlaps':len(raw['self_collisions']),
                    'initial_world_collisions':raw['world_collisions'], 'spawn':copy.deepcopy(self.spawn)})
        self._sync_visuals()
        return self.snapshot()

    def _update_belt(self):
        c = self.core
        distance = c.start_longitudinal + self.config['direction'] * self.config['belt_speed_m_s'] * self.tracking_time_s
        c.cube = c.belt_center + c.normal*self.config['lane_offset_m'] + c.long_axis*distance
        c.cube[2] = c.surface_z + .025
        c.target = c.cube.copy()
        c.target[2] += self._height

    def _sync_visuals(self):
        self.core._sync_visuals()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self._cube_rotation.ravel())
        self.model.geom('conveyor_conveyor_cube').quat[:] = quat
        for name, alpha in (('conveyor_conveyor_cube',1.),('conveyor_target',.65)):
            self.model.geom(name).rgba[3] = alpha if self.cube_visible else 0.
            self.model.geom(name).group = 2 if self.cube_visible else 3

    def _emit(self, level, code, message, details=None):
        self._event_id += 1
        self.events.append(dict(id=self._event_id, time_s=self.time_s,
            tracking_time_s=self.tracking_time_s, level=level, code=code,
            message=message, details=copy.deepcopy(details or {})))
        del self.events[:-200]

    def _update_constraint_events(self):
        active = set()
        if any(tag in self.saturation for tag in ('torso_Joint:speed','torso_Joint:position')):
            active.add('waist_limits')
        if 'torso_Joint:collision_limited' in self.saturation:
            active.add('waist_collision')
        for key, on_code, off_code, on_message, off_message in (
            ('waist_limits','waist_limits_active','waist_limits_released',
             '腰关节达到角度或速度限制，按可实现速度继续。','腰关节角度/速度限制已解除。'),
            ('waist_collision','waist_collision_limited','waist_collision_released',
             '腰转提案受碰撞检查限制，已降低腰速保留可行的左臂动作。','腰转碰撞限制已解除。')):
            if key in active and key not in self._constraint_states:
                self._emit('warning', on_code, on_message,
                    {'saturation':list(self.saturation),
                     'waist_angle_rad':float(self.data.qpos[self.core.waist_qpos]),
                     'waist_speed_limit_rad_s':motion_speed_limits(self.config)[1],
                     'motion_speed_scale':self.config['motion_speed_scale'],
                     'waist_range_rad':[float(self.core.waist_min),float(self.core.waist_max)],
                     'rejected_waist_proposal':self.collision.get('rejected_waist_proposal')})
            elif key not in active and key in self._constraint_states:
                self._emit('info', off_code, off_message)
        self._constraint_states = active

    def _emit_collision_rejection(self):
        collision = self.collision
        details = dict(self_collisions=collision.get('new_or_worsened_self_collisions',[]),
            world_collisions=collision.get('motion_world_collisions',collision.get('world_collisions',[])),
            held_object_collisions=collision.get('held_object_collisions',[]),
            mesh_blocking_collisions=collision.get('mesh_blocking_collisions',[]),
            active_motion_constraints=collision.get('active_motion_constraints'),
            rejected_motion_proposal=collision.get('rejected_motion_proposal',
                                                    collision.get('rejected_waist_proposal')),
            reason=self.block_reason)
        hits = details['self_collisions']+details['world_collisions']+details['held_object_collisions']
        if details['mesh_blocking_collisions']:
            first = details['mesh_blocking_collisions'][0]
            distance = first.get('minimum_distance_m')
            message = f"提案已拒绝：{first.get('hand')} / {first.get('obstacle')}，"
            message += (f"网格凸包间隙 {distance*1000:.3f} mm，未达到 2 mm 离线余量。"
                        if distance is not None else '网格间隙核验未通过，保留碰撞保护。')
        elif hits:
            first = hits[0]
            pair = ' / '.join(first.get('links', [first.get('link','held_cube'),first.get('obstacle','world')]))
            message = f"提案已拒绝：{pair}，碰撞代理重叠 {first.get('penetration_m',0.)*1000:.3f} mm。"
        elif details['active_motion_constraints'] and not details['active_motion_constraints'].get('feasible', True):
            message = '运动优化未返回满足全部限速、限位和网格间隙条件的解，动作已停止。'
        else:
            message = '提案已拒绝：碰撞或接近限制不满足。'
        self._emit('error', 'collision_rejected', message, details)

    def _await_tracking_approval(self):
        self.stage = self.status = 'awaiting_approval'
        self.cube_visible = True
        self.approval = dict(required=True, pending=True, approved=False)
        self._emit('info', 'awaiting_approval', '前任预抓取已到位；方块已在带端出现。等待你批准第二步。',
                   {'spawn':copy.deepcopy(self.spawn), 'preparation_time_s':self.time_s})

    def approve_tracking(self):
        if self._closed:
            raise RuntimeError('Simulation is closed')
        if self.stage != 'awaiting_approval' or self.status != 'awaiting_approval' or not self.approval['pending']:
            raise ValueError('Tracking approval is only valid while awaiting approval after preparation')
        self.approval = dict(required=True, pending=False, approved=True)
        self.status = 'running'
        self._begin_tracking()
        self._emit('info', 'tracking_approved', '已明确批准第二步：下一仿真步启动传送带与左手跟踪抓取尝试。',
                   {'belt_speed_m_s':self.config['belt_speed_m_s'], 'spawn':copy.deepcopy(self.spawn)})
        return self.snapshot()

    def _begin_tracking(self):
        c = self.core
        self.stage = 'tracking'
        c.anchor = self.data.qpos.copy()
        c.arm_min = self.model.jnt_range[c.arm_ids, 0].copy()
        c.arm_max = self.model.jnt_range[c.arm_ids, 1].copy()
        if self.config['profile'] == 'constrained':
            c.arm_min = np.maximum(c.arm_min, c.anchor[c.arm_qpos]-.6)
            c.arm_max = np.minimum(c.arm_max, c.anchor[c.arm_qpos]+.6)

    def _check_collisions(self):
        c = self.core
        raw = c._collision.check(self.data, c.boxes)
        return self._clearance.refine(self.data, raw, c.boxes)

    def _check_step(self, previous):
        c = self.core
        c._forward()
        report = evaluate_collision_policy(self._check_collisions(), self.baseline)
        if report['motion_blocked']:
            self.data.qpos[:] = previous
            c._forward()
            report['rejected_proposal'] = True
            self.status, self.terminal_reason = 'blocked', 'blocked'
            self.block_reason = 'New/worsened self proxy or world collision; proposed motion rejected'
        self.collision = report
        return not report['motion_blocked']

    def _prepare(self):
        c = self.core
        old = self.data.qpos.copy()
        if self.stage == 'natural':
            self._emit('info','preparation_started','开始重放前任 245 点左臂预抓取示教；方块尚未显示。')
        self.stage = 'preparing'
        t = min(self.time_s, self.preparation_duration_s)
        self.data.qpos[c.arm_qpos] = [np.interp(t, self._path_times, self._q_path[:, j]) for j in range(7)]
        if self._check_step(old) and self.ticks >= self.preparation_ticks:
            self.data.qpos[c.arm_qpos] = self._q_path[-1]
            c._forward()
            self._await_tracking_approval()

    def _tracking_motion(self, feedforward):
        from .conveyor_motion_constraints import (solve_tracking_velocity,
                                                   registered_mesh_velocity_constraints)

        c = self.core
        pos, rot = c._errors()
        waist = 0.
        arm_speed, waist_speed = motion_speed_limits(self.config)
        self.saturation = []
        use_waist = self.config['mode'] == 'coordinated'
        if use_waist and not self._captured:
            # The arm target is supplied by the selected perception/control
            # interface. Never bypass that interface for waist tracking.
            relative = c.target - np.array([0., 0., self._height]) - c.initial_torso_origin
            desired = math.atan2(relative[1], relative[0])  # Actual torso-front bearing, no legacy offset.
            if not c.waist_min <= desired <= c.waist_max:
                self.saturation.append('torso_Joint:position')
            desired = np.clip(desired, c.waist_min, c.waist_max)
            rate = (relative[0]*feedforward[1]-relative[1]*feedforward[0])/max(.001, relative[:2]@relative[:2])
            raw = (desired-self.data.qpos[c.waist_qpos])*.8 + rate
            if abs(raw) > waist_speed:
                self.saturation.append('torso_Joint:speed')
            waist = float(np.clip(raw, max(-waist_speed, (c.waist_min-self.data.qpos[c.waist_qpos])/DT),
                                      min(waist_speed, (c.waist_max-self.data.qpos[c.waist_qpos])/DT)))
        # TCP motion is a world-frame objective. Give coordinated tracking the
        # waist as an eighth optimization variable, so arm/CAD constraints can
        # be met using redundancy rather than a fixed waist-speed demand.
        # After capture, zero waist-speed preference suppresses heading pursuit
        # while preserving redundancy for the world TCP lift/hold target.
        # Arm-only mode retains its fixed waist.
        jp, jr = c._jacobian()
        weight = .16
        dofs = np.r_[c.arm_dofs, c.waist_dof] if use_waist else c.arm_dofs
        jac = np.vstack((jp[:, dofs], weight*jr[:, dofs]))
        rhs = np.r_[pos*3.+feedforward, weight*rot*3.]
        low = np.maximum(-arm_speed, (c.arm_min-self.data.qpos[c.arm_qpos])/DT)
        high = np.minimum(arm_speed, (c.arm_max-self.data.qpos[c.arm_qpos])/DT)
        speed_caps = np.full(7, arm_speed)
        if use_waist:
            low = np.r_[low, max(-waist_speed, (c.waist_min-self.data.qpos[c.waist_qpos])/DT)]
            high = np.r_[high, min(waist_speed, (c.waist_max-self.data.qpos[c.waist_qpos])/DT)]
            speed_caps = np.r_[speed_caps, waist_speed]
        old = self.data.qpos.copy()
        try:
            barriers, constraint_info = registered_mesh_velocity_constraints(
                self._clearance, self.data, dofs)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.collision = evaluate_collision_policy(self._check_collisions(), self.baseline)
            self.collision.update(motion_blocked=True, rejected_proposal=True,
                                  active_motion_constraints=dict(feasible=False, reason=str(exc)))
            self.status, self.terminal_reason = 'blocked', 'blocked'
            self.block_reason = 'Registered CAD avoidance unavailable; motion rejected: '+str(exc)
            return False
        constraint_info['constraints'] = [{k: (v.tolist() if k == 'gradient' else v)
                                          for k, v in item.items()} for item in barriers]
        first_rejected = None
        report = None
        last_projection = None
        solver_attempts = []
        gradients = [item['gradient'] for item in barriers]
        minimum = [item['minimum_rate_m_s'] for item in barriers]
        for scale in (1., .5, .25, .125):
            # Re-solve within a smaller trust region after rejection. Blindly
            # scaling a previous solution could invalidate an outward CAD rate.
            candidate_low = np.maximum(low, -speed_caps*scale)
            candidate_high = np.minimum(high, speed_caps*scale)
            try:
                velocity, projection = solve_tracking_velocity(jac, rhs, candidate_low, candidate_high,
                    gradients, minimum, waist_index=7 if use_waist else None, waist_preference=waist)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                velocity, projection = None, dict(feasible=False, changed=False, reason=str(exc))
            projection['trust_region_scale'] = scale
            solver_attempts.append({key: projection.get(key) for key in (
                'trust_region_scale', 'feasible', 'feasibility', 'optimal', 'reason', 'iterations')})
            last_projection = projection
            if velocity is None:
                if first_rejected is None:
                    first_rejected = dict(active_motion_constraints=projection)
                continue
            candidate_waist = float(velocity[7]) if use_waist else 0.
            self.data.qpos[c.arm_qpos] = np.clip(old[c.arm_qpos]+velocity[:7]*DT, c.arm_min, c.arm_max)
            self.data.qpos[c.waist_qpos] = np.clip(old[c.waist_qpos]+candidate_waist*DT, c.waist_min, c.waist_max)
            c._forward()
            report = evaluate_collision_policy(self._check_collisions(), self.baseline)
            report['active_motion_constraints'] = {**constraint_info, **projection,
                'candidate_waist_velocity_rad_s': candidate_waist, 'solver_attempts': solver_attempts.copy()}
            if not report['motion_blocked']:
                self.collision = report
                if first_rejected is not None or projection['changed']:
                    self._collision_limited_ticks += 1
                if first_rejected is not None:
                    self.saturation.append('tracking:collision_limited')
                    self.collision['rejected_motion_proposal'] = first_rejected
                if projection['changed'] and barriers:
                    self.saturation.append('left_arm:mesh_clearance_limited')
                names = [*LEFT_JOINTS, 'torso_Joint'] if use_waist else LEFT_JOINTS
                unconstrained = projection['unconstrained_velocity_rad_s']
                self.saturation += [n+':speed' for n,v,cap in zip(names, unconstrained, speed_caps) if abs(v)>cap]
                self.saturation += [n+':position' for n,v,lo,hi,cap in zip(names, unconstrained,low,high,speed_caps)
                                    if (v<lo and lo>-cap) or (v>hi and hi<cap)]
                return True
            if first_rejected is None:
                first_rejected = dict(new_or_worsened_self_collisions=report['new_or_worsened_self_collisions'],
                                      world_collisions=report.get('motion_world_collisions',report['world_collisions']),
                                      mesh_blocking_collisions=report.get('mesh_blocking_collisions',[]))
            self.data.qpos[:] = old
            c._forward()
        had_nonlinear_candidate = report is not None
        if report is None:
            report = evaluate_collision_policy(self._check_collisions(), self.baseline)
        self.collision = {**report, 'motion_blocked': True, 'rejected_proposal': True}
        if last_projection is not None and not last_projection['feasible']:
            self.collision['active_motion_constraints'] = {**constraint_info, **last_projection,
                                                          'solver_attempts': solver_attempts}
        self.status, self.terminal_reason = 'blocked', 'blocked'
        if had_nonlinear_candidate:
            self.block_reason = 'New/worsened self proxy or world collision; proposed motion rejected'
        elif solver_attempts and solver_attempts[0].get('feasibility') == 'proven_infeasible':
            self.block_reason = 'Registered CAD velocity constraints exceed joint bounds; proposed motion rejected'
        else:
            self.block_reason = ('Velocity solver did not return a verified optimum; '
                                 'geometric infeasibility is not established; motion rejected')
        return False

    def _capture(self):
        c = self.core
        self._captured = True
        self._capture_time = self.tracking_time_s
        self._capture_cube = c.cube.copy()
        self._capture_tcp = self.data.site_xpos[c.site].copy()
        rotation = self.data.site_xmat[c.site].reshape(3,3)
        self._object_in_tcp = rotation.T@(c.cube-self._capture_tcp)
        self._object_rotation_in_tcp = rotation.T@self._cube_rotation
        self._lift_target = self._capture_tcp + np.array([0.,0.,.05])
        self.stage = 'lifting'
        c.target = self._capture_tcp.copy()
        self._emit('info','captured_proxy','几何捕获条件连续满足，开始模拟抬升；不代表接触抓持验证。',
                   {'position_error_m':self._capture_position_error,'orientation_error_deg':self._capture_orientation_error})

    def _advance_hand(self, closing_allowed):
        previous_action = copy.deepcopy(self.hand_action)
        previous_q = self.data.qpos.copy()
        before = self.hand_action.snapshot()
        action = self.hand_action.advance(DT, closing_allowed=bool(closing_allowed), captured=self._captured)
        if action['close_fraction'] != before['close_fraction']:
            self.hand_model.apply(self.data, action['close_fraction'])
            self.core._forward()
            report = evaluate_collision_policy(self._check_collisions(), self.baseline)
            if report['motion_blocked']:
                self.hand_action = previous_action
                self.data.qpos[:] = previous_q
                self.core._forward()
                self.collision = {**report, 'rejected_proposal':True}
                self.status, self.terminal_reason = 'blocked', 'blocked'
                self.block_reason = 'Finger motion would violate registered hand/world mesh clearance'
                return False
            for key in ('held_object_collisions','held_object_check'):
                if key in self.collision:
                    report[key] = self.collision[key]
            self.collision = report
        if action['phase'] != before['phase']:
            labels = {'open':'左手预张开', 'closing':'对准已保持，开始闭合食指、中指与拇指',
                      'holding':'闭合到位，继续跟踪并保持', 'reopening':'对准条件丢失，取消捕获并重新张开',
                      'held':'保持闭手，随左臂抬升'}
            self._emit('warning' if action['phase']=='reopening' else 'info',
                'hand_'+action['phase'], labels.get(action['phase'],action['phase']), action)
        return True

    def _update_hand_geometry(self):
        cube_geom = self.model.geom('conveyor_conveyor_cube')
        cube_geom.pos[:] = self.core.cube
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self._cube_rotation.ravel())
        cube_geom.quat[:] = quat
        self.core._forward()
        self.hand_geometry = self.hand_model.cube_geometry(self.data, cube_geom.id)

    def _follow_captured_object(self):
        c = self.core
        rotation = self.data.site_xmat[c.site].reshape(3,3)
        c.cube = self.data.site_xpos[c.site] + rotation@self._object_in_tcp
        self._cube_rotation = rotation@self._object_rotation_in_tcp

    def _active(self):
        c = self.core
        before_tcp, before_cube = self.data.site_xpos[c.site].copy(), c.cube.copy()
        before_q, before_rotation = self.data.qpos.copy(), self._cube_rotation.copy()
        if not self._captured:
            if (self._active_ticks+1)*DT > self._tracking_duration+1e-10:
                self.status, self.stage = 'finished', 'done'
                self.terminal_reason = 'target_lost' if self._tracking_duration >= c.passage_duration_s else 'time_limit'
                return
            self._active_ticks += 1
            self.tracking_time_s = self._active_ticks*DT
            self._update_belt()
            feedforward = c.long_axis*self.config['direction']*self.config['belt_speed_m_s']
        else:
            self._active_ticks += 1
            self.tracking_time_s = self._active_ticks*DT
            self._lift_elapsed += DT
            # A finite ascent ramp avoids an instantaneous 5 cm TCP target step.
            fraction = min(1., self._lift_elapsed/2.5)
            c.target = self._capture_tcp + np.array([0.,0.,.05*fraction])
            feedforward = np.array([0.,0.,.02 if fraction < 1. else 0.])
        if not self._tracking_motion(feedforward):
            return
        if self._captured:
            self._follow_captured_object()
            object_hits = held_cube_world_collisions(c.cube, self._cube_rotation, c.boxes)
            self.collision['held_object_collisions'] = object_hits
            self.collision['held_object_check'] = 'oriented-box separating axes against conveyor and support table'
            if object_hits:
                self.data.qpos[:] = before_q
                c._forward()
                c.cube, self._cube_rotation = before_cube, before_rotation
                self.collision['motion_blocked'] = True
                self.collision['rejected_proposal'] = True
                self.status, self.terminal_reason = 'blocked', 'blocked'
                self.block_reason = 'Held cube would penetrate world geometry; proposed lift rejected'
                return
        after_tcp = self.data.site_xpos[c.site]
        self._relative_speed = float(np.linalg.norm(((after_tcp-before_tcp)-(c.cube-before_cube))/DT))
        pos, rot = c._errors()
        magnitude, angle = float(np.linalg.norm(pos)), float(np.linalg.norm(rot)*180/math.pi)
        if not self._captured:
            self._error_sum_sq += magnitude*magnitude
            self._orientation_sum_sq += angle*angle
            self._error_max = max(self._error_max, magnitude)
            self._metric_ticks += 1
            self._good_ticks += int(magnitude<=.03 and angle<=10.)
            self._saturated_ticks += bool(self.saturation)
            self.gate.advance(DT, magnitude, angle, self._relative_speed,
                not self.collision['motion_blocked'], hand_ready=False)
            if not self._advance_hand(self.gate.gate_passed and self.gate.state in ('closing','captured_proxy')):
                return
            action = self.hand_action.snapshot()
            if action['close_fraction'] >= .9:
                self._update_hand_geometry()
            else:
                self.hand_geometry = dict(geometry_ready=False,reason='Fingers have not closed yet')
            ready = action['ready_to_capture'] and self.hand_geometry['geometry_ready']
            capture_ready = self.gate.advance(0., magnitude, angle, self._relative_speed,
                not self.collision['motion_blocked'], hand_ready=ready)
            if capture_ready:
                self._capture_position_error, self._capture_orientation_error = magnitude, angle
                self._capture()
            else:
                self.stage = 'closing' if self.hand_action.snapshot()['phase'] in ('closing','holding') else 'tracking'
        else:
            if not self._advance_hand(True):
                return
            self._update_lift_outcome(angle)

    def _update_lift_outcome(self, angle):
        c = self.core
        gain = float(c.cube[2]-self._capture_cube[2])
        xy = float(np.linalg.norm((c.cube-self._capture_cube)[:2]))
        tcp_error = float(np.linalg.norm(self._lift_target-self.data.site_xpos[c.site]))
        if gain >= .049 and xy <= .01 and angle <= 10. and tcp_error <= .01:
            self.stage = 'holding'
            self._hold_elapsed += DT
            if self._hold_elapsed + 1e-10 >= .5:
                self._lift_completed = True
                self.status, self.stage, self.terminal_reason = 'finished', 'done', 'lifted_proxy'
        else:
            self.stage = 'lifting'
            self._hold_elapsed = 0.
        if self._lift_elapsed >= 12. and self.status != 'finished':
            self.status, self.stage, self.terminal_reason = 'finished', 'done', 'grasped_proxy'

    def step(self, dt=DT):
        if self._closed:
            raise RuntimeError('Simulation is closed')
        if isinstance(dt, bool) or not isinstance(dt, (int,float)) or not math.isfinite(dt) or abs(dt-DT)>1e-12:
            raise ValueError('Conveyor sequence requires fixed dt=0.01 seconds')
        if self.status in ('blocked','finished','awaiting_approval'):
            return self.snapshot()
        self.status = 'running'
        self.ticks += 1
        self.time_s = self.ticks*DT
        if self.stage in ('natural','preparing'):
            self._prepare()
        else:
            self._active()
        if self.ticks >= self.max_episode_steps and self.status == 'running':
            self.status, self.stage, self.terminal_reason = 'finished', 'done', 'time_limit'
        self._update_constraint_events()
        if self.status in ('blocked','finished') and not self._terminal_event_emitted:
            if self.status == 'blocked':
                self._emit_collision_rejection()
            outcome_labels = {'lifted_proxy':'几何捕获后已抬升 5 cm 并保持；未验证真实抓持',
                              'grasped_proxy':'几何捕获后未能完成抬升', 'target_lost':'方块离开带面可用区间',
                              'time_limit':'已到仿真时间上限', 'blocked':'碰撞检查拒绝继续运动'}
            self._emit('error' if self.status=='blocked' else 'info', 'episode_ended',
                '本轮已停止：'+outcome_labels.get(self.terminal_reason,str(self.terminal_reason)),
                {'outcome':self.terminal_reason,'captured':self._captured,'lift_completed':self._lift_completed})
            self._terminal_event_emitted = True
        self._sync_visuals()
        state = self.snapshot()
        self.trace.append({k:state[k] for k in ('time_s','tracking_time_s','stage','position_error_m',
                           'orientation_error_deg','waist_angle_rad','status')})
        return state

    def snapshot(self):
        c = self.core
        pos, rot = c._errors()
        joints = {self.model.joint(i).name: float(self.data.qpos[self.model.jnt_qposadr[i]]) for i in range(self.model.njnt)}
        preparation_complete = self.ticks >= self.preparation_ticks and self.stage not in ('natural','preparing')
        progress = min(1., self.time_s/self.preparation_duration_s)
        capture = dict(capture_model='geometric_proxy_no_contact_dynamics', model='geometric_proxy_no_contact_dynamics',
            captured=self._captured, lift_completed=self._lift_completed,
            lift_height_m=0. if not self._captured else float(c.cube[2]-self._capture_cube[2]),
            lift_target_m=.05, capture_tracking_time_s=self._capture_time,
            relative_speed_m_s=self._relative_speed, grasp_tcp_height_m=self._height,
            position_error_at_capture_m=self._capture_position_error,
            orientation_error_at_capture_deg=self._capture_orientation_error,
            hand_articulation_available=True, hand_geometry=copy.deepcopy(self.hand_geometry), **self.gate.snapshot())
        summary = dict(samples=self.ticks, duration_s=self.time_s, planned_duration_s=self.planned_duration_s,
            tracking_elapsed_s=self.tracking_time_s, preparation_duration_s=self.preparation_ticks*DT,
            rms_position_error_m=math.sqrt(self._error_sum_sq/max(1,self._metric_ticks)),
            max_position_error_m=self._error_max,
            rms_orientation_error_deg=math.sqrt(self._orientation_sum_sq/max(1,self._metric_ticks)),
            tracking_fraction=self._good_ticks/max(1,self._metric_ticks), tracking_threshold_m=.03,
            orientation_threshold_deg=10., saturation_fraction=self._saturated_ticks/max(1,self._metric_ticks),
            collision_avoidance_ticks=self._collision_limited_ticks, tracking_duration_s=self._good_ticks*DT,
            tracking_distance_m=self._good_ticks*DT*self.config['belt_speed_m_s'],
            metric_samples=self._metric_ticks, metric_scope='tracking/closing only, excludes preparation and lift',
            completion_fraction=1. if self.status=='finished' else min(1.,self.time_s/self.planned_duration_s),
            passage_fraction=min(1.,self.tracking_time_s/c.passage_duration_s),
            completed_passage=self.terminal_reason=='target_lost', outcome=self.terminal_reason)
        relative = c.cube-c.initial_torso_origin
        body_error = math.atan2(relative[1],relative[0])-self.data.qpos[c.waist_qpos]
        body_error = math.atan2(math.sin(body_error),math.cos(body_error))
        return dict(config=dict(self.config), status=self.status, stage=self.stage,
            stage_label=STAGE_LABELS[self.stage], time_s=self.time_s, tracking_time_s=self.tracking_time_s,
            approval=dict(self.approval), cube_visible=self.cube_visible, spawn=copy.deepcopy(self.spawn),
            events=copy.deepcopy(self.events),
            hand=self.hand_action.snapshot(), hand_model=copy.deepcopy(self.hand_model.metadata),
            hand_grasp_center_m=self.hand_model.grasp_center(self.data).tolist(),
            fingertips_m={k:np.asarray(v).tolist() for k,v in self.hand_model.fingertips(self.data).items()},
            hand_state='closed_proxy' if self._captured else ('closing_proxy' if self.stage=='closing' else 'open_proxy'),
            mode=self.config['mode'], profile=self.config['profile'], max_episode_steps=self.max_episode_steps,
            cube_position_m=c.cube.tolist(), tcp_position_m=self.data.site_xpos[c.site].tolist(),
            target_position_m=c.target.tolist(), position_error_m=float(np.linalg.norm(pos)),
            orientation_error_deg=float(np.linalg.norm(rot)*180/math.pi), bodyfront_error_deg=body_error*180/math.pi,
            waist_angle_rad=float(self.data.qpos[c.waist_qpos]), joint_positions=joints,
            desired_waist_angle_rad=math.atan2(relative[1],relative[0]),
            limits=dict(arm_speed_rad_s=motion_speed_limits(self.config)[0],
                waist_speed_rad_s=motion_speed_limits(self.config)[1],
                motion_speed_scale=self.config['motion_speed_scale'],
                preparation_arm_speed_rad_s=self._preparation_arm_speed, speed_scale_scope='tracking_and_lift',
                arm_min_rad=c.arm_min.tolist(), arm_max_rad=c.arm_max.tolist(),
                waist_range_rad=[float(c.waist_min),float(c.waist_max)],
                session_anchor={n:float(c.anchor[a]) for n,a in zip(LEFT_JOINTS,c.arm_qpos)}),
            saturation=list(self.saturation), collision=copy.deepcopy(self.collision), capture=capture,
            summary=summary, geometry=copy.deepcopy(c.geometry),
            orientation_reference=copy.deepcopy(self.orientation_reference),
            preparation=dict(method='original 245-point left-arm taught replay; belt held during preparation',
                source=str(self._trajectory_file), original_source=self.taught['source_cdr'],
                point_count=245, progress=progress, elapsed_s=min(self.time_s,self.preparation_ticks*DT),
                duration_s=self.preparation_ticks*DT, original_relay_duration_s=float(self.taught['points'][-1]['time_relay_s']),
                retime_scale=self._time_scale, speed_scale=self._preparation_speed_scale,
                speed_scale_basis='Previous preparation retimed at 0.15 rad/s', target_reached=preparation_complete,
                completed_before_time_zero=False, path_verified=preparation_complete,
                path_verification_scope='kinematic model and explicit initial-proxy overlap allowance only',
                right_arm_policy='mirrored initial left pose, frozen joint angles; not measured calibration'),
            block_reason=self.block_reason, terminal_reason=self.terminal_reason,
            hardware_enabled=False, physical_grasp_verified=False, contact_dynamics_enabled=False,
            limitations=['RH56H1沿用原CAD外形，手指关节与闭合姿态为几何近似；物体保持仍为几何代理，未验证接触动力学或真实抓持。',
                '准备时方块隐藏；示教到位后方块在机器人自身左端出现，第二步必须手动批准才开始运动与抓取尝试。',
                'TCP 高于方块中心的距离是仿真模板；目标朝向由前任抓取关节终点在当前修正模型中FK重建，未直接混用旧TCP四元数。',
                '保留原碰撞代理报告；手与立柱/台面先核验实际网格凸包间隙，超过2mm才排除误报，近接触或核验失败仍停止。',
                '右臂保持镜像下垂关节角，只随躯干运动；底盘、立柱与腰俯仰固定。'])

    def render(self, camera=None):
        return self.core.render(camera)

    def close(self):
        if not self._closed:
            self.core.close()
            self._closed = True
