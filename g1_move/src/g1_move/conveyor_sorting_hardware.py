"""Optional post-lift, held-cube sorting on the original continuous writer.

Import and layout validation are offline. No physical motion occurs unless the
predictive runner explicitly calls ``execute_sort_after_lift`` after its lift.
Geometry is nominal because this workflow has no grasp-success sensor.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import numpy as np

from .conveyor_dynamic_model import DynamicRobotModel, STREAM_JOINTS
from .conveyor_grasp_planner import GraspStagePlanner, SearchBudgetExceeded
from .conveyor_sorting_layout import load_sorting_spec, sorting_layout
from .conveyor_sim import _quat_rotation, _rotation_error
from .joints import LEFT_JOINTS, WAIST_JOINTS


REGISTRATION_FILE = 'config/hardware_sorting_layout.json'
BOX_NAMES = frozenset(('work_table', 'support_table'))
GEOMETRY_TOLERANCE_M = .005
CUBE_SIDE_M = .05
PATH_JOINT_STEP_RAD = .02
# The 2026-11-16 transport trace advanced 97.5 mm in 48.3 s. Retiming
# references, rather than increasing feedback gain, avoids amplifying PD lag.
TRANSPORT_REFERENCE_BASE_SPEED_M_S = .002
# Double the previous 12 mm/s reference between lift and release.
TRANSPORT_SPEED_SCALE = 12.
# Preserve the existing 9 mm tracking envelope when retiming the path.
TRANSPORT_REFERENCE_LOOKAHEAD_M = .009
TRANSPORT_TIMEOUT_S = 96.
TRANSPORT_STREAM_DURATION_S = 110.
STATIONARY_JOINT_SPEED_RAD_S = .03
RELEASE_SETTLE_TIMEOUT_S = 1.5
RELEASE_SETTLE_DWELL_S = .25
NOMINAL_REGISTRATION_MODE = 'operator_approved_conservative_scene_envelope'
SCENE_PADDING_M = .002


def _vector(value, count, name):
    row = np.asarray(value, dtype=float)
    if row.shape != (count,) or not np.isfinite(row).all():
        raise ValueError(f'{name} 需要 {count} 个有限数值')
    return row


def _scene_boxes(prepared):
    source = prepared['scene_readback']
    boxes = []
    for name in ('work_table', 'support_table'):
        row = source[name]
        if (row['header']['frame_id'] != 'AGV_link' or len(row['primitives']) != 1
                or row['primitives'][0]['type'] != 1 or len(row['primitive_poses']) != 1):
            raise ValueError('准备阶段桌面碰撞场景不是 AGV_link 单个盒体')
        primitive = row['primitive_poses'][0]
        if (any(abs(float(primitive['position'][key])) > 1e-9 for key in 'xyz')
                or not np.allclose([primitive['orientation'][key] for key in 'xyzw'],
                                   [0., 0., 0., 1.], atol=1e-9)):
            raise ValueError('准备阶段桌面碰撞盒存在未登记的局部变换')
        boxes.append(dict(name=name,
            position=[row['pose']['position'][key] for key in 'xyz'],
            quaternion_xyzw=[row['pose']['orientation'][key] for key in 'xyzw'],
            size=list(row['primitives'][0]['dimensions'])))
    return boxes


def register_existing_sorting_scene(prepared, *, approve_existing_scene=False,
                                    approval_source='', reference_source=''):
    """Build an operator-approved nominal record without hardware access.

    This explicitly preserves the distinction between the existing conservative
    collision envelope and a measured physical tabletop.
    """
    if approve_existing_scene is not True:
        raise ValueError('必须明确批准沿用现有工位包络')
    for name, value in (('批准来源', approval_source), ('工位来源', reference_source)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('必须记录'+name)
    boxes = _scene_boxes(prepared)
    return dict(schema_version=2, frame_id='AGV_link',
        registration_mode=NOMINAL_REGISTRATION_MODE,
        operator_approved=True, physical_layout_verified=False,
        approval_source=approval_source.strip(), reference_source=reference_source.strip(),
        measurement_source=None, collision_padding_m=SCENE_PADDING_M,
        boxes=boxes,
        surface_height_agv_m={row['name']: row['position'][2]+row['size'][2]/2
                             for row in boxes},
        surface_height_source='conservative_collision_envelope_upper_bound_not_measurement')


def validate_hardware_sorting_layout(root, prepared, registration=None):
    """Require measured registration or explicitly approved conservative geometry.

    ``prepared`` is the exact collision scene used by the dynamic controller.
    Both registration modes must match that scene. A nominal record is never
    treated as a measurement of the real tabletop.
    """
    if registration is None:
        path = Path(root)/REGISTRATION_FILE
        if not path.is_file():
            raise ValueError('未登记实物分拣布局：缺少 config/hardware_sorting_layout.json')
        registration = json.loads(path.read_text())
    if (not isinstance(registration, dict) or registration.get('schema_version') not in (1, 2)
            or registration.get('frame_id') != 'AGV_link'):
        raise ValueError('实物分拣布局登记格式或坐标系不正确')
    nominal = registration.get('schema_version') == 2
    measurement = registration.get('measurement_source')
    if nominal:
        if (registration.get('registration_mode') != NOMINAL_REGISTRATION_MODE
                or registration.get('operator_approved') is not True
                or registration.get('physical_layout_verified') is not False
                or measurement is not None
                or registration.get('collision_padding_m') != SCENE_PADDING_M
                or registration.get('surface_height_source') !=
                    'conservative_collision_envelope_upper_bound_not_measurement'):
            raise ValueError('现有工位包络尚未明确批准，或名义布局来源标记无效')
        for name in ('approval_source', 'reference_source'):
            if not isinstance(registration.get(name), str) or not registration[name].strip():
                raise ValueError('名义分拣布局缺少批准或工位来源')
    else:
        if registration.get('physical_layout_verified') is not True:
            raise ValueError('实物分拣布局尚未测量核对：需登记实测布局或明确批准沿用现有工位包络')
        if not isinstance(measurement, str) or not measurement.strip():
            raise ValueError('实物分拣布局缺少测量来源')
    rows = registration.get('boxes')
    if (not isinstance(rows, list) or len(rows) != 2
            or {row.get('name') for row in rows if isinstance(row, dict)} != BOX_NAMES):
        raise ValueError('实物分拣布局必须登记传送带和支撑桌两个盒体')
    measured = registration.get('surface_height_agv_m')
    if not isinstance(measured, dict) or set(measured) != BOX_NAMES:
        raise ValueError('实物分拣布局缺少两个实际台面高度')
    physical, by_name = [], {row['name']: row for row in rows}
    scene = {row['name']: row for row in _scene_boxes(prepared)}
    for name in ('work_table', 'support_table'):
        row = by_name[name]
        position = _vector(row.get('position'), 3, name+' 中心')
        size = _vector(row.get('size'), 3, name+' 尺寸')
        quat = _vector(row.get('quaternion_xyzw'), 4, name+' 姿态')
        if np.any(size <= 0.) or abs(np.linalg.norm(quat)-1.) > 1e-5:
            raise ValueError(name+' 实物盒体无效')
        top = measured[name]
        if type(top) not in (int, float) or not math.isfinite(top):
            raise ValueError(name+(' 登记包络高度无效' if nominal else ' 实测台面高度无效'))
        expected = scene[name]
        expected_position = _vector(expected['position'], 3, name+' 场景中心')
        expected_size = _vector(expected['size'], 3, name+' 场景尺寸')
        expected_quat = _vector(expected['quaternion_xyzw'], 4, name+' 场景姿态')
        scene_top = expected_position[2]+expected_size[2]/2
        if (np.max(np.abs(position-expected_position)) > GEOMETRY_TOLERANCE_M
                or np.max(np.abs(size-expected_size)) > GEOMETRY_TOLERANCE_M
                or not np.allclose(_quat_rotation(quat), _quat_rotation(expected_quat), atol=1e-3)
                or abs(float(top)-scene_top) > GEOMETRY_TOLERANCE_M
                or abs(float(top)-(position[2]+size[2]/2)) > GEOMETRY_TOLERANCE_M):
            label = '登记包络几何/上界' if nominal else '实测几何/桌高'
            raise ValueError(name+' '+label+'与准备阶段碰撞场景相差超过 5 mm；请重新登记布局并更新碰撞场景')
        physical.append(dict(name=name, position=position.tolist(), size=size.tolist(),
                             quaternion_xyzw=quat.tolist()))
    landing_boxes = copy.deepcopy(physical)
    if nominal:
        # Keep padded collision obstacles unchanged. Only patch XY uses the
        # unpadded belt/table footprint; Z remains a conservative upper bound,
        # since the original support-table envelope is not a measured slab.
        for row in landing_boxes:
            row['size'][:2] = [value-2*SCENE_PADDING_M for value in row['size'][:2]]
    result = sorting_layout(landing_boxes, load_sorting_spec(root))
    result.update(frame='AGV_link', physical_layout_verified=not nominal, simulation_only=False,
                  release_height_is_simulation_assumption=False,
                  measurement_source=None if nominal else measurement.strip(),
                  surface_height_agv_m={name: float(measured[name]) for name in BOX_NAMES},
                  registered_boxes=physical)
    for zone in result['zones']:
        zone['frame'] = 'AGV_link'
    result.update(registration_mode=NOMINAL_REGISTRATION_MODE if nominal else 'measured_layout',
                  surface_height_is_measured=not nominal,
                  release_reference_is_conservative_upper_bound=nominal)
    if nominal:
        result.update(operator_approved=True,
            approval_source=registration['approval_source'].strip(),
            reference_source=registration['reference_source'].strip(),
            collision_padding_m=SCENE_PADDING_M,
            surface_height_source=registration['surface_height_source'])
    return result


def capture_object_in_tcp(tcp_pose, cube_center_agv_m, belt_quaternion_xyzw):
    """Freeze a nominal rigid cube transform at the CLOSE command instant."""
    position = _vector(tcp_pose['position_m'], 3, '闭手时 TCP 位置')
    rotation = np.asarray(tcp_pose['rotation'], dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5)):
        raise ValueError('闭手时 TCP 姿态无效')
    cube = _vector(cube_center_agv_m, 3, '闭手时方块中心')
    return dict(center_in_tcp_m=(rotation.T@(cube-position)).tolist(),
                rotation_in_tcp=(rotation.T@_quat_rotation(belt_quaternion_xyzw)).tolist(),
                cube_side_m=CUBE_SIDE_M, nominal_rigid_attachment=True,
                physical_grasp_verified=False)


def cube_pose(tcp_pose, payload):
    rotation = np.asarray(tcp_pose['rotation'], dtype=float)
    position = _vector(tcp_pose['position_m'], 3, 'TCP 位置')
    local_center = _vector(payload['center_in_tcp_m'], 3, '持物偏移')
    local_rotation = np.asarray(payload['rotation_in_tcp'], dtype=float)
    if local_rotation.shape != (3, 3) or not np.isfinite(local_rotation).all():
        raise ValueError('持物姿态无效')
    return position+rotation@local_center, rotation@local_rotation


def release_target(layout, color, current_tcp, payload):
    zones = {row['id']: row for row in layout['zones']}
    if color not in zones:
        raise ValueError('目标颜色没有登记的放置区')
    zone = zones[color]
    held_center, held_rotation = cube_pose(current_tcp, payload)
    tcp_rotation = np.asarray(current_tcp['rotation'], dtype=float)
    cube_half_height = (CUBE_SIDE_M/2)*np.sum(np.abs(held_rotation[2, :]))
    minimum_center_z = (float(zone['surface_height_world_m'])
                        +float(layout['release_cube_bottom_clearance_m'])+cube_half_height)
    target_cube = np.array(zone['center_world_m'], dtype=float)
    target_cube[2] = max(float(held_center[2]), minimum_center_z)
    outward = np.asarray(layout['belt_outward_world'], dtype=float)
    along = np.asarray(layout['belt_motion_world'], dtype=float)
    zone_side = float(zone['size_m'][0])
    for offsets in np.ndindex(2, 2, 2):
        corner = target_cube+held_rotation@(
            (np.array(offsets, dtype=float)*2.-1.)*(CUBE_SIDE_M/2))
        delta = corner-target_cube
        if abs(delta@outward) > zone_side/2+1e-8 or abs(delta@along) > zone_side/2+1e-8:
            raise ValueError('保持当前持物姿态时，方块角点超出 8 cm 放置区')
    tcp_target = target_cube-tcp_rotation@_vector(payload['center_in_tcp_m'], 3, '持物偏移')
    return dict(zone_id=color, cube_center_agv_m=target_cube.tolist(),
                cube_bottom_agv_m=float(target_cube[2]-cube_half_height),
                tcp_position_agv_m=tcp_target.tolist(), tcp_rotation=tcp_rotation.tolist(),
                release_clearance_m=float(target_cube[2]-cube_half_height-zone['surface_height_world_m']),
                surface_height_agv_m=float(zone['surface_height_world_m']))


class SortingPayloadModel(DynamicRobotModel):
    """Check the held 5 cm cube against CAD while allowing gripping contact."""
    def __init__(self, root, prepared, config, payload):
        super().__init__(root, prepared, config)
        from .conveyor_held_right import SORTING_ROLL_LIMIT_RAD
        self.sorting_right_roll_tolerance_rad = SORTING_ROLL_LIMIT_RAD
        self.ignore_sorting_right_roll_held = True
        self.payload = copy.deepcopy(payload)
        self._cube_geom = int(self.model.geom('conveyor_conveyor_cube').id)
        self._payload_links = sorted((self._upper_links-{'left_rh56h1_collision_link'})
                                     | set(self._column_links) | set(self._world_boxes))

    def _apply(self, positions):
        super()._apply(positions)
        if not hasattr(self, 'payload'):
            return
        tcp = self._fk(self._tcp_chain, positions, jacobian=False)
        center = tcp[:3, 3]+tcp[:3, :3]@np.asarray(self.payload['center_in_tcp_m'])
        rotation = tcp[:3, :3]@np.asarray(self.payload['rotation_in_tcp'])
        self.data.geom_xpos[self._cube_geom] = center
        self.data.geom_xmat[self._cube_geom] = rotation.ravel()

    def _cad_uncached(self, *, constraints=False):
        report, gradients, rates = super()._cad_uncached(constraints=constraints)
        if not hasattr(self, 'payload'):
            return report, gradients, rates
        minimum = float('inf')
        failures = []
        for link in self._payload_links:
            for geom in self._geoms(link):
                distance = float(self._mujoco.mj_geomDistance(
                    self.model, self.data, self._cube_geom, geom, .020, np.zeros(6)))
                if not math.isfinite(distance):
                    raise ValueError('持物碰撞距离无效')
                if distance < minimum:
                    minimum, pair = distance, ['held_5cm_cube', link]
                if distance <= .002:
                    failures.append(dict(links=['held_5cm_cube', link], distance_m=distance))
        if minimum < report['minimum_distance_m']:
            report['minimum_distance_m'] = minimum
            report['minimum_pair'] = pair if minimum < .020 else None
        report['passed'] = report['passed'] and not failures
        report['failures'] = (report['failures']+failures)[:8]
        report['payload'] = dict(nominal_rigid_attachment=True,
            physical_grasp_verified=False, minimum_distance_m=minimum,
            failures=failures[:8], gripping_hand_contact_excluded=True)
        return report, gradients, rates


def plan_sort_path(model, positions, command_positions, target, *, budget_s=18.):
    """Search the eight controlled joints; check every joint chord at <= .02 rad."""
    if model.waist_held or model.joint_names != LEFT_JOINTS+['torso_Joint']:
        raise ValueError('抓后转腰分拣需要 coordinated 八自由度控制')
    planner = GraspStagePlanner(model, budget_s=budget_s, seed_count=13)
    overall_deadline = time.monotonic()+budget_s
    planner.deadline = overall_deadline
    planner.fixed = model._resolve(positions)
    planner.cache, planner.checks, planner.minimum = {}, 0, float('inf')
    planner.minimum_report, planner.last_failure = None, None
    current = np.asarray([positions[name] for name in model.joint_names], dtype=float)
    command = np.asarray([command_positions[name] for name in model.joint_names], dtype=float)
    goal_position = _vector(target['tcp_position_agv_m'], 3, '放置 TCP 目标')
    goal_rotation = np.asarray(target['tcp_rotation'], dtype=float)
    if goal_rotation.shape != (3, 3):
        raise ValueError('放置 TCP 姿态无效')
    # A PD writer setpoint is not a measured robot pose. Preserve that writer
    # reference for bumpless command integration, but plan the held object's
    # height, orientation and transfer from actual measured feedback.
    start_tcp = planner._pose_only(current)
    offset = _vector(model.payload['center_in_tcp_m'], 3, '持物偏移')
    local_rotation = np.asarray(model.payload['rotation_in_tcp'])
    start_cube_rotation = start_tcp[:3, :3]@local_rotation
    start_cube_center = start_tcp[:3, 3]+start_tcp[:3, :3]@offset
    start_cube_bottom = float(start_cube_center[2]-
        (CUBE_SIDE_M/2)*np.sum(np.abs(start_cube_rotation[2, :])))

    def corridor_valid(q):
        if not planner._valid(q):
            return False
        pose = planner._pose_only(q)
        center = pose[:3, 3]+pose[:3, :3]@offset
        rotation = pose[:3, :3]@local_rotation
        bottom = center[2]-(CUBE_SIDE_M/2)*np.sum(np.abs(rotation[2, :]))
        orientation_error = np.linalg.norm(_rotation_error(goal_rotation, pose[:3, :3]))
        if bottom < start_cube_bottom-.003 or orientation_error > math.radians(5.):
            planner.last_failure = dict(kind='held_cube_height_or_tcp_orientation_corridor',
                cube_bottom_m=float(bottom), minimum_cube_bottom_m=start_cube_bottom-.003,
                tcp_orientation_error_rad=float(orientation_error))
            return False
        return True

    def corridor_edge(a, b):
        count = max(1, int(np.ceil(np.max(np.abs(b-a))/PATH_JOINT_STEP_RAD)))
        return all(corridor_valid(a+(b-a)*i/count) for i in range(count+1))

    # Reissuing the same held setpoint has zero command velocity. The original
    # joint proposer still validates every measured-to-command CAD sample,
    # including the held waist joint and all command limits. Do not impose a
    # geometric TCP height corridor on the PD controller's biased setpoint FK.
    writer_seam = model.propose_joint_step(positions, command, .05, command_positions)
    if writer_seam['blocked']:
        return dict(status='blocked', reason='measured_to_writer_seam',
                    blocker=writer_seam['report'], cad_queries=planner.checks)
    from .conveyor_ompl import connect
    failure = None
    planner.deadline = min(overall_deadline, time.monotonic()+min(8., budget_s/2))
    try:
        # First attempt a Cartesian continuation from measured lift feedback.
        # Every chord is then checked again against the held-height
        # and 5-degree orientation envelope.
        if np.linalg.norm(_rotation_error(goal_rotation, start_tcp[:3, :3])) <= .04:
            cartesian = planner._cartesian(current, start_tcp[:3, 3],
                                         goal_position, goal_rotation)
            if cartesian is not None and all(corridor_edge(a, b)
                                             for a, b in zip(cartesian, cartesian[1:])):
                final = planner._pose_only(cartesian[-1])
                if (np.linalg.norm(final[:3, 3]-goal_position) <= .003
                        and np.linalg.norm(_rotation_error(goal_rotation, final[:3, :3])) <= .04):
                    return dict(status='planned', joint_names=list(model.joint_names),
                                joint_path=[row.tolist() for row in cartesian],
                                planner='checked_cartesian_continuation',
                                cad_queries=planner.checks,
                                minimum_distance_m=planner.minimum,
                                nominal_held_cube_checked=True, full_joint_edges_checked=True,
                                geometry_start_source='measured_feedback',
                                writer_seam=writer_seam['report'],
                                held_cube_minimum_bottom_m=start_cube_bottom-.003,
                                maximum_tcp_rotation_deviation_rad=math.radians(5.),
                                physical_grasp_verified=False)
    except SearchBudgetExceeded:
        failure = dict(kind='cartesian_search_budget')
    planner.deadline = overall_deadline
    # Keep the grasped TCP orientation fixed. The waist may turn through the
    # planned joint path; no object's nominal offset is reset mid-trajectory.
    waist_index = model.joint_names.index('torso_Joint')
    waist_seeds = [current[waist_index], 0., -.35, .35, -.7, .7, -1., 1.]
    for waist in waist_seeds:
        if time.monotonic() >= planner.deadline:
            break
        seed = current.copy()
        seed[waist_index] = np.clip(waist, model.lower[waist_index]+1e-5,
                                   model.upper[waist_index]-1e-5)
        try:
            goal = planner._ik(seed, goal_position, goal_rotation, iterations=90)
            if goal is None or not corridor_valid(goal):
                failure = planner.last_failure or dict(kind='ik_unresolved')
                continue
            if corridor_edge(current, goal):
                path, method = [current, goal], 'checked_joint_interpolation'
            else:
                remaining = planner.deadline-time.monotonic()
                if remaining <= .1:
                    break
                connected = connect(current, goal, model.lower, model.upper, corridor_valid,
                                    timeout_s=min(4., remaining), max_joint_step=PATH_JOINT_STEP_RAD)
                if connected['status'] != 'exact':
                    failure = dict(kind='connector', detail=connected)
                    continue
                path = [np.asarray(row, dtype=float) for row in connected['path']]
                method = connected['planner']
            # Connector validity is checked again, including the held cube,
            # after its returned waypoints are decoded.
            if not all(corridor_edge(a, b) for a, b in zip(path, path[1:])):
                failure = planner.last_failure
                continue
            final = planner._pose_only(path[-1])
            if (np.linalg.norm(final[:3, 3]-goal_position) > .003
                    or np.linalg.norm(_rotation_error(goal_rotation, final[:3, :3])) > .04):
                failure = dict(kind='tcp_target_residual')
                continue
            return dict(status='planned', joint_names=list(model.joint_names),
                        joint_path=[np.asarray(row).tolist() for row in path],
                        planner=method, cad_queries=planner.checks,
                        minimum_distance_m=planner.minimum,
                        nominal_held_cube_checked=True, full_joint_edges_checked=True,
                        geometry_start_source='measured_feedback',
                        writer_seam=writer_seam['report'],
                        held_cube_minimum_bottom_m=start_cube_bottom-.003,
                        maximum_tcp_rotation_deviation_rad=math.radians(5.),
                        physical_grasp_verified=False)
        except SearchBudgetExceeded:
            break
    return dict(status='blocked', reason='no_checked_eight_dof_path',
                blocker=failure or planner.last_failure,
                cad_queries=planner.checks,
                minimum_distance_m=planner.minimum)


def _check_arrival(model, positions, target, *, position_tolerance_m=.005,
                   rotation_tolerance_rad=.08):
    observed = model.observe(positions)
    position_error = float(np.linalg.norm(observed['position_m']-
                                          np.asarray(target['tcp_position_agv_m'])))
    rotation_error = float(np.linalg.norm(_rotation_error(
        np.asarray(target['tcp_rotation']), observed['rotation'])))
    return position_error <= position_tolerance_m and rotation_error <= rotation_tolerance_rad, dict(
        measured_tcp_agv_m=observed['position_m'].tolist(),
        position_error_m=position_error, rotation_error_rad=rotation_error)


def _cartesian_path_targets(model, measured_positions, joint_path, final_target):
    """Follow nominal path FK with measured TCP feedback, not raw joint equality."""
    rows = [np.asarray(row, dtype=float) for row in joint_path]
    targets = []
    # Densify connector paths too: their checked joint chords may curve in
    # Cartesian space, so a sparse endpoint-only line is not the planned path.
    for start, end in zip(rows, rows[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(end-start))/PATH_JOINT_STEP_RAD)))
        for index in range(1, count+1):
            q = start+(end-start)*index/count
            nominal = {**measured_positions, **dict(zip(model.joint_names, map(float, q)))}
            pose = model.observe(nominal)
            targets.append(dict(tcp_position_agv_m=np.asarray(pose['position_m']).tolist(),
                                tcp_rotation=final_target['tcp_rotation']))
    # Finish at the exact release target even if the IK endpoint has a small
    # accepted residual. This does not replace final measured arrival checks.
    targets.append(final_target)
    return targets


class CartesianTransportFollower:
    """Time-retimed checked polyline, with continuous measured-pose progress.

    Dense collision samples are not stopping points. One bounded reference
    travels along them; the existing measured Cartesian controller tracks it.
    """
    def __init__(self, start_position, path_targets, *, speed_scale=TRANSPORT_SPEED_SCALE):
        if type(speed_scale) not in (int, float) or not math.isfinite(speed_scale) or speed_scale <= 0:
            raise ValueError('Invalid sorting transport speed scale')
        points = [_vector(start_position, 3, '搬运起点')]
        for target in path_targets:
            point = _vector(target['tcp_position_agv_m'], 3, '搬运路径点')
            if np.linalg.norm(point-points[-1]) > 1e-9:
                points.append(point)
        self.points = np.asarray(points)
        self.lengths = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.distances = np.r_[0., np.cumsum(self.lengths)]
        self.total_m = float(self.distances[-1])
        self.speed_m_s = TRANSPORT_REFERENCE_BASE_SPEED_M_S*speed_scale
        self.reference_m = self.measured_m = 0.
        self.lookahead_m = TRANSPORT_REFERENCE_LOOKAHEAD_M

    def _sample(self, distance):
        if len(self.points) == 1:
            return self.points[0].copy()
        index = min(int(np.searchsorted(self.distances, distance, side='right')-1),
                    len(self.lengths)-1)
        fraction = np.clip((distance-self.distances[index])/self.lengths[index], 0., 1.)
        return self.points[index]+fraction*(self.points[index+1]-self.points[index])

    def step(self, measured_position, dt):
        measured = _vector(measured_position, 3, '实测搬运末端')
        if type(dt) not in (int, float) or not math.isfinite(dt) or not 0 < dt <= .2:
            raise ValueError('Invalid sorting transport period')
        # Project only onto the already traversed reference, preserving detours
        # even where a later section happens to pass near the current hand.
        closest = None
        for index, length in enumerate(self.lengths):
            lo = max(self.measured_m, float(self.distances[index]))
            hi = min(self.reference_m, float(self.distances[index+1]))
            if hi < lo:
                continue
            direction = (self.points[index+1]-self.points[index])/length
            distance = float(np.clip(self.distances[index]+
                (measured-self.points[index])@direction, lo, hi))
            error = float(np.linalg.norm(measured-self._sample(distance)))
            if closest is None or error < closest[0]:
                closest = (error, distance)
        if closest is not None:
            self.measured_m = max(self.measured_m, closest[1])
        before = self._sample(self.reference_m)
        self.reference_m = min(self.total_m, self.reference_m+self.speed_m_s*dt,
                               self.measured_m+self.lookahead_m)
        position = self._sample(self.reference_m)
        finished = self.reference_m >= self.total_m-1e-9
        velocity = np.zeros(3) if finished else (position-before)/dt
        return dict(position_m=position, velocity_m_s=velocity, finished=finished,
                    reference_progress_m=self.reference_m, measured_progress_m=self.measured_m,
                    path_length_m=self.total_m)


def _stationary_joint_feedback(live, names, *, max_speed_rad_s=STATIONARY_JOINT_SPEED_RAD_S):
    velocities = live.get('velocities')
    return (isinstance(velocities, dict)
            and all(type(velocities.get(name)) in (int, float)
                    and math.isfinite(velocities[name])
                    and abs(velocities[name]) <= max_speed_rad_s for name in names))


def _release_velocity_feedback(live, names):
    velocities = live.get('velocities')
    values = {name: velocities.get(name) if isinstance(velocities, dict) else None for name in names}
    measured = {name: value if type(value) in (int, float) and math.isfinite(value) else None
                for name, value in values.items()}
    return dict(joint_velocities_rad_s=measured, speed_limit_rad_s=STATIONARY_JOINT_SPEED_RAD_S,
                joints_without_velocity=[name for name, value in measured.items() if value is None],
                joints_above_speed_limit={name: value for name, value in measured.items()
                                          if value is not None and abs(value) > STATIONARY_JOINT_SPEED_RAD_S})


def check_release_footprint(layout, color, measured_tcp, payload, *, margin_m=.001):
    """Project all nominal cube corners using the final measured TCP pose."""
    zone = next(row for row in layout['zones'] if row['id'] == color)
    center, rotation = cube_pose(measured_tcp, payload)
    zone_center = _vector(zone['center_world_m'], 3, '放置区中心')
    axes = np.asarray([layout['belt_outward_world'], layout['belt_motion_world']])
    half = np.asarray(zone['size_m'], dtype=float)/2
    margins = []
    for bits in np.ndindex(2, 2, 2):
        corner = center+rotation@((np.asarray(bits)*2.-1.)*(CUBE_SIDE_M/2))
        margins.extend((half-np.abs(axes@(corner-zone_center))).tolist())
    minimum = float(min(margins))
    passed = bool(math.isfinite(minimum) and minimum >= margin_m)
    return passed, dict(whole_cube_projection_inside_zone=passed,
        minimum_footprint_margin_m=minimum, required_margin_m=margin_m,
        measured_nominal_cube_center_agv_m=center.tolist(),
        transform_source='final_measured_tcp_and_frozen_nominal_payload',
        physical_grasp_verified=False, object_landed_verified=False)


def execute_sort_after_lift(*, root, prepared, config, color, close_tcp_pose,
                            close_cube_center_agv_m, board, state_reader, record,
                            frozen, first_live, hand, last_command, event,
                            progress=None, right_roll_window=None):
    """Move the nominal held cube, verify arrival, then queue one RELEASE.

    Caller completed the original grasp and lift stream. This function starts
    a fresh, single-use writer only after a fully checked path exists.
    """
    from .conveyor_stream_client import ContinuousArmSession
    from .conveyor_dynamic_model import STREAM_JOINTS
    from .conveyor_real_hand import RealHandStream
    from run_conveyor_dynamic_grasp import check_live, check_live_with_right_recheck

    if not isinstance(hand, RealHandStream):
        raise ValueError('抓后分拣必须沿用本次真实手会话')
    layout = validate_hardware_sorting_layout(root, prepared)
    belt = next(row for row in layout['registered_boxes'] if row['name'] == 'work_table')
    payload = capture_object_in_tcp(close_tcp_pose, close_cube_center_agv_m,
                                    belt['quaternion_xyzw'])
    event('sorting_right_roll_held_reference_ignored',
          joint='right_shoulder_roll_joint', scope='sorting_and_return',
          measured_joint_limits_and_other_live_checks_retained=True)
    if hand.read_latest().get('ready') is not True:
        raise RuntimeError('分拣前手部反馈或时钟同步不新鲜')
    live = state_reader.read('sorting_preflight', motion_active=True)
    if live.get('board_clock_id') != first_live.get('board_clock_id'):
        raise RuntimeError('分拣前机器人启动会话改变')
    positions = check_live(live, record, frozen, control_mode='coordinated',
                           ignore_sorting_right_roll_held=True)
    if (live.get('stream') or {}).get('active') is True:
        raise RuntimeError('抓取连续控制未正常结束，拒绝接管分拣')
    # A finished writer may still have a short measured settling tail. Freeze
    # the nominal carried pose only after fresh low-speed feedback; never use
    # command FK as a substitute for the final physical lift pose.
    settle_deadline = time.monotonic()+3.
    settled_since = None
    if progress is not None:
        progress('sorting_planning', '等待抬升后的实测姿态停稳，再规划分拣', zone_id=color)
    while time.monotonic() < settle_deadline:
        tick = time.monotonic()
        if _stationary_joint_feedback(live, LEFT_JOINTS+['torso_Joint']):
            settled_since = tick if settled_since is None else settled_since
            if tick-settled_since >= .25:
                break
        else:
            settled_since = None
        time.sleep(.05)
        live = state_reader.read('sorting_lift_settle', motion_active=True)
        if live.get('board_clock_id') != first_live.get('board_clock_id'):
            raise RuntimeError('分拣停稳等待时机器人启动会话改变')
        positions = check_live(live, record, frozen, control_mode='coordinated',
                               ignore_sorting_right_roll_held=True)
        if (live.get('stream') or {}).get('active') is True:
            raise RuntimeError('分拣停稳等待时出现另一活动控制流')
        if hand.read_latest().get('ready') is not True:
            raise RuntimeError('分拣停稳等待时手部反馈不新鲜')
    else:
        result = dict(status='blocked_holding', zone_id=color,
            reason='抬升后 3 秒内未连续 0.25 秒达到实测低速停稳条件',
            release_command_sent=False, physical_grasp_verified=False,
            object_landed_verified=False)
        event('sorting_blocked_holding', **result)
        if progress is not None:
            progress('sorting_blocked_holding', result['reason']+'；保持闭手', sorting=result)
        return result
    model = SortingPayloadModel(root, prepared, config, payload)
    session = None
    try:
        model.set_hand_closure(1.)
        try:
            target = release_target(layout, color, model.observe(positions), payload)
        except ValueError as exc:
            result = dict(status='blocked_holding', zone_id=color,
                reason=str(exc), release_command_sent=False,
                physical_grasp_verified=False, object_landed_verified=False)
            event('sorting_blocked_holding', **result)
            return result
        if progress is not None:
            progress('sorting_planning', '抬升已完成，正在规划到对应颜色区域的搬运路径',
                     zone_id=color)
        try:
            planned = plan_sort_path(model, positions, last_command, target)
        except (SearchBudgetExceeded, ValueError) as exc:
            planned = dict(status='blocked', reason='path_search_or_model_rejected',
                           blocker=dict(error_type=type(exc).__name__, message=str(exc)))
        if planned['status'] != 'planned':
            result = dict(status='blocked_holding', zone_id=color,
                reason='抓后放置全路径未通过：'+str(planned['reason']),
                blocker=planned.get('blocker'), release_command_sent=False,
                physical_grasp_verified=False, object_landed_verified=False)
            event('sorting_blocked_holding', **result)
            if progress is not None:
                progress('sorting_blocked_holding', '抬升已完成，放置路径不可行；机械臂保持当前位置且手未张开',
                         sorting=result)
            return result
        event('sorting_path_planned', zone_id=color, target=target,
              cad_queries=planned['cad_queries'],
              minimum_distance_m=planned['minimum_distance_m'],
              nominal_held_cube_checked=True, physical_grasp_verified=False)
        # A second scene validation guards against registration changing while
        # the expensive path search was running.
        if validate_hardware_sorting_layout(root, prepared) != layout:
            raise RuntimeError('放置布局登记在规划期间改变')
        live = state_reader.read('sorting_start', motion_active=True)
        if live.get('board_clock_id') != first_live.get('board_clock_id'):
            raise RuntimeError('分拣起步时机器人启动会话改变')
        positions = check_live(live, record, frozen, control_mode='coordinated',
                               ignore_sorting_right_roll_held=True)
        if hand.read_latest().get('ready') is not True:
            raise RuntimeError('分拣起步时手部反馈不新鲜')
        path_targets = _cartesian_path_targets(model, positions, planned['joint_path'], target)
        follower = CartesianTransportFollower(model.observe(positions)['position_m'], path_targets)
        session = ContinuousArmSession(board, speed_profile=model.speed_profile,
                                       max_duration_s=TRANSPORT_STREAM_DURATION_S)
        start = session.start()
        # Start response reports the actual latest-setpoint origin. Do not
        # silently jump from grasp's final command to another writer state.
        if max(abs(start[name]-last_command[name]) for name in STREAM_JOINTS) > .003:
            raise RuntimeError('分拣写入器起点偏离抓取结束指令超过 0.003 rad')
        session.update(start)
        if progress is not None:
            progress('sorting_transport', '正在搬运到对应颜色区域上方', zone_id=color)
        transport_started = time.monotonic()
        deadline = transport_started+TRANSPORT_TIMEOUT_S
        event('sorting_transport_started', zone_id=color,
              speed_scale=TRANSPORT_SPEED_SCALE, reference_speed_m_s=follower.speed_m_s,
              baseline_speed_source='20261116_transport_net_progress_approximately_2mm_per_s',
              path_length_m=follower.total_m, timeout_s=TRANSPORT_TIMEOUT_S,
              stream_max_duration_s=TRANSPORT_STREAM_DURATION_S,
              speed_profile=model.speed_profile)
        settled_since = None
        last_tick = time.monotonic()
        last_log = -math.inf
        detail = {}
        while time.monotonic() < deadline:
            tick = time.monotonic()
            live = state_reader.read('sorting_transport', motion_active=True)
            if live.get('board_clock_id') != first_live.get('board_clock_id'):
                raise RuntimeError('分拣途中机器人启动会话改变')
            live, positions, recheck = check_live_with_right_recheck(live, state_reader,
                'sorting_transport', record, frozen, session_id=session.session_id,
                control_mode='coordinated', right_roll_window=right_roll_window,
                ignore_sorting_right_roll_held=True)
            if recheck is not None:
                event('sorting_held_right_joint_transient_recovered', **recheck)
            session.sync_writer_snapshot(live.get('stream') or {})
            if hand.read_latest().get('ready') is not True:
                raise RuntimeError('分拣途中手部反馈不新鲜')
            if validate_hardware_sorting_layout(root, prepared) != layout:
                raise RuntimeError('分拣途中放置布局登记改变')
            dt = max(.01, min(.2, tick-last_tick))
            arrived, detail = _check_arrival(model, positions, target)
            reference = follower.step(detail['measured_tcp_agv_m'], dt)
            at_end = reference['finished'] and arrived
            stationary = _stationary_joint_feedback(live, model.joint_names)
            if tick-last_log >= 1.:
                telemetry = dict(zone_id=color, elapsed_s=tick-transport_started,
                    timeout_s=TRANSPORT_TIMEOUT_S, reference_speed_m_s=follower.speed_m_s,
                    reference_progress_m=reference['reference_progress_m'],
                    measured_progress_m=reference['measured_progress_m'],
                    path_length_m=reference['path_length_m'],
                    reference_finished=reference['finished'], stationary=stationary, **detail)
                event('sorting_transport_progress', **telemetry)
                if progress is not None:
                    progress('sorting_transport',
                        f'正在搬运：距释放点 {detail["position_error_m"]*100:.1f} cm，'
                        f'已用 {tick-transport_started:.1f} / {TRANSPORT_TIMEOUT_S:g} 秒',
                        **telemetry)
                last_log = tick
            if at_end and stationary:
                settled_since = tick if settled_since is None else settled_since
                if tick-settled_since >= .25:
                    break
            else:
                settled_since = None
            if at_end:
                # Refresh the existing hold while measured velocity settles;
                # the packet watchdog remains independent of transport time.
                session.update(session.positions)
            else:
                proposal = model.propose(positions, reference['position_m'],
                    target['tcp_rotation'], reference['velocity_m_s'], dt, session.positions,
                    captured=True)
                if proposal['blocked']:
                    raise RuntimeError('持物放置笛卡尔反馈/实时碰撞复核失败：'+str(proposal['report']))
                session.update(proposal['positions'])
            last_tick = tick
            time.sleep(max(0., .05-(time.monotonic()-tick)))
        else:
            event('sorting_transport_timeout', elapsed_s=time.monotonic()-transport_started,
                  timeout_s=TRANSPORT_TIMEOUT_S, reference_progress_m=follower.reference_m,
                  path_length_m=follower.total_m, **detail)
            raise RuntimeError(f'抓后放置未在 {TRANSPORT_TIMEOUT_S:g} 秒内达到并稳定在释放姿态'
                f'（距目标 {detail.get("position_error_m", math.nan)*100:.1f} cm）')
        session.finish()
        finish_deadline = time.monotonic()+session.finish_timeout_s
        finished_state = None
        previous_receipt = live.get('feedback_received_monotonic_s')
        recheck_started = False
        stationary_since = None
        release_feedback = {}
        while time.monotonic() < finish_deadline:
            final_live = state_reader.read('sorting_finish', motion_active=True)
            if final_live.get('board_clock_id') != first_live.get('board_clock_id'):
                raise RuntimeError('放置结束时机器人启动会话改变')
            final_live, final_positions, recheck = check_live_with_right_recheck(
                final_live, state_reader, 'sorting_finish', record, frozen,
                session_id=session.session_id, control_mode='coordinated',
                right_roll_window=right_roll_window,
                ignore_sorting_right_roll_held=True)
            if recheck is not None:
                event('sorting_held_right_joint_transient_recovered', **recheck)
            state = final_live.get('stream') or {}
            same_finished_stream = (state.get('session_id') == session.session_id
                                    and state.get('finished') is True and state.get('active') is False)
            if finished_state is None:
                if not same_finished_stream:
                    time.sleep(.05)
                    continue
                if session.confirm_finished(state) is not True:
                    raise RuntimeError('放置连续控制器未确认正常完成')
                finished_state = state
                finish_deadline = time.monotonic()+RELEASE_SETTLE_TIMEOUT_S
            elif (not same_finished_stream or state.get('completed') is not True
                    or state.get('stream_token') != finished_state.get('stream_token')
                    or state.get('positions') != finished_state.get('positions')):
                raise RuntimeError('释放复核期间放置保持状态改变')
            if hand.read_latest().get('ready') is not True:
                raise RuntimeError('释放前手部反馈不新鲜')
            arrived, final_detail = _check_arrival(model, final_positions, target)
            velocity_feedback = _release_velocity_feedback(final_live, model.joint_names)
            stationary = not (velocity_feedback['joints_without_velocity']
                              or velocity_feedback['joints_above_speed_limit'])
            receipt = final_live.get('feedback_received_monotonic_s')
            new_feedback = (type(receipt) in (int, float) and math.isfinite(receipt) and receipt > 0.
                            and (type(previous_receipt) not in (int, float) or receipt > previous_receipt))
            release_feedback = dict(**final_detail, **velocity_feedback, arrived=arrived,
                stationary=stationary, new_feedback=new_feedback,
                feedback_received_monotonic_s=receipt if new_feedback else None)
            if not (arrived and stationary):
                stationary_since = None
            if new_feedback:
                previous_receipt = receipt
                if arrived and stationary:
                    stationary_since = receipt if stationary_since is None else stationary_since
                    settled = not recheck_started or receipt-stationary_since >= RELEASE_SETTLE_DWELL_S-1e-9
                    if settled and time.monotonic() < finish_deadline:
                        if recheck_started:
                            event('sorting_release_settled', zone_id=color,
                                  stable_s=receipt-stationary_since, **release_feedback)
                        break
            if not recheck_started or (new_feedback and not (arrived and stationary)):
                event('sorting_release_settle_wait', zone_id=color,
                      timeout_s=RELEASE_SETTLE_TIMEOUT_S, **release_feedback)
            if not recheck_started and progress is not None:
                progress('sorting_transport', '已结束搬运，正在保持姿态并复核停稳后再张手',
                         zone_id=color, release_feedback=release_feedback)
            recheck_started = True
            time.sleep(.05)
        else:
            if finished_state is None:
                raise RuntimeError('放置连续控制结束回读超时')
            result = dict(status='blocked_holding', zone_id=color,
                reason='到达放置区后未能确认机械臂和腰部停稳',
                reason_code='release_not_settled', release_command_sent=False,
                release_feedback=release_feedback,
                physical_grasp_verified=False, object_landed_verified=False)
            event('sorting_blocked_holding', **result)
            if progress is not None:
                progress('sorting_blocked_holding', result['reason']+'，保持闭手', sorting=result)
            return result
        if validate_hardware_sorting_layout(root, prepared) != layout:
            raise RuntimeError('释放前放置布局登记改变')
        footprint_ok, footprint = check_release_footprint(
            layout, color, model.observe(final_positions), payload)
        if not footprint_ok:
            result = dict(status='blocked_holding', zone_id=color,
                reason='释放前实测 TCP 下方块完整投影未留足 1 mm 区内余量',
                release_command_sent=False, footprint=footprint,
                physical_grasp_verified=False, object_landed_verified=False)
            event('sorting_blocked_holding', **result)
            if progress is not None:
                progress('sorting_blocked_holding', result['reason']+'；保持闭手',
                         sorting=result)
            return result
        # The existing RH56H1 bridge's stop operation sends RELEASE
        # once and ends this hand session; the arm holds its pose.
        release_seq = hand.stop()
        release_deadline = time.monotonic()+2.5
        ack = None
        while time.monotonic() < release_deadline:
            ack = hand.read_latest().get('command_acks', {}).get(release_seq)
            if ack and ack.get('status') == 'controller_ack':
                break
            time.sleep(.02)
        if not ack or ack.get('status') != 'controller_ack':
            raise RuntimeError('手部 RELEASE 未收到控制器确认，物体状态未知')
        from .conveyor_planning_recovery import stream_positions
        result = dict(status='release_command_acknowledged', zone_id=color,
            object_color=color, release_command='RELEASE', release_seq=release_seq,
            release_controller_ack=True, object_landed_verified=False,
            physical_grasp_verified=False, nominal_held_cube_checked=True,
            release_arm_hold=dict(stream_session_id=session.session_id,
                held_joint_positions=stream_positions(state)),
            target=target, arrival=final_detail, footprint=footprint,
            release_feedback=release_feedback,
            path=dict(planner=planned['planner'],
                      cad_queries=planned['cad_queries'],
                      minimum_distance_m=planned['minimum_distance_m']))
        event('sorting_release_acknowledged', **result)
        if progress is not None:
            progress('sorting_release', '已到达放置区并发出张手指令；物体落地尚未验证',
                     sorting=result)
        return result
    except BaseException:
        if session is not None and session.active:
            try:
                session.stop()
            except Exception:
                pass
        raise
    finally:
        model.close()
