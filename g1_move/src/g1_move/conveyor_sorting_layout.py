"""Fixed-station geometry for an optional color-sorting simulation preview.

The two regions are visual targets on the support table. They are not part of
the grasp planner's obstacles or an authorization to execute a place motion.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .conveyor_sim import _quat_rotation, mujoco
from .conveyor_hand_scene import ArticulatedConveyorScene
from .conveyor_contact_scene import ContactConveyorScene
from .conveyor_sequence import ConveyorSequence


ZONE_COLORS = {
    'yellow': '.96 .76 .10 1',
    'green': '.25 .70 .35 1',
}
MARKER_HALF_HEIGHT_M = .0005


def load_sorting_spec(root):
    spec = json.loads((Path(root) / 'config/conveyor_sorting_layout.json').read_text())
    if (set(spec) != {'schema_version', 'frame', 'physical_layout_verified',
                      'zone_side_m', 'belt_edge_gap_m', 'zone_gap_m', 'zone_side',
                      'zone_centers_longitudinal_m', 'release_cube_bottom_clearance_m',
                      'release_height_policy'}
            or spec['schema_version'] != 2
            or spec['frame'] != 'fixed_station_from_belt'
            or spec['physical_layout_verified'] is not False
            or spec['zone_side'] != 'opposite_robot'
            or spec['release_height_policy'] != 'maintain_lift_or_minimum_clearance'
            or not isinstance(spec['zone_centers_longitudinal_m'], dict)
            or set(spec['zone_centers_longitudinal_m']) != set(ZONE_COLORS)):
        raise ValueError('Unsupported sorting layout specification')
    for key in ('zone_side_m', 'belt_edge_gap_m', 'zone_gap_m',
                'release_cube_bottom_clearance_m'):
        value = spec[key]
        if (type(value) not in (float, int) or not math.isfinite(value)
                or value < 0 or (key != 'release_cube_bottom_clearance_m' and value == 0)):
            raise ValueError(f'Invalid {key}')
    centers = spec['zone_centers_longitudinal_m']
    if any(type(value) not in (float, int) or not math.isfinite(value)
           for value in centers.values()):
        raise ValueError('Invalid sorting-zone longitudinal center')
    if not math.isclose(centers['yellow'] - centers['green'],
                        spec['zone_side_m'] + spec['zone_gap_m'], abs_tol=1e-9):
        raise ValueError('Sorting-zone centers do not preserve the configured gap')
    return spec


def sorting_layout(boxes, spec):
    """Resolve belt-relative dimensions into frozen world-frame zone poses."""
    by_name = {box['name']: box for box in boxes}
    if set(by_name) != {'work_table', 'support_table'}:
        raise ValueError('Expected the original belt and support table boxes')
    belt, table = by_name['work_table'], by_name['support_table']
    belt_center = np.asarray(belt['position'], dtype=float)
    table_center = np.asarray(table['position'], dtype=float)
    belt_size = np.asarray(belt['size'], dtype=float)
    table_size = np.asarray(table['size'], dtype=float)
    belt_rotation = _quat_rotation(belt['quaternion_xyzw'])
    table_rotation = _quat_rotation(table['quaternion_xyzw'])
    if (not np.all(np.isfinite([*belt_center, *table_center, *belt_size, *table_size]))
            or np.any(belt_size <= 0) or np.any(table_size <= 0)
            or not np.allclose(belt_rotation[:, 2], [0., 0., 1.], atol=1e-6)
            or not np.allclose(table_rotation[:, 2], [0., 0., 1.], atol=1e-6)):
        raise ValueError('Sorting preview requires finite horizontal belt and table boxes')
    side = float(spec['zone_side_m'])
    belt_gap = float(spec['belt_edge_gap_m'])
    between = float(spec['zone_gap_m'])
    release_clearance = float(spec['release_cube_bottom_clearance_m'])
    outward = belt_rotation[:, 0]  # From robot-side belt edge to opposite side.
    along = -belt_rotation[:, 1]  # Existing positive robot-left -> robot-right motion.
    lateral = belt_size[0]/2 + belt_gap + side/2
    table_top = float(table_center[2] + table_size[2]/2)
    zones = []
    for color in ('yellow', 'green'):
        longitudinal = float(spec['zone_centers_longitudinal_m'][color])
        if abs(longitudinal) + side/2 > belt_size[1]/2 + 1e-8:
            raise ValueError(f'{color} sorting zone exceeds the belt length')
        center = belt_center + outward*lateral + along*longitudinal
        center[2] = table_top
        for dx in (-side/2, side/2):
            for dy in (-side/2, side/2):
                corner = center + outward*dx + along*dy
                local = table_rotation.T @ (corner-table_center)
                if np.any(np.abs(local[:2]) > table_size[:2]/2 + 1e-8):
                    raise ValueError(f'{color} sorting zone exceeds the support table')
        zones.append(dict(id=color, object_color=color, frame='fixed_world_at_reset',
                          center_world_m=center.tolist(), size_m=[side, side],
                          surface_height_world_m=table_top,
                          nominal_5cm_cube_center_world_m=(center + np.array([0., 0., .025])).tolist(),
                          release_cube_bottom_world_m=table_top + release_clearance,
                          nominal_5cm_cube_release_center_world_m=(
                              center + np.array([0., 0., release_clearance + .025])).tolist(),
                          lateral_from_belt_center_m=lateral,
                          longitudinal_from_belt_center_m=float(longitudinal),
                          quaternion_xyzw=list(belt['quaternion_xyzw'])))
    return dict(frame='fixed_world_at_reset', physical_layout_verified=False,
                conveyor_direction='robot_left_to_robot_right',
                belt_dimensions_m=belt_size.tolist(),
                belt_center_world_m=belt_center.tolist(),
                belt_outward_world=outward.tolist(), belt_motion_world=along.tolist(),
                belt_edge_gap_m=belt_gap, between_zone_gap_m=between,
                release_cube_bottom_clearance_m=release_clearance,
                release_height_policy=spec['release_height_policy'],
                release_height_is_simulation_assumption=True,
                table_surface_height_world_m=table_top,
                zones=zones, simulation_only=True)


def direct_tcp_reach_screen(model, qpos, zones, samples=181):
    """Length-bound diagnostic for the minimum elevated release reference.

    This deliberately ignores the held cube's TCP offset, collision and motion
    limits. A negative result rules out direct control-point-at-center
    placement, not all possible object placements.
    """
    shoulder_joint = model.joint('left_shoulder_pitch_joint').id
    shoulder_body = int(model.jnt_bodyid[shoulder_joint])
    cursor = model.body('left_grasp_tcp').id
    chain_bound = 0.
    while cursor != shoulder_body:
        if cursor == 0:
            raise ValueError('Left TCP is not below the left shoulder in the model')
        chain_bound += float(np.linalg.norm(model.body_pos[cursor]))
        cursor = int(model.body_parentid[cursor])
    control_site_bound = chain_bound + float(np.linalg.norm(model.site('conveyor_tcp').pos))
    waist_joint = model.joint('torso_Joint').id
    waist_address = int(model.jnt_qposadr[waist_joint])
    lo, hi = model.jnt_range[waist_joint]
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    shoulders = []
    waist_anchor = None
    for angle in np.linspace(lo, hi, samples):
        data.qpos[waist_address] = angle
        mujoco.mj_forward(model, data)
        shoulders.append(data.xanchor[shoulder_joint].copy())
        if waist_anchor is None:
            waist_anchor = data.xanchor[waist_joint].copy()
    shoulders = np.asarray(shoulders)
    # Every unsampled shoulder pose is within this distance of a sampled one.
    # Subtract it before certifying that a target exceeds the chain bound.
    shoulder_radius = float(np.linalg.norm((shoulders[0]-waist_anchor)[:2]))
    sampling_error = shoulder_radius*float(hi-lo)/(2*(samples-1))
    results = []
    for zone in zones:
        center = np.asarray(zone['nominal_5cm_cube_release_center_world_m'])
        distances = np.linalg.norm(shoulders-center, axis=1)
        lower_distance = float(distances.min()-sampling_error)
        results.append(dict(zone_id=zone['id'],
                            target='minimum_nominal_5cm_release_cube_center',
                            minimum_shoulder_to_release_cube_center_m=float(distances.min()),
                            continuous_minimum_distance_lower_bound_m=lower_distance,
                            direct_tcp_body_at_cube_center_ruled_out_by_length_bound=bool(
                                lower_distance > chain_bound),
                            direct_control_site_at_cube_center_ruled_out_by_length_bound=bool(
                                lower_distance > control_site_bound)))
    return dict(method='shoulder-to-TCP segment-length bound and waist-angle sampling with arc error bound',
                tcp_chain_length_upper_bound_m=chain_bound,
                control_site_length_upper_bound_m=control_site_bound,
                waist_range_rad=[float(lo), float(hi)], waist_samples=samples,
                waist_sampling_error_bound_m=sampling_error,
                object_tcp_offset_not_modeled=True, collision_not_checked=True,
                placement_feasibility_not_proven=True, zones=results)


class _SortingMarkerScene:
    """Add the same non-contact tabletop markers to either hand model."""
    def __init__(self, root):
        super().__init__(root)
        for color in ZONE_COLORS:
            geom = self.model.geom('sorting_' + color + '_zone')
            self.model.geom_sameframe[geom.id] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE

    def _scene_xml(self, source):
        xml = ET.fromstring(super()._scene_xml(source))
        world = xml.find('worldbody')
        for color, rgba in ZONE_COLORS.items():
            ET.SubElement(world, 'geom', name='sorting_' + color + '_zone',
                          type='box', pos='2 0 0', size='.04 .04 .0005',
                          rgba=rgba, group='2', contype='0', conaffinity='0')
        return ET.tostring(xml, encoding='unicode')

    def sync_sorting_markers(self, layout):
        """Position both patches after the station layout is resolved at reset."""
        for zone in layout['zones']:
            geom = self.model.geom('sorting_' + zone['id'] + '_zone')
            center = zone['center_world_m']
            geom.pos[:] = [center[0], center[1], center[2] + MARKER_HALF_HEIGHT_M]
            x, y, z, w = zone['quaternion_xyzw']
            geom.quat[:] = [w, x, y, z]
            geom.size[:] = [zone['size_m'][0]/2, zone['size_m'][1]/2,
                            MARKER_HALF_HEIGHT_M]


class SortingPreviewScene(_SortingMarkerScene, ArticulatedConveyorScene):
    """Layout preview using the original articulated visual hand."""


class SortingContactScene(_SortingMarkerScene, ContactConveyorScene):
    """Sorting markers with the six-drive contact hand used for action simulation."""


class SortingLayoutPreview:
    """Separate preview, so the published grasp simulation is unchanged."""
    def __init__(self, root, config=None):
        self.root = Path(root).resolve()
        self.spec = load_sorting_spec(self.root)
        self.sequence = ConveyorSequence(self.root, config, scene_factory=SortingPreviewScene)
        self.core = self.sequence.core
        self.layout = None
        self.reachability_screen = None
        self._sync_layout()

    def _sync_layout(self):
        self.layout = sorting_layout(self.core.boxes, self.spec)
        self.core.scene.sync_sorting_markers(self.layout)
        self.core._forward()
        self.core._sync_visuals()
        self.reachability_screen = direct_tcp_reach_screen(
            self.core.model, self.core.data.qpos, self.layout['zones'])

    def reset(self, config=None):
        self.sequence.reset(config)
        self._sync_layout()
        return self.snapshot()

    def snapshot(self):
        return dict(layout=self.layout, reachability_screen=self.reachability_screen,
                    grasp_simulation=self.sequence.snapshot(),
                    placement_motion_enabled=False, hardware_enabled=False)

    def render(self, camera=None):
        return self.core.scene.render(camera)

    def close(self):
        self.sequence.close()

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()
