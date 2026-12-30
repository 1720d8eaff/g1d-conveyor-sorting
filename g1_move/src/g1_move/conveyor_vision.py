"""Robot-mounted RGB-D perception for the conveyor simulation.

The detector consumes only rendered RGB/depth and calibrated camera transforms.
It has no input for the simulator's cube pose, conveyor speed, spawn time, or
direction.  This is deliberately a synthetic yellow/green, 50 mm cube detector, not a
claim of general object recognition or a calibrated physical G1-D camera.
"""
from __future__ import annotations

from collections import deque
import copy
import io
import math
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from .control_model import mujoco
from .conveyor_depth_sensor import DepthSensorModel
from .conveyor_observation_cloud import build_observation_cloud
from .conveyor_protection import CAMERA_MAX_AGE_S, OCCLUSION_MAX_HORIZON_S


CAMERA_NAME = 'conveyor_robot_camera'
CAMERA_PITCH_DEG = 40.
CAMERA_FOVY_DEG = 58.


def add_robot_camera(xml_root):
    """Install a fixed camera on the actual head frame before MJCF compilation.

    The URDF head frame is close to the torso origin; its visible head is about
    0.45 m above that frame.  This synthetic mount sits in front of that head.
    MuJoCo cameras look along local -Z, with local +Y pointing up.
    """
    if xml_root.find(f'.//camera[@name="{CAMERA_NAME}"]') is not None:
        return
    head = xml_root.find('.//body[@name="head_link"]')
    if head is None:
        raise ValueError('Robot camera requires the head_link body')
    pitch = math.radians(CAMERA_PITCH_DEG)
    rotation = np.column_stack(([0., -1., 0.],
                               [math.sin(pitch), 0., math.cos(pitch)],
                               [-math.cos(pitch), 0., math.sin(pitch)]))
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    ET.SubElement(head, 'camera', name=CAMERA_NAME, mode='fixed',
                  pos='.10 0 .49', quat=' '.join(map(str, quat)),
                  fovy=str(CAMERA_FOVY_DEG))


def largest_component(mask):
    """Return pixel indices of the largest 8-connected foreground component."""
    mask = np.asarray(mask, dtype=bool)
    visited = np.zeros(mask.shape, dtype=bool)
    best = []
    height, width = mask.shape
    for row, col in zip(*np.nonzero(mask)):
        if visited[row, col]:
            continue
        queue = [(int(row), int(col))]
        visited[row, col] = True
        component = []
        while queue:
            y, x = queue.pop()
            component.append((y, x))
            for yy in range(max(0, y-1), min(height, y+2)):
                for xx in range(max(0, x-1), min(width, x+2)):
                    if mask[yy, xx] and not visited[yy, xx]:
                        visited[yy, xx] = True
                        queue.append((yy, xx))
        if len(component) > len(best):
            best = component
    return np.asarray(best, dtype=int).reshape(-1, 2)


def fit_current_edge_pose(top, visual_prior, observed_edges, *, cube_side_m=.05):
    """Measure square yaw and center from two independently supported edges.

    The old visual pose only associates physical edge identities. Each edge
    must first pass its own line fit, including agreement with the other edge;
    a forced orthogonal joint fit cannot hide a poorly observed short edge.
    """
    top = np.asarray(top, dtype=float)
    prior = np.asarray(visual_prior['position_m'], dtype=float)
    prior_yaw = float(visual_prior['shape_yaw_rad'])
    old_rotation = np.array([[math.cos(prior_yaw), -math.sin(prior_yaw)],
                             [math.sin(prior_yaw), math.cos(prior_yaw)]])
    local = top[:, :2] @ old_rotation
    candidates = [[], []]

    def near_angle(angle):
        return prior_yaw+.5*math.atan2(math.sin(2*(angle-prior_yaw)), math.cos(2*(angle-prior_yaw)))

    for axis in range(2):
        sides = ('lower', 'upper') if observed_edges[axis] == 'both' else (observed_edges[axis],)
        for side in sides:
            bound = local[:, axis].min() if side == 'lower' else local[:, axis].max()
            selected = np.abs(local[:, axis]-bound) <= .002
            points = top[selected, :2]
            span = float(np.ptp(local[selected, 1-axis]))
            if len(points) < 6 or span < .012:
                continue
            centered = points-points.mean(0)
            scatter = centered.T@centered
            values, vectors = np.linalg.eigh(scatter/len(points))
            rms = math.sqrt(max(0., float(values[0])))
            tangent = vectors[:, 1]
            yaw = near_angle(math.atan2(tangent[1], tangent[0])-(math.pi/2 if axis == 0 else 0.))
            if rms > .001 or abs(yaw-prior_yaw) > math.radians(10.):
                continue
            candidates[axis].append(dict(side=side, points=points, centered=centered, scatter=scatter,
                                         count=len(points), span_m=span, rms_m=rms, yaw_rad=yaw))
    best = None
    for first in candidates[0]:
        for second in candidates[1]:
            if (max(first['span_m'], second['span_m']) < .030
                    or abs(first['yaw_rad']-second['yaw_rad']) > math.radians(4.)):
                continue
            # With X-normal a and perpendicular Y-normal b, the joint line
            # error is a'(C_x-C_y)a + trace(C_y). Its smallest eigenvector
            # gives the measured current X-axis, without fixing the old yaw.
            _, vectors = np.linalg.eigh(first['scatter']-second['scatter'])
            axis_x = vectors[:, 0]
            yaw = near_angle(math.atan2(axis_x[1], axis_x[0]))
            rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                                 [math.sin(yaw), math.cos(yaw)]])
            center, residuals = [], []
            for axis, edge in enumerate((first, second)):
                residual = float(np.sqrt(np.mean((edge['centered'] @ rotation[:, axis])**2)))
                residuals.append(residual)
                coordinate = (edge['points'] @ rotation)[:, axis]
                center.append(coordinate.min()+cube_side_m/2 if edge['side'] == 'lower'
                              else coordinate.max()-cube_side_m/2)
            center = np.asarray(center)
            points_local = top[:, :2] @ rotation
            world_center = np.r_[center @ rotation.T, np.median(top[:, 2])-cube_side_m/2]
            if (max(residuals) > .001 or np.linalg.norm(world_center[:2]-prior[:2]) > .009
                    or abs(world_center[2]-prior[2]) > .006
                    or np.any(points_local < center-cube_side_m/2-.003)
                    or np.any(points_local > center+cube_side_m/2+.003)):
                continue
            score = sum(residuals)
            if best is None or score < best[0]:
                best = (score, dict(position_m=world_center.tolist(), shape_yaw_rad=yaw,
                    independent_edge_point_counts=[first['count'], second['count']],
                    independent_edge_spans_m=[first['span_m'], second['span_m']],
                    independent_edge_residuals_m=[first['rms_m'], second['rms_m']],
                    independent_edge_yaws_rad=[first['yaw_rad'], second['yaw_rad']],
                    joint_edge_residuals_m=residuals,
                    observed_outer_edges=[first['side'], second['side']]))
    return None if best is None else best[1]


def localize_cube_top(top, *, cube_side_m=.05, visual_prior=None):
    """Localize a known square from visible metric top points, or fail closed.

    A full face identifies yaw and center. A clipped face identifies neither
    center by itself: its center is accepted only if each horizontal axis has
    a supported *outer* edge near the previous visual motion hypothesis. The
    prior labels edges; current RGB-D edges supply both position coordinates.
    This model assumes an upright rigid square and is not object completion.
    """
    top = np.asarray(top, dtype=float)
    if top.ndim != 2 or top.shape[1] != 3 or len(top) < 8 or not np.isfinite(top).all():
        return None
    xy = top[:, :2]
    # Minimum-area rectangle of raster-sampled top points, with square yaw
    # equivalent modulo 90 degrees. One degree is below 0.5 mm at this size.
    best = None
    for yaw in np.deg2rad(np.arange(90.)):
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                             [math.sin(yaw), math.cos(yaw)]])
        local = xy @ rotation
        lo, hi = local.min(0), local.max(0)
        span = hi-lo
        area = float(np.prod(span))
        if best is None or area < best[0]:
            best = (area, yaw, rotation, lo, hi, span)
    _, yaw, rotation, lo, hi, span = best
    # At the 320x240 synthetic head camera, a complete distant face can lose
    # almost 10 mm of extent to boundary pixel centers. The gate is a synthetic
    # geometry-consistency check, not a calibrated position-error guarantee;
    # the controller's independent uncertainty budget remains necessary.
    full_span_tolerance = .010
    full = np.all(span >= cube_side_m-full_span_tolerance) and np.all(span <= cube_side_m+.004)
    if full:
        center = .5*(lo+hi) @ rotation.T
        return dict(position_m=np.r_[center, np.median(top[:, 2])-cube_side_m/2].tolist(),
                    localization_status='full_top', shape_yaw_rad=float(yaw),
                    top_observed_span_m=span.tolist(), constrained_horizontal_axes=2,
                    velocity_update_allowed=True, partial_occlusion=False)
    if visual_prior is None:
        return None
    try:
        predicted = np.asarray(visual_prior['position_m'], dtype=float)
        yaw = float(visual_prior['shape_yaw_rad'])
        if predicted.shape != (3,) or not np.isfinite(predicted).all() or not math.isfinite(yaw):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    local, expected = xy @ rotation, predicted[:2] @ rotation
    lo, hi = local.min(0), local.max(0)
    span = hi-lo
    if np.any(span < .012) or np.any(span > cube_side_m+.004):
        return None
    # Quantized boundary pixels fall just inside the true face. Require
    # independent edge support, never a nearest-point or centroid fallback.
    centers, edges = [], []
    for axis in range(2):
        lower = abs(lo[axis]-(expected[axis]-cube_side_m/2)) <= .006
        upper = abs(hi[axis]-(expected[axis]+cube_side_m/2)) <= .006
        lower = lower and np.count_nonzero(local[:, axis] <= lo[axis]+.002) >= 3
        upper = upper and np.count_nonzero(local[:, axis] >= hi[axis]-.002) >= 3
        if span[axis] >= cube_side_m-full_span_tolerance and lower and upper:
            centers.append(.5*(lo[axis]+hi[axis]))
            edges.append('both')
        elif lower and not upper:
            centers.append(lo[axis]+cube_side_m/2)
            edges.append('lower')
        elif upper and not lower:
            centers.append(hi[axis]-cube_side_m/2)
            edges.append('upper')
        else:
            # Both interior cuts or ambiguous edge identity cannot measure
            # this coordinate. A prior-only coordinate is not an observation.
            return None
    center = np.asarray(centers)
    if (np.linalg.norm(center-expected) > .009
            or np.any(local < center-cube_side_m/2-.003)
            or np.any(local > center+cube_side_m/2+.003)
            or abs(float(np.median(top[:, 2]))-cube_side_m/2-predicted[2]) > .006):
        return None
    independent = fit_current_edge_pose(top, visual_prior, edges, cube_side_m=cube_side_m)
    return dict(position_m=np.r_[center @ rotation.T, np.median(top[:, 2])-cube_side_m/2].tolist(),
                localization_status='partial_top_outer_edges', shape_yaw_rad=yaw,
                top_observed_span_m=span.tolist(), constrained_horizontal_axes=2,
                observed_outer_edges=edges, edge_association_tolerance_m=.006,
                velocity_update_allowed=False, partial_occlusion=True,
                current_edge_pose_candidate=independent)


def detect_orange_cube(rgb, depth, camera_position, camera_rotation, fovy_deg,
                       *, cube_side_m=.05, visual_prior=None, object_color='orange'):
    """Find a visible yellow/orange or green cube from RGB-D pixels.

    The known upright cube model converts the observed top plane to its center.
    Rotation in the horizontal plane is unrestricted.  A severely cropped or
    tiny component is rejected. Partial top faces require outer-edge constraints
    against a previously observed square pose; an unconstrained center is rejected.
    """
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError('RGB and depth image dimensions must match')
    color = rgb.astype(float)
    red, green, blue = (color[..., i] for i in range(3))
    if object_color == 'orange':
        # Preserve the original orange detector exactly for saved image tests.
        color_mask = ((red > 55) & (green > 20) & (red > 1.35*green)
                      & (green > 1.35*blue) & (green > .24*red))
    elif object_color == 'yellow':
        color_mask = ((red > 65) & (green > 65) & (green >= .75*red)
                      & (green <= 1.2*red) & (green > 1.6*blue))
    elif object_color == 'green':
        # The conveyor is green too, but much darker and bluer than the
        # saturated synthetic cube. Depth support below rejects flat marks.
        color_mask = ((green > 65) & (green > 1.7*red) & (green > 2.2*blue))
    else:
        raise ValueError('Unknown synthetic cube color')
    mask = color_mask & np.isfinite(depth) & (depth > .05) & (depth < 3.)
    pixels = largest_component(mask)
    if len(pixels) < 18:
        return None
    rows, cols = pixels.T
    height, width = depth.shape
    if rows.min() <= 1 or cols.min() <= 1 or rows.max() >= height-2 or cols.max() >= width-2:
        return None
    focal = .5*height / math.tan(math.radians(float(fovy_deg))/2)
    z = depth[rows, cols]
    points_camera = np.column_stack(((cols+.5-width/2)*z/focal,
                                    -(rows+.5-height/2)*z/focal, -z))
    rotation_world = np.asarray(camera_rotation).reshape(3, 3)
    points = points_camera @ rotation_world.T + camera_position
    top_z = float(np.percentile(points[:, 2], 95))
    if object_color == 'green':
        # Require an observed lower surface around this component. It is a
        # camera-depth test, not a query of simulator belt or cube geometry.
        pad = max(6, int(max(np.ptp(rows), np.ptp(cols))*.4))
        y0, y1 = max(0, int(rows.min())-pad), min(height, int(rows.max())+pad+1)
        x0, x1 = max(0, int(cols.min())-pad), min(width, int(cols.max())+pad+1)
        ring = np.zeros(depth.shape, dtype=bool)
        ring[y0:y1, x0:x1] = True
        ring[max(0, int(rows.min())-2):min(height, int(rows.max())+3),
             max(0, int(cols.min())-2):min(width, int(cols.max())+3)] = False
        ring &= np.isfinite(depth) & (depth > .05) & (depth < 3.)
        ring_rows, ring_cols = np.nonzero(ring)
        if len(ring_rows) < 30:
            return None
        ring_depth = depth[ring_rows, ring_cols]
        ring_camera_z = -(ring_rows+.5-height/2)*ring_depth/focal
        ring_world_z = (ring_camera_z*rotation_world[2, 1]
                        -ring_depth*rotation_world[2, 2]
                        +(ring_cols+.5-width/2)*ring_depth/focal*rotation_world[2, 0]
                        +camera_position[2])
        if top_z-float(np.median(ring_world_z)) < .018:
            return None
    # RGB edge pixels can mix target color with a nearer hand/background
    # depth. P95 suppresses a few high outliers only if the selected plane band
    # is bounded on both sides; an unbounded upper tail corrupts its XY edges.
    top = points[np.abs(points[:, 2]-top_z) <= .0015]
    if len(top) < 8:
        return None
    localization = localize_cube_top(top, cube_side_m=cube_side_m, visual_prior=visual_prior)
    edge_filter = None
    if localization is None:
        # A previously accepted image must remain byte-for-byte equivalent at
        # the detector boundary. Retry only rejected geometry with a usable
        # visual association prior, never to initialize an unseen object.
        if not isinstance(visual_prior, dict):
            return None
        try:
            prior_position = np.asarray(visual_prior['position_m'], dtype=float)
            prior_yaw = float(visual_prior['shape_yaw_rad'])
            if (prior_position.shape != (3,) or not np.isfinite(prior_position).all()
                    or not math.isfinite(prior_yaw)):
                return None
            # ConveyorVision already enforces these lifetimes before calling
            # the detector. Keep explicit ages fail-closed for offline callers.
            for key, limit in (('reference_age_s', .6), ('full_shape_age_s', 1.)):
                if key in visual_prior and not 0 <= float(visual_prior[key]) <= limit+1e-9:
                    return None
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        padded = np.pad(color_mask, 1, constant_values=False)
        interior = np.ones(color_mask.shape, dtype=bool)
        for y in range(3):
            for x in range(3):
                interior &= padded[y:y+height, x:x+width]
        # Erode RGB only. A missing depth pixel is not a color boundary, so
        # this cannot enlarge depth holes or invent a replacement surface.
        keep = interior[rows, cols]
        retained = int(np.count_nonzero(keep))
        if retained < 18 or retained == len(pixels):
            return None
        original_count, original_top_count = len(pixels), len(top)
        pixels, points = pixels[keep], points[keep]
        rows, cols = pixels.T
        top_z = float(np.percentile(points[:, 2], 95))
        top = points[np.abs(points[:, 2]-top_z) <= .0015]
        if len(top) < 8:
            return None
        localization = localize_cube_top(top, cube_side_m=cube_side_m, visual_prior=visual_prior)
        if localization is None:
            return None
        # The retry must also agree with its visual association prior when the
        # cleaned face happens to pass full_top. Reuse the existing partial-face
        # displacement gates; successful original full faces are untouched.
        measured = np.asarray(localization['position_m'])
        if (np.linalg.norm(measured[:2]-prior_position[:2]) > .009
                or abs(measured[2]-prior_position[2]) > .006):
            return None
        edge_filter = dict(applied=True, method='rgb_3x3_interior_after_geometry_rejection',
            kernel_size_px=3, input_pixel_count=original_count, retained_pixel_count=retained,
            removed_pixel_count=original_count-retained, original_top_pixel_count=original_top_count,
            filtered_top_pixel_count=len(top), depth_holes_eroded=False, filled_pixel_count=0,
            top_percentile=95, top_band_half_width_m=.0015)
    result = dict(**localization, pixel_count=int(len(pixels)),
                bbox_xyxy=[int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())],
                confidence=float(min(1., len(pixels)/120.) * min(1., len(top)/30.)),
                method=f'{object_color} RGB component + depth + observed full square or prior-associated outer edges')
    if object_color != 'orange':
        result['object_color'] = object_color
    if edge_filter is not None:
        result['rgb_edge_filter'] = edge_filter
    return result


def detect_colored_cube(rgb, depth, camera_position, camera_rotation, fovy_deg,
                        *, cube_side_m=.05, visual_prior=None, prior_color=None, locked_color=None):
    """Discover yellow first, or keep the colour approved for this grasp."""
    if locked_color not in (None, 'green', 'yellow'):
        raise ValueError('Unsupported locked cube color')
    if locked_color != 'green':
        prior = visual_prior if prior_color == 'yellow' else None
        # The original simulation's orange appearance belongs to the yellow class.
        orange = detect_orange_cube(rgb, depth, camera_position, camera_rotation, fovy_deg,
            cube_side_m=cube_side_m, visual_prior=prior)
        if orange is not None:
            return {**orange, 'object_color': 'yellow'}
        yellow = detect_orange_cube(rgb, depth, camera_position, camera_rotation, fovy_deg,
            cube_side_m=cube_side_m, visual_prior=prior, object_color='yellow')
        if yellow is not None or locked_color == 'yellow':
            return yellow
    return detect_orange_cube(rgb, depth, camera_position, camera_rotation, fovy_deg,
        cube_side_m=cube_side_m, visual_prior=visual_prior if prior_color == 'green' else None,
        object_color='green')


class ConveyorVision:
    """Single-owner simulated RGB-D camera with sampled, delayed observations."""
    def __init__(self, model, data, *, fps=10., latency_s=.10,
                 max_age_s=CAMERA_MAX_AGE_S, width=320, height=240, sensor_profile='ideal'):
        if (not all(math.isfinite(value) for value in (fps, latency_s, max_age_s))
                or fps <= 0 or latency_s < 0 or max_age_s <= latency_s):
            raise ValueError('Vision requires positive fps and max age greater than latency')
        self.model, self.data = model, data
        try:
            self.camera_id = model.camera(CAMERA_NAME).id
        except KeyError as exc:
            raise ValueError('Call add_robot_camera before compiling the scene') from exc
        self.fps, self.latency_s, self.max_age_s = float(fps), float(latency_s), float(max_age_s)
        self.width, self.height = int(width), int(height)
        # This whitelist describes robot proprioception, never target identity.
        # Do not ray-cast the whole scene: only these known visible hand meshes
        # can support an explanation of gripper-induced occlusion.
        self._hand_geom_ids = []
        for index in range(22):
            try:
                geom_id = int(model.geom(f'left_h1_cad_part_{index:02d}').id)
            except KeyError:
                continue
            if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                self._hand_geom_ids.append(geom_id)
        self._renderer = None
        self._closed = False
        self.set_sensor_profile(sensor_profile)
        self.reset()

    def set_sensor_profile(self, profile, *, seed=None):
        self._depth_sensor = DepthSensorModel(profile=profile, seed=seed)

    def lock_target_color(self, color):
        if color not in ('yellow', 'green'):
            raise ValueError('Expected a colour identified in the current camera frame')
        self._locked_color = color

    def reset(self):
        self._next_capture_s = 0.
        self._last_update_s = -math.inf
        self._pending = deque()
        self._history = deque(maxlen=6)
        self._full_history = deque(maxlen=6)
        self._edge_pose_history = deque(maxlen=2)
        self._shape_reference = None
        self._reliable_velocity = None
        self._track_color = None
        self._locked_color = None
        self._latest = None
        self._last_detection = None
        self._frame = None
        self._raw_frame = None
        self._delivered_sensor_metadata = None
        self._cloud_cache = None
        self._cloud_frame_id = None
        self._camera_episode_id = uuid.uuid4().hex
        self._depth_sensor.reset()
        self._frame_count = self._detections = self._consecutive = 0
        self._captured_frame_count = 0
        self._camera_pose = None
        self._frame_capture_time_s = None
        self._occlusion_reference = None
        self._occlusion_reference_error = 'no_visual_reference'
        self._self_occlusion = self._empty_occlusion('no_delivered_frame')

    @staticmethod
    def _empty_occlusion(reason, capture_time_s=None):
        return dict(expected=False, reason=reason, capture_time_s=capture_time_s,
                    occluded_fraction=0., bbox_xyxy=None, target_in_frame=False,
                    source='visual_reference_and_known_hand_geometry_with_rendered_depth',
                    target_position_m=None, sampled_rays=0, matching_hand_rays=0)

    def set_occlusion_reference(self, observation):
        """Set a controller-selected *observed* anchor; never create a detection.

        The anchor is extrapolated only for an occlusion hypothesis at the next
        RGB-D capture. A positive result does not authorize motion, confirm
        contact, or replace observation(). The controller owns its independent
        error budget and requested horizon. ``track_associated`` is reserved
        for the controller's two-frame, bounded reassociation to an already
        approved track; it does not change sensor track confirmation. Invalid
        anchors fail closed.
        """
        self._occlusion_reference = None
        self._occlusion_reference_error = 'no_visual_reference'
        if observation is None:
            return
        try:
            if (not isinstance(observation, dict)
                    or not (observation.get('track_confirmed') is True
                            or observation.get('track_associated') is True)
                    or observation.get('valid') is False):
                raise ValueError('unconfirmed_visual_reference')
            position = np.asarray(observation['position_m'], dtype=float)
            velocity = np.asarray(observation['velocity_m_s'], dtype=float)
            capture = observation['capture_time_s']
            horizon = observation.get('max_horizon_s', OCCLUSION_MAX_HORIZON_S)
            if (isinstance(capture, bool) or isinstance(horizon, bool)
                    or not math.isfinite(float(capture)) or not math.isfinite(float(horizon))
                    or not .1 <= float(horizon) <= 60.
                    or position.shape != (3,) or velocity.shape != (3,)
                    or not np.isfinite(position).all() or not np.isfinite(velocity).all()
                    or np.linalg.norm(velocity) > .6):
                raise ValueError('invalid_visual_reference')
            self._occlusion_reference = dict(position_m=position.copy(), velocity_m_s=velocity.copy(),
                                            capture_time_s=float(capture), max_horizon_s=float(horizon))
        except (KeyError, TypeError, ValueError):
            self._occlusion_reference_error = 'invalid_or_unconfirmed_visual_reference'

    def _capture_self_occlusion(self, depth, camera_position, camera_rotation, now_s):
        """Explain occlusion using only an earlier visual anchor and this hand pose.

        mj_rayMesh queries only the whitelist of robot CAD geoms at capture
        time. A ray counts only when its known hand intersection is in front
        of the hypothesized target and agrees with the measured depth. This
        prevents an unrelated foreground object from passing as the robot hand.
        No target geom, body, pose, velocity or segmentation ID is queried.
        """
        result = self._empty_occlusion(self._occlusion_reference_error, now_s)
        reference = self._occlusion_reference
        if reference is None:
            return result
        age = now_s-reference['capture_time_s']
        result.update(reference_age_s=age, reference_max_horizon_s=reference['max_horizon_s'])
        if age < -1e-9 or age > reference['max_horizon_s']+1e-9:
            result['reason'] = 'visual_reference_outside_horizon'
            return result
        position = reference['position_m']+reference['velocity_m_s']*max(0., age)
        result['target_position_m'] = position.tolist()
        # An upright 50 mm cube may have arbitrary yaw. This bounding volume
        # contains every yaw, so a cropped target cannot pass the full-FOV gate.
        half_xy, half_z = .025*math.sqrt(2.), .025
        corners = np.array([[x, y, z] for x in (-half_xy, half_xy)
                           for y in (-half_xy, half_xy) for z in (-half_z, half_z)])+position
        points_camera = (corners-camera_position) @ camera_rotation
        z = -points_camera[:, 2]
        if not np.isfinite(z).all() or np.any(z <= .05) or np.any(z >= 3.):
            result['reason'] = 'target_outside_camera_range'
            return result
        focal = .5*self.height/math.tan(math.radians(float(self.model.cam_fovy[self.camera_id]))/2)
        pixels = np.column_stack((self.width/2-.5+focal*points_camera[:, 0]/z,
                                  self.height/2-.5-focal*points_camera[:, 1]/z))
        lo, hi = pixels.min(0), pixels.max(0)
        bbox = [int(math.floor(lo[0])), int(math.floor(lo[1])),
                int(math.ceil(hi[0])), int(math.ceil(hi[1]))]
        result['bbox_xyxy'] = bbox
        if lo[0] <= 2 or lo[1] <= 2 or hi[0] >= self.width-3 or hi[1] >= self.height-3:
            result['reason'] = 'target_not_fully_in_frame'
            return result
        result['target_in_frame'] = True
        if not self._hand_geom_ids:
            result['reason'] = 'known_hand_meshes_unavailable'
            return result
        target_depth = float(-((position-camera_position) @ camera_rotation)[2])
        matches = intersections = 0
        sample_pixels = {(int(round(x)), int(round(y)))
                         for x in np.linspace(lo[0]+.1*(hi[0]-lo[0]), hi[0]-.1*(hi[0]-lo[0]), 5)
                         for y in np.linspace(lo[1]+.1*(hi[1]-lo[1]), hi[1]-.1*(hi[1]-lo[1]), 5)}
        for x, y in sample_pixels:
            camera_ray = np.array([(x+.5-self.width/2)/focal, -(y+.5-self.height/2)/focal, -1.])
            camera_ray /= np.linalg.norm(camera_ray)
            world_ray = camera_rotation @ camera_ray
            distances = []
            for geom_id in self._hand_geom_ids:
                if (int(self.model.geom_group[geom_id]) not in (1, 2)
                        or self.model.geom_rgba[geom_id, 3] < .99):
                    continue
                distance = mujoco.mj_rayMesh(self.model, self.data, geom_id, camera_position, world_ray)
                if distance >= 0. and math.isfinite(distance):
                    distances.append(distance)
            if not distances:
                continue
            hand_depth = min(distances)*(-camera_ray[2])
            if hand_depth >= target_depth-.005:
                continue
            intersections += 1
            measured_depth = float(depth[y, x])
            if math.isfinite(measured_depth) and measured_depth > .05 and abs(measured_depth-hand_depth) <= .004:
                matches += 1
        fraction = matches/len(sample_pixels) if sample_pixels else 0.
        expected = len(sample_pixels) >= 9 and matches >= 5 and fraction >= .35
        result.update(expected=expected, occluded_fraction=fraction,
                      sampled_rays=len(sample_pixels), matching_hand_rays=matches,
                      foreground_hand_rays=intersections, depth_tolerance_m=.004,
                      reason='known_hand_foreground_matches_depth' if expected else
                             'insufficient_depth_verified_hand_occlusion')
        return result

    def _render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        options = mujoco.MjvOption()
        options.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera=CAMERA_NAME, scene_option=options)
        rgb = self._renderer.render().copy()
        try:
            self._renderer.enable_depth_rendering()
            depth = self._renderer.render().copy()
        finally:
            self._renderer.disable_depth_rendering()
        return rgb, depth

    def _visual_shape_prior(self, now_s):
        reference, motion = self._shape_reference, self._reliable_velocity
        if reference is None or motion is None or motion['sample_count'] < 3:
            return None
        age = now_s-reference['capture_time_s']
        # These are shape/edge association lifetimes, not the controller's
        # configurable occlusion horizon. A full face or independently fitted
        # adjacent edge pair must renew yaw/velocity within one second, and a
        # geometric observation within 0.6 s. Unobserved rotation/acceleration
        # must not silently persist. Expired priors cannot seed edge candidates.
        if (not 0 <= age <= .6+1e-9
                or now_s-reference['shape_observed_time_s'] > 1.+1e-9
                or now_s-motion['capture_time_s'] > 1.+1e-9):
            return None
        return dict(position_m=(np.asarray(reference['position_m'])+motion['velocity']*age).tolist(),
                    shape_yaw_rad=reference['shape_yaw_rad'], reference_age_s=age,
                    full_shape_age_s=now_s-reference['shape_observed_time_s'])

    def update(self, now_s):
        if self._closed:
            raise RuntimeError('Vision camera is closed')
        now_s = float(now_s)
        if not math.isfinite(now_s) or now_s < self._last_update_s-1e-9:
            raise ValueError('Camera time must be finite and monotonic; reset for a new episode')
        self._last_update_s = now_s
        if now_s+1e-9 >= self._next_capture_s:
            rgb, depth = self._render()
            # The detector, displayed cloud and networks receive this same
            # sensor output. No pristine-depth bypass exists for grasp inference.
            rgb, depth, sensor_metadata = self._depth_sensor.apply(rgb, depth, now_s)
            position = self.data.cam_xpos[self.camera_id].copy()
            rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3).copy()
            camera_pose = dict(position_m=position.tolist(), rotation_world_from_camera=rotation.tolist())
            shape_prior = self._visual_shape_prior(now_s)
            detection = detect_colored_cube(rgb, depth, position, rotation,
                                            self.model.cam_fovy[self.camera_id],
                                            visual_prior=shape_prior, prior_color=self._track_color,
                                            locked_color=self._locked_color)
            self_occlusion = self._capture_self_occlusion(depth, position, rotation, now_s)
            self._captured_frame_count += 1
            if detection is None:
                self._consecutive = 0
                self._history.clear()
                self._full_history.clear()
                self._edge_pose_history.clear()
            else:
                if self._track_color is not None and detection['object_color'] != self._track_color:
                    self._consecutive = 0
                    self._history.clear()
                    self._full_history.clear()
                    self._edge_pose_history.clear()
                    self._shape_reference = None
                    self._reliable_velocity = None
                self._track_color = detection['object_color']
                unconfirmed_pose = {key: copy.deepcopy(detection.get(key)) for key in
                    ('position_m', 'shape_yaw_rad', 'localization_status',
                     'velocity_update_allowed', 'partial_occlusion')}
                candidate = detection.get('current_edge_pose_candidate')
                if candidate is None:
                    self._edge_pose_history.clear()
                else:
                    if self._edge_pose_history:
                        previous_time, previous_pose = self._edge_pose_history[-1]
                        elapsed = now_s-previous_time
                        yaw_change = abs(math.atan2(math.sin(candidate['shape_yaw_rad']-previous_pose['shape_yaw_rad']),
                                                    math.cos(candidate['shape_yaw_rad']-previous_pose['shape_yaw_rad'])))
                        if (not 0 < elapsed <= self.max_age_s+1e-9 or yaw_change > math.radians(4.)
                                or np.linalg.norm(np.asarray(candidate['position_m'])-previous_pose['position_m']) > .6*elapsed):
                            self._edge_pose_history.clear()
                    self._edge_pose_history.append((now_s, copy.deepcopy(candidate)))
                    detection['edge_pose_confirmations'] = len(self._edge_pose_history)
                    if len(self._edge_pose_history) == 2:
                        detection.update(position_m=candidate['position_m'], shape_yaw_rad=candidate['shape_yaw_rad'],
                            localization_status='current_edge_pose', velocity_update_allowed=True,
                            partial_occlusion=True, pose_independently_observed=True)
                point = np.asarray(detection['position_m'])
                # A discontinuous colored detection begins a new track, not an
                # implausible velocity command.  No simulator identity is used.
                if self._history:
                    elapsed = now_s-self._history[-1][0]
                    if (elapsed > self.max_age_s+1e-9
                            or np.linalg.norm(point-self._history[-1][1]) > max(.05, .5*elapsed)):
                        self._history.clear()
                        self._full_history.clear()
                        self._edge_pose_history.clear()
                        self._reliable_velocity = None
                        self._consecutive = 0
                        if candidate is not None:
                            # Two candidate poses across a track break are not
                            # a confirmed pair. Neither can renew the old shape
                            # reference or seed the new track's velocity fit.
                            detection.update(unconfirmed_pose)
                            detection.update(edge_pose_confirmations=0,
                                             pose_independently_observed=False)
                            point = np.asarray(detection['position_m'])
                self._history.append((now_s, point))
                self._consecutive += 1
                full_top = detection.get('velocity_update_allowed', True)
                if full_top:
                    if detection.get('localization_status') == 'current_edge_pose':
                        # The preceding candidate is usable only after this
                        # independent second capture confirms the pair.
                        previous_time, previous_pose = self._edge_pose_history[0]
                        if not self._full_history or previous_time > self._full_history[-1][0]+1e-9:
                            self._full_history.append((previous_time, np.asarray(previous_pose['position_m'])))
                    self._full_history.append((now_s, point))
                velocity = np.zeros(3)
                residual, velocity_uncertainty = 0., .6
                velocity_samples = len(self._full_history)
                velocity_source = ('current_edge_pose_fit' if detection.get('localization_status') == 'current_edge_pose'
                                   else 'full_top_fit')
                fit_history = self._full_history
                retain_velocity = (self._reliable_velocity is not None and shape_prior is not None
                                   and (not full_top or len(self._full_history) < 3))
                if retain_velocity:
                    motion = self._reliable_velocity
                    velocity = motion['velocity'].copy()
                    velocity_uncertainty = motion['uncertainty_m_s']
                    velocity_samples = motion['sample_count']
                    velocity_source = 'retained_'+motion.get('source', 'full_top_fit')
                    fit_history = self._history
                if len(fit_history) >= 2:
                    times = np.array([item[0] for item in fit_history])
                    positions = np.array([item[1] for item in fit_history])
                    centered_time = times-times.mean()
                    if not retain_velocity:
                        velocity = (centered_time[:, None]*(positions-positions.mean(0))).sum(0)/(centered_time@centered_time)
                    errors = positions-(positions.mean(0)+centered_time[:, None]*velocity)
                    residual = float(np.sqrt(np.mean(np.sum(errors*errors, axis=1))))
                    estimate = max(.02, residual/math.sqrt(float(centered_time@centered_time)))
                    velocity_uncertainty = max(estimate, velocity_uncertainty) if retain_velocity else estimate
                if full_top and len(self._full_history) >= 3:
                    self._reliable_velocity = dict(velocity=velocity.copy(), sample_count=len(self._full_history),
                        uncertainty_m_s=velocity_uncertainty, capture_time_s=now_s, source=velocity_source)
                if 'shape_yaw_rad' in detection:
                    previous_shape = self._shape_reference or {}
                    self._shape_reference = dict(position_m=point.tolist(), capture_time_s=now_s,
                        shape_yaw_rad=detection['shape_yaw_rad'],
                        source=detection['localization_status'] if full_top else previous_shape.get('source'),
                        shape_observed_time_s=now_s if full_top else previous_shape.get('shape_observed_time_s', now_s))
                detection.update(velocity_m_s=velocity.tolist(), capture_time_s=now_s,
                                 available_time_s=now_s+self.latency_s,
                                 track_confirmed=self._consecutive >= 3, valid=True,
                                 consecutive_detections=self._consecutive,
                                 velocity_sample_count=velocity_samples, position_residual_m=residual,
                                 velocity_uncertainty_m_s=velocity_uncertainty,
                                 velocity_source=velocity_source,
                                 shape_reference_age_s=shape_prior['reference_age_s'] if shape_prior else None,
                                 full_shape_age_s=shape_prior['full_shape_age_s'] if shape_prior else None,
                                 shape_reference_source=self._shape_reference.get('source') if self._shape_reference else None,
                                 uncertainty_scope='engineering_residual_not_calibrated')
            # Mark the image for user inspection without changing sensor input.
            from PIL import ImageDraw
            preview = Image.fromarray(rgb)
            draw = ImageDraw.Draw(preview)
            if detection is not None:
                draw.rectangle(detection['bbox_xyxy'], outline=(0, 255, 100), width=2)
                label = (f"{detection['object_color'].upper()} CUBE RGB-D  "
                         f"{min(self._consecutive, 3)}/3  {detection['confidence']:.2f}")
            else:
                label = 'HAND OCCLUSION (model)' if self_occlusion['expected'] else 'SEARCHING RGB-D'
                if self_occlusion['expected']:
                    draw.rectangle(self_occlusion['bbox_xyxy'], outline=(255, 190, 40), width=2)
            draw.rectangle((0, 0, self.width, 17), fill=(20, 25, 30))
            draw.text((5, 3), label, fill=(150, 255, 180))
            output = io.BytesIO()
            preview.save(output, format='JPEG', quality=82)
            # Pixels, their camera transform, and their detection travel through
            # the same sensor delay.  In particular, a newly captured SEARCHING
            # image must not replace a delivered image whose target is still
            # confirmed, nor may a future detection appear before its image.
            self._pending.append((now_s+self.latency_s, detection,
                                  output.getvalue(), camera_pose, now_s, self_occlusion,
                                  dict(rgb=rgb.copy(), depth=depth.copy(), camera_position=position.copy(),
                                       camera_rotation=rotation.copy(), fovy_deg=float(self.model.cam_fovy[self.camera_id]),
                                       capture_time_s=now_s), sensor_metadata))
            # If a caller skips time, capture one current image.  Never invent
            # intermediate images by repeatedly processing the same world state.
            self._next_capture_s = now_s+1/self.fps
        while self._pending and self._pending[0][0] <= now_s+1e-9:
            (_, self._latest, self._frame, self._camera_pose,
             self._frame_capture_time_s, self._self_occlusion, self._raw_frame,
             self._delivered_sensor_metadata) = self._pending.popleft()
            self._frame_count += 1
            if self._latest is not None:
                self._detections += 1
                self._last_detection = copy.deepcopy(self._latest)

    def observation(self, now_s):
        if self._latest is None:
            return None
        age = float(now_s)-self._latest['capture_time_s']
        if age < -1e-9 or age > self.max_age_s+1e-9:
            return None
        result = copy.deepcopy(self._latest)
        result['age_s'] = max(0., age)
        return result

    def snapshot(self, now_s):
        observation = self.observation(now_s)
        status = ('tracking' if observation and observation['track_confirmed'] else
                  'confirming' if observation else 'searching' if self._frame_count else 'not_sampled')
        self_occlusion = copy.deepcopy(self._self_occlusion)
        capture_time = self_occlusion['capture_time_s']
        camera_age = None if capture_time is None else float(now_s)-capture_time
        self_occlusion['camera_age_s'] = camera_age
        if camera_age is not None and (camera_age < -1e-9 or camera_age > self.max_age_s+1e-9):
            self_occlusion.update(expected=False, reason='camera_frame_stale')
        return dict(status=status, detector='synthetic yellow/green upright cube RGB-D',
                    camera_name=CAMERA_NAME, mounted_body='head_link',
                    camera_mount_verified=False, input='rendered RGB and depth only',
                    fps=self.fps, latency_s=self.latency_s, max_age_s=self.max_age_s,
                    frame_count=self._frame_count, detections=self._detections,
                    captured_frame_count=self._captured_frame_count,
                    observation=observation, last_detection=copy.deepcopy(self._last_detection),
                    robot_camera_pose=copy.deepcopy(self._camera_pose),
                    frame_available=self._frame is not None,
                    self_occlusion=self_occlusion,
                    frame_capture_time_s=self._frame_capture_time_s,
                    sensor=copy.deepcopy(self._delivered_sensor_metadata),
                    dimensions=[self.width, self.height], fovy_deg=float(self.model.cam_fovy[self.camera_id]))

    def frame(self):
        return self._frame

    def raw_capture(self):
        """Delivered sensor pixels and pose, with the same delay as the image.

        The caller receives a copy and cannot alter the camera or pass later
        simulator object state into a network task.
        """
        return copy.deepcopy(self._raw_frame)

    def sensor_metadata(self):
        return copy.deepcopy(self._delivered_sensor_metadata)

    def algorithm_view(self, now_s):
        stamp = self._frame_capture_time_s
        frame_id = f'{self._camera_episode_id}:{stamp}'
        if self._cloud_cache is None or self._cloud_frame_id != frame_id:
            self._cloud_cache = build_observation_cloud(self._raw_frame, self._latest,
                                                       sensor=self._delivered_sensor_metadata)
            self._cloud_cache['frame_id'] = frame_id
            self._cloud_frame_id = frame_id
        view = copy.deepcopy(self._cloud_cache)
        age = None if stamp is None else max(0., float(now_s)-stamp)
        view.update(age_s=age, stale=age is None or age > self.max_age_s+1e-9,
                    max_age_s=self.max_age_s)
        return view

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._closed = True
