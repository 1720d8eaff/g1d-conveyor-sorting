"""Read-only RGB-D verification of the outer shape of one associated target."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from .conveyor_real_anygrasp import CONVEYOR_COLOR_HUE_RANGES, read_conveyor_cube_config


@lru_cache(maxsize=1)
def _color_settings():
    return read_conveyor_cube_config()


def _shape_profiles(contour, normal, offset, edge, lower_height, focal, principal):
    """Compare the measured silhouette to perspective projections of both solids.

    Their top and bottom outlines are constructed in the measured belt frame.
    Use a common physical diameter/width and height, fit yaw only for the square
    prism. Neither model contributes any pixels to the observed silhouette.
    """
    first = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    origin_px = (contour.min(axis=0) + contour.max(axis=0)) / 2
    ray = np.r_[(origin_px - principal) / focal, 1.]
    half_height = (edge - lower_height) / 2
    normal_projection = ray @ normal
    if abs(normal_projection) < 1e-6:
        raise ValueError('invalid_target_projection')
    center = ray * ((lower_height + half_height - offset) / normal_projection)
    if not np.isfinite(center).all() or center[2] < .1:
        raise ValueError('invalid_target_projection')
    angles = np.arange(48) * (2*np.pi/48)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    observed = np.max((contour - origin_px) @ directions.T, axis=0)

    def score(theta, radius):
        xy = radius * (np.cos(theta)[..., None]*first + np.sin(theta)[..., None]*second)
        vertices = np.concatenate((xy + center + half_height*normal, xy + center - half_height*normal), axis=1)
        projected = focal * vertices[..., :2] / vertices[..., 2, None] + principal
        # Center the projected support profiles before comparing them. This
        # estimates 2-D translation only. Size and aspect ratio stay fixed.
        model = ((projected - origin_px) @ directions.T).max(axis=1)
        offset_px = (observed - model) @ directions * (2/len(angles))
        residual = np.abs(model + offset_px @ directions.T - observed)
        rms = np.sqrt(np.mean(residual**2, axis=1))
        best = int(np.argmin(rms))
        return float(rms[best]), float(np.quantile(residual[best], .90))

    yaw = np.deg2rad(np.arange(0, 90, 3))[:, None]
    square = score(yaw + np.pi/4 + np.arange(4)*np.pi/2, edge / np.sqrt(2))
    circle = score(angles[None, :], edge/2)
    return square, circle, edge * np.mean(focal) / center[2]


def _measure(request, frame, diagnostics):
    metadata = frame['metadata']
    if not isinstance(request, dict) or not isinstance(metadata, dict):
        raise ValueError('invalid_capture_metadata')
    if (request.get('status', 'ready') != 'ready' or request.get('supported_object_count', 1) != 1):
        raise ValueError('unique_target_unavailable')
    for key in ('source_session', 'seq', 'camera_serial'):
        if metadata.get(key) is None or request.get(key) != metadata[key]:
            raise ValueError('capture_identity_mismatch')
    if request.get('sample_id') != f"{metadata['source_session']}:{metadata['seq']}":
        raise ValueError('capture_identity_mismatch')
    if metadata.get('aligned_to') != 'color':
        raise ValueError('unaligned_depth')
    color = request.get('object_color')
    settings = _color_settings()
    if color not in ('yellow', 'green'):
        raise ValueError('unknown_target_color')
    edge = float(request.get('object_width_m', request.get('width_m')))
    measured = settings['measured_cube_edges_m'].get(color)
    diagnostics['size_source'] = 'measured' if measured is not None else 'nominal'
    diagnostics['edge_m'] = edge
    if not .04 <= edge <= .06 or (measured is not None and abs(measured-edge) > .001):
        raise ValueError('invalid_target_width')
    region_observation = request.get('region_observation') or {}
    shadow = region_observation.get('cube_geometry_shadow') or {}
    if shadow and any(metadata[key] != shadow.get(key) for key in ('source_session', 'seq', 'camera_serial')):
        raise ValueError('shadow_identity_mismatch')
    normal = np.asarray(request.get('belt_normal_camera', shadow.get('support_normal_camera')), dtype=float)
    offset = float(request.get('support_plane_offset_m', shadow.get('support_plane_offset_m')))
    if normal.shape != (3,) or not np.isclose(np.linalg.norm(normal), 1.) or not np.isfinite(offset):
        raise ValueError('invalid_belt_plane')
    color_image = frame['color_bgr']
    depth_image = frame['depth_raw']
    if (not isinstance(color_image, np.ndarray) or not isinstance(depth_image, np.ndarray)
            or depth_image.dtype != np.uint16 or color_image.dtype != np.uint8
            or depth_image.ndim != 2 or color_image.shape != (*depth_image.shape, 3)
            or list(depth_image.shape) != metadata.get('depth_shape')):
        raise ValueError('raw_frame_unavailable')
    height_px, width_px = depth_image.shape
    bbox = request.get('observed_object_pixel_bounds', request.get('pixel_bounds', region_observation.get('pixel_bounds')))
    if len(bbox) != 4 or any(type(v) != int for v in bbox):
        raise ValueError('invalid_target_bounds')
    left, top, right, bottom = bbox
    roi = (request.get('recognition_roi') or {}).get('roi') or (0, 0, width_px, height_px)
    if not (max(0, roi[0])+1 < left < right < min(width_px, roi[2])-1
            and max(0, roi[1])+1 < top < bottom < min(height_px, roi[3])-1):
        raise ValueError('target_bounds_clipped')
    # The 1-pixel border detects a clipped contour; the actual target bbox
    # identifies this component, including when another color is elsewhere.
    x0, y0, x1, y1 = left-1, top-1, right+1, bottom+1
    hsv = cv2.cvtColor(color_image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    cfg = settings['perception']
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in CONVEYOR_COLOR_HUE_RANGES.get(color, settings['colors'][color]):
        mask |= cv2.inRange(hsv, (low, cfg['saturation_min'], cfg['value_min']), (high, 255, 255))
    intrinsics = metadata['color_intrinsics']
    focal = np.array([intrinsics['fx'], intrinsics['fy']], dtype=float)
    principal = np.array([intrinsics['ppx'], intrinsics['ppy']], dtype=float)
    scale = float(metadata['depth_scale_m_per_unit'])
    if not (np.isfinite(np.r_[focal, principal, scale]).all() and min(focal) > 0 and scale > 0):
        raise ValueError('invalid_intrinsics_or_depth_scale')
    z = depth_image[y0:y1, x0:x1].astype(float) * scale
    v, u = np.indices(z.shape)
    belt_height = z * (normal[2] + normal[0]*(u+x0-principal[0])/focal[0]
                       + normal[1]*(v+y0-principal[1])/focal[1]) + offset
    valid = (z >= cfg['min_depth_m']) & (z <= cfg['max_depth_m'])
    lower_height = cfg['edge_range_m'][0]/2 if color == 'green' else 0.
    if color == 'green':
        mask[~(valid & (belt_height > lower_height) & (belt_height < edge+.020))] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # External contours ignore internal color seams. Unobserved outer edges
    # and separated fragments are not joined or replaced by fitted geometry.
    contours = sorted(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                      key=cv2.contourArea, reverse=True)
    if not contours or cv2.contourArea(contours[0]) < 150:
        raise ValueError('insufficient_outline')
    contour = contours[0]
    area = cv2.contourArea(contour)
    if len(contours) > 1 and cv2.contourArea(contours[1]) > .08*area:
        raise ValueError('fragmented_outline')
    bx, by, bw, bh = cv2.boundingRect(contour)
    if max(abs(bx-1), abs(by-1), abs(bx+bw-1-(right-left)), abs(by+bh-1-(bottom-top))) > 3:
        raise ValueError('outline_disagrees_with_target_bounds')
    solidity = area / max(1., cv2.contourArea(cv2.convexHull(contour)))
    diagnostics['outline_solidity'] = round(solidity, 3)
    if solidity < .93:
        raise ValueError('occluded_or_irregular_outline')
    region = np.zeros_like(mask)
    cv2.drawContours(region, [contour], -1, 255, cv2.FILLED)
    foreground = (region > 0) & (mask > 0)
    if np.mean(valid[foreground]) < .70:
        raise ValueError('insufficient_target_depth')
    heights = belt_height[foreground & valid]
    top_height = float(np.quantile(heights, .85))
    diagnostics['observed_height_m'] = round(top_height, 4)
    if abs(top_height - edge) > .008 or np.mean(np.abs(heights - edge) < .008) < .20:
        raise ValueError('inconsistent_or_sparse_top_depth')
    square, circle, edge_px = _shape_profiles(contour[:, 0, :] + [x0, y0], normal, offset,
                                            edge, lower_height, focal, principal)
    diagnostics.update(edge_px=round(float(edge_px), 1), square_rms_px=round(square[0], 3),
                       round_rms_px=round(circle[0], 3), square_p90_px=round(square[1], 3),
                       round_p90_px=round(circle[1], 3))
    if edge_px < 22:
        raise ValueError('insufficient_outline_resolution')
    # Relative margins scale with resolution; absolute floors allow pixel
    # quantization. Ambiguous cases, including unmodelled shapes, stay unknown.
    if (square[0] <= max(1.35, .038*edge_px) and square[1] <= max(2.1, .065*edge_px)
            and circle[0]-square[0] >= max(.8, .023*edge_px)):
        return 'cube', 'square_prism_matches_observed_outline'
    if (solidity >= .96 and circle[0] <= max(.9, .023*edge_px)
            and circle[1] <= max(1.5, .040*edge_px)
            and square[0]-circle[0] >= max(.9, .029*edge_px)):
        # Missing colored corners are evidence against a square only when the
        # rays outside the contour see lower surfaces. A hand, same-height
        # neighboring object, or depth holes can hide otherwise square corners.
        ring = (cv2.dilate(region, np.ones((7, 7), np.uint8)) > 0) & (region == 0)
        clear = valid & (belt_height < lower_height+.012)
        clearance = np.mean(clear[ring]) if ring.any() else 0.
        diagnostics['visible_lower_surround_fraction'] = round(float(clearance), 3)
        if clearance < .85:
            raise ValueError('surrounding_depth_inconclusive')
        return 'non_cube', 'cylinder_matches_observed_outline'
    return 'unknown', 'outline_models_inconclusive'


_AMBIGUOUS_VIEWS = {
    'target_bounds_clipped', 'insufficient_outline', 'fragmented_outline',
    'outline_disagrees_with_target_bounds', 'occluded_or_irregular_outline',
    'inconsistent_or_sparse_top_depth', 'insufficient_outline_resolution', 'surrounding_depth_inconclusive',
}


def classify_cube_frame(request, frame):
    """Use an existing aligned frame; never provides a grasp center or action."""
    diagnostics = {}
    try:
        decision, reason = _measure(request, frame, diagnostics)
        available = True
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, cv2.error) as exc:
        decision, reason = 'unknown', str(exc)
        available = reason in _AMBIGUOUS_VIEWS
    return dict(decision=decision, reason=reason, measurement_available=available,
                diagnostics=diagnostics)


def classify_cube_shape(request, snapshot_dir):
    """Offline equivalent for a retained, uniquely identified RGB-D capture."""
    try:
        path = Path(snapshot_dir)
        frame = dict(metadata=json.loads((path / 'metadata.json').read_text()),
                     color_bgr=cv2.imread(str(path / 'color.png')),
                     depth_raw=cv2.imread(str(path / 'depth_raw.png'), cv2.IMREAD_UNCHANGED))
    except (OSError, ValueError, TypeError, cv2.error) as exc:
        return dict(decision='unknown', reason=str(exc), measurement_available=False, diagnostics={})
    return classify_cube_frame(request, frame)
