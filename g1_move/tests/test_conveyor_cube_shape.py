"""Single-view cube identity diagnostics using rendered raw pixels only."""
import json

import cv2
import numpy as np
import pytest

from g1_move.conveyor_cube_shape import classify_cube_frame, classify_cube_shape


def view(shape, *, yaw=0., color='yellow', camera_tilt=35., cut=False):
    edge = .0495 if color == 'yellow' else .05
    scale = .001
    focal = 600.
    h, w = 150, 160
    t = np.deg2rad(camera_tilt)
    normal = np.array([0., -np.sin(t), -np.cos(t)])
    offset = .65*np.cos(t)
    bases = np.array([[1., 0., 0.], [0., -np.cos(t), np.sin(t)]])
    bases = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]) @ bases
    # Ray-cast the real top and vertical walls. The recognizer only gets
    # the resulting colors/depth, measured belt plane and a target bbox.
    v, u = np.indices((h, w))
    rays = np.stack(((u-w/2)/focal, (v-h/2)/focal, np.ones((h,w))), axis=-1)
    bottom = np.array([0., 0., .65])
    ray_xy = rays @ bases.T
    camera_xy = -bottom @ bases.T
    ray_z = rays @ normal
    belt_depth = -offset/ray_z
    top_depth = (edge-offset)/ray_z
    with np.errstate(divide='ignore', invalid='ignore'):
        if shape == 'square':
            low = (-edge/2-camera_xy)/ray_xy
            high = (edge/2-camera_xy)/ray_xy
            parallel = abs(ray_xy) < 1e-12
            near_xy = np.where(parallel, -np.inf, np.minimum(low, high)).max(axis=-1)
            far_xy = np.where(parallel, np.inf, np.maximum(low, high)).min(axis=-1)
        else:
            a = (ray_xy**2).sum(axis=-1)
            b = 2*(ray_xy @ camera_xy)
            c = (camera_xy**2).sum()-(edge/2)**2
            disc = b*b-4*a*c
            near_xy = np.where(disc >= 0, (-b-np.sqrt(disc))/(2*a), np.inf)
            far_xy = np.where(disc >= 0, (-b+np.sqrt(disc))/(2*a), -np.inf)
            inside_parallel = (a < 1e-12) & (c <= 0)
            near_xy[inside_parallel], far_xy[inside_parallel] = -np.inf, np.inf
    near = np.maximum(near_xy, top_depth)
    hit = near <= np.minimum(far_xy, belt_depth)
    depth = np.rint(np.where(hit, near, belt_depth)/scale).astype(np.uint16)
    image = np.zeros((h,w,3), dtype=np.uint8)
    image[:] = [25,150,25]
    image[hit] = [10,220,240] if color == 'yellow' else [10,230,10]
    # Live green association uses raised depth to separate the same-colored belt.
    bbox_mask = hit if color == 'yellow' else hit & (depth*scale*ray_z+offset > .0125)
    y, x = np.where(bbox_mask)
    x0,y0,x1,y1 = map(int,(min(x),min(y),max(x)+1,max(y)+1))
    if cut:
        # A foreground object hiding a large inset portion of the silhouette.
        image[(u > x0-1) & (u < x0+.55*(x1-x0)) & (abs(v-(y0+y1)/2) < .2*(y1-y0))] = 0
    m=dict(seq=3, source_session='run', camera_serial='abc', aligned_to='color',
           depth_shape=[h,w], color_intrinsics=dict(fx=focal,fy=focal,ppx=w/2,ppy=h/2),
           depth_scale_m_per_unit=scale)
    q=dict(seq=3,source_session='run',camera_serial='abc',sample_id='run:3',object_color=color,
           observed_object_pixel_bounds=[x0,y0,x1,y1], belt_normal_camera=normal.tolist(),
           support_plane_offset_m=offset, object_width_m=edge)
    return q, dict(color_bgr=image,depth_raw=depth,metadata=m)


@pytest.mark.parametrize('angle', [0., .46, 1.18])
@pytest.mark.parametrize('target,expected', [('square','cube'),('cylinder','non_cube')])
def test_untagged_target_with_oblique_view(target, expected, angle):
    request, frame = view(target, yaw=angle)
    result = classify_cube_frame(request, frame)
    assert result['measurement_available']
    assert result['decision'] == expected, result


@pytest.mark.parametrize('target,expected', [('square','cube'),('cylinder','non_cube')])
def test_green_target_same_color_as_belt(target, expected):
    request, frame = view(target, color='green', yaw=.3)
    result = classify_cube_frame(request, frame)
    assert result['diagnostics']['size_source'] == 'measured'
    assert result['decision'] == expected, result


def test_cut_outline_and_depth_loss_do_not_make_a_non_cube():
    request, frame = view('square', yaw=.3, cut=True)
    assert classify_cube_frame(request, frame)['decision'] == 'unknown'
    frame['depth_raw'][:] = 0
    assert classify_cube_frame(request, frame)['decision'] == 'unknown'


def test_clipped_recognition_roi_keeps_partial_square_unknown():
    request, frame = view('square')
    box = request['observed_object_pixel_bounds']
    request['recognition_roi'] = dict(roi=[box[0], box[1], box[2]+8, box[3]+8])
    assert classify_cube_frame(request, frame)['reason'] == 'target_bounds_clipped'


def test_image_seams_are_not_outer_edges():
    request, frame = view('square', yaw=.23)
    x0,y0,x1,y1 = request['observed_object_pixel_bounds']
    frame['color_bgr'][(y0+y1)//2, x0+15:x1-14] = 0
    result = classify_cube_frame(request, frame)
    assert result['decision'] == 'cube', result


def test_file_and_memory_identity_and_parity(tmp_path):
    request, frame = view('cylinder')
    (tmp_path/'metadata.json').write_text(json.dumps(frame['metadata']))
    cv2.imwrite(str(tmp_path/'color.png'),frame['color_bgr'])
    cv2.imwrite(str(tmp_path/'depth_raw.png'),frame['depth_raw'])
    assert classify_cube_shape(request, tmp_path) == classify_cube_frame(request,frame)
    request['seq'] = 4
    result = classify_cube_shape(request, tmp_path)
    assert (result['decision'],result['measurement_available']) == ('unknown',False)


def test_round_rgb_outline_with_hidden_square_corners_is_ambiguous():
    request, frame = view('cylinder', camera_tilt=0.)
    # A cover at the same depth can make the visible part of a top face round.
    background = frame['color_bgr'][:, :, 2] < 100
    frame['depth_raw'][background] = 600
    result = classify_cube_frame(request, frame)
    assert result['decision'] == 'unknown', result
    assert result['reason'] == 'surrounding_depth_inconclusive'


def test_continuous_observation_uses_same_color_and_frame():
    request, frame = view('square')
    request['width_m'] = request.pop('object_width_m')
    request['pixel_bounds'] = request.pop('observed_object_pixel_bounds')
    assert classify_cube_frame(request, frame)['decision'] == 'cube'
    request['camera_serial'] = 'a different camera'
    result = classify_cube_frame(request, frame)
    assert result['decision'] == 'unknown' and not result['measurement_available']
