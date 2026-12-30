import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_cube_shadow import cube_geometry_shadow


def fixture():
    config = json.loads((Path(__file__).resolve().parents[2]/'G1D_Grasp_Project/config/cube_grasp.json').read_text())
    grid = np.linspace(-.02475, .02475, 31)
    x, y = np.meshgrid(grid, grid)
    top = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .0495)))
    edge = np.linspace(-.10, .10, 50)
    support = np.vstack([np.column_stack((edge, np.full(50, sign*.10), np.zeros(50))) for sign in [-1, 1]]
                        + [np.column_stack((np.full(50, sign*.10), edge, np.zeros(50))) for sign in [-1, 1]])
    return dict(target_points=top, support_points=support, normal=np.array([0.,0.,1.]),
                plane_offset=0., visible_centroid=np.array([-.005,-.003,.04]), color='yellow',config=config)


def test_reuses_top_fit_and_observed_full_footprint_without_changing_inputs():
    args = fixture()
    original = copy.deepcopy(args)
    result = cube_geometry_shadow(**args)
    assert result['status'] == 'available', result
    assert result['diagnostic_only'] is True
    assert result['execution_allowed'] is False
    assert result['active_target_unchanged'] is True
    assert result['physical_geometry_verified'] is False
    assert result['geometric_center_camera_m'] == pytest.approx([0.,0.,.02475], abs=1e-5)
    assert result['visible_centroid_camera_m'] == args['visible_centroid'].tolist()
    assert result['full_footprint_within_observed_hull'] is True
    assert result['fit']['top_coverage'] == 1.
    assert result['processing_ms'] >= 0.
    for key in ('target_points','support_points','normal','visible_centroid'):
        np.testing.assert_array_equal(args[key],original[key])
    assert args['config'] == original['config']


def test_rectangle_bounds_cannot_replace_observed_support_hull():
    args = fixture()
    # Triangle encloses the center and has a large bounding rectangle, but
    # the fitted cube's positive-X/positive-Y corner extends beyond x+y=.02.
    args['support_points'] = np.array([[-.1,-.1,0.],[.1,-.1,0.],[-.1,.12,0.]])
    result = cube_geometry_shadow(**args)
    assert result['status'] == 'unavailable'
    assert result['reason'] == 'cube_footprint_outside_observed_support'
    assert result['full_footprint_within_observed_hull'] is False
    assert result['execution_allowed'] is False
    assert result.get('geometric_center_camera_m') is None


def test_same_geometry_in_a_rotated_camera_frame_keeps_correct_center():
    args = fixture()
    theta = np.deg2rad(37.)
    rotation = np.array([[np.cos(theta),0.,np.sin(theta)],[0.,1.,0.],[-np.sin(theta),0.,np.cos(theta)]])
    translation = np.array([.2,-.1,.7])
    for key in ('target_points','support_points'):
        args[key] = args[key]@rotation.T+translation
    args['visible_centroid'] = rotation@args['visible_centroid']+translation
    args['normal'] = rotation@args['normal']
    args['plane_offset'] = -float(args['normal']@translation)
    result = cube_geometry_shadow(**args)
    assert result['status'] == 'available', result
    assert result['geometric_center_camera_m'] == pytest.approx(rotation@np.array([0.,0.,.02475])+translation, abs=1e-5)
    transform = np.asarray(result['T_camera_fit_frame'])
    assert transform[:3,:3]@result['fit']['center_m']+transform[:3,3] == pytest.approx(result['geometric_center_camera_m'])


@pytest.mark.parametrize('change', ['sparse', 'line_support', 'bad_normal', 'nan_points'])
def test_unsupported_inputs_never_produce_available_or_active_target(change):
    args = fixture()
    if change == 'sparse':
        args['target_points'] = args['target_points'][:8]
    elif change == 'line_support':
        args['support_points'] = np.array([[0.,0.,0.],[.1,0.,0.],[.2,0.,0.]])
    elif change == 'bad_normal':
        args['normal'] = np.array([0.,0.,2.])
    else:
        args['target_points'][0,0] = np.nan
    result = cube_geometry_shadow(**args)
    assert result['status'] == 'unavailable'
    assert result['execution_allowed'] is False
    assert result.get('geometric_center_camera_m') is None


def test_unexpected_fitter_error_is_only_diagnostic(monkeypatch):
    from g1_move import conveyor_manual_cube
    class Broken:
        def fit_cube(self, *args):
            raise RuntimeError('diagnostic-fitter-failed')
    monkeypatch.setattr(conveyor_manual_cube, '_cube_module',lambda:Broken())
    result = cube_geometry_shadow(**fixture())
    assert result['status'] == 'unavailable'
    assert result['diagnostic_error'] == 'RuntimeError: diagnostic-fitter-failed'
    assert result['execution_allowed'] is False


def test_tilt_only_retry_uses_a_same_frame_rgb_interior_without_moving_clean_center(monkeypatch):
    from g1_move import conveyor_manual_cube
    args = fixture()
    original = cube_geometry_shadow(**args)
    interior = args['target_points'][np.abs(args['target_points'][:, 0]) < .02475]
    assert len(interior) < len(args['target_points'])
    legacy = conveyor_manual_cube._cube_module()
    calls = []

    class EdgeMixedDepthFitter:
        def fit_cube(self, points, color, config, geometry):
            calls.append(len(points))
            if len(points) == len(args['target_points']):
                raise ValueError('top is tilted: v1 expects a cube resting flat')
            return legacy.fit_cube(points, color, config, geometry)

    monkeypatch.setattr(conveyor_manual_cube, '_cube_module',
                        lambda: EdgeMixedDepthFitter())
    result = cube_geometry_shadow(**args, target_interior_points=interior)
    assert result['status'] == 'available', result
    assert result['top_edge_retry'] is True
    assert calls == [len(args['target_points']), len(interior)]
    assert result['geometric_center_camera_m'] == pytest.approx(
        original['geometric_center_camera_m'], abs=1e-5)
    assert result['execution_allowed'] is False


def test_true_tilt_is_not_converted_to_a_flat_cube_by_interior_retry():
    args = fixture()
    points = args['target_points'].copy()
    points[:, 2] += .2*points[:, 0]
    args['target_points'] = points
    result = cube_geometry_shadow(**args, target_interior_points=points[
        np.abs(points[:, 0]) < .02475])
    assert result['status'] == 'unavailable'
    assert result['geometric_center_camera_m'] is None
    assert result['full_footprint_within_observed_hull'] is False


def test_same_frame_green_plane_refit_recovers_a_flat_cube_after_normal_jitter():
    args = fixture()
    expected = cube_geometry_shadow(**args)
    angle = .15
    args['normal'] = np.array([math.sin(angle), 0., math.cos(angle)])
    result = cube_geometry_shadow(**args)
    assert result['status'] == 'available', result
    assert result['support_normal_retry'] is True
    assert result['support_plane_refit']['difference_from_local_fit_rad'] == pytest.approx(angle)
    assert result['support_plane_refit']['plane_rms_m'] == pytest.approx(0.)
    assert result['geometric_center_camera_m'] == pytest.approx(
        expected['geometric_center_camera_m'], abs=1e-5)


def test_narrow_green_strip_cannot_replace_a_tilted_plane_normal():
    args = fixture()
    x = np.linspace(-.005, .005, 5)
    y = np.linspace(-.1, .1, 50)
    xx, yy = np.meshgrid(x, y)
    args['support_points'] = np.column_stack((xx.ravel(), yy.ravel(),
                                              np.zeros(xx.size)))
    angle = .15
    args['normal'] = np.array([math.sin(angle), 0., math.cos(angle)])
    result = cube_geometry_shadow(**args)
    assert result['status'] == 'unavailable'
    assert result['geometric_center_camera_m'] is None
    assert result.get('support_normal_retry') is None


def test_interior_retry_is_not_used_for_unrelated_geometry_errors(monkeypatch):
    from g1_move import conveyor_manual_cube
    calls = []

    class IncompleteFaceFitter:
        def fit_cube(self, *args):
            calls.append(1)
            raise ValueError('top face is incomplete')

    monkeypatch.setattr(conveyor_manual_cube, '_cube_module',
                        lambda: IncompleteFaceFitter())
    args = fixture()
    result = cube_geometry_shadow(**args,
        target_interior_points=args['target_points'][:100])
    assert result['status'] == 'unavailable'
    assert result['diagnostic_error'] == 'ValueError: top face is incomplete'
    assert calls == [1]


def frame(*, two=False):
    bgr=np.full((480,640,3),190,np.uint8)
    depth=np.full((480,640),900,np.uint16)
    bgr[160:330,90:550]=[0,170,0]
    depth[160:330,90:550]=700
    for x in ([180,380] if two else [278]):
        bgr[215:261,x:x+46]=[0,255,255]
        depth[215:261,x:x+46]=650
    return dict(color_bgr=bgr,depth_raw=depth,metadata=dict(source_session='shadow-test',seq=12,
        camera_serial='test-camera',color_shape=[480,640,3],depth_shape=[480,640],depth_scale_m_per_unit=.001,
        color_intrinsics=dict(fx=600.,fy=600.,ppx=320.,ppy=240.,coeffs=[0.]*5)))


def test_shadow_success_or_failure_leaves_all_active_fields_and_mask_identical(monkeypatch):
    from g1_move import conveyor_cube_shadow as shadow
    from g1_move.conveyor_real_anygrasp import observe_target_frame
    first=observe_target_frame(frame(),placement_roi=None,live_fast=True)
    assert first['status']=='ready'
    assert first['region_observation']['cube_geometry_shadow']['status']=='available'
    assert first['region_observation']['cube_geometry_shadow']['diagnostic_only']
    monkeypatch.setattr(shadow,'cube_geometry_shadow',lambda **kwargs:dict(status='unavailable',reason='injected',diagnostic_only=True,execution_allowed=False))
    second=observe_target_frame(frame(),placement_roi=None,live_fast=True)
    for value in (first,second):
        value['region_observation'].pop('cube_geometry_shadow')
    np.testing.assert_array_equal(first.pop('_pixel_mask'),second.pop('_pixel_mask'))
    assert first==second


def test_ambiguous_objects_do_not_call_shadow_or_select_a_target(monkeypatch):
    from g1_move import conveyor_cube_shadow as shadow
    from g1_move.conveyor_real_anygrasp import observe_target_frame
    def forbidden(**kwargs):
        pytest.fail('shadow must not select between multiple supported objects')
    monkeypatch.setattr(shadow,'cube_geometry_shadow',forbidden)
    result=observe_target_frame(frame(two=True),placement_roi=None,live_fast=True)
    assert result['status']=='waiting'
    assert result['reason_code']=='multiple_supported_objects'
    assert 'region_observation' not in result


def test_optional_hook_exception_keeps_active_ready_and_compact_diagnostics(monkeypatch):
    from g1_move import conveyor_cube_shadow as shadow
    from g1_move.conveyor_real_anygrasp import observe_target_frame
    from g1_move.conveyor_dynamic_vision import compact_measurement
    def broken(**kwargs):
        raise RuntimeError('shadow-hook-only')
    monkeypatch.setattr(shadow,'cube_geometry_shadow',broken)
    result=observe_target_frame(frame(),placement_roi=None,live_fast=True)
    assert result['status']=='ready'
    assert result['target_definition']=='visible_color_cluster_centroid_not_true_cube_center_or_tcp'
    diagnostic=result['region_observation']['cube_geometry_shadow']
    assert diagnostic['status']=='unavailable'
    assert diagnostic['source_session']=='shadow-test' and diagnostic['seq']==12
    assert diagnostic['diagnostic_error']=='RuntimeError: shadow-hook-only'
    compact=compact_measurement(result)
    assert compact['region_observation']['cube_geometry_shadow']==diagnostic
    assert '_pixel_mask' not in compact
