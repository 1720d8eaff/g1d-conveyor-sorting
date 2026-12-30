import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def snapshot(path):
    path.mkdir()
    rgb = np.full((480, 640, 3), 190, np.uint8)
    depth = np.full((480, 640), 900, np.uint16)
    rgb[160:330, 90:550] = [0, 170, 0]
    depth[160:330, 90:550] = 700
    rgb[215:261, 278:324] = [255, 255, 0]
    depth[215:261, 278:324] = 650
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    meta = {'source_session': 'real-session', 'seq': 23, 'camera_serial': 'test-camera',
            'color_shape': [480, 640, 3], 'depth_shape': [480, 640],
            'depth_scale_m_per_unit': .001,
            'color_intrinsics': {'fx': 600., 'fy': 600., 'ppx': 320., 'ppy': 240., 'coeffs': [0.]*5}}
    (path/'metadata.json').write_text(json.dumps(meta))
    return path


def test_green_cube_is_separated_from_same_color_belt_by_measured_depth(tmp_path):
    from g1_move.conveyor_real_anygrasp import (_read_target_region, prepare_real_anygrasp,
                                                 select_real_anygrasp_target)
    path = snapshot(tmp_path/'green')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    rgb[215:261, 278:324] = [0, 170, 0]  # Exactly the belt's RGB color.
    Image.fromarray(rgb).save(path/'color.png')
    observed = _read_target_region(path, color='green', live_fast=True)
    assert observed['status'] == 'ready', observed
    assert observed['object_color'] == 'green'
    assert observed['width_source'] == 'existing_measured_object_size_not_network_jaw_width'
    assert observed['width_m'] == pytest.approx(.0500)
    assert observed['pixel_bounds'] == [278, 215, 324, 261]
    assert _read_target_region(path, color='auto', live_fast=True)['object_color'] == 'green'
    prepared = prepare_real_anygrasp(path, tmp_path/'green_request', color='auto',
                                     camera_to_torso=np.eye(4), live_fast=True)
    assert prepared['status'] == 'ready' and prepared['object_color'] == 'green'
    assert prepared['input_metadata']['object_color'] == 'green'
    selected = select_real_anygrasp_target(prepared['request_path'],
                                           network_file(prepared, [candidate()]))
    assert selected['status'] == 'ready' and selected['object_color'] == 'green'
    depth[215:261, 278:324] = 700  # Flat green patch is not a cube.
    Image.fromarray(depth).save(path/'depth_raw.png')
    flat = _read_target_region(path, color='green', live_fast=True)
    assert flat['status'] == 'waiting' and flat['object_color'] == 'unknown'
    assert flat['supported_object_count'] == 0


def test_two_supported_colors_prioritize_yellow_with_the_original_mask_and_center(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module
    path = snapshot(tmp_path/'two_colors')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    rgb[215:261, 410:456] = [0, 170, 0]
    depth[215:261, 410:456] = 650
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    explicit = module._read_target_region(path, color='yellow', live_fast=True)
    checked = []
    original = module._observe_color_region
    def observe(color, *args):
        checked.append(color)
        return original(color, *args)
    monkeypatch.setattr(module, '_observe_color_region', observe)
    observed = module._read_target_region(path, color='auto', live_fast=True)
    assert checked == ['yellow']
    assert observed['status'] == 'ready' and observed['object_color'] == 'yellow'
    assert observed['width_m'] == pytest.approx(.0495)
    assert observed['target_camera_m'] == explicit['target_camera_m']
    assert observed['region_observation']['cube_geometry_shadow']['geometric_center_camera_m'] == (
        explicit['region_observation']['cube_geometry_shadow']['geometric_center_camera_m'])
    np.testing.assert_array_equal(observed['_pixel_mask'], explicit['_pixel_mask'])
    assert not observed['_pixel_mask'][215:261, 410:456].any()


@pytest.mark.parametrize('yellow_depth', [700, 0])
def test_unsupported_yellow_cannot_hide_unique_raised_green(tmp_path, yellow_depth):
    from g1_move.conveyor_real_anygrasp import prepare_real_anygrasp
    path = snapshot(tmp_path/'green_and_distractor')
    depth = np.array(Image.open(path/'depth_raw.png'))
    depth[215:261, 278:324] = yellow_depth
    depth[215:261, 410:456] = 650  # Only depth distinguishes this cube from the belt.
    Image.fromarray(depth).save(path/'depth_raw.png')
    observed = prepare_real_anygrasp(path, tmp_path/'request', color='auto',
                                     camera_to_torso=np.eye(4), live_fast=True)
    assert observed['status'] == 'ready' and observed['object_color'] == 'green'
    assert observed['observed_object_pixel_bounds'] == [410, 215, 456, 261]
    assert observed['color_selection']['checked'] == {
        'yellow': 'insufficient_raised_color_depth' if yellow_depth else 'insufficient_color_depth',
        'green': 'target_observed'}
    assert observed['region_observation']['cube_geometry_shadow']['status'] == 'available'
    assert json.loads(Path(observed['request_path']).read_text())['color_selection'] == observed['color_selection']


@pytest.mark.parametrize('ambiguous', ['yellow', 'green'])
def test_auto_preserves_same_colour_ambiguity(tmp_path, ambiguous):
    from g1_move.conveyor_real_anygrasp import _read_target_region
    path = snapshot(tmp_path/'ambiguous')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    rgb[215:261, 278:324] = rgb[215:261, 410:456] = [255, 255, 0] if ambiguous == 'yellow' else [0, 170, 0]
    depth[215:261, 410:456] = 650
    if ambiguous == 'yellow':
        depth[215:261, 160:206] = 650  # A separate green cube is also available.
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    observed = _read_target_region(path, color='auto', live_fast=True)
    assert observed['status'] == 'waiting'
    assert observed['object_color'] == 'unknown'
    assert observed['reason_code'] == 'multiple_supported_objects'
    assert observed['color_selection']['checked'][ambiguous] == 'multiple_supported_objects'
    assert len(observed['supported_candidates']) == 2
    assert 'target_camera_m' not in observed


def test_locked_green_ignores_adjacent_yellow_in_belt_hue_overlap(tmp_path):
    import cv2
    from g1_move.conveyor_real_anygrasp import _read_target_region
    path = snapshot(tmp_path/'overlap')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    # H=36 lies inside the yellow target band and the green *support* band.
    rgb[215:261, 278:324] = cv2.cvtColor(np.uint8([[[36, 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]
    depth[215:261, 354:400] = 650
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    green = _read_target_region(path, color='green', live_fast=True)
    assert green['status'] == 'ready' and green['object_color'] == 'green'
    assert green['pixel_bounds'] == [354, 215, 400, 261]
    assert green['support_plane_offset_m'] == pytest.approx(.700, abs=.001)
    assert not green['_pixel_mask'][215:261, 278:324].any()


def test_nearby_green_cube_cannot_disqualify_visible_yellow_as_belt_impurity(tmp_path):
    from g1_move.conveyor_real_anygrasp import _read_target_region
    path = snapshot(tmp_path/'neighbours')
    rgb = np.full((480, 640, 3), 190, np.uint8)
    depth = np.full((480, 640), 900, np.uint16)
    rgb[208:268, 265:397] = [0, 170, 0]
    depth[208:268, 265:397] = 700
    rgb[215:261, 278:324] = [255, 255, 0]
    depth[215:261, 278:324] = depth[215:261, 340:386] = 650
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    for color in ('auto', 'yellow'):  # Discovery and subsequent locked confirmation.
        observed = _read_target_region(path, color=color, live_fast=True)
        assert observed['object_color'] == 'yellow', observed['association_diagnostics']
        assert observed['region_observation']['green_neighbor_excluded_from_support']
        assert observed['support_plane_offset_m'] == pytest.approx(.700, abs=.001)
        assert not observed['_pixel_mask'][215:261, 340:386].any()


@pytest.mark.parametrize('bad_belt', [False, True])
def test_green_cube_does_not_count_as_off_plane_belt_noise(tmp_path, bad_belt):
    from g1_move.conveyor_real_anygrasp import _read_target_region
    path = snapshot(tmp_path/'local_green_belt')
    rgb = np.full((480, 640, 3), 190, np.uint8)
    depth = np.full((480, 640), 900, np.uint16)
    # The cube occupies over 30% of the locally visible green surface.
    patch = rgb[199:277, 262:340]
    patch[:] = [0, 170, 0]
    belt_depth = depth[199:277, 262:340]
    belt_depth[:] = 700
    if bad_belt:
        rows, cols = np.indices(belt_depth.shape)
        belt_depth[(rows + cols) % 5 < 2] = 725  # Off-plane *belt* must still count.
    depth[215:261, 278:324] = 650
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    observed = _read_target_region(path, color='auto', live_fast=True)
    if bad_belt:
        assert observed['status'] == 'waiting'
        assert observed['color_selection']['checked']['green'] == 'local_green_depth_does_not_support_plane'
    else:
        assert observed['status'] == 'ready' and observed['object_color'] == 'green'
        assert observed['region_observation']['local_plane_inlier_fraction'] == pytest.approx(1.)


@pytest.fixture
def prepared(tmp_path):
    from g1_move.conveyor_real_anygrasp import prepare_real_anygrasp
    # This proper rotation makes camera -Z point down in torso for these fixtures.
    camera_to_torso = np.eye(4)
    result = prepare_real_anygrasp(snapshot(tmp_path/'snapshot'), tmp_path/'job',
                                  camera_to_torso=camera_to_torso)
    assert result['status'] == 'ready', result
    return result


def candidate(tilt=35., score=.5, offset=(0., 0., 0.)):
    angle = math.radians(tilt)
    approach = np.array([math.sin(angle), 0., -math.cos(angle)])
    lateral = np.array([0., 1., 0.])
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((approach, lateral, np.cross(approach, lateral)))
    matrix[:3, 3] = np.array([-.020, -.002, .657])+offset
    return {'id': str(tilt), 'score': score, 'T_camera_grasp': matrix.tolist(),
            'width_m': .06, 'height_m': .03, 'depth_m': .02}


def network_file(prepared, candidates, **overrides):
    request = json.loads(Path(prepared['request_path']).read_text())
    result = {'backend': 'anygrasp', 'frame': 'color_optical_frame',
              'grasp_frame': 'graspnet_parallel_jaw', 'execution_allowed': False,
              'input_file': prepared['input_npz_path'], 'input_metadata': request['input_metadata'],
              'runtime': {'license_checked': True, 'license_passed': True,
                          'model_checkpoint_loaded': True, 'model_inference_verified': True,
                          'sdk_collision_detection': True}, 'candidates': candidates}
    result.update(overrides)
    path = Path(prepared['request_path']).parent/'network.json'
    path.write_text(json.dumps(result))
    return path


def test_prepare_keeps_scene_context_and_boolean_same_frame_object_region(prepared):
    with np.load(prepared['input_npz_path'], allow_pickle=False) as data:
        assert data['region'].dtype == np.bool_
        assert 70 <= data['region'].sum() < len(data['region']) <= 12000
        assert data['points'].shape == data['colors'].shape
        meta = json.loads(data['metadata'].item())
        assert meta['source_session'] == 'real-session' and meta['seq'] == 23
        assert meta['target_role'] == 'region_segmentation_only_not_tcp'
    assert 'run_anygrasp_backend.py' in ' '.join(prepared['backend_command'])
    assert '-s' in prepared['backend_command']
    assert prepared['execution_allowed'] is False


def test_waiting_still_writes_status_but_no_network_cloud(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module
    monkeypatch.setattr(module, '_read_cube', lambda *a, **k: {
        'status': 'waiting', 'reason': 'no cube', 'source_session': 's', 'seq': 4})
    result = module.prepare_real_anygrasp(tmp_path/'missing', tmp_path/'job')
    assert result['status'] == 'waiting'
    assert Path(result['request_path']).is_file()
    assert result['input_npz_path'] is None
    assert result['backend_command'] is None


def test_select_uses_network_translation_plus_old_mapping_and_35_degree_preference(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target, MANUAL_TEACH_PATH
    output = select_real_anygrasp_target(prepared['request_path'],
                                        network_file(prepared, [candidate(25), candidate(35)]), pose_mapping='legacy_fixed')
    assert output['status'] == 'ready', output
    assert output['selected_candidate']['id'] == '35'
    calibration = json.loads(MANUAL_TEACH_PATH.read_text())
    expected = np.array(candidate()['T_camera_grasp'])[:3, 3]+calibration['world_tcp_position_offset_m']
    assert np.allclose(output['tcp_target_torso']['position_m'], expected)
    assert output['tcp_target_torso']['quaternion_xyzw'] == calibration['endpoint_tcp_quaternion_xyzw']
    assert output['mapping']['general_T_grasp_tcp'] is False
    assert output['execution_allowed'] is False
    assert output['sample_id'] == 'real-session:23'


def test_predictive_selection_keeps_only_at_most_25_degree_downward_grasps(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    result = select_real_anygrasp_target(prepared['request_path'],
        network_file(prepared, [candidate(35, score=.9), candidate(24, score=.5)]),
        pose_mapping='taught_reference_se3', tilt_range_deg=(0., 25.))
    assert result['status'] == 'ready', result
    assert result['selected_candidate']['id'] == '24'
    assert result['selection_policy']['tilt_range_deg'] == [0., 25.]
    assert all(row['tilt_deg'] <= 25. for row in result['planning_candidates'])


def test_select_retains_distinct_network_candidates_for_robot_path_search(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    a, b = candidate(35), candidate(36, offset=(.004, 0, 0))
    output = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [a, b]))
    assert output['status'] == 'ready'
    assert len(output['planning_candidates']) == 2
    assert output['pose_mapping_strategy'] == 'taught_reference_se3'
    assert output['planning_candidates'][0]['tcp_target_torso']['quaternion_xyzw'] != output['mapping']['endpoint_tcp_quaternion_xyzw']
    assert output['planning_candidates'][0]['tcp_target_torso'] == output['tcp_target_torso']


def test_network_orientation_alternatives_are_not_deduplicated_by_translation_only(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    first, second = candidate(35), candidate(35)
    angle = np.deg2rad(2.2)
    rotation = np.array([[1., 0., 0.], [0., np.cos(angle), -np.sin(angle)],
                         [0., np.sin(angle), np.cos(angle)]])
    matrix = np.asarray(second['T_camera_grasp'])
    matrix[:3, :3] = matrix[:3, :3] @ rotation
    second.update(id='different_closing_direction', T_camera_grasp=matrix.tolist())
    output = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [first, second]))
    assert output['status'] == 'ready', output
    assert len(output['planning_candidates']) == 2
    a, b = [row['tcp_target_torso'] for row in output['planning_candidates']]
    assert np.linalg.norm(np.asarray(a['position_m'])-np.asarray(b['position_m'])) < .002
    assert a['quaternion_xyzw'] != b['quaternion_xyzw']


@pytest.mark.parametrize('bad', [candidate(0), candidate(70), candidate(35, offset=(.15, 0., 0.))])
def test_wrong_tilt_or_neighboring_object_candidate_never_becomes_target(prepared, bad):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    result = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [bad]))
    assert result['status'] == 'blocked'
    assert result['tcp_target_torso'] is None


@pytest.mark.parametrize('change', ['license', 'frame', 'source_seq', 'input_file', 'execution'])
def test_failed_license_cross_frame_and_forged_execution_flags_block_without_fallback(prepared, change):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    path = network_file(prepared, [candidate()])
    value = json.loads(path.read_text())
    if change == 'license':
        value['runtime']['license_passed'] = False
    elif change == 'frame':
        value['frame'] = 'torso_link'
    elif change == 'source_seq':
        value['input_metadata']['seq'] += 1
    elif change == 'input_file':
        value['input_file'] += '.other'
    else:
        value['execution_allowed'] = True
    path.write_text(json.dumps(value))
    result = select_real_anygrasp_target(prepared['request_path'], path)
    assert result['status'] == 'blocked'
    assert result['tcp_target_torso'] is None
    assert result['geometric_fallback_used'] is False
    assert result['execution_allowed'] is False


def test_missing_result_and_nonfinite_candidate_do_not_copy_cube_center(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    result = select_real_anygrasp_target(prepared['request_path'], '/nonexistent/network.json')
    assert result['status'] == 'blocked' and result['tcp_target_torso'] is None
    bad = candidate()
    bad['T_camera_grasp'][0][3] = float('nan')
    result = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [bad]))
    assert result['status'] == 'blocked' and result['tcp_target_torso'] is None


def test_modified_cloud_after_network_submission_is_rejected(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    path = network_file(prepared, [candidate()])
    with Path(prepared['input_npz_path']).open('ab') as stream:
        stream.write(b'modified')
    result = select_real_anygrasp_target(prepared['request_path'], path)
    assert result['status'] == 'blocked'


def test_prepared_artifacts_are_not_overwritten(prepared):
    from g1_move.conveyor_real_anygrasp import prepare_real_anygrasp
    request = json.loads(Path(prepared['request_path']).read_text())
    before = Path(prepared['request_path']).read_bytes()
    with pytest.raises(FileExistsError):
        prepare_real_anygrasp(request['snapshot_path'], Path(prepared['request_path']).parent)
    assert Path(prepared['request_path']).read_bytes() == before


def test_saved_cloud_loads_through_original_backend_without_sdk_import(prepared):
    path = Path(__file__).resolve().parents[1]/'tools/run_anygrasp_backend.py'
    spec = importlib.util.spec_from_file_location('real_anygrasp_input_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    points, colors, region, metadata = module.load_request(prepared['input_npz_path'])
    assert points.shape == colors.shape
    assert region.sum() == prepared['target_region_points']
    assert metadata == prepared['input_metadata']


@pytest.mark.parametrize('field,value', [('seq', 24), ('observed_object_center_camera_m', [1.]),
                                        ('object_width_m', True)])
def test_invalid_request_geometry_or_changed_source_identity_blocks(prepared, field, value):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    network = network_file(prepared, [candidate()])
    request = copy.deepcopy(prepared)
    request[field] = value
    Path(prepared['request_path']).write_text(json.dumps(request))
    result = select_real_anygrasp_target(prepared['request_path'], network)
    assert result['status'] == 'blocked'
    assert result['tcp_target_torso'] is None


def test_network_position_is_transformed_before_torso_offset(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    request = copy.deepcopy(prepared)
    transform = np.array([[0., -1., 0., .08], [1., 0., 0., .03], [0., 0., 1., .35], [0., 0., 0., 1.]])
    request['T_torso_camera'] = transform.tolist()
    Path(prepared['request_path']).write_text(json.dumps(request))
    result = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [candidate()]),
                                        pose_mapping='legacy_fixed')
    assert result['status'] == 'ready', result
    expected = (transform@np.array(candidate()['T_camera_grasp']))[:3, 3]
    expected += request['mapping']['world_tcp_position_offset_m']
    np.testing.assert_allclose(result['tcp_target_torso']['position_m'], expected)


def new_observation(prepared):
    result = copy.deepcopy(prepared)
    result.update(seq=24, sample_id='real-session:24')
    result['observed_object_center_camera_m'][0] += .009
    return result


def test_static_recheck_requires_new_frame_and_preserves_no_execution(prepared):
    from g1_move.conveyor_real_anygrasp import compare_stationary_observation
    result = compare_stationary_observation(prepared, new_observation(prepared))
    assert result['passed'] is True
    assert result['displacement_m'] == pytest.approx(.009)
    assert result['execution_allowed'] is False
    assert result['scope'] == 'manual_stationary_cube_fixed_camera_only'


@pytest.mark.parametrize('change', ['same_frame', 'old_frame', 'session', 'camera', 'moved',
                                   'transform', 'nan', 'width', 'source_mode'])
def test_static_recheck_rejects_old_changed_or_unusable_observations(prepared, change):
    from g1_move.conveyor_real_anygrasp import compare_stationary_observation
    new = new_observation(prepared)
    if change == 'same_frame': new['seq'] = prepared['seq']
    elif change == 'old_frame': new['seq'] = prepared['seq']-1
    elif change == 'session': new['source_session'] = 'other'
    elif change == 'camera': new['camera_serial'] = 'other'
    elif change == 'moved': new['observed_object_center_camera_m'][0] += .01
    elif change == 'transform': new['T_torso_camera'][0][3] += .01
    elif change == 'nan': new['observed_object_center_camera_m'][0] = float('nan')
    elif change == 'width': new['object_width_m'] = .06
    else: new['source_mode'] = 'simulation'
    assert compare_stationary_observation(prepared, new)['passed'] is False


@pytest.mark.parametrize('threshold', [float('nan'), 0, -.01, .011, True])
def test_static_comparison_does_not_silently_relax_one_centimetre_bound(prepared, threshold):
    from g1_move.conveyor_real_anygrasp import compare_stationary_observation
    assert compare_stationary_observation(prepared, new_observation(prepared), threshold)['passed'] is False


def test_cli_waiting_persists_request_and_prints_last_line_json(tmp_path, capsys):
    from g1_move.conveyor_real_anygrasp import main
    assert main(['prepare', '--snapshot', str(tmp_path/'missing'),
                 '--output-dir', str(tmp_path/'job')]) == 0
    value = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert value['status'] == 'waiting'
    assert json.loads(Path(value['request_path']).read_text()) == value


def test_anygrasp_region_accepts_cube_local_support_despite_unrelated_global_budget_exhaustion(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module
    from g1_move import conveyor_real_camera
    detector = conveyor_real_camera._detector()
    def ambiguous(*args):
        report = detector(*args)
        report.update(status='ambiguous', reason='plane_search_budget_exhausted')
        report.pop('geometry', None); report.pop('pixel_bounds', None)
        report['candidates'].append(dict(id=999, accepted=False, reasons=['visible_metric_extent_insufficient_or_inconsistent']))
        return report
    monkeypatch.setattr(conveyor_real_camera, '_detector', lambda: ambiguous)
    result = module.prepare_real_anygrasp(snapshot(tmp_path/'snapshot'), tmp_path/'job', camera_to_torso=np.eye(4))
    assert result['status'] == 'ready', result
    assert result['region_observation']['global_belt_status'] == 'ambiguous'
    assert result['region_observation']['global_belt_reason'] == 'plane_search_budget_exhausted'
    assert result['region_observation']['scope'] == 'same_frame_color_cluster_associated_green_support'
    assert result['observed_object_position_definition'] == 'visible_color_cluster_centroid_not_true_cube_center_or_tcp'
    assert result['execution_allowed'] is False


@pytest.mark.parametrize('kind', ['two_targets', 'outside_support', 'flat_yellow_mark'])
def test_region_steering_refuses_ambiguous_or_unassociated_color(tmp_path, kind):
    from g1_move import conveyor_real_anygrasp as module
    path = snapshot(tmp_path/'snapshot')
    rgb = np.array(Image.open(path/'color.png')); depth = np.array(Image.open(path/'depth_raw.png'))
    if kind == 'two_targets':
        rgb[215:261,410:456] = [255,255,0]; depth[215:261,410:456] = 650
    elif kind == 'outside_support':
        rgb[215:261,278:324] = [0,170,0]; depth[215:261,278:324] = 700
        rgb[215:261,570:616] = [255,255,0]; depth[215:261,570:616] = 650
    else: depth[215:261,278:324] = 700
    Image.fromarray(rgb).save(path/'color.png'); Image.fromarray(depth).save(path/'depth_raw.png')
    result = module.prepare_real_anygrasp(path, tmp_path/'job', camera_to_torso=np.eye(4))
    assert result['status'] == 'waiting'
    assert result['input_npz_path'] is None and result['backend_command'] is None


@pytest.mark.parametrize('gap_depth,expected', [(650, 'ready'), (700, 'waiting'), (0, 'waiting')])
def test_color_faces_group_only_across_observed_continuous_raised_depth(tmp_path, gap_depth, expected):
    from g1_move.conveyor_real_anygrasp import _read_target_region
    path = snapshot(tmp_path/'snapshot')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    rgb[215:261, 296:303] = [200, 200, 200]  # Same shape, color gap across one surface.
    depth[215:261, 296:303] = gap_depth
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    result = _read_target_region(path, live_fast=True)
    assert result['status'] == expected, result
    assert result['supported_color_fragment_count'] == 2
    if expected == 'ready':
        assert result['supported_object_count'] == 1
        assert result['region_observation']['bridge_pixels_added_to_target'] is False
        assert not result['_pixel_mask'][:, 296:303].any()
        assert result['fragment_grouping'][0]['independent_depth_bridges'] >= 3
    else:
        assert result['reason_code'] == 'multiple_supported_objects'
        assert 'target_camera_m' not in result


def test_continuous_depth_cannot_group_two_objects_beyond_existing_measured_size(tmp_path):
    from g1_move.conveyor_real_anygrasp import _read_target_region
    path = snapshot(tmp_path/'snapshot')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    rgb[215:261, 327:373] = [255, 255, 0]
    rgb[215:261, 324:327] = [200, 200, 200]
    depth[215:261, 324:373] = 650  # Touching/connected equal-height surfaces remain two objects.
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    result = _read_target_region(path, live_fast=True)
    assert result['status'] == 'waiting'
    assert result['reason_code'] == 'multiple_supported_objects'
    assert result['fragment_grouping'][0]['reason'] == 'combined_footprint_exceeds_existing_object_size'


@pytest.mark.parametrize('kind,stage,code', [
    ('no_color', 'color_segmentation', 'no_color_component'),
    ('no_depth', 'depth', 'insufficient_color_depth'),
    ('no_support', 'support_association', 'insufficient_local_green_depth')])
def test_failed_target_observation_reports_the_actual_pipeline_stage(tmp_path, kind, stage, code):
    from g1_move.conveyor_real_anygrasp import _read_target_region
    path = snapshot(tmp_path/'snapshot')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    if kind == 'no_color':
        rgb[215:261, 278:324] = [180, 180, 180]
    elif kind == 'no_depth':
        depth[215:261, 278:324] = 0
    else:
        depth[np.all(rgb == [0, 170, 0], axis=2)] = 0
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    result = _read_target_region(path, live_fast=True)
    assert result['failure_stage'] == stage and result['reason_code'] == code
    assert result['status'] == 'waiting' and 'target_camera_m' not in result


def test_global_belt_shape_rejection_does_not_replace_independent_local_support_check(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module
    from g1_move import conveyor_real_camera
    detector = conveyor_real_camera._detector()
    def rejected(*args):
        report = detector(*args)
        report.update(status='not_found', reason='no_geometrically_valid_green_surface')
        for candidate in report['candidates']:
            candidate.update(accepted=False, reasons=['visible_metric_extent_insufficient_or_inconsistent', 'elongated_surface_not_observed'])
            candidate.pop('geometry', None)
        return report
    monkeypatch.setattr(conveyor_real_camera, '_detector', lambda: rejected)
    result = module.prepare_real_anygrasp(snapshot(tmp_path/'snapshot'), tmp_path/'job', camera_to_torso=np.eye(4))
    assert result['status'] == 'ready', result
    assert result['global_belt_evidence']['status'] == 'not_found'
    assert all(row['accepted'] is False for row in result['global_belt_evidence']['candidates'])
    assert result['region_observation']['support_basis'] == 'independent_target_local_green_depth_fit'


def test_strict_shadow_fitter_failure_does_not_gate_region_or_change_active_target(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module, conveyor_manual_cube
    capture = snapshot(tmp_path/'snapshot')
    before = module._read_target_region(capture, placement_roi=None)
    def unavailable():
        raise ValueError('strict template fitter rejected shadow')
    monkeypatch.setattr(conveyor_manual_cube, '_cube_module', unavailable)
    after = module._read_target_region(capture, placement_roi=None)
    assert after['region_observation']['cube_geometry_shadow']['status'] == 'unavailable'
    assert after['region_observation']['cube_geometry_shadow']['diagnostic_only'] is True
    for observation in (before, after):
        observation['region_observation'].pop('cube_geometry_shadow')
    np.testing.assert_array_equal(before.pop('_pixel_mask'), after.pop('_pixel_mask'))
    assert before == after
    result = module.prepare_real_anygrasp(capture, tmp_path/'job', camera_to_torso=np.eye(4))
    assert result['status'] == 'ready'
    assert result['observed_top_center_camera_m'] is None
    assert result['object_width_source'] == 'existing_measured_object_size_not_network_jaw_width'


def test_accepted_global_label_cannot_replace_actual_local_green_depth(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module, conveyor_real_camera
    path = snapshot(tmp_path/'snapshot')
    rgb = np.array(Image.open(path/'color.png')); depth = np.array(Image.open(path/'depth_raw.png'))
    import cv2
    report = conveyor_real_camera._detector()(rgb[:, :, ::-1].copy(), depth.astype(float)*.001,
                                               json.loads((path/'metadata.json').read_text())['color_intrinsics'])
    assert report['status'] == 'detected'
    monkeypatch.setattr(conveyor_real_camera, '_detector', lambda: lambda *args: report)
    # Multiple actual depth surfaces must not become a 100%-pure plane merely
    # because a cached/global report labelled some other geometry accepted.
    rows, cols = np.indices(depth.shape)
    green = np.all(rgb == [0,170,0], axis=2)
    depth[green] = np.where(((rows[green]//7+cols[green]//7)%2)==0, 680, 720)
    Image.fromarray(depth).save(path/'depth_raw.png')
    result = module.prepare_real_anygrasp(path, tmp_path/'job', camera_to_torso=np.eye(4))
    assert result['status'] == 'waiting'
    assert result['input_npz_path'] is None


def test_duplicate_global_fragments_cannot_make_one_local_plane_ambiguous(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module, conveyor_real_camera
    detector = conveyor_real_camera._detector()
    def two_supports(*args):
        report = detector(*args)
        other = copy.deepcopy(report['candidates'][0]); other['id'] = 2
        report['candidates'].append(other)
        report.update(status='ambiguous', reason='multiple_plausible_green_surfaces')
        return report
    monkeypatch.setattr(conveyor_real_camera, '_detector', lambda: two_supports)
    result = module.prepare_real_anygrasp(snapshot(tmp_path/'snapshot'), tmp_path/'job', camera_to_torso=np.eye(4))
    assert result['status'] == 'ready', result
    assert result['global_belt_evidence']['status'] == 'ambiguous'


@pytest.mark.parametrize('face_hue', [18, 20])
def test_conveyor_yellow_keeps_warm_face_in_prepared_and_live_target(tmp_path, face_hue):
    import cv2
    from g1_move import conveyor_real_anygrasp as module
    path = snapshot(tmp_path/'snapshot')
    rgb = np.asarray(Image.open(path/'color.png')).copy()
    # The observed yellow top has H=18..20, while its brighter front reaches
    # H=23. Losing the top would make the tracked centroid jump between faces.
    rgb[215:249, 278:324] = cv2.cvtColor(
        np.uint8([[[face_hue, 240, 180]]]), cv2.COLOR_HSV2RGB)[0, 0]
    rgb[249:261, 278:324] = cv2.cvtColor(
        np.uint8([[[23, 240, 180]]]), cv2.COLOR_HSV2RGB)[0, 0]
    Image.fromarray(rgb).save(path/'color.png')
    prepared = module.prepare_real_anygrasp(path, tmp_path/'job', camera_to_torso=np.eye(4))
    live = module._read_target_region(path, live_fast=True)
    assert prepared['status'] == live['status'] == 'ready'
    assert prepared['observed_object_pixel_bounds'] == live['pixel_bounds'] == [278, 215, 324, 261]
    np.testing.assert_allclose(prepared['observed_object_center_camera_m'], live['target_camera_m'])
    np.testing.assert_allclose(live['target_camera_m'], [-.021125, -.0027083333333333334, .65])


def test_live_fast_path_skips_only_global_shape_and_preserves_exact_local_result(tmp_path, monkeypatch):
    from g1_move import conveyor_real_anygrasp as module, conveyor_real_camera
    path = snapshot(tmp_path/'snapshot')
    full = module._read_target_region(path)
    assert full['status'] == 'ready'
    assert full['belt_evidence']['status'] == 'detected'
    monkeypatch.setattr(conveyor_real_camera, '_detector',
                        lambda: pytest.fail('live path repeated unrelated full-belt fitting'))
    local_plane = module._local_plane_fitter()
    local_calls = []
    def fit(points):
        local_calls.append(len(points))
        return local_plane(points)
    monkeypatch.setattr(module, '_local_plane_fitter', lambda: fit)
    fast = module._read_target_region(path, live_fast=True)
    assert local_calls and min(local_calls) >= 300
    assert fast['status'] == full['status']
    assert fast['belt_evidence']['status'] == 'not_evaluated'
    assert fast['belt_evidence']['global_shape_evaluated'] is False
    assert fast['belt_evidence']['limits'] == full['belt_evidence']['limits']
    assert fast['association_diagnostics'] == full['association_diagnostics']
    assert fast['target_camera_m'] == full['target_camera_m']
    assert fast['belt_normal_camera'] == full['belt_normal_camera']
    assert fast['support_plane_offset_m'] == full['support_plane_offset_m']
    np.testing.assert_array_equal(fast['_pixel_mask'], full['_pixel_mask'])


def test_prepare_live_fast_preserves_network_arrays_and_target_geometry(tmp_path):
    from g1_move import conveyor_real_anygrasp as module
    path = snapshot(tmp_path/'snapshot')
    full = module.prepare_real_anygrasp(path, tmp_path/'full', camera_to_torso=np.eye(4))
    fast = module.prepare_real_anygrasp(path, tmp_path/'fast', camera_to_torso=np.eye(4), live_fast=True)
    assert full['status'] == fast['status'] == 'ready'
    assert full['global_belt_evidence']['status'] == 'detected'
    assert fast['global_belt_evidence']['status'] == 'not_evaluated'
    for key in ('source_session', 'seq', 'sample_id', 'camera_serial', 'recognition_roi',
                'observed_object_center_camera_m', 'object_width_m', 'observed_object_pixel_bounds',
                'belt_normal_camera', 'support_plane_offset_m', 'T_torso_camera', 'mapping',
                'input_points', 'target_region_points'):
        assert full[key] == fast[key], key
    with np.load(full['input_npz_path'], allow_pickle=False) as a, np.load(fast['input_npz_path'], allow_pickle=False) as b:
        for key in ('points', 'colors', 'region'):
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize('live_fast', [False, True])
def test_prepare_cli_retains_full_diagnostics_unless_explicitly_fast(tmp_path, monkeypatch, capsys, live_fast):
    from g1_move import conveyor_real_anygrasp as module
    calls = []
    def prepare(source, output, **kwargs):
        calls.append((source, output, kwargs['live_fast']))
        return dict(status='waiting', reason='no target')
    monkeypatch.setattr(module, 'prepare_real_anygrasp', prepare)
    args = ['prepare', '--snapshot', str(tmp_path/'snapshot'), '--output-dir', str(tmp_path/'job')]
    assert module.main(args+(['--live-fast'] if live_fast else [])) == 0
    assert calls == [(tmp_path/'snapshot', tmp_path/'job', live_fast)]
    assert json.loads(capsys.readouterr().out)['status'] == 'waiting'


@pytest.mark.parametrize('kind', ['two_targets', 'outside_support', 'flat_yellow_mark',
                                  'mixed_green_depth', 'no_green_depth'])
def test_live_fast_path_keeps_target_uniqueness_and_original_local_depth_gates(tmp_path, kind):
    from g1_move import conveyor_real_anygrasp as module
    path = snapshot(tmp_path/'snapshot')
    rgb = np.array(Image.open(path/'color.png'))
    depth = np.array(Image.open(path/'depth_raw.png'))
    green = np.all(rgb == [0, 170, 0], axis=2)
    if kind == 'two_targets':
        rgb[215:261, 410:456] = [255, 255, 0]
        depth[215:261, 410:456] = 650
    elif kind == 'outside_support':
        rgb[215:261, 278:324] = [0, 170, 0]
        depth[215:261, 278:324] = 700
        rgb[215:261, 570:616] = [255, 255, 0]
        depth[215:261, 570:616] = 650
    elif kind == 'flat_yellow_mark':
        depth[215:261, 278:324] = 700
    elif kind == 'mixed_green_depth':
        rows, cols = np.indices(depth.shape)
        depth[green] = np.where(((rows[green]//7+cols[green]//7) % 2) == 0, 680, 720)
    else:
        depth[green] = 0
    Image.fromarray(rgb).save(path/'color.png')
    Image.fromarray(depth).save(path/'depth_raw.png')
    full = module._read_target_region(path)
    fast = module._read_target_region(path, live_fast=True)
    assert full['status'] == fast['status'] == 'waiting'
    assert full['association_diagnostics'] == fast['association_diagnostics']
    prepared = module.prepare_real_anygrasp(path, tmp_path/'fast_request',
                                           camera_to_torso=np.eye(4), live_fast=True)
    assert prepared['status'] == 'waiting' and prepared['input_npz_path'] is None
    assert prepared['segmentation_status']['association_diagnostics'] == full['association_diagnostics']


@pytest.mark.parametrize('intrinsic', [dict(fx=0.), dict(fx=float('nan')),
                                     dict(coeffs=[.01, 0., 0., 0., 0.])])
def test_live_fast_path_retains_original_camera_input_validation(tmp_path, intrinsic):
    from g1_move import conveyor_real_anygrasp as module
    path = snapshot(tmp_path/'snapshot')
    metadata = json.loads((path/'metadata.json').read_text())
    metadata['color_intrinsics'].update(intrinsic)
    frame = dict(metadata=metadata, color_bgr=np.array(Image.open(path/'color.png'))[:, :, ::-1].copy(),
                 depth_raw=np.array(Image.open(path/'depth_raw.png')).astype(np.uint16))
    full = module.observe_target_frame(frame)
    fast = module.observe_target_frame(frame, live_fast=True)
    assert full['status'] == fast['status'] == 'waiting'
    assert full['belt_evidence']['status'] == fast['belt_evidence']['status'] == 'invalid'
    assert full['belt_evidence']['reason'] == fast['belt_evidence']['reason']


def test_float32_maximum_jaw_width_is_normalized_without_losing_raw_value(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    raw_width = float(np.float32(.1))
    item = candidate(24.)
    item['width_m'] = raw_width
    result = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [item]),
        pose_mapping='taught_reference_se3', tilt_range_deg=(0., 25.))
    assert result['status'] == 'ready', result
    assert result['selected_candidate']['raw_width_m'] == raw_width
    assert result['selected_candidate']['width_m'] == .1
    assert result['candidate_parallel_jaw_width_m'] == .1
    assert result['selection_policy']['tilt_range_deg'] == [0., 25.]
    assert result['execution_allowed'] is False
    normalized_item = {**item, 'width_m': .1}
    reference = select_real_anygrasp_target(prepared['request_path'],
        network_file(prepared, [normalized_item]), pose_mapping='taught_reference_se3',
        tilt_range_deg=(0., 25.))
    assert result['tcp_target_torso'] == reference['tcp_target_torso']


@pytest.mark.parametrize('width', [.10000002, .101, 0., -.01, float('nan'), float('inf')])
def test_width_roundoff_fix_does_not_admit_invalid_or_actually_oversized_grasps(prepared, width):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    item = candidate(24.)
    item['width_m'] = width
    result = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [item]),
        pose_mapping='taught_reference_se3', tilt_range_deg=(0., 25.))
    assert result['status'] == 'blocked'
    if math.isfinite(width):
        assert result['candidate_rejections'][0]['reason'] == 'invalid_parallel_jaw_width'
    else:
        assert result['reason'] == 'nonfinite JSON'
    assert result['tcp_target_torso'] is None


def test_float32_width_fix_keeps_existing_downward_tilt_filter(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    item = candidate(26.)
    item['width_m'] = float(np.float32(.1))
    result = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, [item]),
        pose_mapping='taught_reference_se3', tilt_range_deg=(0., 25.))
    assert result['status'] == 'blocked'
    assert result['candidate_rejections'][0]['reason'] == 'candidate_outside_requested_downward_tilt'


def test_empty_selection_reports_filter_counts_instead_of_motion_planning_failure(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    wrong_tilt = candidate(35., score=.9)
    wrong_width = {**candidate(24., score=.8), 'width_m': .11}
    wrong_region = candidate(24., score=.7, offset=(.15, 0., 0.))
    result = select_real_anygrasp_target(prepared['request_path'],
        network_file(prepared, [wrong_tilt, wrong_width, wrong_region]),
        pose_mapping='taught_reference_se3', tilt_range_deg=(0., 25.))
    assert result['status'] == 'blocked' and result['tcp_target_torso'] is None
    assert result['failure_stage'] == 'candidate_selection'
    assert result['rejection_counts'] == {
        'candidate_outside_requested_downward_tilt': 1,
        'invalid_parallel_jaw_width': 1,
        'candidate_outside_same_frame_object_region': 1,
    }
    assert len(result['candidate_rejections']) == 3
    assert all(word in result['reason'] for word in ('候选筛选', '倾角', '宽度', '目标区域', '尚未进入运动规划'))
    assert result['execution_allowed'] is False


def test_empty_network_candidate_list_has_specific_selection_reason(prepared):
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    result = select_real_anygrasp_target(prepared['request_path'], network_file(prepared, []),
        pose_mapping='taught_reference_se3', tilt_range_deg=(0., 25.))
    assert result['status'] == 'blocked' and result['tcp_target_torso'] is None
    assert result['failure_stage'] == 'candidate_selection'
    assert result['rejection_counts'] == {} and result['candidate_rejections'] == []
    assert '网络未提供候选' in result['reason'] and '尚未进入运动规划' in result['reason']
