from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_cube_localization import (
    CUBE_MODE, NETWORK_MODE, LocalizationUnavailable, apply_cube_targets,
    camera_center, localization_mode, validate_profile,
)


def observation():
    identity = dict(source_session='camera-session', camera_serial='serial-1', seq=17)
    return dict(identity, status='ready', sample_id='camera-session:17',
        observed_object_center_camera_m=[.2, -.1, 1.2],
        T_torso_camera=np.eye(4).tolist(), object_width_m=.05,
        recognition_roi=dict(roi=None, image_size=None, camera_serial=None, revision=0),
        region_observation=dict(accepted=True, cube_geometry_shadow=dict(identity,
            status='available', frame_id='color_optical_frame',
            position_definition='cube_geometric_center_shadow_not_active_target',
            full_footprint_within_observed_hull=True,
            geometric_center_camera_m=[.21, -.12, 1.19])))


def setup_context():
    request = observation()
    config = dict(conveyor_grasp_bias_frame='AGV_link',
        conveyor_grasp_base_forward_offset_m=-.0155,
        conveyor_grasp_base_left_offset_m=.04, conveyor_grasp_upward_offset_m=.02,
        lift_reference_m=.14930255792114622)
    taught = dict(height_m=.815, rotation=np.eye(3).tolist())
    tool = np.eye(4)
    tool[:3, 3] = [.03, -.02, .1]
    profile = dict(schema_version=1, kind=CUBE_MODE, experimental=True,
        physical_calibration_verified=False, frame_id='AGV_link', tcp_link='left_grasp_tcp',
        center_definition='cube_geometric_center',
        offset_semantics='total_tcp_minus_cube_center_includes_existing_bias',
        offset_agv_xy_m=[.00934, .01770],
        context=dict(taught_profile=deepcopy(taught), bias_frame='AGV_link',
            bias_agv_m=[-.0155, .04, .02], camera_serial='serial-1',
            T_torso_camera=deepcopy(request['T_torso_camera']),
            recognition_roi=deepcopy(request['recognition_roi']), object_width_m=.05,
            lift_reference_m=config['lift_reference_m'], T_grasp_tcp=tool.tolist()),
        provenance=dict(source='historical_target_distribution_not_physical_calibration'))
    target = dict(mapping=dict(T_grasp_tcp_derived=tool.tolist()))
    return profile, config, taught, request, target


def validate(args):
    profile, config, taught, request, target = args
    return validate_profile(profile, config=config, taught_profile=taught,
                            request=request, target=target)


def test_mode_defaults_and_explicit_modes():
    assert localization_mode({}) == NETWORK_MODE
    for mode in (CUBE_MODE, NETWORK_MODE):
        assert localization_mode({'conveyor_localization_mode': mode}) == mode


@pytest.mark.parametrize('mode', [None, True, 1, '', 'cube', {}, []])
def test_unknown_mode_is_not_silently_replaced(mode):
    with pytest.raises(LocalizationUnavailable) as error:
        localization_mode({'conveyor_localization_mode': mode})
    assert error.value.reason == error.value.reason_code == 'unsupported_localization_mode'


def test_network_retains_request_and_lightweight_measurement_contract():
    np.testing.assert_array_equal(camera_center(observation(), NETWORK_MODE), [.2, -.1, 1.2])
    np.testing.assert_array_equal(camera_center({'measurement': {'target_camera_m': [1., 2., 3.]}},
                                               NETWORK_MODE), [1., 2., 3.])
    np.testing.assert_array_equal(camera_center({'target_camera_m': [1., 2., 3.]}, NETWORK_MODE),
                                  [1., 2., 3.])
    # Legacy readiness/identity remain upstream concerns, without a new gate.
    np.testing.assert_array_equal(camera_center({'status': 'old',
        'observed_object_center_camera_m': [.2, -.1, 1.2]}, NETWORK_MODE), [.2, -.1, 1.2])


def test_cube_uses_geometry_not_visible_centroid_and_returns_detached_value():
    request = observation()
    before = deepcopy(request)
    center = camera_center(request, CUBE_MODE, identity=request)
    np.testing.assert_array_equal(center, [.21, -.12, 1.19])
    center[:] = 9.
    assert request == before


def test_cube_packet_measurement_region_and_confirmation_only_request():
    packet = observation()
    region = packet.pop('region_observation')
    packet['measurement'] = dict(target_camera_m=[4., 5., 6.], region_observation=region)
    np.testing.assert_array_equal(camera_center(packet, CUBE_MODE), [.21, -.12, 1.19])
    packet.update(status='observed_only', execution_allowed=False,
                  source_mode='continuous_target_confirmation_only')
    np.testing.assert_array_equal(camera_center(packet, CUBE_MODE), [.21, -.12, 1.19])
    assert packet['execution_allowed'] is False


@pytest.mark.parametrize('field,value', [
    ('execution_allowed', True), ('execution_allowed', 0),
    ('source_mode', 'grasp'), ('status', 'unavailable'),
])
def test_confirmation_only_exception_is_narrow(field, value):
    request = observation()
    request.update(status='observed_only', execution_allowed=False,
                   source_mode='continuous_target_confirmation_only')
    request[field] = value
    with pytest.raises(LocalizationUnavailable, match='ready'):
        camera_center(request, CUBE_MODE)


@pytest.mark.parametrize('field,value', [('seq', 18), ('source_session', 'other'),
                                        ('camera_serial', 'other')])
def test_identity_mismatches_never_fall_back(field, value):
    request = observation()
    request['region_observation']['cube_geometry_shadow'][field] = value
    with pytest.raises(LocalizationUnavailable) as error:
        camera_center(request, CUBE_MODE)
    assert error.value.reason == 'geometry_frame_identity_mismatch'
    request = observation()
    metadata = dict(request, **{field: value})
    metadata.pop('sample_id')
    with pytest.raises(LocalizationUnavailable) as error:
        camera_center(request, CUBE_MODE, identity=metadata)
    assert error.value.reason == 'frame_identity_mismatch'


@pytest.mark.parametrize('location,field,value', [
    ('observation', 'source_session', ''), ('observation', 'camera_serial', None),
    ('observation', 'seq', True), ('observation', 'seq', -1),
    ('observation', 'sample_id', 'another:17'), ('observation', 'status', 'unavailable'),
    ('region', 'accepted', False), ('region', 'cube_geometry_shadow', None),
    ('geometry', 'seq', None), ('geometry', 'status', 'unavailable'),
    ('geometry', 'full_footprint_within_observed_hull', False),
    ('geometry', 'frame_id', 'AGV_link'),
    ('geometry', 'position_definition', 'visible_point_cloud_centroid'),
    ('geometry', 'geometric_center_camera_m', [0., 0., 0.]),
    ('geometry', 'geometric_center_camera_m', [0., 0., -1.]),
    ('geometry', 'geometric_center_camera_m', [0., np.nan, 1.]),
    ('geometry', 'geometric_center_camera_m', ['0', '0', '1']),
    ('geometry', 'geometric_center_camera_m', [1., 2.]),
])
def test_missing_or_invalid_cube_evidence_fails_despite_valid_visible_centroid(location, field, value):
    request = observation()
    container = request if location == 'observation' else request['region_observation']
    if location == 'geometry':
        container = container['cube_geometry_shadow']
    container[field] = value
    with pytest.raises(LocalizationUnavailable):
        camera_center(request, CUBE_MODE, identity=observation())


def test_valid_profile_is_detached_and_ignores_legacy_bias_scalars():
    args = setup_context()
    args[1].update(conveyor_grasp_camera_right_offset_m=.6,
                   conveyor_grasp_robot_left_offset_m=.8,
                   conveyor_grasp_robot_forward_offset_m=.9)
    result = validate(args)
    assert result == args[0]
    result['context']['taught_profile']['height_m'] = 99.
    assert args[0]['context']['taught_profile']['height_m'] == .815


def sorting_context(color, width):
    args = setup_context()
    profile, _, _, request, target = args
    profile['context'].update(object_width_m=.0495,
        object_widths_by_color_m={'yellow': .0495, 'green': .0500})
    request.update(object_color=color, object_width_m=width,
        object_width_source='existing_measured_object_size_not_network_jaw_width')
    target.update(object_color=color, object_width_m=width,
                  candidate_parallel_jaw_width_m=.10)
    return args


@pytest.mark.parametrize('color,width', [('yellow', .0495), ('green', .0500)])
def test_color_bound_width_accepts_registered_edge_with_same_tcp_offset(color, width):
    args = sorting_context(color, width)
    result = validate(args)
    assert result['offset_agv_xy_m'] == args[0]['offset_agv_xy_m']


def test_deployed_localization_profile_matches_measured_green_cube():
    config = Path(__file__).resolve().parents[1]/'config'
    context = json.loads((config/'conveyor_cube_localization.json').read_text())['context']
    measured = json.loads((config/'conveyor_cube_measurements.json').read_text())['measured_cube_edges_m']
    assert context['object_widths_by_color_m']['green'] == measured['green']
    assert context['object_widths_by_color_m']['yellow'] == context['object_width_m']


@pytest.mark.parametrize('color,width', [
    ('green', .0495), ('yellow', .0500), ('green', .051), ('red', .0495),
])
def test_each_color_needs_its_own_registered_width(color, width):
    with pytest.raises(LocalizationUnavailable):
        validate(sorting_context(color, width))


@pytest.mark.parametrize('source', [None, 'nominal_green_cube_size_unverified_not_network_jaw_width'])
def test_green_nominal_width_cannot_stand_in_for_the_registered_measurement(source):
    args = sorting_context('green', .0500)
    if source is None:
        del args[3]['object_width_source']
    else:
        args[3]['object_width_source'] = source
    with pytest.raises(LocalizationUnavailable):
        validate(args)


@pytest.mark.parametrize('field,value', [('object_color', 'yellow'), ('object_width_m', .0495)])
def test_target_must_agree_with_confirmed_green_request(field, value):
    args = sorting_context('green', .0500)
    args[4][field] = value
    with pytest.raises(LocalizationUnavailable):
        validate(args)


def test_legacy_colorless_record_still_uses_original_reference_width():
    args = sorting_context('yellow', .0495)
    del args[3]['object_color'], args[3]['object_width_source']
    args[4].pop('object_color')
    args[4].pop('object_width_m')
    validate(args)
    args[3]['object_width_m'] = .0500
    with pytest.raises(LocalizationUnavailable):
        validate(args)


def test_session_and_boot_are_not_persistent_profile_bindings():
    args = setup_context()
    args[0]['context']['source_session'] = 'old-session'
    args[0]['context']['boot_id'] = 'old-boot'
    args[3]['source_session'] = 'new-session'
    args[1]['lift_reference_source'] = dict(boot_id='new-boot', current_boot_verified=True)
    validate(args)


def test_lift_reference_accepts_current_boot_repeatability_without_rebinding_profile():
    args = setup_context()
    args[1]['lift_reference_m'] = .14925001371508037  # 2026-11-16 validated raise15
    original_profile = deepcopy(args[0])
    assert validate(args) == original_profile
    assert args[0] == original_profile


@pytest.mark.parametrize('delta_m', [-.0006, .0006])
def test_lift_reference_still_rejects_a_changed_work_height(delta_m):
    args = setup_context()
    args[1]['lift_reference_m'] += delta_m
    with pytest.raises(LocalizationUnavailable) as error:
        validate(args)
    assert error.value.reason == 'profile_lift_reference_mismatch'


def test_tool_transform_can_be_checked_after_network_inference():
    profile, config, taught, request, _ = setup_context()
    validate_profile(profile, config=config, taught_profile=taught, request=request)


@pytest.mark.parametrize('field,value', [
    ('schema_version', True), ('schema_version', 2), ('kind', NETWORK_MODE),
    ('experimental', False), ('physical_calibration_verified', True),
    ('frame_id', 'torso_link'), ('tcp_link', 'right_grasp_tcp'),
    ('center_definition', 'visible_point_cloud_centroid'),
    ('offset_semantics', 'add_bias_again'), ('offset_agv_xy_m', [np.nan, 0.]),
    ('offset_agv_xy_m', [0., 0., 0.]), ('offset_agv_xy_m', [True, False]),
    ('context', None),
])
def test_invalid_profile_header_rejected(field, value):
    args = setup_context()
    args[0][field] = value
    with pytest.raises(LocalizationUnavailable):
        validate(args)


@pytest.mark.parametrize('binding', [
    'taught_height', 'taught_rotation', 'bias_frame', 'bias', 'camera', 'mount',
    'roi', 'width', 'lift', 'tool',
])
def test_profile_must_match_each_current_context(binding):
    args = setup_context()
    _, config, taught, request, target = args
    if binding == 'taught_height':
        taught['height_m'] += .001
    elif binding == 'taught_rotation':
        taught['rotation'] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    elif binding == 'bias_frame':
        config['conveyor_grasp_bias_frame'] = 'capture_torso'
    elif binding == 'bias':
        config['conveyor_grasp_base_left_offset_m'] += .001
    elif binding == 'camera':
        request['camera_serial'] = 'different-camera'
    elif binding == 'mount':
        request['T_torso_camera'][0][3] = .01
    elif binding == 'roi':
        request['recognition_roi']['revision'] += 1
    elif binding == 'width':
        request['object_width_m'] += .001
    elif binding == 'lift':
        config['lift_reference_m'] += .001
    else:
        target['mapping']['T_grasp_tcp_derived'][1][3] += .001
    with pytest.raises(LocalizationUnavailable) as error:
        validate(args)
    assert 'mismatch' in error.value.reason


@pytest.mark.parametrize('bad', [None, np.nan, np.inf, True, '0.15'])
def test_nonfinite_or_malformed_context_is_rejected(bad):
    args = setup_context()
    args[1]['lift_reference_m'] = bad
    with pytest.raises(LocalizationUnavailable):
        validate(args)


def test_missing_context_is_not_filled_from_live_request():
    for key in setup_context()[0]['context']:
        args = setup_context()
        del args[0]['context'][key]
        with pytest.raises(LocalizationUnavailable):
            validate(args)


def test_invalid_rotations_and_transforms_are_rejected():
    args = setup_context()
    args[0]['context']['taught_profile']['rotation'][0][0] = 2.
    with pytest.raises(LocalizationUnavailable):
        validate(args)
    args = setup_context()
    args[0]['context']['T_torso_camera'][3][0] = .1
    with pytest.raises(LocalizationUnavailable):
        validate(args)
    args = setup_context()
    args[0]['context']['T_grasp_tcp'][0][0] = -1.
    with pytest.raises(LocalizationUnavailable):
        validate(args)


def test_cube_target_xy_replacement_does_not_repeat_bias_or_change_pose_order_or_data():
    profile = validate(setup_context())
    rotation = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    candidates = [
        dict(id=4, rank=.1, position_m=[.7, -.1, .815], rotation=rotation,
             diagnostics={'raw_origin': [10., 20., 30.]}, bias_already_applied=True),
        dict(id=2, rank=.9, position_m=np.array([-.4, .8, .816]),
             rotation=np.asarray(rotation), extra={'untouched': True}),
    ]
    before = deepcopy(candidates)
    result = apply_cube_targets(candidates, [.5, -.1, .1], profile)
    assert [row['id'] for row in result] == [4, 2]
    for old, new in zip(before, result):
        np.testing.assert_allclose(new['position_m'][:2], [.50934, -.08230])
        assert new['position_m'][2] == old['position_m'][2]
        np.testing.assert_array_equal(new['rotation'], old['rotation'])
        assert new.keys() == old.keys()
    assert result[0]['diagnostics'] == before[0]['diagnostics']
    assert isinstance(result[1]['position_m'], np.ndarray)
    np.testing.assert_array_equal(candidates[1]['position_m'], before[1]['position_m'])
    assert candidates[0] == before[0]
    result[0]['diagnostics']['raw_origin'][0] = -99.
    assert candidates[0] == before[0]
    # Repeating this idempotent replacement never adds the configured bias twice.
    again = apply_cube_targets(result, [.5, -.1, .1], profile)
    for row, repeated in zip(result, again):
        np.testing.assert_array_equal(row['position_m'], repeated['position_m'])


@pytest.mark.parametrize('center', [[np.nan, 0., 1.], [0., 1.], ['0', '1', '2']])
def test_invalid_agv_center_rejected(center):
    with pytest.raises(LocalizationUnavailable):
        apply_cube_targets([], center, setup_context()[0])


def test_invalid_candidate_data_rejected_before_target_can_be_returned():
    candidate = dict(position_m=[.1, .2, .815], rotation=np.eye(3).tolist())
    for field, bad in [('position_m', [np.nan, 0., 1.]), ('rotation', np.ones((3, 3)))]:
        row = dict(candidate, **{field: bad})
        with pytest.raises(LocalizationUnavailable):
            apply_cube_targets([row], [.1, .2, .3], setup_context()[0])
