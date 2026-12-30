"""Offline contracts for an explicitly recorded AGV-frame TCP height/rotation."""
from copy import deepcopy
import importlib

import numpy as np
import pytest


def implementation():
    return importlib.import_module('g1_move.conveyor_taught_height')


def profile(**changes):
    value = dict(schema_version=1, enabled=True, frame_id='AGV_link',
                 tcp_link='left_grasp_tcp', height_m=.8,
                 rotation=np.eye(3).tolist(),
                 provenance=dict(source='synthetic_test_fixture'))
    value.update(changes)
    return value


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def candidate():
    return dict(id=10, position_m=[.4, .1, .7],
                rotation=rotation_y(.6).tolist(), metadata=dict(score=.9))


def test_rotation_change_preserves_network_grasp_point_when_height_is_unchanged():
    module = implementation()
    transform = np.eye(4)
    transform[:3, :3] = rotation_y(-.4)
    transform[:3, 3] = [.1, -.02, .03]
    old = candidate()
    # Derive the actual network grasp frame independently by inverting the
    # complete TCP transform, not by repeating the implementation's formula.
    old_tcp = np.eye(4)
    old_tcp[:3, :3], old_tcp[:3, 3] = old['rotation'], old['position_m']
    grasp = old_tcp @ np.linalg.inv(transform)
    taught_rotation = rotation_y(-.7)
    expected_tcp = grasp.copy()
    expected_tcp[:3, :3] = taught_rotation @ transform[:3, :3].T
    expected_tcp = expected_tcp @ transform
    record = profile(rotation=taught_rotation.tolist(), height_m=expected_tcp[2, 3])

    result = module.apply_taught_height([old], record, transform)[0]

    np.testing.assert_allclose(result['rotation'], taught_rotation, atol=1e-12)
    np.testing.assert_allclose(result['position_m'], expected_tcp[:3, 3], atol=1e-12)
    new_tcp = np.eye(4)
    new_tcp[:3, :3], new_tcp[:3, 3] = result['rotation'], result['position_m']
    np.testing.assert_allclose((new_tcp @ np.linalg.inv(transform))[:3, 3],
                               grasp[:3, 3], atol=1e-12)
    assert np.linalg.norm(np.asarray(result['position_m'])-old['position_m']) > .01


def test_height_is_exact_and_xy_still_tracks_the_same_network_grasp_point():
    module = implementation()
    transform = np.eye(4)
    transform[:3, 3] = [.12, -.04, .02]
    old = candidate()
    record = profile(height_m=.812)
    result = module.apply_taught_height([old], record, transform)[0]
    old_grasp = np.asarray(old['position_m'])-np.asarray(old['rotation'])@transform[:3, 3]
    new_grasp = result['position_m']-result['rotation']@transform[:3, 3]
    np.testing.assert_allclose(new_grasp[:2], old_grasp[:2], atol=1e-12)
    assert result['position_m'][2] == .812


def test_application_copies_candidates_profile_and_transform_without_mutation():
    module = implementation()
    rows, record, transform = [candidate()], profile(), np.eye(4)
    original_rows, original_record = deepcopy(rows), deepcopy(record)
    original_transform = transform.copy()
    result = module.apply_taught_height(rows, record, transform)
    assert rows == original_rows
    assert record == original_record
    np.testing.assert_array_equal(transform, original_transform)
    result[0]['metadata']['score'] = 0.
    result[0]['position_m'][0] = 100.
    result[0]['rotation'][0, 0] = 100.
    assert rows == original_rows
    assert record == original_record


def test_unconfigured_mode_needs_no_transform_and_keeps_all_candidate_values():
    module = implementation()
    rows = [candidate()]
    result = module.apply_taught_height(rows, None, None)
    assert result == rows
    assert result is not rows and result[0] is not rows[0]
    assert module.validate_profile(None) is None


def test_valid_profile_is_returned_as_an_independent_record():
    record = profile()
    result = implementation().validate_profile(record)
    assert result == record
    result['rotation'][0][0] = 100.
    result['provenance']['source'] = 'changed'
    assert record['rotation'][0][0] == 1.
    assert record['provenance']['source'] == 'synthetic_test_fixture'


@pytest.mark.parametrize('key,value', [
    ('schema_version', 2), ('schema_version', True), ('enabled', False),
    ('enabled', 1), ('frame_id', 'torso_link'), ('tcp_link', 'left_h1_grasp_center'),
    ('height_m', float('nan')), ('height_m', float('inf')),
    ('height_m', True), ('height_m', '.8'), ('rotation', np.eye(4).tolist()),
    ('rotation', np.diag([1., 1., -1.]).tolist()),
    ('rotation', [[1., .1, 0.], [0., 1., 0.], [0., 0., 1.]]),
    ('rotation', [[float('nan'), 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
    ('provenance', {}), ('provenance', None),
    ('provenance', {'source': ''}), ('provenance', {'source': '  '}),
])
def test_invalid_record_is_rejected_instead_of_silently_enabling(key, value):
    module = implementation()
    record = profile(**{key: value})
    with pytest.raises(ValueError):
        module.validate_profile(record)
    with pytest.raises(ValueError):
        module.apply_taught_height([candidate()], record, np.eye(4))


@pytest.mark.parametrize('key', [
    'schema_version', 'enabled', 'frame_id', 'tcp_link', 'height_m', 'rotation', 'provenance'])
def test_incomplete_record_has_no_default_activation_or_pose(key):
    record = profile()
    del record[key]
    with pytest.raises(ValueError):
        implementation().validate_profile(record)


@pytest.mark.parametrize('transform', [
    None, np.eye(3), np.zeros((4, 4)),
    np.diag([1., -1., 1., 1.]),
    [[1., 0., 0., float('inf')], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]],
])
def test_active_mapping_rejects_invalid_tool_transform(transform):
    with pytest.raises(ValueError):
        implementation().apply_taught_height([candidate()], profile(), transform)


def test_fixed_height_projection_keeps_xy_and_does_not_mutate_the_locked_point():
    module = implementation()
    point = np.array([.4, .1, .7])
    projected = module.project_fixed_height(point, profile(height_m=.83))
    np.testing.assert_array_equal(projected, [.4, .1, .83])
    np.testing.assert_array_equal(point, [.4, .1, .7])
    projected[0] = 9.
    np.testing.assert_array_equal(point, [.4, .1, .7])
    np.testing.assert_array_equal(module.project_fixed_height(point, None), point)


@pytest.mark.parametrize('point', [[.4, .1], [.4, .1, float('nan')]])
def test_fixed_height_projection_rejects_invalid_positions(point):
    with pytest.raises(ValueError):
        implementation().project_fixed_height(point, profile())
