"""Observable local support and same-frame recovery, independent of hardware."""
from copy import deepcopy
import numpy as np
import pytest

from g1_move.vision_detail_support import refine_objects


INTRINSICS = {'fx': 600., 'fy': 600., 'ppx': 320., 'ppy': 240.}


def block(center=(0., 0.), bottom=.025, size=.05):
    xy = np.arange(-size/2, size/2 + .0001, .002)
    xx, yy = np.meshgrid(xy, xy)
    top = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, bottom+size)]
    z = np.arange(bottom, bottom+size, .002)
    aa, zz = np.meshgrid(xy, z)
    side = np.c_[aa.ravel(), np.full(aa.size, -size/2), zz.ravel()]
    result = np.r_[top, side]
    result[:, :2] += center
    return result


def table(center=(0., 0.), height=0.):
    axis = np.arange(-.105, .1051, .003)
    xx, yy = np.meshgrid(axis, axis)
    result = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, height)]
    result[:, :2] += center
    return result


def run(points, seeds):
    return refine_objects(points, seeds, np.eye(4), INTRINSICS, (480, 640), [0, 0, 640, 480])


def obj(points, name='target'):
    return {'id': name, 'points_torso': points[::3].tolist(), 'size': [.07, .07, .07],
            'center': [0., 0., .05], 'box': {'name': name}}


def test_dense_recovery_preserves_ids_input_and_only_real_source_points():
    from scipy.spatial import cKDTree
    observed = block(); raw = np.r_[observed, table()]
    objects = [obj(observed)]; before = deepcopy(objects); raw_before = raw.copy()
    output = run(raw, objects)[0]
    assert objects == before
    np.testing.assert_array_equal(raw, raw_before)
    assert output['id'] == 'target'
    assert output['size'] == objects[0]['size']  # Never reuse inflated box as measurement.
    assert len(output['points_torso']) > len(objects[0]['points_torso'])
    assert np.max(cKDTree(raw).query(output['points_torso'])[0]) == 0
    assert output['refinement']['missing_surfaces_filled'] is False
    assert output['support_context']['candidate_count'] == 1
    assert abs(output['support_plane']['offset_m']) < 1e-6


def test_two_local_support_heights_can_coexist_in_one_frame():
    a, b = block(), block((.35, 0), bottom=.125)
    raw = np.r_[a, b, table(), table((.35, 0), height=.1)]
    results = run(raw, [obj(a, 'first'), obj(b, 'second')])
    assert [r['support_context']['candidate_count'] for r in results] == [1, 1]
    assert abs(results[0]['support_plane']['offset_m']) < 1e-6
    assert abs(results[1]['support_plane']['offset_m'] + .1) < 1e-6
    assert not set(map(tuple, results[0]['points_torso'])) & set(map(tuple, results[1]['points_torso']))


def test_two_genuine_interleaved_local_levels_remain_ambiguous():
    surface = table()
    # Interleaved patches of distinct levels surround the same object. Both
    # have spatial support; neither is discarded merely because it is smaller.
    cells = np.floor((surface[:, :2] + .11) / .018).astype(int)
    surface[(cells.sum(axis=1) % 2) == 0, 2] = .02
    observed = block(bottom=.04)
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_plane'] is None
    assert result['support_context']['candidate_count'] == 2
    assert result['refinement']['support_reason'] == 'local_support_ambiguous'


def test_one_sided_raised_strip_is_not_second_support_under_target():
    surface = table()
    surface[surface[:, 0] < -.06, 2] = .02
    observed = block(bottom=.04)
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_context']['candidate_count'] == 1
    assert abs(result['support_plane']['offset_m']) < .001


def test_one_sided_surface_alone_cannot_establish_support():
    observed = block()
    surface = table(); surface = surface[surface[:, 0] < -.04]
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_plane'] is None
    assert result['support_context']['candidate_count'] == 0


def test_no_table_does_not_invent_support_or_missing_side_points():
    observed = block(); observed = observed[observed[:, 0] < 0]
    result = run(observed, [obj(observed)])[0]
    assert result['support_plane'] is None
    assert np.max(result['points_torso'][:, 0]) < 0
    assert result['refinement']['support_reason'] == 'local_support_points_insufficient'


def test_noisy_single_support_is_not_artificially_split():
    rng = np.random.default_rng(9)
    surface = table(); surface[:, 2] += rng.normal(0, .0014, len(surface))
    observed = block()
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_context']['candidate_count'] == 1
    assert result['support_plane']['rmse_m'] < .002


def test_empty_and_invalid_inputs_are_explicit():
    assert run(np.empty((0, 3)), []) == []
    result = run(np.empty((0, 3)), [{'id': 'empty', 'points_torso': np.empty((0, 3))}])[0]
    assert result['support_plane'] is None
    assert result['refinement']['support_reason'] == 'empty_object'
    with pytest.raises(ValueError, match='finite Nx3'):
        run(np.array([[np.nan, 0, 0]]), [])


@pytest.mark.parametrize('gap', [.008, .010, .012, .015, .020])
@pytest.mark.parametrize('angle', [0., np.pi/4, np.pi/2])
def test_adjacent_level_surfaces_do_not_become_one_fictitious_tilted_plane(gap, angle):
    surface = table()
    normal_xy = np.array([np.cos(angle), np.sin(angle)])
    surface[surface[:, :2] @ normal_xy > 0, 2] = gap
    observed = block(bottom=.03)
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_plane'] is None
    # Either separate levels or insufficient observation is honest; a unique
    # diagonal plane bridging the step would fabricate the object's height.
    assert result['support_context']['candidate_count'] != 1


@pytest.mark.parametrize('gap', [.008, .012, .020])
def test_sensor_noise_does_not_hide_a_real_adjacent_step(gap):
    surface = table()
    surface[surface[:, 0] > 0, 2] = gap
    surface[:, 2] += np.random.default_rng(71).normal(0, .001, len(surface))
    observed = block(bottom=.03)
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_plane'] is None
    assert result['support_context']['candidate_count'] != 1


@pytest.mark.parametrize('slopes', [[.14, 0.], [.08, -.1], [0., 0.]])
def test_genuinely_continuous_tilted_surface_remains_supported(slopes):
    surface = table()
    surface[:, 2] = surface[:, :2] @ slopes
    surface[:, 2] += np.random.default_rng(31).normal(0, .001, len(surface))
    observed = block(bottom=.04)
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_context']['candidate_count'] == 1
    expected = np.array([-slopes[0], -slopes[1], 1.])
    expected /= np.linalg.norm(expected)
    assert np.dot(result['support_plane']['normal_torso'], expected) > .999
    assert result['refinement']['patch_consistency']['consistent']


def test_step_rejection_explains_independent_region_height_inconsistency():
    surface = table(); surface[surface[:, 0] > 0, 2] = .02
    observed = block(bottom=.03)
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['refinement']['support_reason'] == 'local_support_discontinuous'
    rejected = result['refinement']['rejected_inconsistent_surfaces']
    assert any(item['maximum_inconsistent_gap_mm'] > 15 for item in rejected)


@pytest.mark.parametrize('boundary', [-.020, .020])
def test_support_must_cover_observed_footprint_not_only_object_center(boundary):
    surface = table(); surface[surface[:, 0] > boundary, 2] = .020
    observed = block(bottom=.03)
    result = run(np.r_[observed, surface], [obj(observed)])[0]
    assert result['support_plane'] is None
    assert result['support_context']['candidate_count'] != 1
