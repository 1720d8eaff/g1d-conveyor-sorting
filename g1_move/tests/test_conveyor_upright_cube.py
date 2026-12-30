"""Offline tests for the supported, known-size cube after a rejected tilt fit."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_cube_shadow import cube_geometry_shadow
from g1_move.conveyor_manual_cube import _cube_module
from g1_move.conveyor_upright_cube import fit_upright_cube


EDGE = .0495
CENTER_XY = np.array([.023, -.016])


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[2] / "G1D_Grasp_Project/config/cube_grasp.json"
    return json.loads(path.read_text())


def observed_cube(*, omit_corner=False, yaw_deg=28., vertical_offset=0.):
    # Two adjacent vertical faces remain visible when depth is missing on a
    # far corner of the top. The sampling density differs across faces.
    axis = np.linspace(-EDGE / 2, EDGE / 2, 39)
    x, y = np.meshgrid(axis, axis)
    top = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, EDGE)])
    if omit_corner:
        top = top[(top[:, 0] < .010) | (top[:, 1] < .008)]
    u, z = np.meshgrid(axis, np.linspace(.009, EDGE - .001, 16))
    outer = np.full(u.size, -EDGE / 2)
    side_x = np.column_stack([outer, u.ravel(), z.ravel()])
    side_y = np.column_stack([u.ravel(), outer, z.ravel()])
    points = np.vstack([top, side_x, side_y])
    theta = np.deg2rad(yaw_deg)
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
    points[:, :2] = points[:, :2] @ rotation.T + CENTER_XY
    points[:, 2] += vertical_offset
    return points


def observation(points, config, green_x_min=-.14):
    gx, gy = np.meshgrid(np.linspace(green_x_min, .14, 51),
                         np.linspace(-.14, .14, 51))
    support = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    return dict(target_points=points, support_points=support,
                normal=np.array([0., 0., 1.]), plane_offset=0.,
                visible_centroid=points.mean(axis=0), color="yellow", config=config)


def cube_with_corrupt_depth_at_edges():
    points = observed_cube(yaw_deg=0.)
    # A coherent bias on the outside bands tilts the legacy least-squares
    # fit while the center of the top and the vertical side faces still agree.
    top = points[:, 2] == EDGE
    x = points[:, 0] - CENTER_XY[0]
    points[top & (x > .014), 2] += .0034
    points[top & (x < -.014), 2] -= .0034
    return points


def test_recovers_metric_center_from_rotated_cube_with_missing_top_corner(config):
    points = observed_cube(omit_corner=True)
    rng = np.random.default_rng(427)
    points += rng.normal(0., .00045, points.shape)
    for samples in (points, rng.permutation(points)):
        fit = fit_upright_cube(samples, edge_m=EDGE, config=config)
        np.testing.assert_allclose(fit["center_m"], [*CENTER_XY, EDGE / 2], atol=.002)


def test_constrained_fit_enters_common_support_checks(config):
    points = cube_with_corrupt_depth_at_edges()
    result = cube_geometry_shadow(**observation(points, config))
    assert result["status"] == "available", result
    assert result["upright_square_retry"] is True
    assert result["full_footprint_within_observed_hull"]
    np.testing.assert_allclose(result["geometric_center_camera_m"],
                               [*CENTER_XY, EDGE / 2], atol=.002)

    # The center is outside the observed belt even though the cube depth is
    # equally good. A fitted cube alone must not become a localization.
    unsupported = cube_geometry_shadow(**observation(points, config, green_x_min=.060))
    assert unsupported["status"] == "unavailable"
    assert unsupported["geometric_center_camera_m"] is None


def test_tilt_retry_uses_the_measured_edge_of_this_color(config):
    args = observation(cube_with_corrupt_depth_at_edges(), config)
    args["color"] = "green"
    args["config"]["measured_cube_edges_m"].pop("green", None)
    result = cube_geometry_shadow(**args)
    assert result["status"] == "unavailable"
    assert result["geometric_center_camera_m"] is None


def test_accepted_legacy_frame_keeps_original_estimate_exactly(config):
    # A small systematic height bias is deliberately present. A forced
    # known-height template would change z despite the successful legacy fit.
    args = observation(observed_cube(vertical_offset=.002), config)
    result = cube_geometry_shadow(**args)
    assert result["status"] == "available", result
    transform = np.asarray(result["T_camera_fit_frame"])
    local = (args["target_points"] - transform[:3, 3]) @ transform[:3, :3]
    reference = _cube_module().fit_cube(local, "yellow", config, dict(work_table=dict(
        top_z_m=0., center_xyz_m=[0., 0., -.005], size_xyz_m=[.4, .4, .01], yaw_rad=0.)))
    assert result["fit"] == reference


def test_plausible_height_strip_cannot_locate_cube_center(config):
    # A strip can slide across a 49.5 mm square and fit equally well. There
    # are plenty of level points, but neither short-axis boundary is observed.
    x, y = np.meshgrid(np.linspace(-.023, .023, 70), np.linspace(-.008, .008, 30))
    strip = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, EDGE)])
    with pytest.raises(ValueError):
        fit_upright_cube(strip, edge_m=EDGE, config=config)


def test_wrong_observed_height_is_not_replaced_by_expected_height(config):
    with pytest.raises(ValueError):
        fit_upright_cube(observed_cube(vertical_offset=.014), edge_m=EDGE, config=config)


def test_cube_physically_tilted_about_its_bottom_edge_is_rejected(config):
    points = observed_cube(yaw_deg=0.)
    radians = np.deg2rad(12.)
    # Pivot along one bottom edge, retaining the contact with the belt.
    pivot = np.array([CENTER_XY[0] + EDGE / 2, CENTER_XY[1], 0.])
    rotation = np.array([[np.cos(radians), 0., np.sin(radians)],
                         [0., 1., 0.],
                         [-np.sin(radians), 0., np.cos(radians)]])
    tilted = (points - pivot) @ rotation.T + pivot
    tilted[:, 2] += .0015 * np.sin(280 * (points[:, 1] - CENTER_XY[1]))
    with pytest.raises(ValueError):
        fit_upright_cube(tilted, edge_m=EDGE, config=config)


def test_depth_slope_needs_two_independent_vertical_faces(config):
    # The same tilted, noisy top disagrees with the level-cube assumption in
    # both clouds. Only the first retains two independent upright side faces.
    points = observed_cube(yaw_deg=0.)
    top = points[:, 2] == EDGE
    x, y = (points[:, :2] - CENTER_XY).T
    points[top, 2] += .17 * x[top] + .0015 * np.sin(280 * y[top])
    fit = fit_upright_cube(points, edge_m=EDGE, config=config)
    assert fit["upright_walls_confirmed"] is True
    np.testing.assert_allclose(fit["center_m"], [*CENTER_XY, EDGE / 2], atol=.002)
    only_one_wall = top | (~np.isclose(y, -EDGE / 2))
    with pytest.raises(ValueError):
        fit_upright_cube(points[only_one_wall], edge_m=EDGE, config=config)
