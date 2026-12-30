"""The local green patch can be incomplete without becoming a physical belt edge."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_cube_anchor_preview import build_cube_anchor_preview
from g1_move.conveyor_cube_localization import CUBE_MODE, LocalizationUnavailable, camera_center
from g1_move.conveyor_cube_shadow import cube_geometry_shadow, support_evidence_accepted


def _cube_with_green_patch(*, left_edge_m):
    config = json.loads((Path(__file__).resolve().parents[2]
                         / "G1D_Grasp_Project/config/cube_grasp.json").read_text())
    grid = np.linspace(-.02475, .02475, 31)
    x, y = np.meshgrid(grid, grid)
    top = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .0495)))
    xs = np.linspace(left_edge_m, .10, 51)
    ys = np.linspace(-.10, .10, 51)
    green = np.vstack((
        np.column_stack((xs, np.full(xs.size, -.10), np.zeros(xs.size))),
        np.column_stack((xs, np.full(xs.size, .10), np.zeros(xs.size))),
        np.column_stack((np.full(ys.size, left_edge_m), ys, np.zeros(ys.size))),
        np.column_stack((np.full(ys.size, .10), ys, np.zeros(ys.size))),
    ))
    return cube_geometry_shadow(
        target_points=top, support_points=green, normal=np.array([0., 0., 1.]),
        plane_offset=0., visible_centroid=np.array([0., 0., .04]),
        color="yellow", config=config)


def _bound_geometry(geometry):
    result = deepcopy(geometry)
    result.update(source_session="green-patch", camera_serial="camera", seq=17)
    return result


def _camera_observation(geometry):
    identity = dict(source_session="green-patch", camera_serial="camera", seq=17)
    return dict(identity, status="ready", region_observation=dict(
        accepted=True, cube_geometry_shadow=_bound_geometry(geometry)))


def _preview_inputs(geometry):
    identity = dict(source_session="green-patch", camera_serial="camera", seq=17)
    region = dict(accepted=True, cube_geometry_shadow=_bound_geometry(geometry))
    transform = np.eye(4).tolist()
    request = dict(identity, status="ready", request_id="r17", sample_id="green-patch:17",
                   T_torso_camera=transform, region_observation=deepcopy(region))
    target = dict(identity, status="ready", request_id="r17", sample_id="green-patch:17",
                  pose_mapping_strategy="taught_reference_se3",
                  planning_candidates=[dict(id=0, pose_adaptation=dict(
                      T_torso_effective_grasp=transform))],
                  region_observation=deepcopy(region))
    paired = dict(identity, same_frame_bound=True, time_semantics="board_receipt_not_exposure")
    candidates = [dict(id=0, position_m=[.1, .1, .815],
                       rotation=np.diag([1., -1., -1.]).tolist())]
    return dict(target=target, request=request, T_agv_torso=transform,
                transform_evidence=paired, candidates=candidates)


def test_slight_green_patch_truncation_keeps_cube_center_and_explicit_uncertainty():
    complete = _cube_with_green_patch(left_edge_m=-.10)
    truncated = _cube_with_green_patch(left_edge_m=-.01)

    assert complete["status"] == "available", complete
    assert complete["full_footprint_within_observed_hull"] is True
    assert truncated["status"] == "available", truncated
    assert truncated["full_footprint_within_observed_hull"] is False
    assert truncated["full_footprint_within_bounded_support_extension"] is True
    assert truncated["bounded_support_extension_limit_m"] == .02
    assert truncated["observed_hull_center_distance_m"] >= 0.
    assert -.02 <= min(truncated["footprint_hull_corner_distances_m"]) < 0.
    assert truncated["physical_geometry_verified"] is False
    assert truncated["execution_allowed"] is False
    assert truncated["geometric_center_camera_m"] == pytest.approx(
        complete["geometric_center_camera_m"], abs=1e-5)
    assert support_evidence_accepted(truncated) is True
    assert camera_center(_camera_observation(truncated), CUBE_MODE) == pytest.approx(
        truncated["geometric_center_camera_m"])
    preview = build_cube_anchor_preview(**_preview_inputs(truncated))
    assert preview["status"] == "available", preview
    assert preview["execution_allowed"] is False


@pytest.mark.parametrize("left_edge_m", [-.001, .001])
def test_large_gap_or_cube_center_outside_green_hull_stays_rejected(left_edge_m):
    geometry = _cube_with_green_patch(left_edge_m=left_edge_m)

    assert geometry["status"] == "unavailable", geometry
    assert geometry["full_footprint_within_observed_hull"] is False
    assert geometry["full_footprint_within_bounded_support_extension"] is False
    assert support_evidence_accepted(geometry) is False
    # Severe crop may fail in the legacy fitter before hull distances exist.
    # Either way it must never emit an actionable geometric center.
    assert geometry["geometric_center_camera_m"] is None


@pytest.mark.parametrize("field,value", [
    ("full_footprint_within_bounded_support_extension", False),
    ("footprint_hull_corner_distances_m", [-.03, .01, .01, .01]),
    ("observed_hull_center_distance_m", -.001),
    ("bounded_support_extension_limit_m", .03),
    ("bounded_support_extension_required_m", .001),
    ("observed_hull_area_m2", .0001),
    ("support_semantics", "physical_belt_verified"),
    ("footprint_hull_corner_distances_m", [float("nan"), .01, .01, .01]),
])
def test_consumers_reject_unsupported_or_falsified_extension_evidence(field, value):
    geometry = _cube_with_green_patch(left_edge_m=-.01)
    assert geometry["status"] == "available", geometry
    geometry[field] = value
    assert support_evidence_accepted(geometry) is False

    with pytest.raises(LocalizationUnavailable) as error:
        camera_center(_camera_observation(geometry), CUBE_MODE)
    assert error.value.reason == "geometry_support_unverified"

    preview = build_cube_anchor_preview(**_preview_inputs(geometry))
    assert preview["status"] == "unavailable"
    assert preview["reason_code"] == "geometry_support_unverified"
    assert preview["execution_allowed"] is False
    assert preview["comparisons"] == []
