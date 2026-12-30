"""Pure camera-frame surface checks; no RealSense, ROS, socket or robot."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


MODULE = (Path(__file__).resolve().parents[1] / "tracks/predecessor_anygrasp/runtime/"
          "onboard/vision/green_belt_observation.py")


def detect(bgr, depth, intrinsics):
    # Loading by the selected route's explicit path prevents testing a root copy.
    assert MODULE.is_file(), "the predecessor camera-only detector is missing"
    spec = importlib.util.spec_from_file_location("predecessor_green_observation", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.detect_green_belt(bgr, depth, intrinsics)
    json.dumps(result, allow_nan=False)
    assert result["execution_allowed"] is False
    return result


def scene():
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    depth = np.zeros((200, 400), dtype=np.float32)
    intrinsics = dict(fx=300., fy=300., ppx=199.5, ppy=99.5, coeffs=[0.] * 5)
    return bgr, depth, intrinsics


def paint(bgr, depth, rows, cols, z=.6):
    bgr[rows, cols] = [65, 155, 35]
    depth[rows, cols] = z


def test_observes_metric_plane_with_outliers_without_authorizing_motion():
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(50, 150), slice(20, 380))
    rng = np.random.default_rng(7)
    depth[50:150, 20:380] += rng.normal(0, .001, (100, 360)).astype(np.float32)
    depth[60:140:5, 30:370:5] += .08
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "detected"
    assert len([c for c in result["candidates"] if c["accepted"]]) == 1
    geometry = result["geometry"]
    np.testing.assert_allclose(geometry["normal_camera"], [0., 0., -1.], atol=.005)
    assert geometry["plane_offset_m"] == pytest.approx(.6, abs=.003)
    assert geometry["observed_extents_m"][0] == pytest.approx(.69, abs=.03)
    assert geometry["observed_extents_m"][1] == pytest.approx(.19, abs=.02)
    assert geometry["frame_id"] == "color_optical_frame"
    assert geometry["complete_footprint"] is False


def test_camera_frame_tilt_needs_no_torso_calibration():
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(50, 150), slice(20, 380))
    v, _ = np.indices(depth.shape)
    tilted = .7 / (1 + .35 * (v - 99.5) / 300.)
    depth[depth > 0] = tilted[depth > 0]
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "detected"
    expected = np.array([0., -.35, -1.]) / np.sqrt(1 + .35 ** 2)
    np.testing.assert_allclose(result["geometry"]["normal_camera"], expected, atol=.005)


def test_two_plausible_green_surfaces_remain_ambiguous():
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(20, 80), slice(20, 380))
    paint(bgr, depth, slice(120, 180), slice(20, 380), .8)
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "ambiguous"
    assert len([c for c in result["candidates"] if c["accepted"]]) == 2
    assert "geometry" not in result


def test_touching_green_surfaces_at_different_depths_remain_ambiguous():
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(20, 100), slice(20, 380))
    paint(bgr, depth, slice(100, 180), slice(20, 380), .8)
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "ambiguous"
    assert len([c for c in result["candidates"] if c["accepted"]]) == 2
    assert "geometry" not in result


def test_connected_clutter_does_not_contaminate_a_localized_planar_patch():
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(20, 120), slice(20, 380))
    paint(bgr, depth, slice(120, 180), slice(20, 380))
    depth[120:180, 20:380] = np.random.default_rng(17).uniform(.8, 1.1, (60, 360))
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "detected"
    assert result["geometry"]["plane_offset_m"] == pytest.approx(.6, abs=.003)
    assert result["pixel_bounds"][3] <= 121


def test_small_green_object_is_not_reported_as_belt():
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(80, 110), slice(180, 210))
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "not_found"
    assert result["candidates"]
    assert all(not candidate["accepted"] for candidate in result["candidates"])


@pytest.mark.parametrize("kind", ["no_color", "no_depth", "sparse_depth", "nonplanar"])
def test_missing_or_inconsistent_surface_evidence_is_rejected(kind):
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(50, 150), slice(20, 380))
    if kind == "no_color":
        bgr[:] = 0
    elif kind == "no_depth":
        depth[:] = 0
    elif kind == "sparse_depth":
        depth[:] = 0
        depth[75:85, 150:160] = .6
    else:
        depth[50:150, 20:380] = np.random.default_rng(11).uniform(.4, .9, (100, 360))
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "not_found"
    assert "geometry" not in result


@pytest.mark.parametrize("change", ["shape", "raw_units", "nan", "negative", "distortion", "focal", "missing_intrinsic"])
def test_invalid_input_cannot_produce_geometry(change):
    bgr, depth, intrinsics = scene()
    paint(bgr, depth, slice(50, 150), slice(20, 380))
    if change == "shape":
        depth = depth[:-1]
    elif change == "raw_units":
        depth = (depth * 1000).astype(np.uint16)
    elif change == "nan":
        depth[60, 60] = np.nan
    elif change == "negative":
        depth[60, 60] = -.5
    elif change == "distortion":
        intrinsics["coeffs"][0] = .01
    elif change == "focal":
        intrinsics["fx"] = 0.
    else:
        del intrinsics["ppx"]
    result = detect(bgr, depth, intrinsics)
    assert result["status"] == "invalid"
    assert "geometry" not in result
