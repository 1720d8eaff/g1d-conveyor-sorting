"""Evidence aggregation must retain failures and never promote model output."""
import json
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from g1_move.grasp_evaluation import (
    aggregate_results, candidate_metrics, evaluate_objects, validate_manifest,
)
from g1_move.perception_io import save_cloud


def manifest(case):
    return {"schema_version": 1, "execution_allowed": False, "cases": [case]}


def case(source):
    return {"id": "partial", "source_kind": "synthetic", "source": str(source),
            "input_mode": "object", "geometry_family": "box",
            "provenance": {"origin": "deterministic surface sample", "transformations": [],
                           "selection": "generated_surface", "partial_geometry": True}}


def test_aggregation_keeps_rejections_and_model_errors_in_denominators():
    rows = [
        {"source_kind": "recorded_local", "status": "evaluated", "objects": [
            {"backends": {"graspnet": {"status": "ok", "candidate_count": 3}}}]},
        {"source_kind": "synthetic", "status": "rejected", "objects": []},
        {"source_kind": "synthetic", "status": "evaluated", "objects": [
            {"backends": {"graspnet": {"status": "error", "candidate_count": 0}}}]},
    ]
    result = aggregate_results(rows, ["graspnet"])
    assert result["case_count"] == 3
    assert result["by_source_kind"]["recorded_local"]["case_count"] == 1
    assert result["by_source_kind"]["synthetic"]["case_count"] == 2
    assert result["backends"]["graspnet"]["cases_with_candidates"] == 1
    assert result["backends"]["graspnet"]["case_denominator"] == 3
    assert result["backends"]["graspnet"]["inference_error_count"] == 1
    assert result["physical_success_rate"] is None
    assert result["reachability"] == "unknown"


def test_aggregation_does_not_turn_missing_runtime_into_zero():
    attempts = [{"status": "ok", "candidate_count": 1, "timing": {"inference_s": .2},
                 "resources": {"gpu": "test GPU", "peak_allocated_mib": 100.}, "wall_s": 1.5},
                {"status": "ok", "candidate_count": 0, "wall_s": 1.},
                {"status": "error", "candidate_count": 0, "wall_s": 3.}]
    rows = [{"source_kind": "synthetic", "status": "evaluated", "objects": [
        {"backends": {"graspnet": attempt}} for attempt in attempts]}]
    result = aggregate_results(rows, ["graspnet"])["backends"]["graspnet"]
    assert result["inference_timing_s"] == {"sample_count": 1, "min": .2, "median": .2, "max": .2}
    assert result["empty_candidate_attempt_count"] == 1
    assert result["wall_s_including_failures"] == 5.5
    assert result["peak_allocated_mib"] == 100.
    assert result["gpus"] == ["test GPU"]


def test_null_runtime_and_resources_preserve_failed_case_denominators():
    rows = [{"source_kind": "recorded_local", "status": "evaluated", "objects": [
        {"backends": {"graspnet": {"status": "ok", "candidate_count": 2, "timing": None,
                                  "resources": None, "wall_s": .4}}}]},
        {"source_kind": "synthetic", "status": "rejected", "objects": []}]
    result = aggregate_results(rows, ["graspnet"])
    assert result["case_count"] == 2
    backend = result["backends"]["graspnet"]
    assert backend["case_denominator"] == 2 and backend["cases_with_candidates"] == 1
    assert backend["inference_timing_s"]["sample_count"] == 0
    assert backend["peak_allocated_mib"] is None and backend["gpus"] == []
    assert backend["wall_s_including_failures"] == .4


@pytest.mark.parametrize("metadata,observation,reason", [
    ({"camera_serial": "other-camera"}, None, "serial"),
    (None, {"camera_serial": "other-camera"}, "serial"),
    ({"camera_serial": "000000000001"}, {"camera_serial": "different-camera"}, "conflicting"),
    ({"T_torso_camera_used": [[1, 0, 0, 9], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}, None, "transform changed"),
])
def test_candidate_metrics_rejects_wrong_camera_or_changed_scene_transform(metadata, observation, reason):
    raw = {"backend": "graspnet", "frame": "color_optical_frame", "grasp_frame": "graspnet_parallel_jaw",
           "convention": {"approach_axis": "+X", "closing_axis": "+Y"}, "execution_allowed": False,
           "candidates": [], "input_metadata": metadata, "input_observation": observation}
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match=reason):
        candidate_metrics(raw, [[0, 0, .5]], root / "config/grasp_calibration.json",
                          root / "config/grasp_hand_profiles.json")


def test_manifest_rejects_missing_or_contradictory_provenance():
    item = case("cloud.npz")
    del item["provenance"]["transformations"]
    with pytest.raises(ValueError, match="provenance"):
        validate_manifest(manifest(item))
    item = case("cloud.npz")
    item["source_kind"] = "real_robot_success"
    with pytest.raises(ValueError, match="source_kind"):
        validate_manifest(manifest(item))
    payload = manifest(case("cloud.npz")); payload["execution_allowed"] = True
    with pytest.raises(ValueError, match="execution"):
        validate_manifest(payload)


def test_width_unknown_is_not_imputed_and_nonfinite_candidate_is_rejected():
    points = np.array([[-.02, -.03, .5], [.02, .03, .55]])
    raw = {"backend": "graspnet", "frame": "color_optical_frame", "grasp_frame": "graspnet_parallel_jaw",
           "convention": {"approach_axis": "+X", "closing_axis": "+Y"}, "execution_allowed": False,
           "candidates": [{"id": 0, "score": .8, "width_m": .065, "depth_m": .02,
                           "T_camera_grasp": np.eye(4).tolist()},
                          {"id": 1, "score": .7, "width_m": None, "depth_m": None,
                           "T_camera_grasp": np.eye(4).tolist()},
                          {"id": 2, "score": float("nan"), "width_m": .05,
                           "T_camera_grasp": np.eye(4).tolist()}]}
    root = Path(__file__).resolve().parents[1]
    result = candidate_metrics(raw, points, root / "config/grasp_calibration.json",
                               root / "config/grasp_hand_profiles.json")
    assert result["candidate_count"] == 3
    assert result["valid_candidate_count"] == 2
    assert result["invalid_candidate_count"] == 1
    assert result["width_known_count"] == 1
    assert result["observed_span_fits_opening_count"] == 1
    assert result["hand_preview_count"] == 1
    assert result["pose_preview_count"] == 0
    assert result["reachability"]["status"] == "blocked"
    assert "tcp_missing" in result["reachability"]["blockers"]
    json.dumps(result, allow_nan=False)
    raw["convention"]["closing_axis"] = "+Z"
    with pytest.raises(ValueError, match="convention"):
        candidate_metrics(raw, points, root / "config/grasp_calibration.json",
                          root / "config/grasp_hand_profiles.json")


def test_bad_cloud_is_counted_without_inference_and_output_cannot_overwrite(tmp_path):
    source = tmp_path / "bad.npz"
    metadata = {"frame": "color_optical_frame", "units": "metres", "execution_allowed": False,
                "source_kind": "synthetic", "case_id": "partial"}
    np.savez(source, points=np.array([[float("nan"), 0, .5]]), colors=np.zeros((1, 3)),
             metadata=json.dumps(metadata))
    spec = tmp_path / "manifest.json"; spec.write_text(json.dumps(manifest(case(source))))
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "evaluation"
    result = evaluate_objects(root, spec, output, backends=("graspnet",), run_models=False)
    assert result["summary"]["case_count"] == 1
    assert result["cases"][0]["status"] == "rejected"
    assert "finite" in result["cases"][0]["error"]
    assert result["execution_allowed"] is False
    with pytest.raises(FileExistsError):
        evaluate_objects(root, spec, output, run_models=False)


def test_source_kind_mismatch_rejected_even_when_cloud_is_valid(tmp_path):
    source = tmp_path / "cloud.npz"
    save_cloud(source, np.tile([0., 0., .5], (110, 1)), np.zeros((110, 3)),
               metadata={"source_kind": "recorded_local", "case_id": "partial"})
    spec = tmp_path / "manifest.json"; spec.write_text(json.dumps(manifest(case(source))))
    root = Path(__file__).resolve().parents[1]
    result = evaluate_objects(root, spec, tmp_path / "out", run_models=False)
    assert result["cases"][0]["status"] == "rejected"
    assert "provenance" in result["cases"][0]["error"]
    assert result["summary"]["backends"]["graspnet"]["cases_with_candidates"] == 0


def test_generated_fixtures_have_distinct_shapes_and_explicit_transforms(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("evaluate_tool", root / "tools/evaluate_grasp_objects.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    path = module.build_fixtures(root, tmp_path / "fixtures", local_capture=None, public_data=None)
    payload = validate_manifest(json.loads(path.read_text()))
    assert len(payload["cases"]) == 8
    assert {item["geometry_family"] for item in payload["cases"]} >= {"box", "cylinder", "irregular", "mixed"}
    assert all(item["source_kind"] == "synthetic" for item in payload["cases"])
    for item in payload["cases"]:
        assert item["provenance"]["transformations"]
        with np.load(item["source"], allow_pickle=False) as cloud:
            metadata = json.loads(str(cloud["metadata"].item()))
            assert metadata["provenance"] == item["provenance"]
            assert np.isfinite(cloud["points"]).all()
    sparse = next(item for item in payload["cases"] if item["id"] == "synthetic_sparse")
    with np.load(sparse["source"], allow_pickle=False) as data:
        assert len(data["points"]) < 100
