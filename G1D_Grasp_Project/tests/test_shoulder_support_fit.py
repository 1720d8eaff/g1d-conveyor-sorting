"""Offline identification must reject weak evidence instead of certifying it."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "fit_shoulder_support.py"


def module():
    assert TOOL.exists(), "offline support fitter is not implemented"
    spec = importlib.util.spec_from_file_location("fit_shoulder_support", TOOL)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def holds():
    # Independent known curve: 7*sin(q) + 1.2*cos(q) - .3 + .4*direction.
    result = {"schema": "shoulder_support_holds/v1", "posture_id": "fixed-elbow-hand-A", "holds": []}
    for p, q in enumerate((0., .4, .8, 1.2)):
        for direction, sign in (("up", 1), ("down", -1)):
            for repeat in ("run-1", "run-2"):
                result["holds"].append(dict(
                    pose_id=f"pose-{p}", repeat_id=repeat, direction=direction,
                    q_rad=q, support_nm=7 * math.sin(q) + 1.2 * math.cos(q) - .3 + .4 * sign,
                    duration_s=3., command_span_rad=.0001, position_span_rad=.001,
                    max_abs_dq=.001))
    return result


def test_recovers_curve_but_never_certifies_live_execution():
    result = module().fit_holds(holds())
    assert result["coefficients_nm"] == pytest.approx(dict(sin=7., cos=1.2, constant=-.3, direction=.4))
    assert result["status"] == "candidate_only"
    assert result["live_execution_allowed"] is False
    assert result["residuals"]["rmse_nm"] < 1.e-12
    assert result["cross_validation"]["rmse_nm"] < 1.e-11
    assert result["angle_range_rad"] == [0., 1.2]
    assert math.isfinite(result["condition_number"])


def test_cross_validation_holds_out_entire_pose_and_detects_pose_bias():
    data = holds()
    for hold in data["holds"]:
        if hold["pose_id"] == "pose-2":
            hold["support_nm"] += 1.5
    result = module().fit_holds(data)
    folds = result["cross_validation"]["folds"]
    assert len(folds) == 4
    for fold in folds:
        assert fold["held_out_pose_id"] not in fold["training_pose_ids"]
        assert fold["validation_count"] == 4
        assert fold["training_count"] == 12
    held = next(f for f in folds if f["held_out_pose_id"] == "pose-2")
    assert held["mean_error_nm"] == pytest.approx(-1.5)
    assert result["cross_validation"]["rmse_nm"] > result["residuals"]["rmse_nm"]


def test_repeat_identity_is_pose_direction_repeat_tuple_not_just_repeat_name():
    data = holds()
    module().fit_holds(data)  # Same run visits different poses/directions.
    data["holds"].append(copy.deepcopy(data["holds"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        module().fit_holds(data)


@pytest.mark.parametrize("change,reason", [
    (lambda d: d["holds"].pop(0), "repeat"),
    (lambda d: d.update(holds=[h for h in d["holds"] if h["direction"] == "up"]), "direction"),
    (lambda d: d.update(holds=[h for h in d["holds"] if h["pose_id"] in ("pose-0", "pose-1")]), "pose"),
    (lambda d: d["holds"][0].update(posture_id="other-elbow"), "posture"),
    (lambda d: d["holds"][0].update(direction="stationary"), "direction"),
    (lambda d: d["holds"][0].update(support_nm=float("nan")), "finite"),
    (lambda d: d["holds"][0].update(q_rad=float("inf")), "finite"),
    (lambda d: d["holds"][0].update(duration_s=1.), "duration"),
    (lambda d: d["holds"][0].update(command_span_rad=.1), "command_span"),
    (lambda d: d["holds"][0].update(position_span_rad=.1), "position_span"),
    (lambda d: d["holds"][0].update(max_abs_dq=.04), "max_abs_dq"),
    (lambda d: d["holds"][0].update(max_abs_dq=-.01), "nonnegative"),
    (lambda d: d["holds"][0].update(q_rad=True), "number"),
])
def test_rejects_missing_independent_evidence_or_unreliable_windows(change, reason):
    data = holds()
    change(data)
    with pytest.raises(ValueError, match=reason):
        module().fit_holds(data)


def test_narrow_angle_range_is_rejected_even_with_four_pose_names():
    data = holds()
    for hold in data["holds"]:
        hold["q_rad"] *= .01
    with pytest.raises(ValueError, match="angle|separation"):
        module().fit_holds(data)


def test_ill_conditioned_design_is_rejected_with_diagnostic_override():
    data = holds()
    with pytest.raises(ValueError, match="condition"):
        module().fit_holds(data, max_condition_number=2.)


def test_data_changes_change_source_hash_and_fitted_result():
    fitter = module()
    data = holds()
    a = fitter.fit_holds(data)
    data["holds"][0]["support_nm"] += .1
    b = fitter.fit_holds(data)
    assert a["source_sha256"] != b["source_sha256"]
    assert a["coefficients_nm"] != b["coefficients_nm"]
    assert len(a["source_sha256"]) == 64


def test_evaluate_requires_matching_posture_direction_and_measured_angle_range():
    fitter = module()
    result = fitter.fit_holds(holds())
    assert fitter.evaluate(result, 0., direction="up", posture_id="fixed-elbow-hand-A") == pytest.approx(1.3)
    assert fitter.evaluate(result, 0., direction="down", posture_id="fixed-elbow-hand-A") == pytest.approx(.5)
    for q in (-.01, 1.21):
        with pytest.raises(ValueError, match="range|extrapolat"):
            fitter.evaluate(result, q, direction="up", posture_id="fixed-elbow-hand-A")
    with pytest.raises(ValueError, match="posture"):
        fitter.evaluate(result, .5, direction="up", posture_id="different-pose")
    with pytest.raises(ValueError, match="direction"):
        fitter.evaluate(result, .5, direction="unknown", posture_id="fixed-elbow-hand-A")


def test_cli_hashes_exact_input_bytes_and_emits_candidate_json(tmp_path):
    source = tmp_path / "holds.json"
    output = tmp_path / "model.json"
    source.write_text(json.dumps(holds()))
    process = subprocess.run([sys.executable, str(TOOL), str(source), "--output", str(output)],
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    import hashlib
    result = json.loads(output.read_text())
    assert result["source_file_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["live_execution_allowed"] is False


def test_cross_validation_rejects_badly_conditioned_training_fold():
    data = holds()
    q_by_pose = {"pose-0": 0., "pose-1": .1, "pose-2": .2, "pose-3": .7}
    for hold in data["holds"]:
        hold["q_rad"] = q_by_pose[hold["pose_id"]]
    with pytest.raises(ValueError, match="condition"):
        module().fit_holds(data)


def test_labels_cannot_disguise_identical_poses_or_inconsistent_pose_repeats():
    fitter = module()
    data = holds()
    for hold in data["holds"]:
        if hold["pose_id"] == "pose-1":
            hold["q_rad"] = 0.
    with pytest.raises(ValueError, match="separation"):
        fitter.fit_holds(data)
    data = holds()
    data["holds"][0]["q_rad"] += .15
    with pytest.raises(ValueError, match="same pose"):
        fitter.fit_holds(data)


def test_cli_rejects_nonfinite_data_without_creating_candidate(tmp_path):
    source = tmp_path / "bad.json"
    output = tmp_path / "model.json"
    data = holds()
    data["holds"][0]["support_nm"] = float("nan")
    source.write_text(json.dumps(data))
    process = subprocess.run([sys.executable, str(TOOL), str(source), "--output", str(output)],
                             capture_output=True, text=True)
    assert process.returncode != 0
    assert "finite" in process.stderr
    assert not output.exists()


@pytest.mark.parametrize("mutate", [
    lambda m: m.update(schema="other-model"),
    lambda m: m.update(status="validated"),
    lambda m: m.update(live_execution_allowed=True),
    lambda m: m.update(live_execution_allowed=0),
    lambda m: m.update(extrapolation_allowed=True),
    lambda m: m.update(extrapolation_allowed=0),
    lambda m: m.update(angle_range_rad=[float("nan"), 1.2]),
    lambda m: m.update(angle_range_rad=[0., float("inf")]),
    lambda m: m.update(angle_range_rad=[False, 1.2]),
    lambda m: m.update(angle_range_rad=[1.2, 0.]),
    lambda m: m.update(angle_range_rad=[0., 0.]),
    lambda m: m.update(angle_range_rad=[0., 1., 2.]),
    lambda m: m.update(angle_range_rad=None),
    lambda m: m.update(coefficients_nm=[]),
    lambda m: m["coefficients_nm"].pop("sin"),
    lambda m: m["coefficients_nm"].update(unused_term=1.),
    lambda m: m["coefficients_nm"].update(sin=True),
    lambda m: m["coefficients_nm"].update(cos=float("inf")),
    lambda m: m["coefficients_nm"].update(constant=10 ** 1000),
    lambda m: m["coefficients_nm"].update(cos=1.e308, constant=1.e308),
    lambda m: m.update(approach_sign={"up": -1., "down": 1.}),
    lambda m: m.update(approach_sign={"up": True, "down": -1.}),
    lambda m: m.update(approach_sign=None),
])
def test_evaluate_rejects_malformed_or_misleading_candidate_metadata(mutate):
    fitter = module()
    model = fitter.fit_holds(holds())
    mutate(model)
    with pytest.raises(ValueError):
        fitter.evaluate(model, 0., direction="up", posture_id="fixed-elbow-hand-A")


@pytest.mark.parametrize("model", [None, [], "not-a-model", {}])
def test_evaluate_rejects_non_model_objects(model):
    with pytest.raises(ValueError):
        module().evaluate(model, .5, direction="up", posture_id="fixed-elbow-hand-A")


def test_evaluate_rejects_empty_or_missing_posture_even_if_both_sides_match():
    fitter = module()
    model = fitter.fit_holds(holds())
    for bad_posture in (None, "", " ", 17):
        model["posture_id"] = bad_posture
        with pytest.raises(ValueError):
            fitter.evaluate(model, .5, direction="up", posture_id=bad_posture)


@pytest.mark.parametrize("same_as_input", [False, True])
def test_cli_never_overwrites_existing_output_or_its_input(tmp_path, same_as_input):
    source = tmp_path / "holds.json"
    source.write_text(json.dumps(holds()))
    output = source if same_as_input else tmp_path / "existing-model.json"
    if not same_as_input:
        output.write_text("keep this original model")
    before = output.read_bytes()
    process = subprocess.run([sys.executable, str(TOOL), str(source), "--output", str(output)],
                             capture_output=True, text=True)
    assert process.returncode != 0
    assert output.read_bytes() == before
