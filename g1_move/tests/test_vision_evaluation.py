import pytest

from g1_move.vision_evaluation import summarize_samples


def location(x, state="observed", track_id="track_1"):
    return {"track_id": track_id, "state": state,
            "center_camera_m": [x, 0, .5], "filtered_camera_m": [99, 99, 99],
            "position_method": "observed_cluster_centroid", "measurement_source": "geometry"}


def sample(index, rows, **extra):
    return {"sample_id": str(index), "elapsed_s": index * .2, "localizations": rows, **extra}


def test_raw_statistics_deduplicate_and_preserve_failure_missing_uncertain_denominators():
    samples = [sample(0, [location(0)]), sample(1, [location(.002)]),
               sample(2, [], error="processing failed"), sample(3, [location(.2, "uncertain")]),
               sample(4, [location(.3, "missing")])]
    result = summarize_samples(samples + [sample(1, [location(100)])])
    track = result["tracks"][0]
    assert result["total_samples"] == track["total_samples"] == 5
    assert result["duplicate_samples"] == 1
    assert result["failed_samples"] == 1
    assert track["n_valid"] == 2
    assert track["missing_count"] == 2
    assert track["uncertain_count"] == 1
    assert track["n_missing"] == 2
    assert track["n_uncertain"] == 1
    assert track["sigma_xyz_mm"] == pytest.approx([2 ** .5, 0, 0])
    assert track["p95_radius_mm"] == pytest.approx(1)
    assert track["drift_mm"] == pytest.approx(2)
    assert track["history"][1] == {"t": .2, "xyz_mm": [2, 0, 500]}
    assert all(row["xyz_mm"] is None for row in track["history"][2:])
    assert result["absolute_accuracy_evaluated"] is False


def test_predictions_invalid_depth_and_duplicate_track_rows_are_not_measurements():
    prediction = location(.1)
    prediction["measurement_source"] = "prediction"
    nan_row = location(float("nan"))
    result = summarize_samples([sample(0, [prediction]), sample(1, [nan_row]),
                                sample(2, [location(.1), location(.2)])])
    track = result["tracks"][0]
    assert track["n_valid"] == 0
    assert track["uncertain_count"] == 3
    assert track["sigma_xyz_mm"] is None
    assert all(row["xyz_mm"] is None for row in track["history"])


def test_single_measurement_is_not_reported_as_zero_uncertainty():
    track = summarize_samples([sample(0, []), sample(1, [location(.1)])])["tracks"][0]
    assert track["n_valid"] == 1
    assert track["missing_count"] == 1
    assert track["sigma_xyz_mm"] is track["p95_radius_mm"] is track["drift_mm"] is None


def test_history_is_bounded_but_statistics_include_whole_recording():
    result = summarize_samples([sample(i, [location(i / 1000)]) for i in range(180)])
    track = result["tracks"][0]
    assert track["n_valid"] == 180
    assert len(track["history"]) == 150
    assert track["history"][0]["t"] == 6
    assert track["drift_mm"] == pytest.approx(144)


def test_unknown_sample_identity_is_rejected_and_failed_sample_cannot_leak_old_measurement():
    with pytest.raises(ValueError, match="sample_id"):
        summarize_samples([{"localizations": []}])
    result = summarize_samples([sample(0, [location(0)]), sample(1, [location(10)], error="timeout")])
    assert result["tracks"][0]["n_valid"] == 1
    assert result["tracks"][0]["missing_count"] == 1
