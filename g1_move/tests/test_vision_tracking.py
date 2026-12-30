import numpy as np
import pytest

from g1_move.vision_tracking import VisionTracker


pytest.importorskip("norfair")


def observation(identifier, x, y=0.0, z=0.6):
    return {"id": identifier, "center_camera_m": [x, y, z],
            "position_method": "observed_cluster_centroid", "object_class": "unclassified_observed_cluster"}


def observed(rows):
    return [row for row in rows if row["state"] == "observed"]


def test_real_norfair_keeps_instance_ids_when_frame_ids_and_order_change():
    tracker = VisionTracker()
    first = observed(tracker.update([observation("object_001", 0), observation("object_002", .15)], 10, "a"))
    second = observed(tracker.update([observation("object_001", .151), observation("object_002", .001)], 10.2, "b"))
    assert len(second) == 2
    assert second[0]["track_id"] == first[0]["track_id"]
    assert second[0]["id"] == "object_002"
    assert second[0]["center_camera_m"] == [.001, 0, .6]
    assert second[0]["filtered_camera_m"] != second[0]["center_camera_m"]
    assert tracker.metadata()["backend"] == "norfair"
    assert all(not row["execution_allowed"] for row in second)


def test_missing_frame_never_contains_current_measurement_or_filter_prediction():
    tracker = VisionTracker()
    first = tracker.update([observation("a", .1)], 0, "a")[0]
    missing = tracker.update([], .2, "b")[0]
    assert missing["track_id"] == first["track_id"]
    assert missing["state"] == missing["tracking_state"] == "missing"
    assert missing["center_camera_m"] is None
    assert missing["filtered_camera_m"] is None
    assert missing["last_observed_m"] == [.1, 0, .6]
    assert missing["last_observed_sample_id"] == "a"
    assert missing["observation_age_s"] == pytest.approx(.2)


def test_ambiguous_association_retracts_model_center_without_mutating_measurement():
    tracker = VisionTracker()
    tracker.update([observation('a', 0), observation('b', .08)], 0, 'first')
    merged = observation('merged', .04)
    merged['geometry_annotation'] = {'model_center': {'state': 'available',
        'center_camera_m': [.04, 0, .6], 'center_torso_m': [0, 0, 0]}}
    rows = tracker.update([merged], .2, 'second')
    row = next(v for v in rows if v.get('id') == 'merged')
    center = row['geometry_annotation']['model_center']
    assert center['state'] == 'unavailable'
    assert center['center_camera_m'] is None and center['center_torso_m'] is None
    assert merged['geometry_annotation']['model_center']['state'] == 'available'


def test_merge_is_quarantined_and_old_identity_does_not_resume_after_resolution():
    tracker = VisionTracker()
    old = observed(tracker.update([observation("a", 0), observation("b", .08)], 0, "a"))
    ambiguous = tracker.update([observation("merged", .04)], .2, "b")
    assert not observed(ambiguous)
    assert len([row for row in ambiguous if row["track_id"]]) == 2
    assert all(row["state"] == "uncertain" for row in ambiguous)
    raw = next(row for row in ambiguous if row["id"] == "merged")
    assert raw["center_camera_m"] == [.04, 0, .6]
    assert raw["track_id"] is None
    new = observed(tracker.update([observation("a", 0), observation("b", .08)], .4, "c"))
    assert {row["track_id"] for row in new}.isdisjoint(row["track_id"] for row in old)


def test_real_time_step_updates_filter_transition_and_process_noise():
    tracker = VisionTracker()
    tracker.update([observation("a", .1)], 100, "a")
    tracker.update([observation("b", .102)], 100.1, "b")
    kalman = tracker._tracker.tracked_objects[0].filter
    short_q = kalman.Q.copy()
    assert np.diag(kalman.F[:3, 3:]) == pytest.approx([.1] * 3)
    tracker.update([observation("c", .103)], 100.55, "c")
    assert np.diag(kalman.F[:3, 3:]) == pytest.approx([.45] * 3)
    assert kalman.Q[0, 0] > short_q[0, 0]
    assert tracker.metadata()["norfair_period"] == 1


def test_duplicate_backward_time_and_reset_do_not_reuse_identity():
    tracker = VisionTracker()
    first = tracker.update([observation("a", 0)], 2, "a")[0]
    with pytest.raises(ValueError, match="重复"):
        tracker.update([observation("a", 0)], 2.1, "a")
    with pytest.raises(ValueError, match="递增"):
        tracker.update([observation("a", 0)], 1, "b")
    assert tracker._last_timestamp == 2
    tracker.reset()
    new = tracker.update([observation("a", 0)], 1, "a")[0]
    assert new["track_id"] != first["track_id"]


def test_expired_tracks_and_non_geometry_inputs_do_not_become_current_measurements():
    tracker = VisionTracker(max_missing_s=.5)
    original = tracker.update([observation("a", 0)], 0, "a")[0]
    expired = tracker.update([observation("a", 0)], 1, "b")
    assert observed(expired)[0]["track_id"] != original["track_id"]
    predicted = observation("prediction", 0)
    predicted["measurement_source"] = "prediction"
    bad = tracker.update([predicted], 1.1, "c")
    assert not observed(bad)
    assert next(row for row in bad if row["id"] == "prediction")["center_camera_m"] is None
