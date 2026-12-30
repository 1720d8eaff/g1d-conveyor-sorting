"""Geometry contracts and bad-input gates; no weights, ROS or robot needed."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graspnet_offline.data import deproject, export_candidates, geometric_rows, load_snapshot, validate_rows


def test_metric_projection_and_camera_axes():
    depth = np.array([[0, 1000, 2000], [1000, 1000, 1000]], dtype=np.uint16)
    cloud = deproject(depth, dict(fx=100, fy=200, ppx=1, ppy=0), .001)
    np.testing.assert_allclose(cloud[0, 1], [0, 0, 1])
    np.testing.assert_allclose(cloud[0, 2], [.02, 0, 2])
    np.testing.assert_allclose(cloud[1, 0], [-.01, .005, 1])
    np.testing.assert_array_equal(cloud[0, 0], 0)


def test_reject_preview_and_distorted_inputs():
    k = dict(fx=100, fy=100, ppx=0, ppy=0)
    with pytest.raises(ValueError):
        deproject(np.zeros((2, 2, 3),np.uint8), k, .001)
    with pytest.raises(ValueError):
        deproject(np.ones((2, 2),np.uint16), {**k,"coeffs":[.1,0,0,0,0]}, .001)
    with pytest.raises(ValueError):
        deproject(np.ones((2, 2),np.uint16), k, float("nan"))


def test_snapshot_preserves_rgb_and_rejects_shape_mismatch(tmp_path, monkeypatch):
    bgr = np.zeros((20,20,3),np.uint8)
    bgr[:] = [10,20,30]
    cv2.imwrite(str(tmp_path/"color.png"),bgr)
    cv2.imwrite(str(tmp_path/"depth_raw.png"), np.full((20,20),500,np.uint16))
    meta = dict(color_shape=[20,20,3], depth_shape=[20,20], depth_scale_m_per_unit=.001,
                color_intrinsics=dict(fx=100,fy=100,ppx=10,ppy=10))
    (tmp_path/"metadata.json").write_text(json.dumps(meta))
    data = load_snapshot(tmp_path)
    np.testing.assert_allclose(data["colors"][0],np.array([30,20,10])/255)
    assert data["points"].shape == (400,3)
    assert set(data["hashes"]) == {"color.png", "depth_raw.png", "metadata.json"}
    def unexpected_hash(path):
        pytest.fail(f"snapshot hashing was disabled: {path}")
    monkeypatch.setattr("graspnet_offline.data.sha256", unexpected_hash)
    unhashed = load_snapshot(tmp_path, verify_artifacts=False)
    assert unhashed["hashes"] is None
    np.testing.assert_array_equal(unhashed["points"], data["points"])
    meta["depth_shape"] = [10,40]
    (tmp_path/"metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="shapes"):
        load_snapshot(tmp_path)


@pytest.mark.parametrize("verify", [False, True])
def test_prepare_only_audits_sources_and_input_files_only_when_requested(tmp_path, monkeypatch, verify):
    from graspnet_offline import evaluate
    from tools import graspnet_environment_manifest
    runtime = tmp_path/"runtime"
    runtime.mkdir()
    (runtime/"environment.lock.json").write_text(json.dumps({"sources": {
        "graspnet-baseline": {"tracked_files_sha256": "registered-source"}}}))
    snapshot = tmp_path/"snapshot"
    snapshot.mkdir()
    cv2.imwrite(str(snapshot/"color.png"), np.full((20,20,3), [0,255,255], np.uint8))
    cv2.imwrite(str(snapshot/"depth_raw.png"), np.full((20,20),500,np.uint16))
    (snapshot/"metadata.json").write_text(json.dumps(dict(
        color_shape=[20,20,3], depth_shape=[20,20], depth_scale_m_per_unit=.001,
        color_intrinsics=dict(fx=100,fy=100,ppx=10,ppy=10))))
    lock = json.loads((evaluate.ROOT/"config/graspnet_offline.lock.json").read_text())
    monkeypatch.setattr(evaluate.subprocess, "check_output",
                        lambda command, **kw: lock["baseline_commit"] if command[-1] == "HEAD" else "")
    monkeypatch.setattr(graspnet_environment_manifest, "fingerprint", lambda path: "changed-source")
    def unexpected_hash(path):
        pytest.fail(f"file hashing was not requested: {path}")
    monkeypatch.setattr("graspnet_offline.data.sha256", unexpected_hash)
    monkeypatch.setattr(evaluate, "visualize", lambda *args, **kwargs: None)
    out = tmp_path/"report"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--runtime", str(runtime), "--prepare-only",
        "--snapshot", str(snapshot), "--output", str(out)] + (["--verify-artifacts"] if verify else []))
    assert evaluate.main() == (1 if verify else 0)
    report = json.loads((out/"report.json").read_text())
    if verify:
        assert "source changed since environment build" in report["error"]
    else:
        assert report["cases"][0]["input_sha256"] is None
        assert report["cases"][0]["target_points"] == 400


@pytest.mark.parametrize("official_example", [False, True])
def test_inference_loads_official_example_only_when_requested(tmp_path, monkeypatch, official_example):
    from graspnet_offline import evaluate
    runtime = tmp_path/"runtime"
    runtime.mkdir()
    (runtime/"checkpoint-rs.tar").write_bytes(b"test checkpoint; never deserialized")
    (runtime/"checkpoint.lock.json").write_text(json.dumps({"sha256": "registered-checkpoint"}))
    # Only the GPU/model boundary is replaced; argument handling and report writing are real.
    noop = lambda *args, **kwargs: None
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "test GPU",
        get_device_properties=lambda index: SimpleNamespace(total_memory=0), synchronize=noop)
    torch = SimpleNamespace(cuda=cuda, __version__="test", version=SimpleNamespace(cuda="test"),
        set_num_threads=noop, manual_seed=noop, load=noop)
    def example_loader(path):
        raise RuntimeError("explicit official example reached")
    official = SimpleNamespace(get_net=lambda: object(), get_and_process_data=example_loader)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "demo", official)
    def unexpected_hash(path):
        pytest.fail(f"checkpoint hashing was not requested: {path}")
    monkeypatch.setattr(evaluate, "sha256", unexpected_hash)
    out = tmp_path/"report"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--runtime", str(runtime), "--output", str(out)]
        + (["--official-example"] if official_example else []))
    assert evaluate.main() == (1 if official_example else 0)
    report = json.loads((out/"report.json").read_text())
    if official_example:
        assert report["error"] == "RuntimeError: explicit official example reached"
    else:
        assert report["official_example"]["status"] == "not_requested"
        assert not (out/"official_example").exists()


def test_explicit_artifact_verification_rejects_changed_checkpoint(tmp_path, monkeypatch):
    from graspnet_offline import evaluate
    runtime = tmp_path/"runtime"
    runtime.mkdir()
    (runtime/"environment.lock.json").write_text(json.dumps({"sources": {}}))
    (runtime/"checkpoint-rs.tar").write_bytes(b"test checkpoint; never deserialized")
    (runtime/"checkpoint.lock.json").write_text(json.dumps({"sha256": "registered-checkpoint"}))
    lock = json.loads((evaluate.ROOT/"config/graspnet_offline.lock.json").read_text())
    monkeypatch.setattr(evaluate.subprocess, "check_output",
                        lambda command, **kw: lock["baseline_commit"] if command[-1] == "HEAD" else "")
    monkeypatch.setattr(evaluate, "sha256", lambda path: "changed-checkpoint")
    out = tmp_path/"report"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--runtime", str(runtime),
        "--verify-artifacts", "--output", str(out)])
    assert evaluate.main() == 1
    report = json.loads((out/"report.json").read_text())
    assert report["error"] == "ValueError: checkpoint checksum differs from registered file"


def test_candidate_frames_and_schema_are_not_robot_targets():
    angle = .3
    t = np.eye(4)
    t[:3,:3] = [[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]]
    t[:3,3] = [.1,.2,.3]
    cube = dict(center_m=[.4,.1,.6], yaw_rad=.2, edge_m=.05)
    rows = geometric_rows(cube,t)
    assert len(rows)==4
    for row in rows:
        centre_torso = t[:3,:3] @ (row[13:16] + row[4:13].reshape(3,3)[:,0]*.01)+t[:3,3]
        np.testing.assert_allclose(centre_torso,cube["center_m"])
    exported = export_candidates(rows,"cube_geometry_side_proxy")
    assert exported["execution_allowed"] is False
    assert exported["rh56h1_adapted"] is False
    assert exported["candidates"][0]["model_score"] is None
    rows[0,4:13] = np.diag([1,1,-1]).ravel()
    with pytest.raises(ValueError,match="right-handed"):
        validate_rows(rows)


def test_candidate_source_observation_preserves_same_frame_geometry_and_missing_fields(tmp_path):
    from graspnet_offline.evaluate import source_observation
    cube = dict(color="yellow", center_m=[.4,.1,.6], yaw_rad=.2, edge_m=.05)
    other = dict(color="green", center_m=[.4,.2,.6], yaw_rad=.1, edge_m=.05)
    scene = {"work_table": {"frame_id": "torso_link", "plane_abc": [0,0,.5]}}
    config = {"T_torso_color_optical": np.eye(4).tolist()}
    geometry = dict(scene=scene, cubes=[cube,other], rejected={}, settings_sha256="existing-settings",
                    calibration_verified=False, camera_to_torso_status="inherited_unverified")
    metadata = dict(captured_unix_s=1234.5, camera_serial="fixture-camera")
    observation = source_observation(tmp_path/"snapshot", {"metadata": metadata}, "yellow", config, geometry)
    exported = export_candidates(np.empty((0,17)), "graspnet", source_observation=observation)
    assert exported["source_observation"] == dict(
        schema="g1d_grasp_source_observation_v1", snapshot=str(tmp_path/"snapshot"),
        captured_unix_s=1234.5, camera_serial="fixture-camera", color="yellow", frame_id="torso_link",
        cube=cube, cubes=[cube,other], scene=scene, T_torso_camera=np.eye(4).tolist(),
        settings_sha256="existing-settings", calibration_verified=False,
        camera_to_torso_status="inherited_unverified", geometry_rejected={}, missing_fields=[])
    missing_geometry = dict(geometry, scene=None, cubes=[], rejected={"scene": "fixture rejection"})
    missing = source_observation(tmp_path, {"metadata": {}}, "yellow", config, missing_geometry)
    assert missing["cube"] is None and missing["scene"] is None and missing["cubes"] == []
    assert missing["captured_unix_s"] is None and missing["camera_serial"] is None
    assert set(missing["missing_fields"]) == {"captured_unix_s", "camera_serial", "cube", "scene"}
    assert missing["geometry_rejected"] == {"scene": "fixture rejection"}
    assert export_candidates(np.empty((0,17)), "graspnet")["source_observation"] is None


def test_prepare_saves_observation_from_its_snapshot_geometry(tmp_path, monkeypatch):
    from graspnet_offline import evaluate
    snapshot = tmp_path/"snapshot"
    snapshot.mkdir()
    cv2.imwrite(str(snapshot/"color.png"), np.full((20,20,3), [0,255,255], np.uint8))
    cv2.imwrite(str(snapshot/"depth_raw.png"), np.full((20,20),500,np.uint16))
    metadata = dict(color_shape=[20,20,3], depth_shape=[20,20], depth_scale_m_per_unit=.001,
        color_intrinsics=dict(fx=100,fy=100,ppx=10,ppy=10), captured_unix_s=4321.5, camera_serial="fixture-camera")
    (snapshot/"metadata.json").write_text(json.dumps(metadata))
    cube = dict(color="yellow", center_m=[0,0,.5], yaw_rad=0, edge_m=.05)
    config = dict(T_torso_color_optical=np.eye(4).tolist(), colors={"yellow": [[20,40]]})
    geometry = dict(scene={"fixture_scene": "same-frame"}, cubes=[cube], rejected={}, settings_sha256="existing-settings",
        calibration_verified=False, camera_to_torso_status="inherited_unverified")
    def geometry_for_loaded_snapshot(data):
        assert data["metadata"]["captured_unix_s"] == 4321.5
        return config, geometry
    monkeypatch.setattr(evaluate, "existing_geometry", geometry_for_loaded_snapshot)
    monkeypatch.setattr(evaluate, "check_candidates", lambda rows, *args: {"offline_usable": np.ones(len(rows), bool)})
    monkeypatch.setattr(evaluate, "visualize", lambda *args, **kwargs: None)
    report = dict(cases=[], limitations=[])
    out = tmp_path/"report"
    out.mkdir()
    assert evaluate.prepare_inputs(out, report, [snapshot], "yellow") == 0
    exported = json.loads((out/"00_snapshot/geometry_candidates.json").read_text())
    observation = exported["source_observation"]
    assert observation["snapshot"] == str(snapshot)
    assert observation["captured_unix_s"] == 4321.5
    assert observation["cube"] == cube and observation["scene"] == geometry["scene"]
    assert report["cases"][0]["source_observation"] == observation
    assert report["cases"][0]["input_sha256"] is None


def test_candidate_rejects_bad_dimensions_and_nonfinite():
    row=np.r_[.5,.05,.02,.02,np.eye(3).ravel(),[0,0,.5],-1][None]
    validate_rows(row)
    for column,value in [(1,-.01),(1,.2),(13,float("nan"))]:
        bad=row.copy();bad[0,column]=value
        with pytest.raises(ValueError):validate_rows(bad)


def test_observed_obstacle_empty_grasp_and_target_association():
    runtime=Path.home()/".local/share/g1d-graspnet"
    if not (runtime/"graspnet-baseline/utils/collision_detector.py").exists():
        pytest.skip("requires installed official collision detector")
    sys.path.insert(0,str(runtime/"graspnet-baseline/utils"))
    pytest.importorskip("graspnetAPI")
    from graspnet_offline.evaluate import check_candidates
    row=np.r_[.5,.05,.02,.02,np.eye(3).ravel(),[0,0,.5],-1][None]
    x,y=np.meshgrid(np.linspace(-.03,.015,20),np.linspace(-.02,.02,20))
    target=np.c_[x.ravel(),y.ravel(),np.full(x.size,.5)]
    clear=check_candidates(row,target,target)
    assert clear["offline_usable"][0]
    x,z=np.meshgrid(np.linspace(-.035,.019,25),np.linspace(-.009,.009,12))
    obstacle=np.c_[x.ravel(),np.full(x.size,.03),z.ravel()+.5]
    blocked=check_candidates(row,np.r_[target,obstacle],target)
    assert blocked["observed_cloud_collision"][0]
    assert not blocked["offline_usable"][0]
    empty=check_candidates(row,target+[1,0,0],target+[1,0,0])
    assert empty["empty_closing_volume"][0]
    assert not empty["target_associated"][0]
