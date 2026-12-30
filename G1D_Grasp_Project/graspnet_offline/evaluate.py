"""Reproducible offline inference; never imports the robot's execution pipeline."""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np

from .data import (export_candidates, geometric_rows, load_snapshot, sha256,
                   target_mask, validate_rows)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME = Path.home()/".local/share/g1d-graspnet"


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def existing_geometry(data):
    from cube_grasp.adaptive import load_adaptive_settings, estimate_scene, validate_adaptive_cube
    from cube_grasp.perception import detect_cubes
    config, calibration, digest = load_adaptive_settings(ROOT, require_verified=False)
    result = dict(settings_sha256=digest, calibration_verified=calibration["verified"],
                  camera_to_torso_status=calibration["camera_to_torso_status"],
                  scene=None, cubes=[], rejected={})
    try:
        scene, table_points = estimate_scene(data["bgr"], data["points"], data["pixels"], config, calibration)
        result["scene"] = scene
        cubes, rejected = detect_cubes(data["bgr"], data["points"], data["pixels"], config, scene)
        for cube in cubes:
            try:
                validate_adaptive_cube(cube, scene, config, calibration, table_points,
                                       min_ring_hits=8 if calibration["verified"] else 6)
                result["cubes"].append(cube)
            except ValueError as exc:
                rejected[cube["color"]] = str(exc)
        result["rejected"] = rejected
    except ValueError as exc:
        result["rejected"]["scene"] = str(exc)
    return config, result


def source_observation(directory, data, color, config, geometry):
    """Bind candidates to this loaded frame and its geometry, never a later live frame."""
    metadata = data["metadata"]
    cubes = geometry.get("cubes", [])
    matching = [cube for cube in cubes if cube["color"] == color]
    observation = dict(schema="g1d_grasp_source_observation_v1", snapshot=str(Path(directory).resolve()),
        captured_unix_s=metadata.get("captured_unix_s"), camera_serial=metadata.get("camera_serial"),
        color=color, frame_id="torso_link", cube=matching[0] if len(matching) == 1 else None,
        cubes=cubes, scene=geometry.get("scene"), T_torso_camera=config["T_torso_color_optical"],
        settings_sha256=geometry.get("settings_sha256"), calibration_verified=geometry.get("calibration_verified"),
        camera_to_torso_status=geometry.get("camera_to_torso_status"), geometry_rejected=geometry.get("rejected", {}))
    observation["missing_fields"] = [key for key in ("captured_unix_s", "camera_serial", "cube", "scene")
                                     if observation[key] is None]
    return observation


def check_candidates(rows, points, target_points=None):
    from graspnetAPI import GraspGroup
    from collision_detector import ModelFreeCollisionDetector
    from scipy.spatial import cKDTree
    rows = validate_rows(rows)
    detector = ModelFreeCollisionDetector(points, voxel_size=.005)
    collision, empty = [], []
    for start in range(0, len(rows), 32):
        c, e = detector.detect(GraspGroup(rows[start:start+32]), approach_dist=.05,
                              collision_thresh=.01, return_empty_grasp=True, empty_thresh=.01)
        collision.extend(c.tolist())
        empty.extend(e.tolist())
    collision, empty = np.asarray(collision, bool), np.asarray(empty, bool)
    target = np.ones(len(rows), dtype=bool)
    if target_points is not None:
        target[:] = False
        if len(target_points):
            distances = cKDTree(target_points).query(rows[:, 13:16])[0]
            for i, row in enumerate(rows):
                local = (target_points-row[13:16]) @ row[4:13].reshape(3, 3)
                inside = ((np.abs(local[:, 2]) < row[2]/2) &
                          (np.abs(local[:, 1]) < row[1]/2) &
                          (local[:, 0] > row[3]-.06) & (local[:, 0] < row[3]))
                target[i] = distances[i] <= .025 and np.count_nonzero(inside) >= 10
    usable = target & ~collision & ~empty
    return dict(target_associated=target, observed_cloud_collision=collision,
                empty_closing_volume=empty, offline_usable=usable)


def wire(row):
    """Same 60 mm fingers / 10 mm palm as official point-cloud collision proxy."""
    w, h, d = row[1:4]
    # A wire represents inner finger faces and palm; full dimensions are in JSON.
    p = np.array([[d, -w/2, 0], [d-.06, -w/2, 0], [d-.06, w/2, 0], [d, w/2, 0]])
    return p @ row[4:13].reshape(3, 3).T + row[13:16]


def visualize(out, data, rows, checks, target=None, label="GRASPNET", score_label="score"):
    import plotly.graph_objects as go
    import open3d as o3d
    from graspnetAPI import GraspGroup
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(data["points"])
    cloud.colors = o3d.utility.Vector3dVector(data["colors"])
    o3d.io.write_point_cloud(str(out/"scene.ply"), cloud)
    usable = rows[checks["offline_usable"]]
    distinct = GraspGroup(usable).nms().grasp_group_array if len(usable) else usable
    shown = distinct[np.argsort(-distinct[:, 0])[:20]]
    if len(shown):
        mesh = o3d.geometry.TriangleMesh()
        for gripper in GraspGroup(shown).to_open3d_geometry_list():
            mesh += gripper
        o3d.io.write_triangle_mesh(str(out/"parallel_jaw_candidates.ply"), mesh)
    indices = np.linspace(0, len(data["points"])-1, min(20000, len(data["points"])), dtype=int)
    pc, colors = data["points"][indices], data["colors"][indices]
    colors = [f"rgb({r},{g},{b})" for r,g,b in (colors*255).astype(int)]
    figure = go.Figure(go.Scatter3d(x=pc[:,0], y=pc[:,1], z=pc[:,2], mode="markers",
                                   marker=dict(size=1.5, color=colors), name="RGB-D"))
    overlay = data["bgr"].copy()
    if target is not None:
        contours, _ = cv2.findContours(target.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 0, 255), 1)
    intr = data["intrinsics"]
    for i, row in enumerate(shown):
        p = wire(row)
        figure.add_trace(go.Scatter3d(x=p[:,0], y=p[:,1], z=p[:,2], mode="lines",
            line=dict(width=4), name=f"candidate {i} {score_label}: {row[0]:.3f}"))
        if np.all(p[:,2] > 0):
            uv = np.c_[p[:,0]/p[:,2]*intr["fx"]+intr["ppx"],
                       p[:,1]/p[:,2]*intr["fy"]+intr["ppy"]]
            cv2.polylines(overlay, [np.rint(uv).astype(np.int32)], False, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.rectangle(overlay, (0,0), (overlay.shape[1],32), (25,25,25), -1)
    cv2.putText(overlay, f"{label} | OFFLINE | usable={len(usable)} | shown={len(shown)}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out/"overlay.png"), overlay)
    figure.update_layout(title=f"{label}: offline parallel-jaw proposals — not RH56H1 or motion validation",
        scene=dict(aspectmode="data", xaxis_title="camera x right / m",
                   yaxis_title="camera y down / m", zaxis_title="camera z forward / m"))
    figure.write_html(str(out/"candidates.html"), include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--snapshot", type=Path, action="append", default=[])
    parser.add_argument("--all-snapshots", action="store_true")
    parser.add_argument("--color", choices=["yellow", "green"], default="yellow")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true", help="Validate inputs/geometry without any weights or inference")
    parser.add_argument("--verify-artifacts", action="store_true",
                        help="Audit registered source/checkpoint hashes and record snapshot file hashes")
    parser.add_argument("--official-example", action="store_true",
                        help="Also run the author's example and warmup before requested snapshots")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    out = args.output or ROOT/"runs"/("graspnet-offline-"+dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema="g1d_graspnet_offline_report_v1", execution_allowed=False,
        status="running", artifact_verification_requested=args.verify_artifacts,
        official_example={"status": "not_requested"}, cases=[], limitations=[
            "Single aligned RGB-D stills; no physical success measurement or temporal stability test.",
            "Sampling repeatability is measured on identical inputs, not new camera frames.",
            "Collision test sees only observed depth and uses a parallel-jaw proxy, not RH56H1/arm.",
            "Target association uses a colour/depth mask, not manually labelled ground truth.",
            "Existing geometry uses inherited unverified camera extrinsics.",
            "Geometric side-grasp proxies are not verified cube/TCP hand templates."])
    try:
        repo = args.runtime/"graspnet-baseline"
        checkpoint = args.runtime/"checkpoint-rs.tar"
        if args.verify_artifacts:
            lock = json.loads((ROOT/"config/graspnet_offline.lock.json").read_text())
            commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            if commit != lock["baseline_commit"]:
                raise ValueError("source commit differs from lock")
            report["lock"] = lock
            report["baseline_local_diff"] = subprocess.check_output(["git", "-C", str(repo), "diff"], text=True)
            environment_lock = json.loads((args.runtime/"environment.lock.json").read_text())
            from tools.graspnet_environment_manifest import fingerprint
            for name, expected in environment_lock["sources"].items():
                if fingerprint(args.runtime/name) != expected["tracked_files_sha256"]:
                    raise ValueError(f"{name} source changed since environment build")
            report["environment_lock"] = environment_lock
        for sub in ("models", "dataset", "utils", ""):
            sys.path.insert(0, str(repo/sub))
        snapshots = list(args.snapshot)
        if args.all_snapshots:
            snapshots += sorted(p.parent for p in (ROOT/"runs").glob("*/metadata.json")
                                if (p.parent/"depth_raw.png").exists())
        snapshots = list(dict.fromkeys(p.resolve() for p in snapshots))
        if args.prepare_only:
            return prepare_inputs(out, report, snapshots, args.color, verify_artifacts=args.verify_artifacts)
        checkpoint_lock = args.runtime/"checkpoint.lock.json"
        if not checkpoint_lock.exists() or not checkpoint.exists():
            raise FileNotFoundError("Official checkpoint not registered. Run: ./g1d-graspnet-offline register /path/to/checkpoint-rs.tar")
        weights = json.loads(checkpoint_lock.read_text())
        if args.verify_artifacts and sha256(checkpoint) != weights["sha256"]:
            raise ValueError("checkpoint checksum differs from registered file")
        report["checkpoint"] = weights
        import torch
        import importlib
        argv = sys.argv
        try:
            sys.argv = ["demo.py", "--checkpoint_path", str(checkpoint)]
            official = importlib.import_module("demo")
        finally:
            sys.argv = argv
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for official PointNet++ operators")
        torch.set_num_threads(4)
        report["environment"] = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), gpu_total_mib=torch.cuda.get_device_properties(0).total_memory/2**20)
        original_load = torch.load
        try:
            # Only tensors/basic structures from checkpoint; never execute arbitrary pickle globals.
            torch.load = lambda *a, **kw: original_load(*a, **{**kw, "weights_only": True})
            net = official.get_net()
        finally:
            torch.load = original_load
        np.random.seed(0)
        torch.manual_seed(0)

        def infer(points, seed):
            rng = np.random.default_rng(seed)
            n = len(points)
            if n < 100:
                raise ValueError("too few points for model input")
            idx = rng.choice(n, 20000, replace=n < 20000)
            tensor = torch.from_numpy(points[idx][None].astype(np.float32)).cuda()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            gg = official.get_grasps(net, {"point_clouds": tensor})
            torch.cuda.synchronize()
            metrics = dict(inference_s=time.perf_counter()-start,
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            raw = gg.grasp_group_array
            valid = np.isfinite(raw).all(axis=1) & (raw[:,1:4] > 0).all(axis=1) & (raw[:,1] <= .1001)
            metrics["invalid_dimension_or_nonfinite_count"] = int((~valid).sum())
            return validate_rows(raw[valid]), metrics

        if args.official_example:
            # Run the author's unmodified input loader, network, decoding and default collision filter.
            inputs, example_cloud = official.get_and_process_data(str(repo/"doc/example_data"))
            with torch.no_grad():
                official.get_grasps(net, inputs)  # warmup excluded from timing
            official_out = out/"official_example"
            official_out.mkdir()
            torch.cuda.synchronize()
            start = time.perf_counter()
            example_gg = official.get_grasps(net, inputs)
            torch.cuda.synchronize()
            official_elapsed = time.perf_counter()-start
            filtered = official.collision_detection(example_gg, np.asarray(example_cloud.points))
            from scipy.io import loadmat
            example_meta = loadmat(repo/"doc/example_data/meta.mat")
            k = example_meta["intrinsic_matrix"]
            example_data = dict(points=np.asarray(example_cloud.points), colors=np.asarray(example_cloud.colors),
                bgr=cv2.imread(str(repo/"doc/example_data/color.png")),
                intrinsics=dict(fx=k[0,0], fy=k[1,1], ppx=k[0,2], ppy=k[1,2]))
            raw_example = example_gg.grasp_group_array
            valid_example = np.isfinite(raw_example).all(axis=1) & (raw_example[:,1:4] > 0).all(axis=1) & (raw_example[:,1] <= .1001)
            exrows = validate_rows(raw_example[valid_example])
            exchecks = check_candidates(exrows, example_data["points"])
            save_json(official_out/"candidates.json", export_candidates(exrows, "graspnet", exchecks))
            visualize(official_out, example_data, exrows, exchecks)
            report["official_example"] = dict(raw_count=len(exrows), official_default_filtered_count=len(filtered),
                invalid_dimension_or_nonfinite_count=int((~valid_example).sum()),
                project_filter_usable_count=int(exchecks["offline_usable"].sum()), inference_s=official_elapsed,
                status="passed" if len(filtered) else "no_candidates", input_source="official doc/example_data",
                display_only_change="headless HTML/PLY instead of opening Open3D window")
        save_json(out/"report.json", report)
        for index, directory in enumerate(snapshots):
            case_out = out/f"{index:02d}_{directory.name}"
            case_out.mkdir()
            case = dict(snapshot=str(directory), output=str(case_out), color=args.color, repeats=[])
            try:
                data = load_snapshot(directory, verify_artifacts=args.verify_artifacts)
                case["input_sha256"] = data["hashes"]
                config, geometry = existing_geometry(data)
                observation = source_observation(directory, data, args.color, config, geometry)
                case["source_observation"] = observation
                save_json(case_out/"existing_geometry.json", geometry)
                case["geometry_rejected"] = geometry["rejected"]
                mask = target_mask(data, args.color, config, geometry["scene"])
                cv2.imwrite(str(case_out/"target_mask.png"), mask.astype(np.uint8)*255)
                target_points = data["xyz"][mask]
                low, high = np.quantile(target_points, [.02,.98], axis=0)
                # Includes local tabletop/context; collision filtering always uses the full depth cloud.
                in_roi = np.all((data["points"] >= low-.12) & (data["points"] <= high+.12), axis=1)
                inference_points = data["points"][in_roi]
                case.update(target_points=len(target_points), input_points=len(inference_points),
                    full_collision_cloud_points=len(data["points"]),
                    input_policy="target colour/depth AABB plus 120 mm context, 20000 sampled points",
                    roi_low_m=(low-.12).tolist(), roi_high_m=(high+.12).tolist())
                best_positions = []
                for repeat in range(args.repeats):
                    rows, metrics = infer(inference_points, repeat)
                    checks = check_candidates(rows, data["points"], target_points)
                    save_json(case_out/f"candidates_seed{repeat}.json",
                              export_candidates(rows, "graspnet", checks, source_observation=observation))
                    usable = rows[checks["offline_usable"]]
                    from graspnetAPI import GraspGroup
                    metrics.update(seed=repeat, raw_count=len(rows),
                        target_count=int(checks["target_associated"].sum()),
                        usable_count=len(usable), distinct_usable_count=len(GraspGroup(usable).nms()) if len(usable) else 0,
                        observed_collision_count=int(checks["observed_cloud_collision"].sum()))
                    if len(usable):
                        best = usable[np.argmax(usable[:,0])]
                        metrics["top_candidate_position_m"] = best[13:16].tolist()
                        best_positions.append(best[13:16])
                    case["repeats"].append(metrics)
                    if repeat == 0:
                        visualize(case_out, data, rows, checks, mask)
                matching = [cube for cube in geometry["cubes"] if cube["color"] == args.color]
                if len(matching) == 1:
                    grows = geometric_rows(matching[0], config["T_torso_color_optical"])
                    gchecks = check_candidates(grows, data["points"], target_points)
                    save_json(case_out/"geometry_candidates.json",
                              export_candidates(grows, "cube_geometry_side_proxy", gchecks, source_observation=observation))
                    case["geometric_proxy"] = dict(raw_count=len(grows), usable_count=int(gchecks["offline_usable"].sum()),
                        cube=matching[0], hand_tcp_template_used=False,
                        note="existing cube pose plus four analytical parallel-jaw side proxies; not existing verified RH56H1 candidates")
                else:
                    case["geometric_proxy"] = dict(raw_count=0, usable_count=0, reason="existing geometry rejected target")
                case["top_position_sampling_spread_m"] = (float(np.max(np.linalg.norm(
                    np.asarray(best_positions)[:,None]-np.asarray(best_positions)[None,:], axis=-1)))
                    if len(best_positions) > 1 else None)
                case["status"] = "offline_candidates_found" if all(r["usable_count"] for r in case["repeats"]) else "insufficient_candidates"
            except Exception as exc:
                case.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                (case_out/"error.txt").write_text(traceback.format_exc())
            report["cases"].append(case)
            save_json(out/"report.json", report)
            print(json.dumps({"snapshot": directory.name, "status": case["status"],
                              "counts": [r["usable_count"] for r in case["repeats"]]}, ensure_ascii=False), flush=True)
        report["status"] = "completed_with_failures" if any(c["status"] == "failed" for c in report["cases"]) else "completed"
        save_json(out/"report.json", report)
        make_report(out, report)
        print(f"REPORT={out/'report.html'}", flush=True)
        return 1 if report["status"] == "completed_with_failures" else 0
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save_json(out/"report.json", report)
        (out/"error.txt").write_text(traceback.format_exc())
        print(f"OFFLINE_ERROR: {exc}\nREPORT={out/'report.json'}", file=sys.stderr)
        return 1


def prepare_inputs(out, report, snapshots, color, *, verify_artifacts=False):
    """An honest partial report: data/geometry only, never fabricated network results."""
    report["model_inference_performed"] = False
    report["official_example"] = {"status": "not_run_prepare_only"}
    for index, directory in enumerate(snapshots):
        case_out = out/f"{index:02d}_{directory.name}"
        case_out.mkdir()
        case = dict(snapshot=str(directory), output=str(case_out), color=color, repeats=[])
        try:
            data = load_snapshot(directory, verify_artifacts=verify_artifacts)
            case.update(input_sha256=data["hashes"], valid_points=len(data["points"]),
                        depth_range_m=[float(data["points"][:,2].min()),float(data["points"][:,2].max())])
            config, geometry = existing_geometry(data)
            observation = source_observation(directory, data, color, config, geometry)
            case["source_observation"] = observation
            save_json(case_out/"existing_geometry.json", geometry)
            case["geometry_rejected"] = geometry["rejected"]
            mask = None
            try:
                mask = target_mask(data, color, config, geometry["scene"])
                cv2.imwrite(str(case_out/"target_mask.png"), mask.astype(np.uint8)*255)
                case["target_points"] = int(mask.sum())
            except ValueError as exc:
                case["target_error"] = str(exc)
            matching = [c for c in geometry["cubes"] if c["color"] == color]
            if matching and mask is not None:
                rows = geometric_rows(matching[0], config["T_torso_color_optical"])
                checks = check_candidates(rows, data["points"], data["xyz"][mask])
                save_json(case_out/"geometry_candidates.json",
                          export_candidates(rows, "cube_geometry_side_proxy", checks, source_observation=observation))
                case["geometric_proxy"] = dict(raw_count=len(rows), usable_count=int(checks["offline_usable"].sum()),
                                               hand_tcp_template_used=False)
            else:
                rows = np.empty((0,17))
                checks = {k: np.empty(0,dtype=bool) for k in ("offline_usable",)}
                case["geometric_proxy"] = dict(raw_count=0, usable_count=0)
            visualize(case_out, data, rows, checks, mask, label="GEOMETRY PROXY; NO MODEL")
            case["status"] = "inputs_ready_model_pending" if mask is not None else "target_roi_rejected"
        except Exception as exc:
            case.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            (case_out/"error.txt").write_text(traceback.format_exc())
        report["cases"].append(case)
        print(json.dumps({"snapshot":directory.name,"status":case["status"]},ensure_ascii=False),flush=True)
    report["status"] = "prepared_awaiting_official_checkpoint"
    save_json(out/"report.json", report)
    make_report(out, report)
    print(f"REPORT={out/'report.html'}",flush=True)
    return 1 if any(c["status"]=="failed" for c in report["cases"]) else 0


def make_report(out, report):
    import html
    esc = html.escape
    body = ['<h1>GraspNet 离线验证</h1><p>仅评测平行夹爪候选；没有机器人运动或真机抓取成功结论。</p>']
    if (out/"official_example/candidates.html").exists():
        body.append('<p><a href="official_example/candidates.html">官方样例 3D</a></p>')
    body.append('<p><a href="report.json">完整数据</a></p>')
    example = report.get("official_example", {})
    if "official_default_filtered_count" in example:
        body.append(f'<p>官方样例：默认碰撞筛选保留 {example["official_default_filtered_count"]} 个候选。'
                    '项目筛选采用不同体素尺寸并检查空抓，两种数量不可按严格程度直接排序。</p>')
    if report.get("model_inference_performed") is False:
        body.append('<p><b>等待官方权重：尚未进行模型推理。图中如有夹爪，均为几何侧抓代理。</b></p>')
    body.append('<table><tr><th>快照</th><th>状态</th><th>各次可用候选</th><th>几何侧抓代理</th><th>推理秒</th></tr>')
    for c in report["cases"]:
        name = Path(c["output"]).name
        snapshot_name = esc(Path(c["snapshot"]).name)
        cell = (f'<a href="{esc(name)}/candidates.html">{snapshot_name}</a>'
                if (out/name/"candidates.html").exists() else snapshot_name)
        body.append(f'<tr><td>{cell}</td>'
            f'<td>{esc(c["status"])}</td><td>{[r["usable_count"] for r in c["repeats"]] if c["repeats"] else "未运行"}</td>'
            f'<td>{c.get("geometric_proxy",{}).get("usable_count", "—")}</td>'
            f'<td>{[round(r["inference_s"],3) for r in c["repeats"]]}</td></tr>')
    body.append('</table><h2>结果图</h2>')
    for c in report["cases"]:
        name = Path(c["output"]).name
        body.append(f'<h3>{esc(Path(c["snapshot"]).name)}</h3>')
        if (out/name/"overlay.png").exists():
            body.append(f'<img src="{esc(name)}/overlay.png" width="640">')
        if "error" in c:
            body.append(f'<p>{esc(c["error"])}</p>')
    body.append('<h2>范围与限制</h2><ul>'+''.join('<li>'+esc(s)+'</li>' for s in report['limitations'])+'</ul>')
    (out/"report.html").write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>GraspNet 离线验证</title>'
        '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;color:#263448;background:#f6f8fb}'
        'table{border-collapse:collapse;width:100%}td,th{padding:12px;border:1px solid #ccd6e0;text-align:left}'
        'img{max-width:100%;border-radius:8px}a{color:#1564aa}</style>'+''.join(body)+'</html>')


if __name__ == "__main__":
    raise SystemExit(main())
