#!/usr/bin/env python3
"""Build traceable file fixtures and evaluate installed models, without hardware."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from g1_move.core import load_json, project_root, save_json
from g1_move.grasp_evaluation import evaluate_objects
from g1_move.perception_io import load_observation, save_cloud, transform_points


def _box(rng, size, center, count=2000):
    points = (rng.random((count, 3)) - .5) * size
    faces = rng.integers(0, 6, count)
    for axis in range(3):
        for side in range(2):
            mask = faces == 2 * axis + side
            points[mask, axis] = (side - .5) * size[axis]
    return points + center


def _cylinder(rng, radius, height, center, count=2200):
    angles = rng.uniform(0, 2 * np.pi, count)
    radii = np.full(count, radius)
    z = rng.uniform(-height / 2, height / 2, count)
    caps = rng.random(count) < .3
    radii[caps] *= np.sqrt(rng.random(np.sum(caps)))
    z[caps] = rng.choice([-.5, .5], np.sum(caps)) * height
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles), z)) + center


def build_fixtures(root, output, *, local_capture=None, public_data=None):
    """Create eight deterministic stress scenes, optionally recorded/public cases.

    Public pc arrays are retained at original scale and translated only. Their
    semantic labels and original coordinate frame are unknown; the new optical
    placement is explicitly artificial. No provided example grasps are reused.
    """
    root = Path(root).resolve(); output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    cases = []; rng = np.random.default_rng(20261022)
    # A virtual downward-facing camera, in a synthetic tabletop frame only.
    transform = np.array([[1., 0, 0, .5], [0, -1., 0, 0], [0, 0, -1., .65], [0, 0, 0, 1.]])
    calibration = {"schema_version": 1, "T_torso_camera": transform.tolist(),
                   "camera_status": "inferred", "camera_serial": None,
                   "T_grasp_tcp": None, "tcp_status": "missing", "tcp_source_frame": "graspnet_parallel_jaw",
                   "hand": "left_RH56H1", "allow_inferred_preview": False, "execution_allowed": False,
                   "provenance": "artificial_tabletop_frame_for_segmentation_only_not_robot_calibration"}
    calibration_file = output / "synthetic_segmentation_calibration.json"
    save_json(calibration_file, calibration)

    def add(identifier, kind, family, points, colors, origin, selection, transformations, *,
            mode="object", metadata=None, limitations=None, expected_objects=None, calibration_path=None):
        provenance = {"origin": origin, "selection": selection, "transformations": transformations,
                      "partial_geometry": True, "limitations": limitations or []}
        path = output / (identifier + ".npz")
        info = {**(metadata or {}), "source_kind": kind, "case_id": identifier,
                "provenance": provenance, "semantic_label": "unknown" if kind != "synthetic" else "generated_geometry"}
        save_cloud(path, points, colors, metadata=info)
        item = {"id": identifier, "source_kind": kind, "source": str(path), "input_mode": mode,
                "geometry_family": family, "provenance": provenance,
                "calibration": str(calibration_path or calibration_file), "max_inference_objects": 3}
        if expected_objects is not None:
            item["generated_object_count"] = expected_objects
        cases.append(item)

    if local_capture is not None:
        capture = Path(local_capture).resolve()
        # Geometry selectors inspected in the stored RGB image; no class detector.
        selections = [("local_recorded_clutter", None, "mixed", "scene"),
                      ("local_elongated_roi", [507, 148, 619, 222], "elongated_observed_patch", "object"),
                      ("local_irregular_roi", [277, 189, 357, 279], "irregular_observed_patch", "object")]
        for identifier, roi, family, mode in selections:
            obs = load_observation(capture, roi=roi)
            add(identifier, "recorded_local", family, obs["points_camera"], obs["colors"], str(capture),
                "all_valid_depth_then_open3d" if roi is None else "manual_pixel_roi_not_instance_mask",
                [{"operation": "pinhole_deprojection", "depth_limits_m": [.2, 1.2],
                  "intrinsics_source": str(capture / "metadata.json"), "pixel_roi_ltrb": roi}],
                metadata=obs["metadata"], mode=mode, calibration_path=root / "config/grasp_calibration.json",
                limitations=["historical 2026-10-13 recording", "ROI can contain support/background or occluders",
                             "semantic identity and complete surface not annotated"])

    if public_data is not None:
        public_data = Path(public_data).resolve()
        for filename, family in [("1740787897_012511.json", "elongated_observed_patch"),
                                 ("1740788032_190651.json", "flat_observed_patch"),
                                 ("1741385877_42353.json", "compact_observed_patch")]:
            source = public_data / filename
            data = load_json(source); points = np.asarray(data["pc"], dtype=float)
            colors = np.asarray(data["pc_color"], dtype=float) / 255.
            translation = np.array([0., 0., .6]) - points.mean(axis=0)
            add("public_" + source.stem, "public_recorded_geometry", family, points + translation, colors,
                str(source), "official_presegmented_object_pc",
                [{"operation": "translation_only", "translation_m": translation.tolist(),
                  "scale": 1., "original_frame": "unspecified_in_example_json", "synthetic_camera_placement": True}],
                limitations=["public example observed geometry with artificial optical placement",
                             "no semantic label or physical outcome annotation", "no automatic segmentation rerun",
                             "upstream grasp_poses and grasp_conf ignored"])

    x, y = np.meshgrid(np.linspace(.2, .8, 76), np.linspace(-.28, .28, 71))
    table = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    box = _box(rng, [.05, .05, .05], [.5, 0, .025])
    cylinder = _cylinder(rng, .025, .1, [.5, 0, .05])
    irregular = np.vstack((_box(rng, [.09, .025, .05], [.5, 0, .025], 1200),
                           _box(rng, [.025, .07, .08], [.4675, .025, .04], 1200)))
    tiny = _box(rng, [.015, .015, .015], [.5, 0, .0075], 800)
    wide = _box(rng, [.16, .12, .08], [.5, 0, .04], 3200)
    occluded = cylinder[cylinder[:, 0] >= .5]
    clutter = np.vstack((box + [-.16, -.1, 0], cylinder + [.14, -.08, 0], irregular + [0, .14, 0]))
    sparse = box[np.linspace(0, len(box) - 1, 50, dtype=int)]
    geometries = [("box", "box", box, 1), ("cylinder", "cylinder", cylinder, 1),
                  ("irregular", "irregular", irregular, 1), ("tiny", "box", tiny, 1),
                  ("wide", "box", wide, 1), ("occluded", "cylinder", occluded, 1),
                  ("clutter", "mixed", clutter, 3), ("sparse", "box", sparse, 1)]
    for name, family, points, count in geometries:
        scene = points if name == "sparse" else np.vstack((table, points))
        camera = transform_points(scene, np.linalg.inv(transform))
        transformations = [{"operation": "deterministic_surface_generation", "seed": 20261022,
                            "generator": "tools/evaluate_grasp_objects.py", "scale": 1.},
                           {"operation": "synthetic_tabletop_to_virtual_camera", "T_tabletop_camera": transform.tolist()}]
        limits = ["generated geometry; not a sensor observation", "no material/friction/contact evidence"]
        if name == "occluded":
            transformations.append({"operation": "remove_points_where_tabletop_x_below", "threshold_m": .5})
            limits.append("half-space occlusion stress fixture, not a ray-traced depth image")
        if name == "sparse":
            transformations.append({"operation": "uniform_index_subsample", "retained_points": 50})
        add("synthetic_" + name, "synthetic", family, camera, np.tile([.45, .6, .7], (len(camera), 1)),
            "deterministic geometry generator in tools/evaluate_grasp_objects.py", "generated_surface",
            transformations, mode="object" if name == "sparse" else "scene", limitations=limits,
            expected_objects=count)
    manifest = output / "manifest.json"
    save_json(manifest, {"schema_version": 1, "execution_allowed": False, "cases": cases,
                        "description": "recorded/public geometry and synthetic stress cases counted separately"})
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project_root())
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--build-fixtures", type=Path)
    parser.add_argument("--local-capture", type=Path)
    parser.add_argument("--public-data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend-config", type=Path)
    parser.add_argument("--backends", nargs="+", choices=["graspnet", "graspgenx"], default=["graspnet", "graspgenx"])
    parser.add_argument("--num-grasps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args(argv)
    if args.build_fixtures and args.manifest:
        parser.error("choose --build-fixtures or --manifest")
    manifest = args.manifest
    if args.build_fixtures:
        manifest = build_fixtures(args.root, args.build_fixtures, local_capture=args.local_capture, public_data=args.public_data)
        print(json.dumps({"manifest": str(manifest), "execution_allowed": False}), flush=True)
    if args.output:
        if manifest is None:
            parser.error("--output requires --manifest or --build-fixtures")
        report = evaluate_objects(args.root, manifest, args.output, runtime_config=args.backend_config,
                                  backends=tuple(args.backends), num_grasps=args.num_grasps, seed=args.seed,
                                  run_models=not args.skip_inference)
        print(json.dumps(report["summary"], indent=2, ensure_ascii=False, allow_nan=False))
    elif manifest is None:
        parser.error("provide --manifest with --output, or --build-fixtures")


if __name__ == "__main__":
    main()
