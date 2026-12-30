#!/usr/bin/env python3
"""Prepare/review a one-time D435+table calibration, never command the robot.

Input correspondences are measured 3-D points in the D435 color optical frame
and the G1-D torso_link frame. Solving writes candidate files only. Approval
requires operator review and writes another bundle; neither command modifies
the active project files or a running process.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cube_grasp.calibration import solve_camera_to_torso
from cube_grasp.core import digest, read_json
from cube_grasp.calibration_review import init_reuse, prepare_reuse, approve_bundle, seal


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init-reuse", help="freeze inherited config and prepare blank evidence form")
    init.add_argument("--output-dir", type=Path, required=True)
    reuse = commands.add_parser("reuse", help="check existing transform without refitting; candidate only")
    reuse.add_argument("--request-dir", type=Path, required=True)
    reuse.add_argument("--evidence", type=Path, required=True)
    reuse.add_argument("--output-dir", type=Path, required=True)
    solve = commands.add_parser("solve")
    solve.add_argument("--correspondences", type=Path, required=True)
    solve.add_argument("--output-dir", type=Path, required=True)
    solve.add_argument("--measured-work-width-m", type=float, required=True)
    solve.add_argument("--measured-support-near-extension-m", type=float, required=True)
    solve.add_argument("--measured-support-top-below-m", type=float, required=True)
    approve = commands.add_parser("approve")
    approve.add_argument("--candidate-dir", type=Path, required=True)
    approve.add_argument("--output-dir", type=Path, required=True)
    approve.add_argument("--note", required=True)
    approve.add_argument("--confirm-rviz-overlay-and-measured-table", action="store_true", required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("output directory already exists; calibration artifacts are immutable")
    if args.command == "init-reuse":
        init_reuse(ROOT, output)
    elif args.command == "reuse":
        prepare_reuse(args.request_dir, args.evidence, output)
    elif args.command == "solve":
        source = read_json(args.correspondences)
        matrix, report = solve_camera_to_torso(source["camera_optical_m"], source["torso_link_m"])
        if report["rms_m"] > .008 or report["max_error_m"] > .015:
            raise SystemExit("calibration residual exceeds 8 mm RMS / 15 mm max; recapture landmarks")
        camera = read_json(ROOT/"config/cube_grasp.json")
        calibration = read_json(ROOT/"config/cube_scene_calibration.json")
        if source.get("camera_serial") != calibration["camera_serial"]:
            raise SystemExit("calibration landmarks came from a different D435 serial")
        if (not .12 <= args.measured_work_width_m <= .35 or
                not .01 <= args.measured_support_near_extension_m <= .15 or
                not .03 <= args.measured_support_top_below_m <= .15):
            raise SystemExit("measured table dimensions outside supported range")
        camera["T_torso_color_optical"] = matrix.tolist()
        calibration["work_surface"]["width_m"] = args.measured_work_width_m
        calibration["support_surface"]["near_edge_extension_m"] = args.measured_support_near_extension_m
        calibration["support_surface"]["top_below_work_m"] = args.measured_support_top_below_m
        calibration["verified"] = False
        calibration["camera_to_torso_status"] = "solved_pending_physical_review"
        calibration["calibration_id"] = "cube_scene_"+digest(source)[:12]
        report.update(method="solved_correspondences",
                      candidate_settings_sha256=digest({"config": camera, "calibration": calibration}),
                      source_sha256=digest(source),
                      measured_table_m={"work_width":args.measured_work_width_m,
                                        "support_near_extension":args.measured_support_near_extension_m,
                                        "support_top_below":args.measured_support_top_below_m},
                      status="candidate_only", created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                      instructions="Review RGB-D/table overlay and tape-measured height at multiple robot setups; then approve separately.")
        output.mkdir(parents=True)
        write(output/"cube_grasp.json", camera)
        write(output/"cube_scene_calibration.json", calibration)
        write(output/"calibration_report.json", report)
        (output/"evidence").mkdir()
        write(output/"evidence/correspondences.json", source)
        seal(output)
    else:
        approve_bundle(args.candidate_dir, output, args.note)
    print(f"CALIBRATION_BUNDLE={output}")
    print("Active config files were not modified. Stop services, review and deploy the bundle to both machines together.")


if __name__ == "__main__":
    main()
