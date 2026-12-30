#!/usr/bin/env python3
"""Separate cube-mode CLI; defaults never authorize robot motion."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cube_grasp.core import (candidates, digest, file_digest, read_json)
from cube_grasp.adaptive import load_adaptive_settings


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="offline configuration and dependency check")
    commands.add_parser("demo", help="offline synthetic cube geometry demonstration")
    observe = commands.add_parser("observe", help="save one stable real observation, no motion")
    observe.add_argument("--color", required=True)
    preview = commands.add_parser("preview-scene", help="show live table/cube collision objects in RViz; no motion")
    preview.add_argument("--color", required=True)
    register = commands.add_parser("register", help="read current successful contact pose via FK, no motion")
    register.add_argument("--color", required=True)
    register.add_argument("--observation", type=Path, required=True)
    register.add_argument("--output", type=Path, required=True)
    register.add_argument("--confirm-cube-unmoved", action="store_true", required=True)
    register.add_argument("--note", required=True)
    approve = commands.add_parser("approve-template", help="record operator review of a measured TCP template")
    approve.add_argument("--template", type=Path, required=True)
    approve.add_argument("--confirm-contact", action="store_true", required=True)
    approve.add_argument("--note", required=True)
    plan = commands.add_parser("plan", help="MoveIt plan and RViz preview only")
    plan.add_argument("--color", required=True)
    source = plan.add_mutually_exclusive_group(required=True)
    source.add_argument("--template", type=Path)
    source.add_argument("--graspnet-candidates", type=Path)
    plan.add_argument("--grasp-calibration", type=Path)
    execute = commands.add_parser("execute", help="explicit real grasp + 5 cm lift, requires typed review phrase")
    execute.add_argument("--run", type=Path, required=True)
    clear = commands.add_parser("clear-scene", help="remove cube collision/attachment records after physical release")
    clear.add_argument("--confirm-object-released", action="store_true", required=True)
    result = commands.add_parser("result", help="record a human-observed outcome independently of action status")
    result.add_argument("--run", type=Path, required=True)
    result.add_argument("--outcome", choices=["success", "failure", "uncertain"], required=True)
    result.add_argument("--note", default="")
    args = parser.parse_args(argv)
    if args.command == "plan" and bool(args.graspnet_candidates) != bool(args.grasp_calibration):
        parser.error("--graspnet-candidates and --grasp-calibration must be supplied together")
    return parser, args


def main():
    parser, args = parse_args()
    config, calibration, settings_hash = load_adaptive_settings(
        ROOT, require_verified=args.command in ("register", "approve-template", "plan", "execute")
    )
    if args.command == "doctor":
        import importlib.util
        import g1dctl
        ok = g1dctl.run_doctor(require_verified_geometry=False, check_geometry=False)
        print(f"ADAPTIVE calibration hash: {settings_hash}")
        print(f"CALIBRATION verified={calibration['verified']} camera={calibration['camera_to_torso_status']}; left TCP requires a separately approved contact template")
        for dependency in ("numpy", "cv2", "rclpy", "moveit_msgs"):
            print(f"{'AVAILABLE' if importlib.util.find_spec(dependency) else 'MISSING IN THIS SHELL'} {dependency}")
        print("CAMERA BOARD: numpy, OpenCV, pyrealsense2 in tv_jetson; cube mode does not load AnyGrasp.")
        print("SITE CHECK PENDING: one-time camera/TCP calibration, dynamic-scene RViz review, physical grasp trials.")
        raise SystemExit(0 if ok else 2)
    if args.command == "demo":
        subprocess.run([sys.executable, str(ROOT/"tools/cube_demo.py")], check=True)
        return
    if args.command == "approve-template":
        template = read_json(args.template)
        if template.get("status") != "captured_unreviewed" or not template.get("robot_model_sha256"):
            raise SystemExit("Only a measured, unreviewed template can be approved.")
        template["status"] = "operator_verified"
        candidates(template["reference_cube"], template, settings_hash, config)
        template["review"] = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "note": args.note, "contact_confirmed": True}
        temporary = args.template.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(template, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        os.replace(temporary, args.template)
        print(f"APPROVED {args.template}")
        return
    if args.command == "result":
        run = args.run.resolve()
        if not (run/"plan.json").is_file() or not (run/"execution.json").is_file():
            raise SystemExit("This run has no execution attempt to assess.")
        record = {"outcome": args.outcome, "source": "human_visual_judgment", "note": args.note,
                  "utc": dt.datetime.now(dt.timezone.utc).isoformat(), "plan_sha256": file_digest(run/"plan.json"),
                  "execution_status_at_review": read_json(run/"execution.json")["status"]}
        with (run/"human_results.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False)+"\n")
        print(f"RECORDED human outcome={args.outcome}")
        return
    if getattr(args, "color", None) is not None and args.color not in config["colors"]:
        parser.error("--color must be one of: "+", ".join(config["colors"]))
    if args.command == "execute":
        run = args.run.resolve()
        if not (run/"plan.json").is_file():
            parser.error("--run must point to an existing cube plan")
    else:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run = ROOT/"runs"/f"cube-{args.command}-{stamp}"
        run.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["G1D_RUN_DIR"] = str(run)
    env.pop("G1D_PREVIOUS_PLANNER_PREVIEW", None)
    env.update(RMW_IMPLEMENTATION="rmw_cyclonedds_cpp", ROS_DOMAIN_ID="0", ROS_LOCALHOST_ONLY="0",
               CYCLONEDDS_URI=str(Path.home()/"cyclonedds_ws/cyclonedds.xml"))
    argv = [sys.executable, str(ROOT/"laptop/pipeline/color_cube_runtime.py"), args.command, "--run", str(run)]
    for name in ("color", "template", "graspnet_candidates", "grasp_calibration", "observation", "output", "note"):
        value = getattr(args, name, None)
        if value is not None:
            argv.extend(["--"+name.replace("_", "-"), str(value.resolve() if isinstance(value, Path) else value)])
    if args.command == "register":
        argv.append("--confirm-cube-unmoved")
    if args.command == "clear-scene":
        argv.append("--confirm-object-released")
    print(f"RUN_DIR={run}", flush=True)
    subprocess.run(argv, env=env, check=True)


if __name__ == "__main__":
    main()
