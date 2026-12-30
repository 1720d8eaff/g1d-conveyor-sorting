#!/usr/bin/env python3
"""One offline dynamic-policy/model replay from saved robot geometry.

No transport modules are imported. The actuator follows proposed setpoints
ideally; finger feedback is synthetic, and synthetic post-close object motion
follows the palm by assumption. This tests control/state-machine integration,
not contact physics or real grasp success. All physical-success fields remain
false even when the policy accepts the explicitly synthetic visual evidence.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
BASE = ROOT / "runs/hardware_baseline_20261026"
DEFAULT_PREPARED = BASE / "web_preaction_20261026_153234_b1f52553"
DEFAULT_TARGET = BASE / "web_grasp_20261026_153354_b70ef3e5/observation_0027/real_target.json"


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    return value


def load(path):
    return json.loads(Path(path).read_text())


def replay(args):
    from g1_move.conveyor_dynamic_grasp import ClosureProgress, DynamicGraspPolicy, MovingGraspTarget
    from g1_move.conveyor_dynamic_model import DynamicRobotModel
    from g1_move.conveyor_sim import _quat_rotation, _rotation_error

    if not math.isfinite(args.max_sim_seconds) or not 0 < args.max_sim_seconds <= 60.:
        raise ValueError("This single replay is bounded to at most 60 simulated seconds")
    target_velocity = np.asarray(args.velocity_m_s, dtype=float)
    if target_velocity.shape != (3,) or not np.isfinite(target_velocity).all():
        raise ValueError("Target velocity must contain three finite AGV-frame metres/second values")
    args.output.mkdir(parents=True, exist_ok=True)
    record = load(args.prepared_run / "real_first_step.json")
    plan_path = args.prepared_run / "moveit_preaction_plan.json"
    prepared = load(plan_path)
    target = load(args.target)
    request = load(target["request_path"])
    hardware_config = load(ROOT / "config/hardware.json")  # Values only, no client construction.
    hardware_config['conveyor_grasp_control_mode'] = args.control_mode
    hand_config = load(ROOT / "config/conveyor_legacy_hand.json")
    open_angles = np.array([0. if value is None else value for value in hand_config["commands"]["PREOPEN"]["six_channel_values"]])
    close_angles = np.array([0. if value is None else value for value in hand_config["commands"]["CLOSE"]["six_channel_values"]])
    close_duration = hand_config["simulation_timing"]["close_duration_s"]
    positions = dict(record["final_joint_positions"])
    command = dict(record["nominal_joint_positions"])
    model = None
    start = time.monotonic()
    result = dict(schema_version=1, scope="offline_saved_geometry_ideal_feedback_replay",
        hardware_commands_sent=0, network_connections_opened=0, physical_grasp_verified=False,
        sources=dict(preaction_result=str(args.prepared_run / "real_first_step.json"),
                     prepared_plan=str(plan_path), target=str(args.target)),
        assumptions=dict(actuator="ideal_setpoint_following_after_each_discrete_control_tick",
                         initial_state="saved_preaction_end_measurement_not_original_grasp_instant",
                         previous_command="saved_nominal_preaction_endpoint_preserved",
                         object="constant_velocity_until_synthetic_attachment_at_lift_transition",
                         fingers="synthetic_interpolation_of_existing_PREOPEN_CLOSE_values",
                         visual="synthetic_fresh_points_follow_palm_during_lift_by_assumption",
                         contact_physics_simulated=False, live_camera_used=False,
                         force_feedback="synthetic_raw_zero_values_not_contact_evidence"),
        initial_measured_positions=positions, initial_nominal_command=command,
        control_mode=args.control_mode,
        initial_max_nominal_measured_delta_rad=max(abs(positions[name]-command[name]) for name in command),
        stages=[], completed=False, status="started", max_sim_seconds=args.max_sim_seconds,
        target_velocity_agv_m_s=target_velocity, target_motion="moving" if np.linalg.norm(target_velocity) else "static")
    durations, close_time, closure, action, proposal = [], None, None, None, None
    now = 0.
    try:
        model = DynamicRobotModel(ROOT, prepared, hardware_config)
        initial = model.observe(positions)
        torso = np.asarray(initial["T_base_torso"])
        T_base_camera = torso @ np.asarray(request["T_torso_camera"])
        target_tcp = torso[:3, :3] @ np.asarray(target["tcp_target_torso"]["position_m"]) + torso[:3, 3]
        rotation = torso[:3, :3] @ _quat_rotation(target["tcp_target_torso"]["quaternion_xyzw"])
        camera_center = np.asarray(request["observed_object_center_camera_m"])
        tracker = MovingGraspTarget("offline_replay", "synthetic_saved_camera", T_base_camera,
                                    camera_center, target_tcp, moving_camera=True)
        center = tracker.to_base(camera_center)
        policy = DynamicGraspPolicy()
        follower = None
        if getattr(args, 'whole_stage', False):
            from g1_move.conveyor_grasp_planner import GraspStagePlanner, JointPathFollower, mapped_candidates
            if np.linalg.norm(target_velocity) > .003:
                raise ValueError('Whole-stage replay is currently for stationary targets')
            global_plan = GraspStagePlanner(model).plan(positions, command, mapped_candidates(target, torso))
            result['whole_stage_plan'] = global_plan
            (args.output/'whole_stage_plan.json').write_text(json.dumps(plain(global_plan), indent=2))
            if global_plan['status'] != 'planned':
                raise RuntimeError('whole_stage_'+global_plan['status'])
            tracker.offset += np.asarray(global_plan['target_position_m'])-target_tcp
            rotation = np.asarray(global_plan['target_rotation'])
            follower = JointPathFollower(global_plan)
        dt = policy.config.period_s
        result.update(initial_tcp_m=initial["position_m"], static_target_tcp_m=target_tcp,
                      static_target_center_m=center, arm_speed_cap_rad_s=model.arm_speed, period_s=dt,
                      controlled_joint_names=model.joint_names, waist_speed_cap_rad_s=model.waist_speed)

        def observe(seq, stamp, point):
            # Render the synthetic point through the camera's CURRENT waist
            # pose, then recover the world point with that frame's same pose.
            frame_torso = model._fk(model._torso_chain, {**model._saved_positions, **positions})
            frame_camera = frame_torso @ np.asarray(request['T_torso_camera'])
            inverse = np.linalg.inv(frame_camera)
            camera_point = inverse[:3, :3] @ point + inverse[:3, 3]
            tracker.observe(dict(status="ready", source_session="offline_replay", seq=seq,
                                 camera_serial="synthetic_saved_camera", target_camera_m=camera_point),
                            dict(source_session="offline_replay", camera_serial="synthetic_saved_camera",
                                 seq=seq, board_received_monotonic_s=stamp),
                            T_base_camera=frame_camera, T_base_torso=frame_torso)

        for index in range(20):
            stamp = (index-20)*dt
            observe(index, stamp, center + target_velocity*stamp)
        previous_stage = None
        with (args.output / "trace.jsonl").open("w") as trace:
            for index in range(math.floor(args.max_sim_seconds/dt)+1):
                now = index*dt
                tick = time.monotonic()
                fraction = 0. if close_time is None else min(1., max(0., (now-close_time)/close_duration))
                finger_angles = open_angles + fraction*(close_angles-open_angles)
                hand = dict(ready=True, angle=dict(values=finger_angles.tolist(), finger_ids=list(range(1, 7)),
                            received_board_monotonic_s=now), force=dict(values=[0]*6, source="synthetic"),
                            command_acks={} if close_time is None else {1: dict(command="close", status="controller_ack",
                                                                             board_monotonic_s=close_time+.001)})
                model.set_hand_closure(fraction)
                measured = model.observe(positions)
                if policy.stage in ("lifting", "holding", "completed"):
                    # Explicit synthetic attachment assumption, not a contact solver.
                    object_center = policy.capture_center + measured["position_m"] - policy.capture_tcp
                else:
                    object_center = center + target_velocity*now
                observe(index+20, now, object_center)
                estimate = tracker.predict(now, allow_occlusion=policy.stage in ("descending", "closing"))
                evidence = closure.update(hand) if closure else dict(ready=False, contact_verified=False)
                observation = tracker.last_observation
                rotation_error = float(np.linalg.norm(_rotation_error(rotation, measured["rotation"])))
                if follower is not None and not follower.finished:
                    proposal = follower.step(model, positions, command, dt, estimate['tcp_m'])
                    durations.append(time.monotonic()-tick)
                    if proposal is not None:
                        trace.write(json.dumps(plain(dict(sim_time_s=now, stage='global_approach',
                            proposal=proposal, physical_grasp_verified=False)))+'\n')
                        if proposal['blocked']:
                            result.update(status='global_path_blocked', blocking_report=proposal['report'])
                            break
                        command = dict(proposal['positions'])
                        positions = {**positions, **command}
                        continue
                action = policy.step(now, measured["position_m"], rotation_error, estimate,
                    closure_ready=evidence["ready"], observed_center=observation["position_m"],
                    observed_age_s=now-observation["timestamp_s"])
                if policy.stage != previous_stage:
                    result["stages"].append(dict(stage=policy.stage, sim_time_s=now))
                    print(json.dumps(dict(stage=policy.stage, sim_time_s=now), ensure_ascii=False), flush=True)
                    previous_stage = policy.stage
                if action.get("waiting"):
                    result.update(status="prediction_wait", reason=action.get("reason"))
                    break
                proposal = model.propose(positions, action["position_m"], rotation,
                                          action["velocity_m_s"], dt, command,
                                          captured=policy.stage in ('lifting', 'holding', 'completed'))
                duration = time.monotonic()-tick
                durations.append(duration)
                row = dict(sim_time_s=now, stage=policy.stage, tcp_position_m=measured["position_m"],
                    desired_position_m=action["position_m"], rotation_error_rad=rotation_error,
                    closure_fraction=fraction, closure_evidence=evidence,
                    observation=observation, policy_visual_claim_on_synthetic_feedback=action.get("physical_grasp_verified", False),
                    physical_grasp_verified=False, computation_s=duration,
                    measured_positions=positions, previous_command=command, proposal=proposal)
                trace.write(json.dumps(plain(row), ensure_ascii=False, allow_nan=False)+"\n")
                if proposal["blocked"]:
                    result.update(status="model_blocked", blocking_report=proposal["report"])
                    break
                if action.get("close_now"):
                    close_time = now
                    closure = ClosureProgress(hand, 1, open_angles, close_angles)
                # No real transport exists: the next observation is ideal FK
                # of these values, while the initial measured/nominal seam
                # remains exactly the saved one in the first proposal.
                command = dict(proposal["positions"])
                positions = {**positions, **command}
                if policy.stage == "completed":
                    result.update(status="completed_ideal_feedback_replay", completed=True)
                    break
                if index % 100 == 0:
                    print(json.dumps(dict(sim_time_s=now, stage=policy.stage,
                        position_error_m=proposal["report"]["position_error_m"],
                        rotation_error_rad=proposal["report"]["rotation_error_rad"],
                        cad_minimum_m=proposal["report"]["cad"]["minimum_distance_m"])), flush=True)
            else:
                result.update(status="simulated_time_limit", reason="bounded_60_second_single_case")
        final = model.observe(positions)
        result.update(final_stage=policy.stage, final_tcp_m=final["position_m"],
                      final_positions=positions, close_requested_at_sim_s=close_time,
                      waist_yaw_change_rad=positions['torso_Joint']-record['final_joint_positions']['torso_Joint'],
                      policy_visual_claim_on_synthetic_feedback=bool(action and action.get("physical_grasp_verified")),
                      final_position_error_m=float(np.linalg.norm(final["position_m"]-action["position_m"])) if action and "position_m" in action else None,
                      final_rotation_error_rad=float(np.linalg.norm(_rotation_error(rotation, final["rotation"]))),
                      last_proposal_report=proposal["report"] if proposal else None,
                      lift_from_capture_m=float(final["position_m"][2]-policy.capture_tcp[2]) if policy.capture_tcp is not None else None)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if model is not None:
            model.close()
        result.update(simulated_seconds=now, elapsed_wall_seconds=time.monotonic()-start,
                      steps=len(durations), computation_seconds=dict(
                          median=float(np.median(durations)), p95=float(np.quantile(durations, .95)),
                          maximum=max(durations)) if durations else {})
        (args.output / "result.json").write_text(json.dumps(plain(result), ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps(plain({key: result.get(key) for key in ("status", "completed", "final_stage", "simulated_seconds",
        "elapsed_wall_seconds", "final_position_error_m", "final_rotation_error_rad", "lift_from_capture_m",
        "policy_visual_claim_on_synthetic_feedback", "physical_grasp_verified", "computation_seconds", "error")})), flush=True)
    return 0 if result["completed"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-run", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--output", type=Path, default=BASE / "dynamic_replay")
    parser.add_argument("--max-sim-seconds", type=float, default=60.)
    parser.add_argument("--velocity-m-s", type=float, nargs=3, metavar=("VX", "VY", "VZ"), default=(0., 0., 0.),
                        help="Synthetic target velocity in AGV_link; default is static")
    parser.add_argument('--whole-stage', action='store_true', help='Validate all static stages and globally connect before servo')
    parser.add_argument('--control-mode', choices=('coordinated', 'fixed'), default='coordinated')
    return replay(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
