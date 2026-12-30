"""Local, simulation-only conveyor preview and comparison web service."""
from __future__ import annotations

import argparse
from collections import deque
import copy
import csv
import hmac
import io
import json
import mimetypes
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .core import project_root, save_json, utc_now


STATIC = Path(__file__).with_name("static")
TICK_S = .01
EXTERNAL_POLL_S = .05
FIRST_STEP_PLAYBACK_RATE = 5
FIRST_STEP_PLAYBACK_STAGES = frozenset(("natural", "preparing", "orienting"))
CAMERA_RANGES = {"azimuth": (-360., 360.), "elevation": (-89., 89.), "distance": (.35, 6.)}
DEFAULT_CAMERA = {"azimuth": 135., "elevation": -14., "distance": 2.65,
                  "lookat": [.1, 0., .63]}


def _playback_rate(state):
    return FIRST_STEP_PLAYBACK_RATE if state.get("stage") in FIRST_STEP_PLAYBACK_STAGES else 1


def _playback_halted(state):
    return (state.get("status") in ("blocked", "finished", "awaiting_approval", "awaiting_grasp")
            or state.get("stage") in ("awaiting_approval", "planning_grasp")
            or (state.get("approval") or {}).get("pending") is True)


def _awaiting_network(state):
    return state.get("status") == "awaiting_grasp" or state.get("stage") == "planning_grasp"


def _external_signature(state):
    network = state.get("network_grasp") or {}
    return (state.get("stage"), state.get("status"), *(network.get(key) for key in (
        "backend", "status", "worker_stage", "capture_time_s", "inference_s", "candidate_count",
        "compatible_candidate_count", "selected_candidate_id")))


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 需要有限数字")
    result = float(value)
    if not -float("inf") < result < float("inf"):
        raise ValueError(f"{name} 需要有限数字")
    return result


def _trace_row(mode, state):
    summary = state.get("summary") or {}
    config = state.get("config") or {}
    limits = state.get("limits") or {}
    arm_speed_limit = limits.get("arm_speed_rad_s")
    waist_speed_limit = limits.get("waist_speed_rad_s")
    if state.get("stage") in ("natural", "preparing", "awaiting_approval", "planning_grasp"):
        arm_speed_limit = limits.get("preparation_arm_speed_rad_s")
        waist_speed_limit = 0. if limits else None
    elif state.get("stage") == "orienting":
        arm_speed_limit = limits.get("preparation_arm_speed_rad_s")
        waist_speed_limit = limits.get("observation_waist_speed_rad_s", waist_speed_limit)
    collision = state.get("collision") or state.get("collisions") or {}
    planned = summary.get("planned_duration_s")
    duration = state.get("time_s")
    completion = summary.get("completion_fraction")
    if completion is None and isinstance(planned, (int, float)) and planned > 0 and isinstance(duration, (int, float)):
        completion = min(1., max(0., duration / planned))
    collision_blocked = bool(isinstance(collision, dict) and
        collision.get("motion_blocked", collision.get("blocked") or collision.get("passed") is False))
    return {
        "mode": mode, "time_s": state.get("time_s"), "status": state.get("status"),
        "motion_speed_scale": config.get("motion_speed_scale"),
        "arm_speed_limit_rad_s": arm_speed_limit,
        "waist_speed_limit_rad_s": waist_speed_limit,
        "position_error_m": state.get("position_error_m"),
        "orientation_error_deg": state.get("orientation_error_deg"),
        "waist_angle_rad": state.get("waist_angle_rad"),
        "completion_fraction": completion,
        "stage": state.get("stage"), "tracking_time_s": state.get("tracking_time_s"),
        "hand_state": state.get("hand_state"), "capture": state.get("capture"),
        "hand": state.get("hand"), "hand_grasp_center_m": state.get("hand_grasp_center_m"),
        "hand_interface": {key:value for key,value in (state.get("hand_interface") or {}).items()
                           if key not in ("packets", "commands")},
        "hand_physics": {key:value for key,value in (state.get("hand_physics") or {}).items() if key != "details"},
        "fingertips_m": state.get("fingertips_m"),
        "approval": state.get("approval"), "cube_visible": state.get("cube_visible"),
        "vision": state.get("vision"), "perception_gate": state.get("perception_gate"),
        "grasp_backend": config.get("grasp_backend"),
        "network_grasp": {key: value for key, value in (state.get("network_grasp") or {}).items()
                          if key in ("enabled", "backend", "status", "message", "capture_time_s",
                                     "inference_s", "wall_elapsed_s", "worker_stage", "candidate_count",
                                     "compatible_candidate_count", "selected_candidate_id", "result_file",
                                     "simulation_only", "preparation_freezes_simulation", "no_geometric_fallback")},
        "occlusion_prediction": state.get("occlusion_prediction"),
        "environment": state.get("environment"), "observation": state.get("observation"),
        "bodyfront_error_deg": state.get("bodyfront_error_deg"),
        "waist_desired_angle_rad": state.get("desired_waist_angle_rad"),
        "cube_position_m": state.get("cube_position_m"),
        "tcp_position_m": state.get("tcp_position_m"),
        "target_position_m": state.get("target_position_m"),
        "joint_positions": state.get("joint_positions"),
        "saturation": state.get("saturation"),
        "collision": collision,
        "collision_blocked": collision_blocked,
    }


class ConveyorRuntime:
    """Own the rendered simulation on one thread; keep HTTP handlers read-only."""

    def __init__(self, root, simulation_factory=None):
        self.root = Path(root)
        if simulation_factory is None:
            from .conveyor_network_sequence import NetworkConveyorSequence
            simulation_factory = NetworkConveyorSequence
        self.simulation_factory = simulation_factory
        self._lock = threading.Lock()
        self._requests = queue.Queue()
        self._done = threading.Event()
        self._ready = threading.Event()
        self._state = None
        self._error = None
        self._playing = False
        self._frame = None
        self._frame_at = None
        self._frame_error = None
        self._vision_frame = None
        self._vision_frame_at = None
        self._vision_frame_error = None
        self._algorithm_view = None
        self._algorithm_at = None
        self._algorithm_error = None
        self._algorithm_generation = 0
        self._camera = copy.deepcopy(DEFAULT_CAMERA)
        self._trace = []
        self._events = deque(maxlen=200)
        self._telemetry = deque(maxlen=600)
        self._event_id = self._core_event_id = 0
        self._comparison = {"status": "idle", "progress": 0., "results": []}
        self._compare_generation = 0
        self._compare_thread = None
        self._compare_approval = None
        self.started_at = utc_now()
        self._worker = threading.Thread(target=self._run, name="conveyor-mujoco", daemon=True)
        self._worker.start()
        if not self._ready.wait(60):
            raise RuntimeError("仿真模型加载超时")
        if self._error:
            raise RuntimeError(f"仿真模型加载失败: {self._error}")

    def _publish(self, state):
        with self._lock:
            self._state = copy.deepcopy(state)
            for event in state.get("events", []):
                core_id = event["id"]
                if core_id > self._core_event_id:
                    self._event_id += 1
                    self._events.append({**copy.deepcopy(event), "id": self._event_id,
                                         "core_id": core_id, "source": "simulation"})
                    self._core_event_id = core_id
            previous = self._telemetry[-1] if self._telemetry else None
            if (previous is None or state.get("time_s", 0.) - previous["time_s"] >= .099999
                    or state.get("stage") != previous["stage"] or state.get("status") != previous["status"]):
                self._telemetry.append({key: state.get(key) for key in (
                    "time_s", "tracking_time_s", "stage", "position_error_m", "orientation_error_deg",
                    "waist_angle_rad", "bodyfront_error_deg", "status")})
                sample = self._telemetry[-1]
                sample["waist_desired_angle_rad"] = state.get("desired_waist_angle_rad")
                if state.get("cube_visible") is False or (state.get("vision") is not None and
                        not state["vision"].get("track_confirmed")):
                    sample["position_error_m"] = sample["orientation_error_deg"] = None

    def _event(self, code, message, level="info", details=None, expected_generation=None):
        with self._lock:
            if expected_generation is not None and expected_generation != self._compare_generation:
                return
            state = self._state or {}
            self._event_id += 1
            self._events.append(dict(id=self._event_id, source="runtime", time_s=state.get("time_s", 0.),
                tracking_time_s=state.get("tracking_time_s", 0.), level=level, code=code,
                message=message, details=copy.deepcopy(details or {})))

    def diagnostics(self):
        with self._lock:
            return {"events": copy.deepcopy(list(self._events)), "telemetry": copy.deepcopy(list(self._telemetry)),
                    "time_basis": "simulation seconds; approval waiting does not advance time",
                    "limits": {"events": 200, "telemetry": 600, "sample_interval_s": .1}}

    def _run(self):
        sim = None
        try:
            sim = self.simulation_factory(self.root)
            self._publish(sim.snapshot())
            self._ready.set()
            next_tick = time.monotonic() + TICK_S
            next_render = 0.
            next_external_poll = 0.
            external_poll_failed = False
            while not self._done.is_set():
                now = time.monotonic()
                try:
                    request = self._requests.get(timeout=max(0., min(.01, next_tick - now if self._playing else .01)))
                except queue.Empty:
                    request = None
                if request is not None:
                    action, payload, done = request
                    try:
                        done["result"] = self._execute(sim, action, payload)
                        if action in ("reset", "configure"):
                            external_poll_failed = False
                            next_external_poll = 0.
                    except Exception as exc:
                        done["error"] = exc
                        self._event("command_rejected", str(exc), "warning", {"action": action})
                    finally:
                        done["event"].set()
                    if action != "camera":
                        next_tick = time.monotonic() + TICK_S
                now = time.monotonic()
                if not external_poll_failed and now >= next_external_poll:
                    try:
                        self._poll_external(sim)
                    except Exception as exc:
                        external_poll_failed = True
                        self._playing = False
                        with self._lock:
                            self._error = f"外部候选状态读取失败: {type(exc).__name__}: {exc}"
                        self._event("external_poll_error", str(exc), "error")
                    next_external_poll = time.monotonic() + EXTERNAL_POLL_S
                if self._playing and now >= next_tick:
                    try:
                        self._advance_playback(sim)
                    except Exception as exc:
                        self._playing = False
                        with self._lock:
                            self._error = f"仿真推进失败: {type(exc).__name__}: {exc}"
                        self._event("simulation_error", str(exc), "error")
                    next_tick = time.monotonic() + TICK_S  # Target rate; slow under load, never skip physics steps.
                if time.monotonic() >= next_render:
                    self._cache_algorithm_view(sim)
                    # The sensor belongs to the simulation worker. HTTP only reads
                    # its cached JPEG; external camera changes never aim it.
                    try:
                        vision_frame = sim.vision_frame() if hasattr(sim, "vision_frame") else None
                        with self._lock:
                            self._vision_frame = vision_frame
                            self._vision_frame_at = time.monotonic() if vision_frame else None
                            self._vision_frame_error = None
                    except Exception as exc:
                        with self._lock:
                            self._vision_frame = None
                            self._vision_frame_error = f"{type(exc).__name__}: {exc}"
                    try:
                        frame = sim.render(dict(self._camera))
                        with self._lock:
                            self._frame, self._frame_at, self._frame_error = frame, time.monotonic(), None
                    except Exception as exc:
                        message = f"{type(exc).__name__}: {exc}"
                        with self._lock:
                            changed = self._frame_error != message
                            self._frame_error = message
                        if changed:
                            self._event("render_error", message, "error")
                    next_render = time.monotonic() + .05
        except Exception as exc:
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
            self._ready.set()
        finally:
            if sim is not None:
                sim.close()

    def _cache_algorithm_view(self, sim):
        """Publish current sensor points on the owner thread, never in HTTP."""
        try:
            capture = getattr(sim, "algorithm_view", None)
            packet = capture() if callable(capture) else None
            if packet is not None:
                if not isinstance(packet, dict):
                    raise ValueError("算法视角必须返回 JSON 对象")
                # Own a finite, JSON-safe copy; a partial/invalid new capture
                # must not leave a previous episode's cloud presented as current.
                packet = json.loads(json.dumps(packet, allow_nan=False))
            with self._lock:
                if packet is not None:
                    packet["cache_generation"] = self._algorithm_generation
                self._algorithm_view = packet
                self._algorithm_at = time.monotonic() if packet is not None else None
                self._algorithm_error = None
        except Exception as exc:
            with self._lock:
                self._algorithm_view = None
                self._algorithm_at = None
                self._algorithm_error = f"{type(exc).__name__}: {exc}"

    def _poll_external(self, sim):
        """Collect completed inference on the owner thread without taking a step."""
        poll = getattr(sim, "poll_external", None)
        if not callable(poll) or not poll():
            return
        state = sim.snapshot()
        with self._lock:
            previous = self._state or {}
        if _playback_halted(state):
            self._playing = False
        changed = _external_signature(state) != _external_signature(previous)
        if changed:
            self._record(state)
        self._publish(state)
        if changed and state.get("status") in ("blocked", "finished"):
            self._export()

    def _advance_playback(self, sim):
        """Batch original fixed steps for first-step animation, respecting each gate."""
        state = sim.snapshot()
        if _playback_halted(state):
            self._playing = False
            self._publish(state)
            return state
        rate = _playback_rate(state)
        for _ in range(rate):
            if not self._playing or self._done.is_set():
                break
            state = sim.step(TICK_S)
            self._record(state)
            halted = _playback_halted(state)
            if halted:
                self._playing = False
            self._publish(state)
            if halted:
                if state.get("status") in ("blocked", "finished"):
                    self._export()
                break
            # Do not spend first-step time on watching or the approved second step.
            # Yield between substeps when a pause/reset/camera command is queued.
            if _playback_rate(state) != rate or not self._requests.empty():
                break
        return state

    def _record(self, state):
        self._trace.append(_trace_row(state.get("mode", ""), state))

    def _execute(self, sim, action, payload):
        if action == "start":
            state = sim.snapshot()
            if _awaiting_network(state):
                raise ValueError("正在生成并筛选网络抓取候选，仿真时间暂停；完成后仍需批准第二步")
            if state.get("status") == "awaiting_approval":
                raise ValueError("第一步已完成，请点击批准进入第二步")
            if state.get("status") in ("blocked", "finished"):
                raise ValueError("当前回合已结束，请先重置")
            self._playing = True
            self._event("playback_started", "开始播放当前阶段")
        elif action == "pause":
            self._playing = False
            self._event("playback_paused", "已暂停；仿真时间和物体冻结")
        elif action == "step":
            self._playing = False
            state = sim.snapshot()
            if _awaiting_network(state):
                raise ValueError("网络抓取候选尚在准备，单步不能推进仿真或绕过批准")
            if state.get("status") == "awaiting_approval":
                raise ValueError("等待批准，单步不能进入第二步")
            if sim.snapshot().get("status") in ("blocked", "finished"):
                raise ValueError("当前回合已结束，请先重置")
            state = sim.step(TICK_S)
            self._record(state)
            self._publish(state)
            if state.get("status") in ("blocked", "finished"):
                self._export()
        elif action == "approve_tracking":
            approval_state = sim.snapshot()
            if approval_state.get("status") != "awaiting_approval":
                raise ValueError("仅视觉确认目标、等待批准时可以批准第二步")
            backend = (approval_state.get("config") or {}).get("grasp_backend", "geometric")
            network = approval_state.get("network_grasp") or {}
            if backend != "geometric" and not (network.get("enabled") is True
                    and network.get("backend") == backend and network.get("status") == "ready"):
                raise ValueError("当前网络抓取候选尚未就绪，不能批准第二步")
            if approval_state.get("vision") is not None and not approval_state["vision"].get("track_confirmed"):
                raise ValueError("相机尚未确认目标，不能批准抓取")
            state = sim.approve_tracking()
            self._record(state)
            self._publish(state)
            self._playing = True
            self._event("tracking_approved_by_user", "相机已确认目标，用户批准第二步连续跟踪、抓取与抬升 5 cm")
        elif action == "spawn_object":
            if not hasattr(sim, "spawn_object"):
                raise ValueError("当前仿真不支持独立投放")
            state = sim.spawn_object()
            self._publish(state if isinstance(state, dict) else sim.snapshot())
            self._record(sim.snapshot())
            self._event("object_spawn_requested", "已独立投放物体；保持当前播放和批准状态，跟踪仍等待视觉确认")
        elif action in ("reset", "configure"):
            config = payload.get("config")
            if config is not None and not isinstance(config, dict):
                raise ValueError("config 必须是对象")
            if action == "configure" and not config:
                raise ValueError("请选择至少一个配置参数")
            self._playing = False
            with self._lock:
                self._vision_frame = self._vision_frame_at = None
                self._vision_frame_error = None
                self._algorithm_view = self._algorithm_at = None
                self._algorithm_error = None
                self._algorithm_generation += 1
                self._compare_generation += 1
                self._comparison = {"status": "idle", "progress": 0., "results": []}
                if self._compare_approval is not None:
                    self._compare_approval.set()
                self._events.clear()
                self._telemetry.clear()
                self._event_id = self._core_event_id = 0
            current = sim.snapshot()["config"]
            state = sim.reset({**current, **(config or {})})
            with self._lock:
                self._error = None
            self._trace = []
            self._publish(state if isinstance(state, dict) else sim.snapshot())
            self._event("configuration_reset", "回合已重置，第二步批准已撤销", details={"config": config or {}})
        elif action == "camera":
            if not isinstance(payload, dict) or not payload or set(payload) - (set(CAMERA_RANGES) | {"lookat"}):
                raise ValueError("相机参数无效")
            proposed = copy.deepcopy(self._camera)
            for key, value in payload.items():
                if key == "lookat":
                    if not isinstance(value, list) or len(value) != 3:
                        raise ValueError("lookat 需要三个有限坐标")
                    proposed[key] = [max(-3., min(3., _number(component, "lookat"))) for component in value]
                else:
                    lo, hi = CAMERA_RANGES[key]
                    proposed[key] = max(lo, min(hi, _number(value, key)))
            with self._lock:
                self._camera = proposed
        elif action == "export":
            self._export()
        else:
            raise ValueError("未知操作")
        return self.snapshot()

    def _request(self, action, payload=None):
        if self._done.is_set():
            raise RuntimeError("仿真已关闭")
        done = {"event": threading.Event()}
        self._requests.put((action, payload or {}, done))
        if not done["event"].wait(30):
            raise RuntimeError("仿真线程未响应")
        if "error" in done:
            raise done["error"]
        return done["result"]

    def snapshot(self):
        with self._lock:
            state = copy.deepcopy(self._state) if self._state is not None else {}
            state["playback"] = "playing" if self._playing else "paused"
            state["playback_timing"] = {"first_step_rate": FIRST_STEP_PLAYBACK_RATE,
                                        "other_stage_rate": 1,
                                        "current_stage_rate": _playback_rate(state),
                                        "simulation_step_s": TICK_S,
                                        "basis": "wall_time_target",
                                        "control_limits_unchanged": True}
            state["comparison"] = {k: copy.deepcopy(v) for k, v in self._comparison.items() if k != "results"}
            state["comparison"]["results"] = [
                {**{k: copy.deepcopy(v) for k, v in result.items() if k != "trace"},
                 "trace_points": len(result.get("trace", []))}
                for result in self._comparison.get("results", [])]
            state["render"] = {"available": self._frame is not None,
                               "age_s": None if self._frame_at is None else time.monotonic() - self._frame_at,
                               "error": self._frame_error}
            state["vision_render"] = {"available": self._vision_frame is not None,
                                      "age_s": None if self._vision_frame_at is None else time.monotonic() - self._vision_frame_at,
                                      "error": self._vision_frame_error}
            algorithm = self._algorithm_view or {}
            state["algorithm_render"] = {
                "available": bool(algorithm.get("available", False)),
                "capture_time_s": algorithm.get("capture_time_s"),
                "frame_id": algorithm.get("frame_id"),
                "cache_generation": self._algorithm_generation,
                "age_s": None if self._algorithm_at is None else time.monotonic() - self._algorithm_at,
                "error": self._algorithm_error,
            }
            state["service_error"] = self._error
            state["camera"] = copy.deepcopy(self._camera)
            state["diagnostics"] = {"events": copy.deepcopy(list(self._events)),
                                    "telemetry": copy.deepcopy(list(self._telemetry))}
        return state

    def command(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("请求必须是对象")
        action = payload.get("action")
        if action == "compare":
            return self._start_compare()
        if action == "approve_comparison":
            with self._lock:
                if self._comparison["status"] != "awaiting_approval" or self._compare_approval is None:
                    raise ValueError("对照尚未完成第一步，不能批准第二步")
                self._comparison["status"] = "running"
                self._comparison["second_stage_approved"] = True
                self._compare_approval.set()
                generation = self._compare_generation
            self._event("comparison_approved_by_user", "用户批准两种对照的第二步；当前画面的批准状态不变",
                        expected_generation=generation)
            return self.snapshot()
        if action not in ("start", "pause", "step", "reset", "configure", "export", "approve_tracking", "spawn_object"):
            raise ValueError("未知操作")
        return self._request(action, payload)

    def camera(self, payload):
        self._request("camera", payload)
        with self._lock:
            return copy.deepcopy(self._camera)

    def frame(self):
        with self._lock:
            return self._frame

    def vision_frame(self):
        with self._lock:
            return self._vision_frame

    def algorithm_view(self):
        with self._lock:
            return copy.deepcopy(self._algorithm_view) if self._algorithm_view is not None else {
                "available": False, "capture_time_s": None, "frame_id": None, "frame": "world",
                "points_world_m": [], "colors_rgb": [], "target_mask": [],
                "observation": None, "estimate": None, "counts": {},
                "sensor": {"calibrated": False}, "limitations": [],
                "error": self._algorithm_error, "cache_generation": self._algorithm_generation,
            }

    def _start_compare(self):
        with self._lock:
            config = copy.deepcopy(self._state["config"])
            if (config.get("grasp_backend", "geometric") != "geometric"
                    or (self._state.get("network_grasp") or {}).get("enabled") is True):
                raise ValueError("网络抓取模式暂不支持自动双回合对照；请分别选择固定腰或腰臂协同运行单回合。不会自动切换为几何抓取。")
            if self._comparison["status"] in ("running", "awaiting_approval", "saving"):
                raise ValueError("对照正在运行或等待批准，请继续当前对照或重置")
            self._compare_generation += 1
            generation = self._compare_generation
            approval = threading.Event()
            self._compare_approval = approval
            self._comparison = {"status": "running", "progress": 0., "results": [], "second_stage_approved": False}
        self._event("comparison_started", "开始两种模式的准备与视觉搜索；确认目标后仍需单独批准", expected_generation=generation)
        self._compare_thread = threading.Thread(target=self._run_compare, args=(generation, config, approval),
                                                name="conveyor-compare", daemon=True)
        self._compare_thread.start()
        return self.snapshot()

    def _run_compare(self, generation, config, approval):
        runs, results = [], []

        def active():
            with self._lock:
                return generation == self._compare_generation and not self._done.is_set()

        def result(run):
            state, trace = run["state"], run["trace"]
            summary = dict(state.get("summary", {}))
            summary.setdefault("completion_fraction", trace[-1]["completion_fraction"])
            tracked_fraction = summary.get("tracking_fraction")
            if isinstance(tracked_fraction, (int, float)):
                summary.setdefault("tracking_duration_s", float(tracked_fraction * state.get("tracking_time_s", state["time_s"])))
                summary.setdefault("tracking_distance_m", float(summary["tracking_duration_s"] * run["config"]["belt_speed_m_s"]))
            outcome = state.get("task_outcome") or state.get("terminal_reason") or (
                state["status"] if state.get("status") in ("blocked", "finished", "awaiting_approval") else "time_cap")
            return {"mode": run["mode"], "config": run["config"], "final_state": state,
                    "summary": summary, "outcome": outcome, "trace": trace}

        try:
            # Each model remains on this owner thread across the approval wait.
            # Approval resumes the exact prepared state; no hidden replay/reset.
            for phase in (0, 1):
                for index, mode in enumerate(("fixed", "coordinated")):
                    if not active():
                        return
                    if phase == 0:
                        sim = self.simulation_factory(self.root, {**config, "mode": mode})
                        state = sim.snapshot()
                        run = dict(sim=sim, mode=mode, config={**config, "mode": mode}, state=state,
                                   trace=[_trace_row(mode, state)], ticks=0,
                                   max_steps=min(30000, max(1, int(state.get("max_episode_steps", 2500)))))
                        runs.append(run)
                    else:
                        run = runs[index]
                        sim = run["sim"]
                        if run["state"].get("status") == "awaiting_approval":
                            run["state"] = sim.approve_tracking()
                            run["trace"].append(_trace_row(mode, run["state"]))
                    while run["ticks"] < run["max_steps"]:
                        if not active():
                            return
                        if run["state"].get("status") in ("blocked", "finished", "awaiting_approval"):
                            break
                        run["state"] = sim.step(TICK_S)
                        run["trace"].append(_trace_row(mode, run["state"]))
                        run["ticks"] += 1
                        if run["ticks"] % 25 == 0:
                            with self._lock:
                                if generation != self._compare_generation:
                                    return
                                self._comparison["progress"] = min(.99, sum(r["ticks"]/r["max_steps"] for r in runs)/2)
                            time.sleep(0)
                results = [result(run) for run in runs]
                if phase == 1 or not any(run["state"].get("status") == "awaiting_approval" for run in runs):
                    break
                with self._lock:
                    if generation != self._compare_generation:
                        return
                    self._comparison.update(status="awaiting_approval", results=results)
                self._event("comparison_waiting_approval", "可继续的对照回合已到达批准关口；等待批准抓取",
                            expected_generation=generation)
                while not approval.wait(.1):
                    if not active():
                        return
                if not active():
                    return
            with self._lock:
                if generation != self._compare_generation:
                    return
                self._comparison.update(status="saving", progress=1., results=results)
            self._event("comparison_completed", "对照计算结束，结果与事件已保存",
                        details={r["mode"]: r["outcome"] for r in results}, expected_generation=generation)
            self._export()
            with self._lock:
                if generation == self._compare_generation:
                    self._comparison["status"] = "complete"
        except Exception as exc:
            with self._lock:
                if generation == self._compare_generation:
                    self._comparison = {"status": "error", "progress": self._comparison["progress"],
                                        "results": results, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            for run in runs:
                run["sim"].close()

    def report(self):
        with self._lock:
            state = copy.deepcopy(self._state)
            comparison = copy.deepcopy(self._comparison)
            trace = copy.deepcopy(self._trace)
        return {"schema_version": 6, "kind": "conveyor_visual_grasp_sequence",
                "hardware_enabled": False, "physical_grasp_verified": False,
                "started_at": self.started_at, "generated_at": utc_now(),
                "config": state.get("config", {}) if state else {}, "current_state": state,
                "episode_trace": trace, "comparison": comparison, "diagnostics": self.diagnostics()}

    def report_csv(self, report=None):
        report = self.report() if report is None else report
        output = io.StringIO()
        fields = list(_trace_row("", {}).keys())
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in report["episode_trace"]:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})
        for run in report["comparison"].get("results", []):
            for row in run["trace"]:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})
        return output.getvalue().encode("utf-8-sig")

    def _export(self):
        folder = self.root / "runs"
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"conveyor-sim-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        report = self.report()
        if report["comparison"]["status"] == "saving":
            report["comparison"]["status"] = "complete"
        save_json(folder / f"{stem}.json", report)
        (folder / f"{stem}.csv").write_bytes(self.report_csv(report))

    def close(self):
        with self._lock:
            self._compare_generation += 1
            self._playing = False
            if self._compare_approval is not None:
                self._compare_approval.set()
        self._done.set()
        self._worker.join(timeout=10)
        if self._compare_thread:
            self._compare_thread.join(timeout=10)


def make_server(runtime, port=8774, *, hardware_context=None, hardware_observation=None):
    if hardware_context is not None and hardware_observation is None:
        from .conveyor_hardware_observation import HardwareObservation
        hardware_observation = HardwareObservation(
            frame_torso_reader=getattr(hardware_context, 'display_torso_at_frame', None))
    adapter = getattr(getattr(hardware_context, 'workflow', None), 'adapter', None)
    bind_observation = getattr(adapter, 'bind_target_observation', None)
    packet_reader = getattr(hardware_observation, 'read_target_packet', None)
    if callable(bind_observation) and callable(packet_reader):
        bind_observation(packet_reader)
    bind_shapes = getattr(adapter, 'bind_shape_history', None)
    shape_reader = getattr(hardware_observation, 'read_shape_history', None)
    if callable(bind_shapes) and callable(shape_reader):
        bind_shapes(shape_reader)
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(2.)

        def log_message(self, *args):
            pass

        def output(self, status, body, mime="application/json; charset=utf-8", filename=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def host_ok(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}",
                                                f"localhost:{self.server.server_port}")

        def do_GET(self):
            if not self.host_ok():
                return self.output(403, {"error": "Host 不匹配"})
            path = urlsplit(self.path).path
            if path == "/api/control-token":
                return self.output(200, {"token": token})
            if path in ('/api/hardware-recording', '/api/hardware-recording/download'):
                if hardware_context is None:
                    return self.output(503, {'error': '真机记录通道未接入'})
                try:
                    if path == '/api/hardware-recording':
                        return self.output(200, hardware_context.recording_snapshot())
                    query = parse_qs(urlsplit(self.path).query)
                    if (set(query) != {'id', 'kind'} or any(len(v) != 1 for v in query.values())
                            or query['kind'][0] not in ('metadata.json', 'samples.jsonl', 'trajectory.csv')):
                        raise ValueError('需要一个实验编号和有效文件类型')
                    kind = query['kind'][0]
                    data = hardware_context.recording_artifact(query['id'][0], kind)
                    mime = {'metadata.json': 'application/json; charset=utf-8',
                            'samples.jsonl': 'application/x-ndjson; charset=utf-8',
                            'trajectory.csv': 'text/csv; charset=utf-8'}[kind]
                    return self.output(200, data, mime, kind)
                except (ValueError, OSError, RuntimeError) as exc:
                    return self.output(400, {'error': str(exc)})
            if path == '/api/hardware-grasp-height':
                if hardware_context is None:
                    return self.output(503, {'error': '真机控制通道未接入'})
                return self.output(200, hardware_context.grasp_height_snapshot())
            if path == "/api/hardware-recognition-roi":
                if hardware_context is None:
                    return self.output(503, {"error": "真机观察未接入"})
                return self.output(200, hardware_context.recognition_roi_settings())
            if path == "/api/hardware-context":
                if hardware_context is None:
                    return self.output(503, {"error": "本次服务未接入真机观察", "motion_execution_available": False})
                return self.output(200, hardware_context.snapshot())
            if path in ("/api/hardware-observation", "/hardware-observation.jpg"):
                if hardware_context is None or hardware_observation is None:
                    return self.output(503, {"error": "真实相机观察未接入"})
                try:
                    if path == "/api/hardware-observation":
                        return self.output(200, hardware_observation.snapshot())
                    samples = parse_qs(urlsplit(self.path).query).get("id", [])
                    if len(samples) != 1:
                        raise ValueError("需要一个真实相机帧号")
                    return self.output(200, hardware_observation.image(samples[0]), "image/jpeg")
                except (ValueError, OSError) as exc:
                    return self.output(503, {"error": str(exc)})
            if path == "/hardware-camera.jpg":
                if hardware_context is None:
                    return self.output(503, {"error": "真实相机未接入"})
                try:
                    return self.output(200, hardware_context.frame(), "image/jpeg")
                except (ValueError, OSError) as exc:
                    return self.output(503, {"error": str(exc)})
            if path == "/api/bootstrap":
                return self.output(200, {"token": token, "state": runtime.snapshot()})
            if path == "/api/state":
                return self.output(200, runtime.snapshot())
            if path == "/api/vision/algorithm":
                return self.output(200, runtime.algorithm_view())
            if path == "/api/report":
                return self.output(200, runtime.report(), filename="conveyor-sim-report.json")
            if path == "/api/logs":
                return self.output(200, runtime.diagnostics(), filename="conveyor-diagnostics.json")
            if path == "/api/report.csv":
                return self.output(200, runtime.report_csv(), "text/csv; charset=utf-8", "conveyor-sim-trace.csv")
            if path == "/frame.jpg":
                frame = runtime.frame()
                return self.output(200, frame, "image/jpeg") if frame else self.output(503, {"error": "模型画面准备中"})
            if path == "/vision.jpg":
                frame = runtime.vision_frame()
                return self.output(200, frame, "image/jpeg") if frame else self.output(503, {"error": "机器人相机等待采样"})
            files = {"/": "conveyor.html", "/conveyor.html": "conveyor.html",
                     "/simulation": "conveyor.html", "/simulation/": "conveyor.html",
                     "/hardware": "conveyor.html", "/hardware/": "conveyor.html",
                     "/entry": "workbench.html", "/entry/": "workbench.html",
                     "/conveyor_hardware.js": "conveyor_hardware.js",
                     "/conveyor_recording.js": "conveyor_recording.js",
                     "/conveyor_hardware_observation.js": "conveyor_hardware_observation.js",
                     "/conveyor.css": "conveyor.css", "/conveyor.js": "conveyor.js"}
            if path not in files:
                return self.output(404, {"error": "未找到"})
            file = STATIC / files[path]
            try:
                body = file.read_bytes()
            except OSError:
                return self.output(404, {"error": "界面尚未安装"})
            if path in ("/hardware", "/hardware/"):
                # Hardware controls have their own transport and lifecycle; never
                # attach the simulation controller to the same document.
                body = body.replace(b'<script src="/conveyor.js" defer></script>', b'')
                body = body.replace(b'<body>', b'<body class="hardware-mode">')
            return self.output(200, body, (mimetypes.guess_type(file.name)[0] or "application/octet-stream") + "; charset=utf-8")

        def do_POST(self):
            if (not self.host_ok() or self.headers.get("Origin") != "http://" + self.headers.get("Host", "")
                    or not hmac.compare_digest(self.headers.get("X-Control-Token", ""), token)):
                return self.output(403, {"error": "控制请求需要本页授权且必须同源"})
            path = urlsplit(self.path).path
            hardware_actions = {"/api/hardware-recording": "recording_action",
                                "/api/hardware-recognition-roi": "set_recognition_roi",
                                "/api/hardware-grasp-height": "grasp_height_action",
                                "/api/hardware-preaction": "start_preaction",
                                "/api/hardware-grasp": "start_grasp",
                                "/api/hardware-static-alignment": "start_static_alignment",
                                "/api/hardware-motion-settings": "set_motion_settings",
                                "/api/hardware-grasp-bias": "set_grasp_bias_settings",
                                "/api/hardware-scene-settings": "set_scene_settings",
                                "/api/hardware-column-zero": "start_column_zero",
                                "/api/hardware-column-raise15": "start_column_raise15",
                                "/api/hardware-stop": "stop"}

            def error_body(message):
                result = {"error": message}
                if path not in hardware_actions:
                    result["state"] = runtime.snapshot()
                return result

            try:
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("请求需要 JSON")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError("请求大小无效")
                payload = json.loads(self.rfile.read(size), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("不能使用 NaN 或 Infinity")))
                if not isinstance(payload, dict):
                    raise ValueError("请求必须是对象")
                if path in hardware_actions:
                    if hardware_context is None:
                        return self.output(503, {"error": "真机控制通道未接入"})
                    if path == '/api/hardware-recording':
                        return self.output(200, hardware_context.recording_action(payload))
                    if path == '/api/hardware-grasp-height':
                        return self.output(200, hardware_context.grasp_height_action(payload))
                    if path == '/api/hardware-recognition-roi':
                        if hardware_observation is None:
                            return self.output(503, {"error": "真机观察未接入"})
                        return self.output(200, hardware_context.set_recognition_roi(payload, observation=hardware_observation))
                    if path == '/api/hardware-motion-settings':
                        from .conveyor_target_motion import normalize_motion_settings
                        return self.output(200, hardware_context.set_motion_settings(normalize_motion_settings(payload)))
                    if path == '/api/hardware-grasp-bias':
                        from .conveyor_display_parameters import normalize_grasp_bias_settings
                        return self.output(200, hardware_context.set_grasp_bias_settings(normalize_grasp_bias_settings(payload)))
                    if path == '/api/hardware-scene-settings':
                        from .conveyor_hardware_scene import normalize_scene_settings
                        return self.output(200, hardware_context.set_scene_settings(normalize_scene_settings(payload)))
                    if path == '/api/hardware-column-zero':
                        if set(payload) != {'confirmed_mechanical_bottom'} or payload['confirmed_mechanical_bottom'] is not True:
                            raise ValueError('记录零位需要明确确认当前已在机械最低点')
                        return self.output(200, hardware_context.start_column_zero(confirmed_mechanical_bottom=True))
                    if path == '/api/hardware-preaction':
                        from .conveyor_preaction_mode import validate_preaction_mode
                        if set(payload) - {'preaction_mode', 'auto_grasp'}:
                            raise ValueError('预动作只接受版本选择和自动衔接设置')
                        mode = validate_preaction_mode(payload.get('preaction_mode', 'with_waist'))
                        kwargs = {}
                        if 'auto_grasp' in payload:
                            from .conveyor_hardware_workflow import normalize_auto_grasp_request
                            kwargs['auto_grasp'] = normalize_auto_grasp_request(payload['auto_grasp'])
                        return self.output(200, hardware_context.start_preaction(preaction_mode=mode, **kwargs))
                    if path == '/api/hardware-grasp':
                        from .conveyor_control_mode import validate_grasp_control_mode
                        if set(payload) - {'grasp_control_mode', 'target_motion', 'sort_after_lift'}:
                            raise ValueError('第二步只接受腰臂模式和目标速度设置')
                        mode = payload.get('grasp_control_mode')
                        if 'grasp_control_mode' in payload:
                            mode = validate_grasp_control_mode(mode)
                        kwargs = dict(grasp_control_mode=mode)
                        if 'sort_after_lift' in payload:
                            if type(payload['sort_after_lift']) is not bool:
                                raise ValueError('sort_after_lift 必须是布尔值')
                            kwargs['sort_after_lift'] = payload['sort_after_lift']
                        if 'target_motion' in payload:
                            from .conveyor_target_motion import normalize_motion_settings
                            kwargs['target_motion'] = normalize_motion_settings(payload['target_motion'])
                        return self.output(200, hardware_context.start_grasp(**kwargs))
                    if path == '/api/hardware-static-alignment':
                        from .conveyor_control_mode import validate_grasp_control_mode
                        from .conveyor_target_motion import normalize_motion_settings
                        if (set(payload) != {'grasp_control_mode', 'target_motion', 'operator_static_confirmed'}
                                or payload['operator_static_confirmed'] is not True):
                            raise ValueError('静态对准需要本次明确确认现场已手动停稳，并提供腰臂模式和速度设置')
                        mode = validate_grasp_control_mode(payload['grasp_control_mode'])
                        settings = normalize_motion_settings(payload['target_motion'])
                        if settings['mode'] != 'manual' or settings['manual_speed_cm_s'] != 0.:
                            raise ValueError('静态对准仅接受手动速度 0；速度设置不能替代现场停带确认')
                        return self.output(200, hardware_context.start_static_alignment(
                            grasp_control_mode=mode, target_motion=settings, operator_static_confirmed=True))
                    if payload:
                        raise ValueError("真机步骤请求不接受动作参数")
                    return self.output(200, getattr(hardware_context, hardware_actions[path])())
                if path == "/api/command":
                    return self.output(200, runtime.command(payload))
                if path == "/api/camera":
                    return self.output(200, runtime.camera(payload))
                return self.output(404, {"error": "未找到"})
            except (ValueError, TypeError, KeyError) as exc:
                return self.output(400, error_body(str(exc)))
            except TimeoutError:
                return self.output(408, {"error": "请求读取超时"})
            except Exception as exc:
                return self.output(500, error_body(f"{type(exc).__name__}: {exc}"))

    class Server(ThreadingHTTPServer):
        def server_close(self):
            observer_close = getattr(hardware_observation, 'close', None)
            if observer_close:
                observer_close()
            super().server_close()

    return Server(("127.0.0.1", port), Handler)


def serve(root, port=8774, config=None, *, hardware_context=None, sorting=False):
    simulation_factory = None
    if config is not None or sorting:
        from .conveyor_network_sequence import NetworkConveyorSequence
        from .conveyor_sorting_sequence import SortingConveyorSequence

        def simulation_factory(project, override=None):
            factory = SortingConveyorSequence if sorting else NetworkConveyorSequence
            return factory(project, config if override is None else override)

    runtime = ConveyorRuntime(root, simulation_factory=simulation_factory)
    server = None
    try:
        server = make_server(runtime, port, hardware_context=hardware_context)
        print(f"G1-D 仿真验收：http://127.0.0.1:{server.server_port}/simulation", flush=True)
        print(f"仿真 / 真机入口：http://127.0.0.1:{server.server_port}/entry", flush=True)
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        preview = getattr(hardware_context, 'motion_preview', None)
        if preview is not None:
            preview.close()
        recorder = getattr(hardware_context, 'recorder', None)
        if recorder is not None:
            recorder.close()
        runtime.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="G1-D 传送带局部运动学 MuJoCo 仿真")
    parser.add_argument("--root", type=Path, default=project_root())
    parser.add_argument("--port", type=int, default=8774)
    parser.add_argument("--config", type=Path, help="启动场景配置 JSON；新回合仍暂停并等待用户操作")
    parser.add_argument("--sorting", action="store_true", help="启用独立颜色分拣仿真：抬升后搬运并张手")
    args = parser.parse_args(argv)
    config = None
    if args.config is not None:
        try:
            config = json.loads(args.config.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("配置必须是 JSON 对象")
        except (OSError, ValueError) as exc:
            parser.error(f"无法读取启动配置：{exc}")
    serve(args.root, args.port, config=config, sorting=args.sorting)


if __name__ == "__main__":
    main()
