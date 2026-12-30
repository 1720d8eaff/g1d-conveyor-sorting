"""Board-local bounded teleoperation, reusing the installed Unitree backend.

Importing this module never imports the SDK or connects to a robot. Construction
of the injected backend subscribes to state only; ARM is a separate operation.
Compatible with the board's Python 3.8; no ROS and SDK in the same process.
"""
import argparse
import copy
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .control import ControlSession
from .command_writer import create_command_writer_class
from .teleop_diagnostics import TeleopDiagnostics
from .board_trajectory import BoardTrajectoryController
from .precision_feedback import make_precision_cache_class
from .precision_experiment import PrecisionExperimentOwner


TELEOP_LIMIT_CAPS = {
    "arms": {"velocity_rad_s": .15, "window_rad": .60},
    "waist": {"velocity_rad_s": .075, "window_rad": .25},
}
# Ordinary running guards match the predecessor trajectory backend. These are
# measured-motion trip limits, not requested jog speed or arrival accuracy.
RUNNING_GUARD_CAPS = {
    "max_tracking_error_rad": .60,
    "max_measured_speed_rad_s": 1.00,
    "tracking_warning_rad": .15,
}
PRECISION_RUNNING_GUARDS = {
    "max_tracking_error_rad": .15,
    "max_measured_speed_rad_s": .25,
    "tracking_warning_rad": .15,
}
DEFAULT_TELEOP_CONFIG = dict(schema_version=1,
                            running_guards=copy.deepcopy(RUNNING_GUARD_CAPS),
                            **copy.deepcopy(TELEOP_LIMIT_CAPS))


def validate_teleop_config(config=None):
    """Capture startup-only limits, refusing malformed or excessive settings."""
    config = DEFAULT_TELEOP_CONFIG if config is None else config
    required = {"schema_version", "arms", "waist"}
    if (not isinstance(config, dict) or not required.issubset(config)
            or set(config) - required - {"running_guards"}):
        raise ValueError("点动配置必须包含 schema_version、arms、waist；可选 running_guards")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("不支持的点动配置版本")
    result = {"schema_version": 1}
    for group, caps in TELEOP_LIMIT_CAPS.items():
        values = config[group]
        if not isinstance(values, dict) or set(values) != set(caps):
            raise ValueError(group + " 必须明确指定 velocity_rad_s 和 window_rad")
        result[group] = {}
        for name, maximum in caps.items():
            value = values[name]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError("%s.%s 必须为 (0, %s] 内的有限数字" % (group, name, maximum))
            result[group][name] = float(value)
    guards = config.get("running_guards", RUNNING_GUARD_CAPS)
    if not isinstance(guards, dict) or set(guards) != set(RUNNING_GUARD_CAPS):
        raise ValueError("running_guards 必须明确指定跟踪硬限、实测速度硬限和跟踪提示门槛")
    result["running_guards"] = {}
    for name, maximum in RUNNING_GUARD_CAPS.items():
        value = guards[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError("running_guards.%s 必须为 (0, %s] 内的有限数字" % (name, maximum))
        result["running_guards"][name] = float(value)
    if guards["tracking_warning_rad"] > guards["max_tracking_error_rad"]:
        raise ValueError("跟踪提示门槛不能高于跟踪硬限")
    return result


def load_teleop_config(path):
    """CLI requires an explicit saved configuration before loading the SDK."""
    with Path(path).open(encoding="utf-8") as stream:
        return validate_teleop_config(json.load(stream))


# Bounds copied from models/g1_move.urdf, including the asymmetric waist/roll.
AXES = [
    dict(name="torso_Joint", label="腰部转动", group="body", motor=12,
         min=-2.7053, max=2.7053),
    dict(name="Yaw_Joint", label="腰部俯仰", group="body", motor=14,
         min=-.04363, max=2.3562),
]
_ARM_PARTS = [
    ("shoulder_pitch", "肩部前后", -3.0892, 2.6704),
    ("shoulder_roll", "肩部展开", -1.5882, 2.2515),
    ("shoulder_yaw", "肩部旋转", -2.618, 2.618),
    ("elbow", "肘部", -1.0472, 2.0944),
    ("wrist_roll", "手腕旋转", -1.972222054, 1.972222054),
    ("wrist_pitch", "手腕俯仰", -1.614429558, 1.614429558),
    ("wrist_yaw", "手腕偏转", -1.614429558, 1.614429558),
]
for _side, _first, _prefix in (("left", 15, "左"), ("right", 22, "右")):
    for _offset, (_part, _label, _lo, _hi) in enumerate(_ARM_PARTS):
        if _side == "right" and _part == "shoulder_roll": _lo, _hi = -2.2515, 1.5882
        AXES.append(dict(name=_side + "_" + _part + "_joint", label=_prefix + _label,
                         group=_side, motor=_first + _offset, min=_lo, max=_hi))
for _axis in AXES:
    _defaults = DEFAULT_TELEOP_CONFIG["waist" if _axis["group"] == "body" else "arms"]
    _axis.update(unit="rad", home=0.0, velocity=_defaults["velocity_rad_s"],
                 window=_defaults["window_rad"])
INDEX = {a["name"]: a["motor"] for a in AXES}


def local_ros_preflight():
    """Read the graph on this board in a separate ROS-only process."""
    program = """
import json, time
import rclpy
rclpy.init()
node = rclpy.create_node('g1_move_lowcmd_preflight')
deadline = time.monotonic() + 4.0
stable = None
publishers = subscriptions = -1
try:
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        publishers = node.count_publishers('/lowcmd')
        subscriptions = node.count_subscribers('/lowcmd')
        if publishers == 0 and subscriptions == 1:
            if stable is None: stable = time.monotonic()
            if time.monotonic() - stable >= .3: break
        else: stable = None
    print(json.dumps(dict(lowcmd_publishers=publishers,
        lowcmd_subscriptions=subscriptions, preflight_monotonic=time.monotonic())))
finally:
    node.destroy_node()
    rclpy.shutdown()
"""
    command = ("source /opt/ros/foxy/setup.bash && "
               "source /home/unitree/ros2_ws/install/setup.bash && "
               "/usr/bin/python3 -c " + shlex.quote(program))
    env = os.environ.copy()
    env.update(ROS_DOMAIN_ID="0", ROS_LOCALHOST_ONLY="0", RMW_IMPLEMENTATION="rmw_cyclonedds_cpp")
    result = subprocess.run(["/bin/bash", "-c", command], env=env,
                            capture_output=True, text=True, timeout=8, check=True)
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if not lines: raise RuntimeError("板端 ROS 预检没有返回端点数据")
    payload = json.loads(lines[-1])
    if payload.get("lowcmd_publishers") != 0 or payload.get("lowcmd_subscriptions") != 1:
        raise RuntimeError("/lowcmd 端点预检不满足 0 个发布者、1 个订阅者：" + str(payload))
    stamp = payload.get("preflight_monotonic")
    if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or not 0 <= time.monotonic()-stamp <= 2:
        raise RuntimeError("板端端点预检已过期")
    return payload


def create_backend_class(base_module):
    """Inject the real installed module, or a fake base with no DDS for tests."""
    class BoardBackend(base_module.UnitreeTrajectoryBackend):
        def __init__(self, interface="eth0", clock=time.monotonic,
                     preflight=local_ros_preflight, start_monitor=True, config=None,
                     diagnostics=None, diagnostics_dir=None, execution_models=None,
                     precision_policy=None, precision_strategy=None, gravity_runtime=None):
            # Validate before the base can acquire robot resources. Neither HTTP
            # commands nor later file edits can enlarge a running session.
            self._teleop_config = validate_teleop_config(config)
            precision_strategy = PrecisionExperimentOwner.validate_registration(
                precision_policy, precision_strategy)
            if getattr(precision_policy, "strategy_kind", None) == "upper":
                if gravity_runtime is None or precision_strategy.gravity_provider is not gravity_runtime:
                    raise ValueError("upper policy requires the same explicitly managed gravity runtime")
            self._gravity_runtime = gravity_runtime
            self._axes = copy.deepcopy(AXES)
            for axis in self._axes:
                limits = self._teleop_config["waist" if axis["group"] == "body" else "arms"]
                axis.update(velocity=limits["velocity_rad_s"], window=limits["window_rad"])
            self._teleop_lock = threading.RLock()
            self._clock, self._preflight = clock, preflight
            self._monitor_enabled = start_monitor
            self._control = ControlSession(self._axes, {a["name"]: 0. for a in self._axes}, clock=clock)
            self._reason = "已连接板端，尚未接管；未发送电机命令"
            self._operation = self._mode_thread = None
            self._generation = 0
            self._had_lease = False
            self._last_monitor = clock()
            self._last_monitor_interval = None
            self._stationary_since = None
            self._tracking_warning = None
            # Keep the default socket path: its .lock is shared with the old backend.
            super().__init__(interface=interface)
            self._diagnostics = diagnostics if diagnostics is not None else TeleopDiagnostics(
                directory=diagnostics_dir, clock=clock)
            self._trajectory = BoardTrajectoryController(self, execution_models)
            # An explicit reviewed profile may select partial or upper control.
            # Every owner still uses this backend's sole existing writer.
            self._precision = PrecisionExperimentOwner(
                self, clock=clock, feedback=self.precision_feedback, policy=precision_policy,
                strategy=precision_strategy)
            self._diagnostics_error = None
            self._diagnostics.boundary("DISARMED", self._reason)

        def _create_server_socket(self):
            # No legacy IPC server or ROS frontend; the base still owns its lock.
            self._server_socket = None

        def _feedback(self):
            q, dq, machine, mode, age = self._cache.snapshot()
            age_valid = isinstance(age, (int, float)) and math.isfinite(age) and 0 <= age <= .10
            valid = len(q) == len(dq) == 35 and machine == 5 and mode == 0 and age_valid
            if valid:
                valid = all(math.isfinite(q[i]) and math.isfinite(dq[i]) for i in INDEX.values())
            now = self._clock()
            quiet = valid and all(abs(dq[i]) < .03 for i in INDEX.values())
            if quiet:
                if self._stationary_since is None: self._stationary_since = now
            else: self._stationary_since = None
            stopped = bool(quiet and now-self._stationary_since >= .25)
            return q, dq, age, bool(valid), stopped

        def _writer_healthy(self):
            writer = self._writer
            if writer is None: return False
            try:
                writer.raise_if_failed()
                return writer.is_running() is True
            except Exception: return False

        def _writer_health(self):
            getter = getattr(self._writer, "get_publish_health", None)
            return getter() if callable(getter) else None

        def _running_guards(self):
            guards = dict(self._teleop_config["running_guards"])
            # A registered compensation experiment keeps its previous outer
            # bounds for its entire session, including entry and post-run hold.
            if self._precision.policy is not None:
                guards = {key: min(value, PRECISION_RUNNING_GUARDS[key])
                          for key, value in guards.items()}
            return guards

        def snapshot(self, *, precision_detail=True):
            with self._teleop_lock:
                result = self._control.snapshot()
                q, dq, age, fresh, stopped = self._feedback()
                with self._state_lock: backend_state = self._state
                healthy = self._writer_healthy()
                writer = self._writer
                held = writer.get_targets() if writer is not None else {}
                positions = {n: (q[i] if i < len(q) and math.isfinite(q[i]) else None)
                             for n, i in INDEX.items()}
                positions["lift"] = .15
                monitor_alive = (not self._monitor_enabled or
                                 self._execution_thread is not None and self._execution_thread.is_alive())
                result.update(mode="hardware", hardware_enabled=True, positions=positions,
                              commanded_positions={n: held[i] for n, i in INDEX.items() if i in held},
                              axes=copy.deepcopy(list(self._control.axes.values())),
                              teleop_config=copy.deepcopy(self._teleop_config),
                              running_guards=self._running_guards(),
                              running_guard_scope=("precision_profile" if self._precision.policy is not None
                                                   else "ordinary_motion"),
                              tracking_warning=copy.deepcopy(self._tracking_warning) if fresh else None,
                              reason=self._reason, backend_state=backend_state,
                              holding=healthy, feedback_fresh=fresh,
                              lowstate_age=age if isinstance(age, (int, float)) and math.isfinite(age) else None,
                              control_released=(backend_state == "DISARMED" and self._writer is None and
                                                self._lowcmd_publisher is None and self._operation is None),
                              measured_stopped=stopped,
                              hardware_ready=(backend_state == "ARMED" and fresh and healthy and
                                              monitor_alive and self._operation is None),
                              operation=self._operation, lift_measured=False,
                              lift_reference_m=.15, collision_avoidance=False,
                              scope="waist_and_arms_bounded_jog", monitor_alive=bool(monitor_alive))
                result["sample_monotonic"] = self._clock()
                result["last_fault"] = self._diagnostics.snapshot()
                result["diagnostics_error"] = self._diagnostics_error
                result["command_writer_health"] = self._writer_health()
                result["command_writer_implementation"] = getattr(
                    getattr(base_module, "ContinuousCommandWriter", None), "__name__", None)
                result["snapshot_detail"] = "full" if precision_detail else "live"
                result["precision_experiment"] = self._precision.status(detail=precision_detail)
                describe = getattr(self._precision.policy, "describe", None)
                result["precision_profile"] = describe() if callable(describe) else None
                result["precision_runtime"] = self._gravity_status()
                return result

        def precision_feedback(self, *, since_sequence=None, cache_instance=None):
            with self._teleop_lock:
                getter = getattr(self._cache, "precision_snapshot", None)
                # Cache takes its own same-domain clock while holding its lock;
                # a callback between an earlier time read and that lock is valid.
                if callable(getter):
                    if since_sequence is None and cache_instance is None: return getter()
                    return getter(since_sequence=since_sequence, cache_instance=cache_instance)
                return dict(schema_version=1, valid=False,
                            source="legacy_cache_missing_full_raw_feedback",
                            reasons=["complete raw feedback cache is unavailable"],
                            execution_allowed=False, compensation_enabled=False,
                            physical_stop_verified=False)

        def precision_status(self):
            with self._teleop_lock: return self._precision.status()

        def _gravity_status(self):
            runtime = self._gravity_runtime
            if runtime is None: return None
            result = runtime.snapshot()
            context = result.get("context") or {}
            describe = getattr(self._precision.policy, "describe", None)
            result.update(epoch=context.get("epoch"),
                          profile_id=describe()["profile_id"] if callable(describe) else None)
            return result

        def _invalidate_gravity(self, reason):
            if self._gravity_runtime is not None:
                self._gravity_runtime.invalidate(reason)

        def precision_prepare(self, payload):
            with self._teleop_lock:
                if not isinstance(payload, dict) or set(payload) != {"epoch", "reviewed_profile_id"}:
                    raise ValueError("重力准备需要当前会话和方案编号")
                self._check_epoch(payload)
                policy, runtime = self._precision.policy, self._gravity_runtime
                if runtime is None or getattr(policy, "strategy_kind", None) != "upper":
                    raise ValueError("未配置完整重力试验")
                if payload["reviewed_profile_id"] != policy.describe()["profile_id"]:
                    raise ValueError("重力方案已变化")
                if (self._state != "ARMED" or self._operation is not None or self._control.lease
                        or self._control.motion or self._trajectory.active or self._precision_blocks_commands()):
                    raise ValueError("请先完成ARM并保持，退出点动后准备重力进程")
                context = policy.prepare_spec(self)["context"]
                generation = self._generation
            # Loading Pinocchio is a separate preparation, before capturing the
            # state used for control. No command is changed by this request.
            runtime.prepare(context)
            with self._teleop_lock:
                if (self._gravity_runtime is not runtime or self._precision.policy is not policy
                        or self._generation != generation or self._control.epoch != context["epoch"]
                        or self._state != "ARMED" or self._operation is not None
                        or self._control.lease or self._control.motion or self._precision_blocks_commands()):
                    runtime.invalidate("control changed during gravity preparation")
                    raise ValueError("准备期间控制已变化；未启用重力进程")
                return dict(accepted=True, epoch=self._control.epoch,
                            precision_runtime=self._gravity_status())

        def precision_begin(self, payload):
            with self._teleop_lock:
                if not isinstance(payload, dict) or set(payload) != {'epoch', 'reviewed_profile_id', 'physical_ready'}:
                    raise ValueError("实验开始只接受当前会话、已审阅方案编号及现场确认")
                self._check_epoch(payload)
                if payload['physical_ready'] is not True:
                    raise ValueError("需要现场确认空手、无遮挡及停止装置")
                policy = self._precision.policy
                prepare = getattr(policy, 'prepare_spec', None)
                describe = getattr(policy, 'describe', None)
                if policy is None or not policy.execution_allowed or not callable(prepare) or not callable(describe):
                    raise ValueError("尚未登记可用于现场的单次实验方案")
                if payload['reviewed_profile_id'] != describe()['profile_id']:
                    raise ValueError("实验方案已变化，请重新审阅")
                if self._state != 'ARMED' or self._operation is not None:
                    raise ValueError("需要先由操作者完成ARM并保持")
                spec = prepare(self)
                if self._gravity_runtime is not None:
                    runtime_status = self._gravity_runtime.snapshot()
                    if (not runtime_status.get("prepared") or
                            runtime_status.get("context") != spec["context"]):
                        raise ValueError("请先为本次ARM准备重力进程")
                owner = self._precision
                request = dict(epoch=self._control.epoch, board_generation=self._generation)
            # Owner captures and revalidates the writer under this lock itself.
            # Its model calculation must not inherit an outer board lock.
            owner.begin(spec, request, return_status=False)
            with self._teleop_lock:
                if (self._precision is not owner or not owner.active
                        or self._state != 'ARMED' or self._operation is not None
                        or self._control.epoch != request['epoch']
                        or self._generation != request['board_generation']
                        or owner._spec != spec):
                    raise ValueError("实验开始期间控制会话已变化；未确认请求成功")
                self._reason = "承重切换A请求已接受；实际进度由状态接口报告"
                return dict(accepted=True, run_id=owner._run_id,
                            epoch=self._control.epoch)

        def precision_tracking(self, payload):
            with self._teleop_lock:
                fields = {"epoch", "run_id", "reviewed_profile_id", "physical_ready"}
                if not isinstance(payload, dict) or set(payload) != fields:
                    raise ValueError("恢复目标需要当前会话、试验和方案编号")
                self._check_epoch(payload)
                policy = self._precision.policy
                if payload["physical_ready"] is not True or getattr(policy, "allow_tracking", False) is not True:
                    raise ValueError("请确认现场条件及已开放的恢复目标方案")
                if payload["reviewed_profile_id"] != policy.describe()["profile_id"]:
                    raise ValueError("恢复目标方案已改变")
                if self._state != "ARMED" or self._operation is not None:
                    raise ValueError("恢复目标需要保持同一轮ARM")
                self._precision.request_tracking(dict(epoch=self._control.epoch,
                    board_generation=self._generation, run_id=payload["run_id"]), return_status=False)
                if not self._precision.active or self._precision._phase != "tracking":
                    raise ValueError(self._precision._reason)
                self._reason = "恢复目标请求已接受；重力随姿态更新，残差学习关闭"
                return dict(accepted=True, run_id=self._precision._run_id, epoch=self._control.epoch)

        def precision_restore(self, payload):
            with self._teleop_lock:
                fields = {'epoch', 'run_id', 'reviewed_profile_id', 'physical_ready'}
                if not isinstance(payload, dict) or set(payload) != fields:
                    raise ValueError("B需要当前会话、试验编号、方案编号和现场确认")
                self._check_epoch(payload)
                if payload['physical_ready'] is not True:
                    raise ValueError("需要重新确认现场条件后手动开始B")
                policy = self._precision.policy
                if getattr(policy, 'allow_restore', False) is not True:
                    raise ValueError("当前A配置未开放B")
                if payload['reviewed_profile_id'] != policy.describe()['profile_id']:
                    raise ValueError("B试验方案已改变")
                if self._state != 'ARMED' or self._operation is not None:
                    raise ValueError("B需要保持同一轮ARM控制")
                self._precision.request_restore(dict(
                    epoch=self._control.epoch, board_generation=self._generation,
                    run_id=payload['run_id']), return_status=False)
                if not self._precision.active or self._precision._phase != 'restoring':
                    raise ValueError(self._precision._reason)
                self._reason = "B请求已接受；保持前馈并缓慢恢复原位置参考"
                return dict(accepted=True, run_id=self._precision._run_id,
                            epoch=self._control.epoch)

        def _precision_blocks_commands(self):
            return (self._precision.active or
                    self._precision.requires_recovery)

        def execution_state(self):
            with self._teleop_lock: return self._trajectory.get_state()

        def execution_control(self):
            with self._teleop_lock: return self._trajectory.get_control()

        def execution_policy(self):
            with self._teleop_lock: return self._trajectory.get_backend_policy()

        def trajectory_submit(self, payload):
            with self._teleop_lock: return self._trajectory.submit(payload)

        def trajectory_status(self, payload):
            with self._teleop_lock: return self._trajectory.status(payload)

        def trajectory_cancel(self, payload):
            with self._teleop_lock: return self._trajectory.cancel(payload)

        def _check_epoch(self, payload):
            if not isinstance(payload, dict) or type(payload.get("epoch")) is not int or payload["epoch"] != self._control.epoch:
                raise ValueError("操作已过期，请读取当前状态后重新明确操作")

        def _lock_input(self, reason):
            self._precision.cancel(reason)
            self._invalidate_gravity(reason)
            self._control.stop(reason)
            self._reason = reason
            self._stationary_since = None

        def _record_diagnostic_sample(self, writer, q=None, dq=None, age=None,
                                      held=None, force=False):
            # Snapshot existing cache/writer only; no new DDS connection or writes.
            try:
                if q is None:
                    q, dq, _, _, age = self._cache.snapshot()
                if held is None:
                    held = writer.get_targets() if writer is not None else {}
                shoulder = None
                getter = getattr(writer, "get_shoulder_command", None)
                if callable(getter):
                    try: shoulder = getter()
                    except Exception: pass  # Explicitly unavailable in the evidence.
                return self._diagnostics.sample(
                    stamp=self._clock(),
                    positions={n: q[i] if i < len(q) else None for n, i in INDEX.items()},
                    velocities={n: dq[i] if i < len(dq) else None for n, i in INDEX.items()},
                    commanded_positions={n: held.get(i) for n, i in INDEX.items()},
                    lowstate_age=age, backend_state=self._state,
                    shoulder_command=shoulder, force=force)
            except Exception as exc:
                self._diagnostics_error = str(exc)
                return None

        def _recover(self, reason, fault_info=None, trigger_sample=None):
            # Repeated faults with an unchanged reason still revoke pending work.
            self._precision.cancel(reason)
            self._invalidate_gravity(reason)
            self._trajectory.finish("aborted", reason)
            try:
                info = dict(fault_info or {})
                self._diagnostics.fault(info.pop("kind", "control_recovery"), reason,
                                        sample=trigger_sample, context={"backend_state": self._state,
                                                                       "epoch": self._control.epoch,
                                                                       "monitor_interval_s": self._last_monitor_interval,
                                                                       "monitor_timeout_s": .15,
                                                                       "running_guards": self._running_guards(),
                                                                       "command_writer_health": self._writer_health()}, **info)
            except Exception as exc:
                self._diagnostics_error = str(exc)
            if self._reason != reason or self._control.lease is not None:
                self._lock_input(reason)
            with self._state_lock: armed = self._state == "ARMED"
            # No _execution_lock here: the base event path obtains it itself.
            if armed: self._require_recovery()
            self._diagnostics.boundary(self._state, reason)

        def _configure_arm_origin(self):
            self._precision.cancel("ARM session replaced")
            self._invalidate_gravity("ARM session replaced")
            held = self._writer.get_targets()
            axes, initial = [], {}
            for source in self._axes:
                a = dict(source); value = held[a["motor"]]
                if not math.isfinite(value) or not a["min"] <= value <= a["max"]:
                    raise RuntimeError("接管目标超出模型范围：" + a["name"])
                a.update(home=value, min=max(a["min"], value-a["window"]),
                         max=min(a["max"], value+a["window"]))
                axes.append(a); initial[a["name"]] = value
            old_epoch = self._control.epoch
            self._control = ControlSession(axes, initial, clock=self._clock)
            self._control.epoch = old_epoch + 1
            self._had_lease = False
            self._last_monitor = self._clock()
            self._diagnostics.begin_session()
            self._diagnostics.boundary("ARMED", "explicit ARM completed")

        def _validate_arm_feedback(self):
            q, dq, _, fresh, _ = self._feedback()
            if not fresh: raise ValueError("LowState 不新鲜，拒绝接管")
            for a in AXES:
                i = a["motor"]
                if not a["min"] <= q[i] <= a["max"]:
                    raise ValueError("实测关节超出模型范围，拒绝接管：" + a["name"])
                if abs(dq[i]) > .20:
                    raise ValueError("机器人当前并非静止，拒绝接管：" + a["name"])

        def _start_monitor(self):
            if not self._monitor_enabled or self._writer is None or self._shutdown_requested.is_set(): return
            with self._execution_lock:
                if self._execution_thread is not None and self._execution_thread.is_alive(): return
                self._cancel_event.clear()
                self._active_goal_id = "g1_move_teleop"
                self._execution_thread = threading.Thread(target=self._monitor_loop,
                                                          name="g1-move-board-watchdog", daemon=True)
                self._execution_thread.start()

        def arm(self, payload):
            with self._teleop_lock:
                self._check_epoch(payload)
                if payload.get("physical_ready") is not True:
                    raise ValueError("需要明确确认现场空间与实体停止装置")
                if self._operation is not None or self._state != "DISARMED":
                    raise ValueError("当前不能接管；先完成已有操作或明确释放控制")
                self._validate_arm_feedback()
                self._generation += 1
                generation = self._generation
                self._lock_input("正在接管；尚未允许点动")
                self._operation = "arm"
                self._mode_thread = threading.Thread(target=self._arm_worker, args=(generation,),
                                                     name="g1-move-arm", daemon=True)
                self._mode_thread.start()
                return self.snapshot()

        def _arm_worker(self, generation):
            try:
                preflight = self._preflight()
                with self._teleop_lock:
                    if generation != self._generation or self._shutdown_requested.is_set():
                        self._reason = "接管请求已取消，未启用电机控制"
                        return
                    self._validate_arm_feedback()
                success, message, _ = super()._handle_request("set_control", dict(preflight, enabled=True))
                with self._teleop_lock:
                    if success and self._state == "ARMED":
                        self._configure_arm_origin()
                        if generation != self._generation or self._shutdown_requested.is_set():
                            self._recover("接管过程中收到停止；保留原位保持，需明确释放控制")
                        else: self._reason = "已接管并保持当前位置；点击启用点动后才接受输入"
                    else: self._reason = "接管未完成：" + message
            except Exception as exc:
                with self._teleop_lock:
                    self._recover("接管失败：" + str(exc))
            finally:
                with self._teleop_lock:
                    self._start_monitor()
                    self._operation = None

        def disarm(self, payload):
            with self._teleop_lock:
                self._check_epoch(payload)
                if self._operation is not None: raise ValueError("已有接管/释放操作进行中；一键停止仍可使用")
                self._trajectory.finish("canceled", "explicit control release")
                self._generation += 1
                self._lock_input("正在释放控制；确认 ai 接管前继续保持")
                self._operation = "disarm"
                self._mode_thread = threading.Thread(target=self._disarm_worker,
                                                     name="g1-move-disarm", daemon=True)
                self._mode_thread.start()
                return self.snapshot()

        def _disarm_worker(self):
            try:
                success, message, _ = super()._handle_request("set_control", {"enabled": False})
                with self._teleop_lock:
                    self._reason = ("释放结果：" if success else "尚未确认释放：") + message
                    self._diagnostics.boundary(self._state, self._reason)
            except Exception as exc:
                with self._teleop_lock: self._recover("释放异常：" + str(exc))
            finally:
                with self._teleop_lock:
                    self._operation = None
                    self._precision.cancel("control release result observed")
                    self._start_monitor()  # A failed handover still needs feedback monitoring.

        def command(self, payload):
            with self._teleop_lock:
                if not isinstance(payload, dict): raise ValueError("命令必须为对象")
                if payload.get("action") == "stop":
                    self._trajectory.finish("canceled", "explicit stop")
                    self._generation += 1
                    self._lock_input("已停止目标更新；若仍在保持，请另行释放控制")
                    with self._state_lock: armed = self._state == "ARMED"
                    if armed: self._require_recovery()
                    self._diagnostics.boundary(self._state, self._reason)
                    return self.snapshot()
                if self._trajectory.active: raise ValueError("trajectory owns the writer")
                if self._precision_blocks_commands():
                    raise ValueError("precision experiment owns the writer or requires explicit control release")
                if payload.get("mode", "hardware") != "hardware": raise ValueError("这是独立真机入口")
                if self._state != "ARMED" or self._operation is not None:
                    raise ValueError("尚未完成接管或需要恢复，不能点动")
                precision_hold = payload.get("action") == "precision_hold"
                if precision_hold:
                    if self._control.motion is not None:
                        raise ValueError("请先松开点动，再准备精度保持")
                    if self._writer is None:
                        raise ValueError("保持控制器不可用")
                    targets = {INDEX[n]: v for n, v in self._control.positions.items()}
                    if targets != self._writer.get_targets():
                        raise ValueError("点动末拍尚未同步，请先保持当前目标")
                    prepare = getattr(self._precision.policy, "prepare_spec", None)
                    if not callable(prepare):
                        raise ValueError("尚未登记有效的精度试验方案")
                    prepare(self)
                self.monitor_once()
                if self._state != "ARMED": raise ValueError(self._reason)
                previous_lease = self._control.lease
                core_payload = dict(payload); core_payload.pop("mode", None)
                if precision_hold: core_payload["action"] = "heartbeat"
                try:
                    result = self._control.command(core_payload)
                except ValueError:
                    if previous_lease and self._control.status == "locked":
                        self._recover(self._control.reason)
                    raise
                if precision_hold:
                    reason = "已保持当前目标并退出点动；等待完整3秒准入，再手动开始A"
                    self._control.stop(reason)
                    self._generation += 1
                    self._had_lease = False
                    self._precision._reset_history()
                    self._precision._entry = dict(qualified=False, reason=reason)
                    self._reason = reason
                    self._diagnostics.boundary("ARMED", reason)
                    return self.snapshot()
                if payload.get("action") == "enable": self._had_lease = True
                self._reason = result["reason"].replace("仿真控制", "点动").replace("仿真初始姿态", "本次接管姿态").replace("模型姿态", "目标姿态")
                return self.snapshot()

        def monitor_once(self):
            """Board time and raw feedback own the watchdog, independently of HTTP."""
            precision_tick = False
            with self._teleop_lock:
                now = self._clock(); dt = now-self._last_monitor; self._last_monitor = now
                self._last_monitor_interval = dt
                writer = self._writer
                if writer is None:
                    self._tracking_warning = None
                    self._feedback()
                    return
                q = dq = age = held = None
                fault_info = {"kind": "control_guard"}
                try:
                    if dt < 0 or dt > .15:
                        fault_info = {"kind": "loop_timeout"}
                        raise RuntimeError("板端控制循环超时")
                    fault_info = {"kind": "command_writer"}
                    writer.raise_if_failed()
                    if not writer.is_running(): raise RuntimeError("LowCmd 发布线程已停止")
                    fault_info = {"kind": "control_guard"}
                    q, dq, age, fresh, _ = self._feedback()
                    if not fresh:
                        fault_info = {"kind": "invalid_feedback"}
                        raise RuntimeError("LowState 超时或模式/数据异常")
                    held = writer.get_targets()
                    self._record_diagnostic_sample(writer, q, dq, age, held)
                    guards = self._running_guards()
                    self._tracking_warning = None
                    for a in AXES:
                        i = a["motor"]
                        if not a["min"] <= q[i] <= a["max"]:
                            fault_info = {"kind": "position_limit", "joint": a["name"]}
                            raise RuntimeError("实测关节超限：" + a["name"])
                        speed_limit = guards["max_measured_speed_rad_s"]
                        if abs(dq[i]) > speed_limit:
                            fault_info = {"kind": "speed_limit", "joint": a["name"], "threshold_rad_s": speed_limit}
                            raise RuntimeError("实测关节速度过大：" + a["name"])
                        error = abs(q[i]-held[i])
                        if error > guards["tracking_warning_rad"] and (
                                self._tracking_warning is None or error > self._tracking_warning["error_rad"]):
                            self._tracking_warning = dict(joint=a["name"], error_rad=error,
                                threshold_rad=guards["tracking_warning_rad"], q_rad=q[i],
                                commanded_q_rad=held[i], sample_monotonic=now, stops_motion=False)
                        if error > guards["max_tracking_error_rad"]:
                            fault_info = {"kind": "tracking_error", "joint": a["name"],
                                          "threshold_rad": guards["max_tracking_error_rad"]}
                            raise RuntimeError("实测关节跟踪误差过大：" + a["name"])
                    # Record named local guard evidence before the inherited
                    # checker; retain all of its mode/state/transport checks.
                    self._check_running_safety(writer)
                    if self._state != "ARMED" or self._cancel_event.is_set(): return
                    if not self._precision.active and self._precision_blocks_commands():
                        self._recover("精度实验已结束；保留最后命令，需明确释放控制")
                        return
                    if (self._precision.active or self._precision.policy is not None
                            and self._control.lease is None and not self._trajectory.active):
                        precision_tick = True
                    elif self._trajectory.active:
                        self._trajectory.tick()
                        return
                    else:
                        result = self._control.tick()
                        if result["status"] == "locked":
                            if self._had_lease: self._recover(result["reason"])
                            return  # Newly ARMED and awaiting explicit enable is normal.
                        targets = {INDEX[n]: v for n, v in result["positions"].items()}
                        if targets != held: writer.update_targets(targets)
                except Exception as exc:
                    precision_tick = False
                    trigger = self._record_diagnostic_sample(writer, q, dq, age, held, force=True)
                    self._recover(str(exc) + "；已锁定并保留最后命令，未确认实体停稳",
                                  fault_info=fault_info, trigger_sample=trigger)
            # Capture and commit take the board lock inside the owner. The pure
            # calculation does not: stop/disarm can invalidate its pending ticket.
            if precision_tick:
                try:
                    self._precision.tick(return_status=False)
                    with self._teleop_lock:
                        if self._precision.requires_recovery:
                            self._recover("精度实验停止更新；保留最后命令，需明确释放控制")
                except Exception as exc:
                    with self._teleop_lock:
                        self._recover("精度实验异常：" + str(exc))

        def _monitor_loop(self):
            try:
                while not self._cancel_event.is_set() and not self._shutdown_requested.is_set():
                    started = time.perf_counter()
                    self.monitor_once()
                    # Processing belongs to this 10 ms period. A slow iteration
                    # starts a fresh period; never run catch-up updates.
                    self._cancel_event.wait(max(0., .01 - (time.perf_counter() - started)))
            finally:
                with self._execution_lock:
                    self._execution_thread = None
                    self._active_goal_id = None

        def safe_shutdown(self):
            self.command({"action": "stop"})
            thread = self._mode_thread
            if thread is not None and thread.is_alive(): thread.join()
            try:
                super().safe_shutdown()
            finally:
                self._diagnostics.close()
                if self._gravity_runtime is not None:
                    self._gravity_runtime.close()

    return BoardBackend


def write_token_file(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    flags = os.O_CREAT | os.O_TRUNC | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    with os.fdopen(fd, "w") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(token + "\n")
    return token


def make_server(backend, token, port=8877):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup(); self.connection.settimeout(1.)
        def log_message(self, *args): pass
        def output(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError): pass
        def authorized(self):
            supplied = self.headers.get("Authorization", "").encode("utf-8")
            return hmac.compare_digest(supplied, ("Bearer " + token).encode("utf-8"))
        def do_GET(self):
            if not self.authorized(): return self.output(403, {"error": "需要板端访问令牌"})
            route = {"/state": backend.snapshot,
                     "/state/live": lambda: backend.snapshot(precision_detail=False), "/execution/state": backend.execution_state,
                     "/execution/control": backend.execution_control, "/execution/policy": backend.execution_policy,
                     "/precision/state": backend.precision_status,
                     "/precision/feedback": backend.precision_feedback}.get(urlsplit(self.path).path)
            if route is None: return self.output(404, {"error": "未找到"})
            return self.output(200, route())
        def do_POST(self):
            if not self.authorized(): return self.output(403, {"error": "需要板端访问令牌"})
            try:
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json": raise ValueError("需要 JSON")
                size = int(self.headers.get("Content-Length", "0"))
                limit = 16 * 1024 * 1024 if urlsplit(self.path).path == "/trajectory/submit" else 8192
                if not 0 < size <= limit: raise ValueError("请求长度无效")
                value = json.loads(self.rfile.read(size), parse_constant=lambda v: (_ for _ in ()).throw(ValueError("非有限数字")))
                if not isinstance(value, dict): raise ValueError("请求必须为对象")
                route = {"/command": backend.command, "/arm": backend.arm, "/disarm": backend.disarm, "/trajectory/submit": backend.trajectory_submit,
                         "/trajectory/status": backend.trajectory_status, "/trajectory/cancel": backend.trajectory_cancel,
                         "/precision/begin": backend.precision_begin,
                         "/precision/prepare": backend.precision_prepare,
                         "/precision/tracking": backend.precision_tracking,
                         "/precision/restore": backend.precision_restore}.get(urlsplit(self.path).path)
                if route is None: return self.output(404, {"error": "未找到"})
                return self.output(200, route(value))
            except TimeoutError:
                return self.output(408, {"error": "请求读取超时，未执行"})
            except (ValueError, TypeError, KeyError) as exc:
                return self.output(400, {"error": str(exc), "state": backend.snapshot()})
            except Exception as exc:
                backend.command({"action": "stop"})
                return self.output(500, {"error": str(exc), "state": backend.snapshot()})
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def load_execution_models(paths):
    """Startup registry: same group may have multiple exact payload/station models."""
    from .joints import GROUPS
    models = {}
    for path in paths:
        model = json.loads(Path(path).read_text())
        if not isinstance(model, dict): raise ValueError("execution model must be an object")
        group = next((g for g, names in GROUPS.items() if names == model.get("joint_names")), None)
        signature = model.get("model_signature")
        if group is None or not isinstance(signature, str) or not signature:
            raise ValueError("execution model requires a supported group and model_signature")
        entries = models.setdefault(group, {})
        if signature in entries and entries[signature] != model:
            raise ValueError("conflicting trusted models share one signature")
        entries[signature] = model
    return models


def load_precision_components(profile_path=None, runtime_path=None):
    """Select a saved policy before importing the SDK; never start its worker."""
    if profile_path is None:
        if runtime_path is not None:
            raise ValueError("gravity runtime requires an explicit upper-gravity profile")
        return None, None, None
    config = json.loads(Path(profile_path).read_text())
    from .upper_commissioning import PROFILE_KIND, load_upper_pilot
    if config.get("kind") == PROFILE_KIND:
        if runtime_path is None:
            raise ValueError("upper-gravity profile requires --gravity-runtime-config")
        from .gravity_runtime import GravityRuntime, load_gravity_runtime_config
        from .precision_strategy import UpperPrecisionStrategy
        policy = load_upper_pilot(profile_path)
        runtime = GravityRuntime(load_gravity_runtime_config(runtime_path))
        return policy, UpperPrecisionStrategy(runtime), runtime
    if runtime_path is not None:
        raise ValueError("partial A/B profile cannot use an upper-gravity runtime")
    from .precision_commissioning import load_transfer_pilot
    return load_transfer_pilot(profile_path), None, None


def main(argv=None):
    parser = argparse.ArgumentParser(description="G1 Move 板端低速小范围控制；启动 DISARMED")
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--token-file", type=Path, default=Path.home()/"g1_move/run/teleop.token")
    parser.add_argument("--config", type=Path, default=Path.home()/"g1_move/config/teleop.json",
                        help="启动时读取的点动参数；运行中不自动重载")
    parser.add_argument("--diagnostics-dir", type=Path, default=Path.home()/"g1_move/run/diagnostics",
                        help="后台保存首次故障及之前约5秒反馈；不改变控制命令")
    parser.add_argument("--execution-model", type=Path, action="append", default=[],
                        help="Trusted locally verified model JSON, repeat per group; absent blocks trajectory execution")
    parser.add_argument("--precision-pilot-config", type=Path,
                        help="显式审阅的精度试验文件；默认不加载，候选文件不能启用")
    parser.add_argument("--gravity-runtime-config", type=Path,
                        help="完整重力策略的本机运行环境；进程由操作者在ARM后另行准备")
    args = parser.parse_args(argv)
    execution_models = load_execution_models(args.execution_model)
    config = load_teleop_config(args.config)
    precision_policy, precision_strategy, gravity_runtime = load_precision_components(
        args.precision_pilot_config, args.gravity_runtime_config)
    from g1_d_trajectory_bridge import trajectory_backend as base
    # Process-local adapter only: the installed backend source and its other
    # services are unchanged. Constructing the class creates no DDS endpoints.
    base.ContinuousCommandWriter = create_command_writer_class(base.ContinuousCommandWriter)
    base.LowStateCache = make_precision_cache_class(base.LowStateCache)
    backend = create_backend_class(base)(interface=args.interface, config=config,
                                        diagnostics_dir=args.diagnostics_dir, execution_models=execution_models,
                                        precision_policy=precision_policy,
                                        precision_strategy=precision_strategy, gravity_runtime=gravity_runtime)
    server = None
    try:
        token = write_token_file(args.token_file)
        server = make_server(backend, token, args.port)
        def shutdown(signum, frame):
            # Never terminate an active holding writer from a signal handler.
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGINT, shutdown)
        signal.signal(signal.SIGTERM, shutdown)
        print("G1 Move board http://127.0.0.1:%d DISARMED; token file %s" %
              (server.server_port, args.token_file), flush=True)
        print("Running guards: " + json.dumps(backend._running_guards(), sort_keys=True), flush=True)
        server.serve_forever(poll_interval=.1)
    finally:
        if server is not None: server.server_close()
        backend.safe_shutdown()


if __name__ == "__main__": main()
