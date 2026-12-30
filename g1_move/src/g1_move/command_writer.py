"""Command snapshots isolate monitor/update access from transport latency.

The factory reuses the supplied backend writer's command validation, startup,
error handling and stop/join semantics. Importing this module never imports a
robot SDK or creates a DDS channel. A snapshot belongs to the writer thread
once published: command updates replace it instead of mutating it.
"""
import copy
import math
from .joints import MOTOR_INDICES, UPPER_JOINTS
import threading
import time
from uuid import uuid4


_COMMAND_FIELDS = {"q", "tau", "kp", "kd", "dq", "mode"}


def create_command_writer_class(base_writer, *, clock=time.perf_counter):
    class SnapshotCommandWriter(base_writer):
        PROGRESS_TIMEOUT = .15
        CONTROL_DT = .002

        def __init__(self, publisher, crc, cmd):
            super().__init__(publisher, crc, cmd)
            # Inherited mutation methods acquire the same lock. Reentrancy
            # permits the validated mutation and snapshot replacement together.
            self._cmd_lock = threading.RLock()
            self._send_snapshot = copy.deepcopy(self._cmd)
            self._writer_instance = uuid4().hex
            self._command_generation = 0
            self._progress_lock = threading.Lock()
            self._progress_clock = clock
            self._progress = dict(started_monotonic=None, last_started_monotonic=None,
                                  last_completed_monotonic=None, in_flight=False,
                                  completed_count=0, last_duration_s=None,
                                  max_duration_s=0., last_interval_s=None,
                                  max_interval_s=0., deadline_missed=False, deadline_reason=None,
                                  last_error=None)

        def _replace_changed_slots(self, changes):
            """Called under _cmd_lock; fields outside q/tau stay read-only.

            Initialization detached all nested fields from the mutable base
            command. Runtime methods only change q/tau, so untouched motors
            and reserved arrays can safely be shared by immutable snapshots.
            """
            previous = self._send_snapshot
            changes = [(index, values) for index, values in changes
                       if any(getattr(previous.motor_cmd[index], name) != value
                              for name, value in values.items())]
            if not changes:
                return
            snapshot = copy.copy(previous)
            snapshot.motor_cmd = list(previous.motor_cmd)
            for index, values in changes:
                motor = copy.copy(previous.motor_cmd[index])
                for name, value in values.items():
                    setattr(motor, name, value)
                snapshot.motor_cmd[index] = motor
            snapshot.crc = 0  # New identity is always CRC-checked by _run.
            self._send_snapshot = snapshot
            self._command_generation += 1

        def update_targets(self, targets):
            with self._cmd_lock:
                # The legacy base converts/writes one axis at a time. Validate
                # the entire input first, so a late bad axis cannot change _cmd
                # without committing a published snapshot and its generation.
                validated = {}
                for index, value in targets.items():
                    if type(index) is not int or index not in MOTOR_INDICES.values():
                        raise ValueError("unsupported motor index")
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError("joint targets must be finite numbers")
                    validated[index] = float(value)
                super().update_targets(validated)
                changes = [(index, {"q": self._cmd.motor_cmd[index].q})
                           for index in validated
                           if self._cmd.motor_cmd[index].q != self._send_snapshot.motor_cmd[index].q]
                self._replace_changed_slots(changes)

        @staticmethod
        def _full_commands(command):
            return {name: {field: copy.deepcopy(getattr(command.motor_cmd[MOTOR_INDICES[name]], field))
                           for field in _COMMAND_FIELDS} for name in UPPER_JOINTS}

        @staticmethod
        def _validate_full_commands(commands):
            if not isinstance(commands, dict) or set(commands) != set(UPPER_JOINTS):
                raise ValueError("complete sixteen-joint commands are required")
            result = {}
            for name in UPPER_JOINTS:
                entry = commands[name]
                if not isinstance(entry, dict) or set(entry) != _COMMAND_FIELDS:
                    raise ValueError(name + " requires q/tau/kp/kd/dq/mode")
                if type(entry["mode"]) is not int or entry["mode"] != 1:
                    raise ValueError(name + " requires integer mode 1")
                if any(type(value) not in (int, float) or not math.isfinite(value)
                       for field, value in entry.items() if field != "mode"):
                    raise ValueError(name + " commands must be finite numbers")
                if entry["kp"] <= 0 or entry["kd"] < 0:
                    raise ValueError(name + " requires positive Kp and nonnegative Kd")
                result[name] = {field: float(value) if field != "mode" else 1
                                for field, value in entry.items()}
            return result

        def _joint_command_snapshot_locked(self):
            return dict(writer_instance=self._writer_instance,
                        generation=self._command_generation,
                        commands=self._full_commands(self._send_snapshot))

        def get_joint_command_snapshot(self):
            """Read all committed motor commands, detached from in-flight frames.

            This describes the writer's accepted command, not measured joints or
            confirmation of motor application. Identity/generation is not an
            ARM lease, experiment approval, feedback freshness or stop proof.
            """
            with self._cmd_lock:
                return self._joint_command_snapshot_locked()

        def compare_and_update_joint_commands(self, *, expected_snapshot, commands, selected_joints):
            """Compare the full 16-axis snapshot and atomically replace selected q/tau.

            The separately registered experiment owner must own the control
            epoch and verify all motion/torque/rate,
            state freshness and approval limits. Stale/mismatched snapshots
            raise ValueError without changing any command or generation.
            """
            with self._cmd_lock:
                if not isinstance(expected_snapshot, dict) or set(expected_snapshot) != {
                        "writer_instance", "generation", "commands"}:
                    raise ValueError("complete writer identity/generation/command snapshot required")
                if (not isinstance(expected_snapshot["writer_instance"], str)
                        or expected_snapshot["writer_instance"] != self._writer_instance):
                    raise ValueError("writer instance changed")
                if (type(expected_snapshot["generation"]) is not int
                        or expected_snapshot["generation"] != self._command_generation):
                    raise ValueError("command generation changed")
                if (not isinstance(selected_joints, (list, tuple)) or not selected_joints
                        or any(not isinstance(n, str) for n in selected_joints)
                        or len(set(selected_joints)) != len(selected_joints)
                        or not set(selected_joints) <= set(UPPER_JOINTS)):
                    raise ValueError("selected joints must be a nonempty unique upper-body subset")
                expected = self._validate_full_commands(expected_snapshot["commands"])
                current = self._validate_full_commands(self._full_commands(self._send_snapshot))
                mutable = self._validate_full_commands(self._full_commands(self._cmd))
                if expected != current:
                    raise ValueError("complete command snapshot changed")
                if mutable != current:
                    raise ValueError("mutable command diverged from committed snapshot")
                proposed = self._validate_full_commands(commands)
                for name in UPPER_JOINTS:
                    if any(proposed[name][field] != current[name][field]
                           for field in ("kp", "kd", "dq", "mode")):
                        raise ValueError(name + " gain/mode/dq command may not change")
                    if name not in selected_joints and proposed[name] != current[name]:
                        raise ValueError(name + " inactive command may not change")
                updates = {MOTOR_INDICES[name]: dict(q=proposed[name]["q"], tau=proposed[name]["tau"],
                           expected_kp=current[name]["kp"], expected_kd=current[name]["kd"])
                           for name in selected_joints}
                self.update_joint_commands(updates)
                return self._joint_command_snapshot_locked()

        def update_joint_commands(self, commands):
            """Atomically replace q/tau only; gain/mode validation precedes mutation."""
            with self._cmd_lock:
                changes = []
                for index, values in commands.items():
                    if type(index) is not int or index not in MOTOR_INDICES.values():
                        raise ValueError("unsupported motor index")
                    if set(values) != {"q", "tau", "expected_kp", "expected_kd"}:
                        raise ValueError("q/tau and expected gains are required")
                    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values.values()):
                        raise ValueError("joint commands must be finite numbers")
                    motor = self._cmd.motor_cmd[index]
                    if type(motor.mode) is bool or motor.mode != 1 or motor.kp != values["expected_kp"] or motor.kd != values["expected_kd"]:
                        raise ValueError("motor mode or gains changed")
                    changes.append((index, {"q": float(values["q"]), "tau": float(values["tau"])}))
                for index, values in changes:
                    for name, value in values.items(): setattr(self._cmd.motor_cmd[index], name, value)
                self._replace_changed_slots(changes)

        def update_shoulder_command(self, q, tau, *, expected_kp, expected_kd):
            with self._cmd_lock:
                super().update_shoulder_command(q, tau, expected_kp=expected_kp,
                                               expected_kd=expected_kd)
                motor, previous = self._cmd.motor_cmd[16], self._send_snapshot.motor_cmd[16]
                if motor.q != previous.q or motor.tau != previous.tau:
                    self._replace_changed_slots([(16, {"q": motor.q, "tau": motor.tau})])

        def get_publish_health(self):
            with self._progress_lock:
                result = dict(self._progress)
                now = self._progress_clock()
            last = result["last_completed_monotonic"]
            reference = last if last is not None else result["started_monotonic"]
            result["last_success_age_s"] = None if reference is None else max(0., now-reference)
            result["current_duration_s"] = (
                max(0., now-result["last_started_monotonic"]) if result["in_flight"] else 0.)
            return result

        def _run(self):
            next_tick = time.perf_counter()
            with self._progress_lock:
                self._progress["started_monotonic"] = self._progress_clock()
            self._started.set()
            crc_snapshot = None
            while not self._stop.is_set():
                try:
                    with self._cmd_lock:
                        snapshot = self._send_snapshot
                    started = self._progress_clock()
                    with self._progress_lock:
                        self._progress.update(last_started_monotonic=started, in_flight=True)
                    # Only this thread mutates snapshot.crc. No command update
                    # can modify the motor fields of this in-flight object.
                    if snapshot is not crc_snapshot:
                        snapshot.crc = self._crc.Crc(snapshot)
                        crc_snapshot = snapshot
                    if self._publisher.Write(snapshot) is not True:
                        raise RuntimeError("LowCmd 发布器未确认发送成功")
                    completed = self._progress_clock()
                    with self._progress_lock:
                        state = self._progress
                        previous = state["last_completed_monotonic"]
                        duration = completed-started
                        reference = previous if previous is not None else state["started_monotonic"]
                        interval = completed-reference
                        state.update(last_completed_monotonic=completed, in_flight=False,
                                     completed_count=state["completed_count"]+1,
                                     last_duration_s=duration,
                                     max_duration_s=max(state["max_duration_s"], duration),
                                     last_interval_s=interval,
                                     max_interval_s=max(state["max_interval_s"], interval))
                        if max(duration, interval) > self.PROGRESS_TIMEOUT:
                            self._latch_progress_timeout(state, max(duration, interval))
                except BaseException as exc:
                    with self._progress_lock:
                        self._progress.update(in_flight=False, last_error=str(exc))
                    with self._error_lock:
                        self._error = exc
                    return
                next_tick += self.CONTROL_DT
                sleep_time = next_tick-time.perf_counter()
                if sleep_time > 0:
                    self._stop.wait(sleep_time)
                elif sleep_time < -.020:
                    next_tick = time.perf_counter()

        def _latch_progress_timeout(self, state, age):
            if not state["deadline_missed"]:
                state["deadline_missed"] = True
                state["deadline_reason"] = "LowCmd 发送完成进度超时：%.3f 秒没有完成发送" % age

        def raise_if_failed(self):
            super().raise_if_failed()
            with self._progress_lock:
                state = self._progress
                completed = state["last_completed_monotonic"]
                reference = completed if completed is not None else state["started_monotonic"]
                age = None if reference is None else self._progress_clock()-reference
                if self.is_running() and age is not None and age > self.PROGRESS_TIMEOUT:
                    self._latch_progress_timeout(state, age)
                reason = state["deadline_reason"]
            if reason is not None:
                raise RuntimeError(reason)

    return SnapshotCommandWriter
