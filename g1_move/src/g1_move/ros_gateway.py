"""Python 3.10 / ROS Humble gateway, isolated from cuRobo's Python 3.11.

Importing this module is inert. ROS/DDS/SSH/network access starts only in main()
or an explicitly configured SSHMeasuredState.get_state() call.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import select
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from .execution import (DEFAULT_CONFIG, LEFT_JOINTS, TERMINAL_STATES, CONFIRMED_TERMINAL_STATES,
                        ExecutionManager, _number, safety_model_snapshot)

RIGHT_JOINTS = [n.replace("left_", "right_") for n in LEFT_JOINTS]
MEASURED_JOINTS = LEFT_JOINTS + RIGHT_JOINTS + ["Yaw_Joint", "torso_Joint"]


class MeasurementCache:
    """ROS receive age only; the legacy republisher does NOT certify source age."""
    def __init__(self, now=time.monotonic):
        self.now = now
        self._lock = threading.Lock()
        self._state = None
        self._received_at = None
        self._sequence = 0
        self._session = str(uuid4())

    def update(self, names, positions, velocities):
        if len(names) != len(set(names)) or len(names) != len(positions):
            raise ValueError("malformed JointState names/positions")
        if velocities and len(velocities) != len(names):
            raise ValueError("malformed JointState velocities")
        q = {n: _number(q, n) for n, q in zip(names, positions) if n in MEASURED_JOINTS}
        dq = {n: _number(v, n) for n, v in zip(names, velocities) if n in MEASURED_JOINTS}
        with self._lock:
            self._sequence += 1
            self._received_at = self.now()
            self._state = {
                "schema_version": 1, "provenance": "live", "captured_at": datetime.now(timezone.utc).isoformat(),
                "source": "/joint_states; legacy source freshness unverified", "source_verified": False,
                "age_source": "local_receive", "sample_id": f"{self._session}:{self._sequence}",
                "joint_positions": q, "joint_velocities": dq, "measured_joints": list(q), "measured_velocity_joints": list(dq),
                "source_warning": "Legacy publisher fills zeros and restamps cached data. Use verified direct LowState source before hardware execution.",
            }

    def get_state(self):
        with self._lock:
            if self._state is None:
                raise ValueError("no measured JointState received")
            state = copy.deepcopy(self._state)
            state["age_sec"] = self.now() - self._received_at
            return state


class StatusMailbox:
    """Register before publishing; preserve first terminal status by UUID."""
    def __init__(self):
        self._condition = threading.Condition()
        self._pending = {}
        self._terminal = {}

    def register(self, goal_id):
        with self._condition:
            if goal_id in self._pending:
                raise ValueError("goal ID already registered")
            # Retain a bounded audit mailbox; the manager separately guards reuse.
            if len(self._pending) >= 512:
                for old in tuple(self._terminal):
                    self._pending.pop(old, None)
                    self._terminal.pop(old, None)
                    if len(self._pending) < 256:
                        break
            self._pending[goal_id] = deque()

    def put(self, payload):
        if not isinstance(payload, dict):
            return
        goal_id, state = payload.get("goal_id"), payload.get("state")
        if state not in TERMINAL_STATES | {"accepted", "executing"}:
            return
        with self._condition:
            if goal_id not in self._pending or goal_id in self._terminal:
                return
            item = copy.deepcopy(payload)
            # Remote monotonic is retained for audit only, never compared locally.
            item["received_at"] = datetime.now(timezone.utc).isoformat()
            if state in CONFIRMED_TERMINAL_STATES:
                self._terminal[goal_id] = item
                self._pending[goal_id].clear()
            self._pending[goal_id].append(item)
            self._condition.notify_all()

    def wait(self, goal_id, timeout):
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while goal_id in self._pending and not self._pending[goal_id] and goal_id not in self._terminal:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            if goal_id in self._terminal:
                return copy.deepcopy(self._terminal[goal_id])
            queue = self._pending.get(goal_id)
            return copy.deepcopy(queue.popleft()) if queue else None


def state_from_lowstate(payload, request_roundtrip_sec):
    """Use source-computed age plus local RTT; never compare remote clocks."""
    if not isinstance(payload, dict) or payload.get("mode_machine") != 5 or payload.get("mode_pr") != 0:
        raise ValueError("unexpected G1-D LowState modes")
    q, dq = payload.get("position"), payload.get("velocity")
    if not isinstance(q, list) or not isinstance(dq, list) or len(q) != 14 or len(dq) != 14:
        raise ValueError("LowState must contain fourteen measured arm q/dq values")
    positions = {n: _number(v, n) for n, v in zip(LEFT_JOINTS + RIGHT_JOINTS, q)}
    velocities = {n: _number(v, n) for n, v in zip(LEFT_JOINTS + RIGHT_JOINTS, dq)}
    positions.update({"Yaw_Joint": _number(payload.get("waist_pitch_position"), "waist pitch"), "torso_Joint": _number(payload.get("waist_yaw_position"), "waist yaw")})
    velocities.update({"Yaw_Joint": _number(payload.get("waist_pitch_velocity"), "waist pitch velocity"), "torso_Joint": _number(payload.get("waist_yaw_velocity"), "waist yaw velocity")})
    source_age = _number(payload.get("source_age_sec"), "source age")
    roundtrip = _number(request_roundtrip_sec, "request roundtrip")
    if source_age < 0 or roundtrip < 0 or not payload.get("sample_id"):
        raise ValueError("invalid source sample age/identity")
    return {"schema_version": 1, "provenance": "live", "captured_at": datetime.now(timezone.utc).isoformat(),
            "source": "SSH read-only direct LowState subscriber", "source_verified": True,
            "age_source": "local_receive", "age_sec": source_age + roundtrip, "sample_id": payload["sample_id"],
            "joint_positions": positions, "joint_velocities": velocities,
            "measured_joints": list(positions), "measured_velocity_joints": list(velocities),
            "source_age_sec": source_age, "request_roundtrip_sec": roundtrip}


# This program subscribes only to rt/lowstate. It never opens LowCmd or modifies
# the board filesystem. A request is answered only by a NEW DDS callback after
# its nonce arrives; stale cached JSON or mtime is deliberately not used.
_SSH_PROGRAM = r'''
import json, sys, threading, time, uuid
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
condition = threading.Condition()
latest = None
sequence = 0
session = str(uuid.uuid4())
def callback(msg):
    global latest, sequence
    sample = {"position": [float(msg.motor_state[i].q) for i in range(15, 29)],
              "velocity": [float(msg.motor_state[i].dq) for i in range(15, 29)],
              "waist_yaw_position": float(msg.motor_state[12].q),
              "waist_pitch_position": float(msg.motor_state[14].q),
              "waist_yaw_velocity": float(msg.motor_state[12].dq),
              "waist_pitch_velocity": float(msg.motor_state[14].dq),
              "mode_machine": int(msg.mode_machine), "mode_pr": int(msg.mode_pr)}
    with condition:
        sequence += 1
        sample["sample_id"] = session + ":" + str(sequence)
        latest = (sample, time.monotonic())
        condition.notify_all()
ChannelFactoryInitialize(0)
subscriber = ChannelSubscriber("rt/lowstate", LowState_)
subscriber.Init(callback, 1)
print(json.dumps({"kind": "ready"}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    with condition:
        initial = sequence
        deadline = time.monotonic() + 1.0
        while sequence <= initial and time.monotonic() < deadline:
            condition.wait(max(0.0, deadline - time.monotonic()))
        if sequence <= initial:
            response = {"request_id": request["request_id"], "error": "no new DDS LowState after request"}
        else:
            data, received = latest
            response = dict(data, request_id=request["request_id"], source_age_sec=time.monotonic() - received)
    print(json.dumps(response, allow_nan=False), flush=True)
'''


class SSHMeasuredState:
    """Explicit opt-in measured source. Starts lazily; has no automatic retries."""
    def __init__(self, board, python="python3", timeout=3.0):
        if not board or board.startswith("-") or any(c.isspace() for c in board):
            raise ValueError("board must be an explicit SSH host or user@host")
        if not python or "\n" in python:
            raise ValueError("invalid board Python interpreter")
        self.board, self.python, self.timeout = board, python, timeout
        self._process = None
        self._lock = threading.Lock()
        self._buffer = b""
        self._failed = False

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                try:
                    value = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue  # SDK startup messages are not protocol replies.
                if isinstance(value, dict):
                    return value
            remaining = deadline - time.monotonic()
            readable, _, _ = select.select([self._process.stdout], [], [], max(0.0, remaining))
            if readable:
                data = os.read(self._process.stdout.fileno(), 65536)
                if not data:
                    raise ValueError("read-only SSH state source closed")
                self._buffer += data
                if len(self._buffer) > 1024 * 1024:
                    raise ValueError("read-only SSH state response exceeded size limit")
        raise ValueError("read-only SSH state source timed out")

    def _start(self):
        if self._failed:
            raise ValueError("SSH state source failed; explicit restart required (no automatic retry)")
        command = shlex.join([self.python, "-u", "-c", _SSH_PROGRAM])
        self._process = subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", self.board, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)
        ready = self._read(self.timeout + 3.0)
        if ready.get("kind") != "ready":
            raise ValueError("SSH state subscriber did not become ready")

    def get_state(self):
        with self._lock:
            try:
                if self._process is None:
                    self._start()
                if self._failed:
                    raise ValueError("SSH state source failed; explicit restart required")
                request_id = str(uuid4())
                start = time.monotonic()
                self._process.stdin.write((json.dumps({"request_id": request_id}) + "\n").encode())
                self._process.stdin.flush()
                response = self._read(self.timeout)
                elapsed = time.monotonic() - start
                if response.get("request_id") != request_id or response.get("error"):
                    raise ValueError(response.get("error", "uncorrelated SSH state response"))
                return state_from_lowstate(response, elapsed)
            except Exception:
                self._failed = True
                self.close()
                raise

    def close(self):
        # Closing stdin lets the read-only remote loop exit; never terminate the
        # board's original reader, bridge or control services.
        if self._process:
            try:
                self._process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=1.0)
            self._process.stdout.close()
            self._process = None


# Reads only this selected process; never returns unrelated environment values.
_BACKEND_POLICY_SCRIPT = r"""
import json, pathlib, sys
pid = int(sys.argv[1])
proc = pathlib.Path('/proc') / str(pid)
def instance():
    stat = (proc / 'stat').read_text()
    ticks = stat[stat.rfind(')') + 2:].split()[19]
    boot = pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return boot + ':' + str(pid) + ':' + ticks
before = instance()
args = [v.decode() for v in (proc / 'cmdline').read_bytes().split(b'\0') if v]
values = [v.split(b'=', 1)[1].decode() for v in (proc / 'environ').read_bytes().split(b'\0')
          if v.startswith(b'G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK=')]
if len(values) > 1 or before != instance():
    raise RuntimeError('ambiguous environment or backend process changed during inspection')
print(json.dumps({'pid': pid, 'backend_instance': before, 'cmdline': args,
                  'endpoint_environment_value': values[0] if values else '0'}))
"""


class SSHBackendPolicy:
    """Explicit selected-PID, read-only environment inspection on every execute.

    Operator confirmation binds this PID to the actual ROS/IPC backend and its
    reviewed deployment. Environment inspection alone cannot prove that mapping.
    """
    def __init__(self, board, pid, python='python3', confirmation=None):
        if not isinstance(board, str) or not board or board.startswith('-') or any(c.isspace() for c in board):
            raise ValueError('explicit board host required for backend policy inspection')
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError('select one exact positive backend PID')
        self.board, self.pid, self.python = board, pid, python
        self.confirmation = copy.deepcopy(confirmation or {})

    def get_backend_policy(self):
        start = time.monotonic()
        command = shlex.join([self.python, '-c', _BACKEND_POLICY_SCRIPT, str(self.pid)])
        completed = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3',
                                    '--', self.board, command], capture_output=True, text=True,
                                   check=True, timeout=5.0)
        raw = json.loads(completed.stdout)
        args = raw.get('cmdline', [])
        names = {Path(arg).name for arg in args if isinstance(arg, str)}
        identifiable = bool(names & {'trajectory_backend', 'trajectory_backend.py'} or
                            'g1_d_trajectory_bridge.trajectory_backend' in args)
        c = self.confirmation
        verified = bool(c.get('verified') is True and
                        c.get('endpoint_setpoint_compensation_enabled') is False and
                        c.get('board') == self.board and c.get('pid') == self.pid == raw.get('pid') and
                        c.get('backend_instance') == raw.get('backend_instance') and
                        c.get('confirmed_at') and c.get('confirmation_source') and identifiable)
        value = raw.get('endpoint_environment_value')
        enabled = value == '1' if isinstance(value, str) else None
        return {**raw, 'verified': verified, 'endpoint_setpoint_compensation_enabled': enabled,
                'board': self.board, 'age_sec': time.monotonic() - start, 'age_source': 'local_receive',
                'source': 'read-only SSH /proc selected backend PID environment and start identity',
                'inspected_at': datetime.now(timezone.utc).isoformat(), 'deployment_confirmation': c,
                'note': 'operator must bind this exact process and reviewed code to the active ROS/IPC backend'}


class RosTransport:
    """Construct only after rclpy.init; the HTTP server spins ROS separately."""
    def __init__(self, node, state_source=None, backend_policy_source=None):
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        from trajectory_msgs.msg import JointTrajectory
        self.node = node
        self._cache = MeasurementCache()
        self.state_source = state_source or self._cache
        self._mailbox = StatusMailbox()
        self._status_listener = None
        self.backend_policy_source = backend_policy_source
        self._control_lock = threading.Lock()
        self.publisher = node.create_publisher(JointTrajectory, "/g1_d/trajectory_command", 10)
        self.cancel_publisher = node.create_publisher(String, "/g1_d/trajectory_cancel", 10)
        self._subscriptions = [
            node.create_subscription(JointState, "/joint_states", self._joint_callback, 20),
            node.create_subscription(String, "/g1_d/trajectory_status", self._status_callback, 20),
        ]
        self.control_client = node.create_client(Trigger, "/g1_d/get_trajectory_control")

    def track_goal(self, goal_id):
        self._mailbox.register(goal_id)

    def set_status_listener(self, listener):
        self._status_listener = listener

    def get_backend_policy(self):
        if self.backend_policy_source is None:
            return {"verified": False, "endpoint_setpoint_compensation_enabled": None, "source": "no exact backend PID inspector configured"}
        return self.backend_policy_source.get_backend_policy()

    def _joint_callback(self, message):
        try:
            self._cache.update(list(message.name), list(message.position), list(message.velocity))
        except ValueError as exc:
            self.node.get_logger().warning(str(exc))

    def _status_callback(self, message):
        try:
            status = json.loads(message.data)
            self._mailbox.put(status)
            if self._status_listener:
                self._status_listener(status)
        except (ValueError, TypeError):
            self.node.get_logger().warning("ignored malformed trajectory status")

    def get_state(self):
        return self.state_source.get_state()

    def get_control(self):
        from std_srvs.srv import Trigger
        with self._control_lock:
            if not self.control_client.wait_for_service(timeout_sec=0.5):
                raise ValueError("board get_trajectory_control service unavailable")
            start = time.monotonic()
            future = self.control_client.call_async(Trigger.Request())
            ready = threading.Event()
            future.add_done_callback(lambda _: ready.set())
            if not ready.wait(2.0):
                future.cancel()
                raise ValueError("board control query timed out")
            response = future.result()
            if response is None or not response.success:
                raise ValueError("board rejected control query" if response is None else response.message)
            data = json.loads(response.message)
            if not isinstance(data, dict):
                raise ValueError("board control reply is not an object")
            # Board reports lowstate_age as a duration. No clock subtraction.
            data["age_sec"] = time.monotonic() - start
            data["age_source"] = "local_receive"
            return data

    def send_trajectory(self, goal_id, trajectory):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        if self.publisher.get_subscription_count() != 1:
            raise ValueError("expected exactly one board trajectory subscriber")
        message = JointTrajectory()
        message.header.frame_id = "g1d:" + goal_id
        message.joint_names = list(trajectory["joint_names"])
        for point in trajectory["points"]:
            item = JointTrajectoryPoint()
            item.positions = list(point["positions"])
            nanoseconds = round(point["time_from_start"] * 1_000_000_000)
            item.time_from_start.sec = nanoseconds // 1_000_000_000
            item.time_from_start.nanosec = nanoseconds % 1_000_000_000
            # Derivatives deliberately empty: backend consumes positions/time.
            message.points.append(item)
        self._mailbox.register(goal_id)  # Before publish: fast board status is safe.
        self.publisher.publish(message)

    def wait_status(self, goal_id, timeout):
        return self._mailbox.wait(goal_id, timeout)

    def cancel(self, goal_id):
        from std_msgs.msg import String
        if self.cancel_publisher.get_subscription_count() != 1:
            raise ValueError("expected exactly one board cancel subscriber")
        message = String()
        message.data = goal_id
        self.cancel_publisher.publish(message)

    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


class GatewayApplication:
    """Pure route dispatch tested without opening sockets or initializing ROS."""
    def __init__(self, manager, model_provider, scene_provider):
        self.manager = manager
        self.model_provider = model_provider
        self.scene_provider = scene_provider

    def dispatch(self, method, path, payload=None):
        if method == "GET" and path == "/state":
            return self.manager.transport.get_state()
        if method == "GET" and path == "/control":
            return self.manager.control()
        if method != "POST" or not isinstance(payload, dict):
            raise ValueError("unsupported gateway route or request")
        if path == "/execute":
            # Never trust the client's claim about CURRENT model/scene.
            current_model, current_scene = self.model_provider(), self.scene_provider()
            if safety_model_snapshot(current_model) != safety_model_snapshot(self.manager.model):
                raise ValueError("model changed since gateway start; reload the gateway and replan")
            return self.manager.execute(payload.get("artifact", {}), current_scene, reviewed=payload.get("reviewed", False))
        if path == "/cancel":
            return self.manager.cancel(payload.get("goal_id"))
        raise ValueError("unsupported gateway route")


def make_handler(application):
    class Handler(BaseHTTPRequestHandler):
        server_version = "G1MoveGateway/1"

        def _respond(self, code, data):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _serve(self, method):
            try:
                # No browser cross-origin actuator access, even from localhost.
                # The web UI calls its own backend which calls this gateway.
                if self.headers.get("Origin"):
                    raise ValueError("browser cross-origin gateway calls are disabled")
                host = self.headers.get("Host", "").split(":", 1)[0]
                if host not in {"127.0.0.1", "localhost"}:
                    raise ValueError("gateway requires a loopback Host header")
                payload = None
                if method == "POST":
                    if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                        raise ValueError("JSON request required")
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 16 * 1024 * 1024:
                        raise ValueError("request size outside safe bounds")
                    payload = json.loads(self.rfile.read(length))
                result = application.dispatch(method, urlparse(self.path).path, payload)
                self._respond(200, result)
            except (ValueError, TypeError, KeyError) as exc:
                self._respond(400, {"error": str(exc)})
            except Exception as exc:
                self._respond(503, {"error": str(exc)})

        def do_GET(self):
            self._serve("GET")

        def do_POST(self):
            self._serve("POST")

        def log_message(self, fmt, *args):
            sys.stderr.write("gateway: " + fmt % args + "\n")
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--state-source", choices=["joint-states", "ssh"], default="joint-states")
    parser.add_argument("--board", help="explicit SSH host/user@host for optional read-only state/policy inspection")
    parser.add_argument("--backend-pid", type=int, help="explicit PID of the reviewed running trajectory backend")
    parser.add_argument("--inspect-backend-policy", action="store_true", help="read selected backend policy and exit without ROS initialization")
    parser.add_argument("--board-python", default="python3", help="existing Unitree SDK Python interpreter on the board")
    args = parser.parse_args(argv)
    if (args.backend_pid or args.inspect_backend_policy) and not args.board:
        parser.error("backend policy inspection requires explicit --board")
    if args.inspect_backend_policy and not args.backend_pid:
        parser.error("--inspect-backend-policy requires explicit --backend-pid")
    if args.state_source == "ssh" and not args.board:
        parser.error("--state-source ssh requires explicit --board")
    if not 1024 <= args.port <= 65535:
        parser.error("port must be 1024..65535")
    root = args.root.resolve()
    config_path = root / "config" / "execution.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else DEFAULT_CONFIG
    policy_source = SSHBackendPolicy(args.board, args.backend_pid, args.board_python,
                                    config.get("backend_policy")) if args.backend_pid else None
    if args.inspect_backend_policy:
        print(json.dumps(policy_source.get_backend_policy(), ensure_ascii=False, indent=2))
        return
    # A dedicated ROS 3.10 process: no planner/torch imports here.
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from .model import load_model
    root = args.root.resolve()
    model_provider = lambda: load_model(root)
    scene_provider = lambda: json.loads((root / "config" / "scene.json").read_text())
    model = model_provider()
    state_source = SSHMeasuredState(args.board, args.board_python) if args.state_source == "ssh" else None
    rclpy.init()
    node = Node("g1_move_execution_gateway")
    transport = RosTransport(node, state_source, policy_source)
    manager = ExecutionManager(model, transport, root / "runs" / "execution", config)
    application = GatewayApplication(manager, model_provider, scene_provider)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, name="g1-move-ros", daemon=True)
    spin_thread.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(application))
    print(f"Read/execute gateway at http://127.0.0.1:{args.port}; no automatic ARM; state source={args.state_source}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # Best effort cancel of our active goal; no DISARM or other control change.
        goal_id = manager._active_goal
        if goal_id:
            manager.cancel(goal_id)
        server.server_close()
        if state_source:
            state_source.close()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
