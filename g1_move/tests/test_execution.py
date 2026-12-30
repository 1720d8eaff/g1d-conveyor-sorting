"""Safety contracts exercised without sockets, ROS, DDS or robot access."""
import copy
import importlib.util
import unittest
from pathlib import Path
from uuid import uuid4

LEFT = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]


class FakeTransport:
    """Only the external transport is replaced; all gates run in production code."""
    def __init__(self):
        self.clock = 10.0
        self.sent = []
        self.cancels = []
        self.control_queries = 0
        self.board_state = "succeeded"
        self.arrived = True
        self.frozen_samples = False
        self.state_patch = {}
        self.control_patch = {}
        self.after_send = None
        self.status_listener = None
        self.policy = {"verified": True, "endpoint_setpoint_compensation_enabled": False, "age_sec": 0., "age_source": "local_receive", "backend_instance": "fake-boot:123:456", "source": "test exact-PID environment"}

    def set_status_listener(self, listener):
        self.status_listener = listener

    def get_backend_policy(self):
        return copy.deepcopy(self.policy)

    def now(self):
        return self.clock

    def sleep(self, seconds):
        self.clock += seconds

    def get_state(self):
        at_goal = self.arrived and bool(self.sent)
        q = {name: (0.1 if at_goal else 0.0) for name in LEFT}
        q["right_elbow_joint"] = 0.0
        state = {"schema_version": 1, "provenance": "live", "captured_at": "2026-10-19T00:00:00+00:00", "source": "test measured stream", "source_verified": True, "age_sec": 0.0, "age_source": "local_receive", "sample_id": 1 if self.frozen_samples else int(self.clock * 1000), "joint_positions": q, "measured_joints": list(q), "joint_velocities": {n: 0.0 for n in q}, "measured_velocity_joints": list(q)}
        state.update(copy.deepcopy(self.state_patch))
        return state

    def get_control(self):
        self.control_queries += 1
        control = {"state": "ARMED", "active_goal_id": "", "lowcmd_active": True, "high_level_released": True, "lowstate_age": 0.0, "mode_machine": 5, "mode_pr": 0, "age_sec": 0.0, "age_source": "local_receive"}
        control.update(copy.deepcopy(self.control_patch))
        return control

    def send_trajectory(self, goal_id, trajectory):
        self.sent.append((goal_id, copy.deepcopy(trajectory)))
        if self.after_send:
            self.after_send()

    def wait_status(self, goal_id, timeout):
        self.sleep(timeout)
        if self.board_state is None:
            return None
        return {"goal_id": goal_id, "state": self.board_state, "message": "fake board", "stamp_monotonic": -999999.0}

    def cancel(self, goal_id):
        self.cancels.append(goal_id)


class ExecutionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module_present = importlib.util.find_spec("g1_move.execution") is not None

    def setUp(self):
        self.assertTrue(self.module_present, "execution safety module has not been implemented")
        from g1_move.execution import ExecutionManager, safety_model_snapshot, trajectory_signature
        self.Manager = ExecutionManager
        self.transport = FakeTransport()
        self.model = {"model_id": "test-model", "base_link": "torso_link", "tool_link": "left_tool", "joint_names": LEFT[:], "joint_limits": {n: [-1.0, 1.0] for n in LEFT}, "velocity_limits": {n: 0.35 for n in LEFT}, "fixed_joint_defaults": {"right_elbow_joint": 0.0}, "model_verified": True, "tcp_verified": True, "station_verified": True}
        self.scene = {"schema_version": 1, "revision": 1, "frame": "torso_link", "onsite_verified": True, "boxes": []}
        self.artifact = {"schema_version": 1, "plan_id": str(uuid4()), "created_at": "2026-10-19T00:00:00+00:00", "provenance": "live", "source_state": self.transport.get_state(), "model_id": "test-model", "model_snapshot": safety_model_snapshot(self.model), "scene": copy.deepcopy(self.scene), "fixed_joints": {"right_elbow_joint": 0.0}, "trajectory": {"joint_names": LEFT[:], "points": [{"time_from_start": 0.0, "positions": [0.0] * 7}, {"time_from_start": 1.0, "positions": [0.1] * 7}]}, "checks": {"passed": True}}
        self.artifact["checks"]["trajectory_sha256"] = trajectory_signature(self.artifact["trajectory"])
        self.manager = self.Manager(self.model, self.transport, config={"arrival_timeout_sec": 0.6, "status_timeout_margin_sec": 0.2, "cancel_timeout_sec": 0.2})

    def reject(self, artifact=None, scene=None, reviewed=True):
        with self.assertRaises(ValueError):
            self.manager.execute(artifact or self.artifact, scene or self.scene, reviewed=reviewed)
        self.assertEqual(self.transport.sent, [], "a rejected plan must never reach transport")

    def test_cancel_before_delayed_accept_retains_goal_and_reissues_after_accept(self):
        self.transport.board_state = None
        self.transport.after_send = lambda: self.transport.state_patch.update(source_verified=False)
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        goal = self.transport.sent[0][0]
        self.assertEqual(result["state"], "monitor_aborted")
        self.assertNotEqual(result["control_state"], "holding")
        self.assertFalse(result["cancel_result"]["cancel_confirmed"])
        self.assertEqual(self.manager.control()["gateway_owned_goal_id"], goal)
        self.transport.state_patch.clear()
        self.transport.arrived = False
        other = copy.deepcopy(self.artifact); other["plan_id"] = str(uuid4())
        with self.assertRaisesRegex(ValueError, "outstanding"):
            self.manager.execute(other, self.scene, reviewed=True)
        self.manager.cancel(goal)
        self.assertEqual(len(self.transport.cancels), 2)
        self.transport.status_listener({"goal_id": goal, "state": "accepted"})
        self.assertEqual(len(self.transport.cancels), 3)
        self.transport.status_listener({"goal_id": goal, "state": "canceled"})
        self.assertIsNone(self.manager.control()["gateway_owned_goal_id"])
        self.assertEqual(len(self.transport.sent), 1)

    def test_restart_restores_unresolved_goal_blocks_send_and_clears_only_terminal(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            self.manager = self.Manager(self.model, self.transport, record_dir=directory,
                                        config={"cancel_timeout_sec": .1})
            self.transport.board_state = None
            self.transport.after_send = lambda: self.transport.state_patch.update(source_verified=False)
            self.manager.execute(self.artifact, self.scene, reviewed=True)
            goal = self.transport.sent[0][0]
            restarted_transport = FakeTransport(); restarted_transport.board_state = None
            restarted = self.Manager(self.model, restarted_transport, record_dir=directory,
                                     config={"cancel_timeout_sec": .1})
            self.assertEqual(restarted.control()["gateway_owned_goal_id"], goal)
            self.assertEqual(restarted_transport.sent, [])
            with self.assertRaisesRegex(ValueError, "outstanding"):
                restarted.execute(self.artifact, self.scene, reviewed=True)
            restarted.cancel(goal)
            self.assertEqual(restarted_transport.cancels, [goal])
            restarted_transport.status_listener({"goal_id": goal, "state": "rejected"})
            self.assertTrue(restarted.control()["outstanding"])
            restarted_transport.status_listener({"goal_id": goal, "state": "accepted"})
            self.assertEqual(restarted_transport.cancels, [goal, goal])
            restarted_transport.status_listener({"goal_id": goal, "state": "canceled"})
            self.assertFalse(restarted.control()["outstanding"])
            clean = self.Manager(self.model, FakeTransport(), record_dir=directory)
            self.assertFalse(clean.control()["outstanding"])

    def test_pending_journal_exists_before_publication_and_failure_prevents_send(self):
        import tempfile, json
        with tempfile.TemporaryDirectory() as directory:
            self.manager = self.Manager(self.model, self.transport, record_dir=directory)
            def inspect_before_publish_returns():
                pending = json.loads((Path(directory) / ".outstanding.json").read_text())
                self.assertEqual(pending["goal_id"], self.transport.sent[0][0])
            self.transport.after_send = inspect_before_publish_returns
            result = self.manager.execute(self.artifact, self.scene, reviewed=True)
            self.assertEqual(result["state"], "succeeded")
            self.assertFalse((Path(directory) / ".outstanding.json").exists())
        self.transport = FakeTransport()
        with tempfile.TemporaryDirectory() as directory:
            self.manager = self.Manager(self.model, self.transport, record_dir=directory)
            (Path(directory) / ".outstanding.json.tmp").mkdir()
            self.reject()

    def test_frontend_rejected_does_not_hide_late_accept_or_release_goal(self):
        self.transport.board_state = "rejected"
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        goal = self.transport.sent[0][0]
        self.assertTrue(result["outstanding"])
        self.transport.status_listener({"goal_id": goal, "state": "accepted"})
        self.assertEqual(len(self.transport.cancels), 2)
        self.transport.status_listener({"goal_id": goal, "state": "aborted"})
        self.assertIsNone(self.manager.control()["gateway_owned_goal_id"])

    def test_owned_goal_survives_control_failure_without_claiming_other_goal(self):
        self.transport.board_state = None
        self.transport.after_send = lambda: self.transport.state_patch.update(source_verified=False)
        self.manager.execute(self.artifact, self.scene, reviewed=True)
        goal = self.transport.sent[0][0]
        self.transport.get_control = lambda: (_ for _ in ()).throw(OSError("offline"))
        control = self.manager.control()
        self.assertEqual(control["gateway_owned_goal_id"], goal)
        self.assertTrue(control["outstanding"])
        self.assertEqual(control["control_state"], "unknown")
        with self.assertRaises(ValueError): self.manager.cancel("another-client-goal")

    def test_backend_policy_unknown_enabled_stale_or_unidentified_blocks_send(self):
        for patch in ({"verified": False}, {"endpoint_setpoint_compensation_enabled": True},
                      {"endpoint_setpoint_compensation_enabled": None}, {"age_sec": 99.},
                      {"backend_instance": None}):
            with self.subTest(patch=patch):
                original = copy.deepcopy(self.transport.policy)
                self.transport.policy.update(patch)
                self.reject()
                self.transport.policy = original

    def test_review_offline_and_unverified_model_are_separate_closed_gates(self):
        self.reject(reviewed=False)
        for key in ("model_verified", "tcp_verified", "station_verified"):
            with self.subTest(key=key):
                self.model[key] = False
                self.manager = self.Manager(self.model, self.transport)
                self.reject()
                self.model[key] = True
        self.manager = self.Manager(self.model, self.transport)
        self.artifact["provenance"] = "offline"
        self.reject()

    def test_missing_model_snapshot_or_changed_scene_or_changed_model_rejected(self):
        original = copy.deepcopy(self.artifact)
        del self.artifact["model_snapshot"]
        self.reject()
        self.artifact = copy.deepcopy(original)
        self.scene["boxes"].append({"name": "new obstacle"})
        self.reject()
        self.scene = copy.deepcopy(original["scene"])
        self.model["joint_limits"][LEFT[0]][1] = 0.8
        self.manager = self.Manager(self.model, self.transport)
        self.reject()

    def test_strict_joint_order_finite_limits_times_step_and_velocity(self):
        mutations = [
            lambda t: t["joint_names"].reverse(),
            lambda t: t["points"][1]["positions"].__setitem__(0, float("nan")),
            lambda t: t["points"][1]["positions"].__setitem__(0, 1.1),
            lambda t: t["points"][1].__setitem__("time_from_start", 0.0),
            lambda t: t["points"][1].__setitem__("time_from_start", 61.0),
            lambda t: t["points"][1]["positions"].__setitem__(0, 0.13),
            lambda t: t["points"][1].__setitem__("time_from_start", 0.1),
            lambda t: t["points"][0]["positions"].__setitem__(0, 0.02),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                artifact = copy.deepcopy(self.artifact)
                mutation(artifact["trajectory"])
                self.reject(artifact=artifact)

    def test_stale_or_incomplete_or_unverified_measurements_never_send(self):
        for patch in ({"age_sec": 1.0}, {"age_sec": -1.0}, {"age_source": "remote_clock"}, {"measured_joints": LEFT}, {"source_verified": False}, {"measured_velocity_joints": []}):
            with self.subTest(patch=patch):
                self.transport.state_patch = patch
                self.reject()

    def test_fixed_pose_and_start_drift_require_replan(self):
        q = self.transport.get_state()["joint_positions"]
        q["right_elbow_joint"] = 0.02
        self.transport.state_patch = {"joint_positions": q}
        self.reject()
        q["right_elbow_joint"] = 0.0
        q[LEFT[0]] = 0.04
        self.reject()

    def test_disarmed_busy_stale_or_no_writer_precheck_rejected(self):
        for patch in ({"state": "DISARMED"}, {"active_goal_id": "other-goal"}, {"lowcmd_active": False}, {"lowstate_age": 1.0}, {"high_level_released": False}):
            with self.subTest(patch=patch):
                self.transport.control_patch = patch
                self.reject()

    def test_success_requires_board_terminal_and_fresh_stable_arrival(self):
        self.artifact["trajectory"]["points"][0]["velocities"] = [99.0] * 7
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(result["state"], "succeeded")
        self.assertTrue(result["board_success"])
        self.assertTrue(result["arrival_verified"])
        self.assertGreaterEqual(result["arrival"]["stable_sec"], 0.25)
        self.assertEqual(result["arrival"]["measured_state"]["joint_positions"]["left_elbow_joint"], 0.1)
        self.assertEqual(result["arrival"]["measured_state"]["joint_velocities"]["left_elbow_joint"], 0.0)
        self.assertIn("sample_id", result["arrival"]["measured_state"])
        self.assertIsNone(result["arrival"]["model_estimated_tcp"])
        self.assertEqual(len(self.transport.sent), 1)
        sent = self.transport.sent[0][1]
        self.assertEqual(sent["points"], [{"time_from_start": 0.0, "positions": [0.0] * 7}, {"time_from_start": 1.0, "positions": [0.1] * 7}])
        self.assertFalse(result["disarmed"])
        self.assertEqual(result["control_state"], "holding")

    def test_board_success_without_arrival_is_not_success(self):
        self.transport.arrived = False
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(result["state"], "arrival_unverified")
        self.assertTrue(result["board_success"])
        self.assertFalse(result["arrival_verified"])
        self.assertEqual(result["arrival"]["measured_state"]["joint_positions"]["left_elbow_joint"], 0.0)
        self.assertAlmostEqual(result["arrival"]["max_error_rad"], 0.1)
        self.assertEqual(len(self.transport.sent), 1)

    def test_repeated_sample_cannot_prove_stability(self):
        self.transport.frozen_samples = True
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertFalse(result["arrival_verified"])

    def test_wrong_goal_status_ignored_and_timeout_canceled_once_without_retry(self):
        self.transport.wait_status = lambda goal_id, timeout: (self.transport.sleep(timeout) or {"goal_id": "wrong", "state": "succeeded"})
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(result["state"], "timeout")
        self.assertFalse(result["board_success"])
        self.assertEqual(len(self.transport.cancels), 1)
        self.assertEqual(len(self.transport.sent), 1)

    def test_cancel_requeries_control_and_reports_holding_not_disarmed(self):
        self.transport.board_state = "canceled"
        def during_send():
            result = self.manager.cancel(self.transport.sent[0][0])
            self.assertEqual(result["control_state"], "holding")
            self.assertFalse(result["disarmed"])
        self.transport.after_send = during_send
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(result["state"], "canceled")
        self.assertGreaterEqual(self.transport.control_queries, 2)
        self.assertEqual(len(self.transport.cancels), 1)

    def test_aborted_board_never_claims_arrival_even_if_target_measured(self):
        self.transport.board_state = "aborted"
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(result["state"], "aborted")
        self.assertFalse(result["arrival_verified"])



    def test_configuration_cannot_relax_freshness_drift_or_endpoint_bounds(self):
        for config in ({"max_state_age_sec": 99.0}, {"max_fixed_drift_rad": 1.0}, {"max_plan_start_drift_rad": 1.0}, {"arrival_tolerance_rad": 0.10}, {"arrival_stable_sec": 0.01}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    self.Manager(self.model, self.transport, config=config)

    def test_explicit_unverified_collision_model_blocks_hardware(self):
        from g1_move.execution import safety_model_snapshot
        self.model["collision_verified"] = False
        self.artifact["model_snapshot"] = safety_model_snapshot(self.model)
        self.manager = self.Manager(self.model, self.transport)
        self.reject()

    def test_invalid_board_mode_is_not_an_arm_precheck(self):
        self.transport.control_patch = {"mode_machine": 0}
        self.reject()

    def test_configured_station_joints_require_exact_frozen_values_not_fake_measurements(self):
        from g1_move.execution import safety_model_snapshot
        self.model["observed_fixed_joint_names"] = ["right_elbow_joint"]
        self.model["measured_required_joints"] = LEFT + ["right_elbow_joint"]
        self.model["fixed_joint_defaults"] = {"LZ_it_Joint": 0.075}
        self.artifact["model_snapshot"] = safety_model_snapshot(self.model)
        self.artifact["fixed_joints"]["LZ_it_Joint"] = 0.075
        self.manager = self.Manager(self.model, self.transport)
        changed = copy.deepcopy(self.artifact)
        changed["fixed_joints"]["LZ_it_Joint"] = 0.05
        self.reject(artifact=changed)
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertTrue(result["arrival_verified"])

    def test_transport_error_after_publication_requests_cancel_without_retry(self):
        def fail_after_publish():
            raise OSError("connection lost after send")
        self.transport.after_send = fail_after_publish
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(result["state"], "transport_error")
        self.assertEqual(len(self.transport.sent), 1)
        self.assertEqual(len(self.transport.cancels), 1)

    def test_second_execution_cannot_enter_during_first(self):
        def overlapping_execute():
            with self.assertRaises(ValueError):
                self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.transport.after_send = overlapping_execute
        self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(len(self.transport.sent), 1)

    def test_gateway_http_uses_server_scene_and_rejects_browser_origin_without_socket(self):
        from io import BytesIO
        from g1_move.ros_gateway import GatewayApplication, make_handler
        import json
        class MemorySocket:
            def __init__(self, data):
                self.input = BytesIO(data)
                self.output = bytearray()
            def makefile(self, *args, **kwargs):
                return self.input
            def sendall(self, data):
                self.output.extend(data)
        server_scene = copy.deepcopy(self.scene)
        server_scene["revision"] = 2
        app = GatewayApplication(self.manager, lambda: self.model, lambda: server_scene)
        def request(payload, origin=False):
            body = json.dumps(payload).encode()
            headers = b"POST /execute HTTP/1.0\r\nHost: 127.0.0.1:8766\r\nContent-Type: application/json\r\n"
            if origin:
                headers += b"Origin: https://unrelated.example\r\n"
            socket = MemorySocket(headers + ("Content-Length: %d\r\n\r\n" % len(body)).encode() + body)
            make_handler(app)(socket, ("127.0.0.1", 1), object())
            return bytes(socket.output)
        payload = {"artifact": self.artifact, "current_scene": self.scene, "reviewed": True}
        self.assertIn(b"400 Bad Request", request(payload))
        self.assertEqual(self.transport.sent, [])
        server_scene["revision"] = 1
        self.assertIn(b"400 Bad Request", request(payload, origin=True))
        self.assertEqual(self.transport.sent, [])
        response = request(payload)
        self.assertIn(b"200 OK", response)
        result = json.loads(response.split(b"\r\n\r\n", 1)[1])
        self.assertTrue(result["board_success"])
        self.assertTrue(result["arrival_verified"])
        self.assertEqual(len(self.transport.sent), 1)




    def test_fixed_pose_drift_while_running_cancels_once(self):
        self.transport.board_state = "executing"
        def drift_after_send():
            q = self.transport.get_state()["joint_positions"]
            q["right_elbow_joint"] = 0.02
            self.transport.state_patch = {"joint_positions": q}
        self.transport.after_send = drift_after_send
        result = self.manager.execute(self.artifact, self.scene, reviewed=True)
        self.assertEqual(result["state"], "monitor_aborted")
        self.assertFalse(result["board_success"])
        self.assertEqual(len(self.transport.cancels), 1)
        self.assertLess(self.transport.clock, 10.5)

    def test_unavailable_record_directory_blocks_before_send(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            unavailable = Path(directory) / "is-file"
            unavailable.write_text("not a directory")
            self.manager = self.Manager(self.model, self.transport, record_dir=unavailable)
            self.reject()


class GatewayContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("g1_move.ros_gateway"), "gateway safety layer has not been implemented")
        from g1_move.ros_gateway import MeasurementCache, StatusMailbox, state_from_lowstate
        self.MeasurementCache, self.StatusMailbox = MeasurementCache, StatusMailbox
        self.state_from_lowstate = state_from_lowstate

    def test_backend_policy_probe_requires_matching_confirmed_instance_and_disabled_environment(self):
        from g1_move.ros_gateway import SSHBackendPolicy
        from unittest.mock import patch
        from types import SimpleNamespace
        import json
        raw = {"pid": 123, "backend_instance": "boot:123:456", "cmdline": ["python3", "/reviewed/trajectory_backend.py"],
               "endpoint_environment_value": "0"}
        confirmation = {"verified": True, "endpoint_setpoint_compensation_enabled": False,
                        "board": "test-board", "pid": 123, "backend_instance": raw["backend_instance"],
                        "confirmed_at": "2026-10-19T00:00:00Z", "confirmation_source": "operator-reviewed deployment and selected backend PID"}
        probe = SSHBackendPolicy("test-board", 123, confirmation=confirmation)
        with patch("g1_move.ros_gateway.subprocess.run", side_effect=lambda *a, **k: SimpleNamespace(stdout=json.dumps(raw), returncode=0)):
            policy = probe.get_backend_policy()
            self.assertTrue(policy["verified"])
            self.assertFalse(policy["endpoint_setpoint_compensation_enabled"])
            raw["endpoint_environment_value"] = "1"
            self.assertTrue(probe.get_backend_policy()["endpoint_setpoint_compensation_enabled"])
            raw["backend_instance"] = "boot:123:999"
            self.assertFalse(probe.get_backend_policy()["verified"])
        probe = SSHBackendPolicy("test-board", 123, confirmation={"verified": False})
        with patch("g1_move.ros_gateway.subprocess.run", return_value=SimpleNamespace(stdout=json.dumps(raw), returncode=0)):
            self.assertFalse(probe.get_backend_policy()["verified"])

    def test_default_ros_source_does_not_certify_zero_fill_or_omitted_velocity(self):
        clock = [2.0]
        cache = self.MeasurementCache(now=lambda: clock[0])
        cache.update(LEFT + ["LZ_it_Joint"], [0.0] * 8, [])
        state = cache.get_state()
        self.assertFalse(state["source_verified"])
        self.assertNotIn("LZ_it_Joint", state["measured_joints"])
        self.assertEqual(state["measured_velocity_joints"], [])
        clock[0] = 2.4
        self.assertAlmostEqual(cache.get_state()["age_sec"], 0.4)

    def test_mailbox_preserves_terminal_status_arriving_before_accepted(self):
        box = self.StatusMailbox()
        goal_id = str(uuid4())
        box.register(goal_id)
        box.put({"goal_id": goal_id, "state": "succeeded", "stamp_monotonic": -1e20})
        box.put({"goal_id": goal_id, "state": "accepted", "stamp_monotonic": 1e20})
        self.assertEqual(box.wait(goal_id, 0)["state"], "succeeded")
        box.put({"goal_id": "unsolicited", "state": "succeeded"})
        self.assertIsNone(box.wait("unsolicited", 0))

    def test_mailbox_frontend_rejection_does_not_suppress_late_acceptance(self):
        box = self.StatusMailbox()
        goal_id = str(uuid4()); box.register(goal_id)
        box.put({"goal_id": goal_id, "state": "rejected", "message": "IPC timeout"})
        box.put({"goal_id": goal_id, "state": "accepted"})
        self.assertEqual(box.wait(goal_id, 0)["state"], "rejected")
        self.assertEqual(box.wait(goal_id, 0)["state"], "accepted")
        box.put({"goal_id": goal_id, "state": "canceled"})
        self.assertEqual(box.wait(goal_id, 0)["state"], "canceled")

    def test_lowstate_source_maps_physical_waist_without_zero_filled_joints(self):
        payload = {"position": [0.1] * 14, "velocity": [0.02] * 14, "waist_yaw_position": 0.3, "waist_pitch_position": 0.4, "waist_yaw_velocity": 0.01, "waist_pitch_velocity": 0.02, "source_age_sec": 0.005, "sample_id": "session-8", "request_id": "nonce", "mode_machine": 5, "mode_pr": 0}
        state = self.state_from_lowstate(payload, 0.02)
        self.assertEqual(state["joint_positions"]["Yaw_Joint"], 0.4)
        self.assertEqual(state["joint_positions"]["torso_Joint"], 0.3)
        self.assertNotIn("LZ_it_Joint", state["joint_positions"])
        self.assertAlmostEqual(state["age_sec"], 0.025)
        self.assertTrue(state["source_verified"])
        self.assertEqual(len(state["measured_joints"]), 16)
        payload["velocity"] = []
        with self.assertRaises(ValueError):
            self.state_from_lowstate(payload, 0.02)


if __name__ == "__main__":
    unittest.main()
