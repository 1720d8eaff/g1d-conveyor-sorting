"""Board adapter isolation: no Unitree import, network robot or motor writes."""
import threading
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from g1_move.teleop_board import create_backend_class, make_server, write_token_file


class Clock:
    now = 100.0
    def __call__(self): return self.now
    def advance(self, dt): self.now += dt


class Writer:
    def __init__(self, positions):
        self.targets = dict(positions)
        self.writes = []
        self.error = None
    def get_targets(self): return dict(self.targets)
    def update_targets(self, values):
        self.targets.update(values)
        self.writes.append(dict(values))
    def raise_if_failed(self):
        if self.error: raise RuntimeError(self.error)
    def is_running(self): return not self.error


class Base:
    def __init__(self, interface="eth0"):
        self._state_lock = threading.RLock()
        self._execution_lock = threading.Lock()
        self._mode_operation_lock = threading.Lock()
        self._state = "DISARMED"
        self._writer = self._lowcmd_publisher = None
        self._execution_thread = self._active_goal_id = None
        self._cancel_event = threading.Event()
        self._shutdown_requested = threading.Event()
        self.q, self.dq, self.age = [0.0] * 35, [0.0] * 35, .001
        self.q[15] = .4
        self._cache = SimpleNamespace(snapshot=lambda: (self.q[:], self.dq[:], 5, 0, self.age))
        self.arm_gate = None
        self.arm_entered = threading.Event()
        self.calls = []
    def _handle_request(self, op, payload):
        self.calls.append((op, dict(payload)))
        if payload["enabled"]:
            self._state = "ENABLING"
            self.arm_entered.set()
            if self.arm_gate: self.arm_gate.wait(2)
            self._writer = Writer({i: self.q[i] for i in [12, 14] + list(range(15, 29))})
            self._lowcmd_publisher = object()
            self._state = "ARMED"
        else:
            self._cancel_event.set()
            if self._execution_thread: self._execution_thread.join(1)
            self._writer = self._lowcmd_publisher = None
            self._state = "DISARMED"
        return True, "mode changed", {}
    def _require_recovery(self):
        if self._state == "ARMED": self._state = "RECOVERY_REQUIRED"
        return "保持最后命令；未确认实物停稳"
    def _check_running_safety(self, writer): return None
    def request_shutdown(self): self._shutdown_requested.set(); self._cancel_event.set()
    def safe_shutdown(self): self.request_shutdown()


@pytest.fixture
def board():
    clock = Clock()
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    b = cls(clock=clock, preflight=lambda: dict(lowcmd_publishers=0, lowcmd_subscriptions=1,
                                             preflight_monotonic=clock()), start_monitor=False)
    return b, clock


def armed(b):
    b.arm({"epoch": b.snapshot()["epoch"], "physical_ready": True})
    b._mode_thread.join(1)
    assert b.snapshot()["backend_state"] == "ARMED"
    return b.command({"action": "enable", "client_id": "page", "epoch": b.snapshot()["epoch"]})


def intent(b, lease, seq, action="jog", **extra):
    return b.command(dict(action=action, client_id="page", lease=lease["lease"],
                          epoch=lease["epoch"], seq=seq, **extra))


def teleop_config():
    return {"schema_version": 1,
            "arms": {"velocity_rad_s": .15, "window_rad": .60},
            "waist": {"velocity_rad_s": .075, "window_rad": .25},
            "running_guards": {"max_tracking_error_rad": .60,
                               "max_measured_speed_rad_s": 1., "tracking_warning_rad": .15}}


def configured_board(config):
    clock = Clock()
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    return cls(config=config, clock=clock, start_monitor=False,
               preflight=lambda: dict(lowcmd_publishers=0, lowcmd_subscriptions=1,
                                      preflight_monotonic=clock())), clock


def test_default_limits_and_shipped_config_match(board):
    b, _ = board
    assert b.snapshot()["teleop_config"] == teleop_config()
    path = Path(__file__).resolve().parents[1] / "config/teleop.json"
    assert json.loads(path.read_text()) == teleop_config()


def test_custom_limits_are_captured_at_startup_and_cannot_grow_in_session():
    config = teleop_config()
    config["arms"] = {"velocity_rad_s": .10, "window_rad": .30}
    b, _ = configured_board(config)
    config["arms"]["window_rad"] = .60
    b.snapshot()["teleop_config"]["arms"]["window_rad"] = .60
    armed(b)
    axis = next(a for a in b.snapshot()["axes"] if a["name"] == "left_shoulder_pitch_joint")
    assert (axis["min"], axis["max"], axis["velocity"]) == pytest.approx((.1, .7, .1))
    assert b.snapshot()["teleop_config"]["arms"]["window_rad"] == .30


@pytest.mark.parametrize("group,field,maximum", [
    ("arms", "velocity_rad_s", .15), ("arms", "window_rad", .60),
    ("waist", "velocity_rad_s", .075), ("waist", "window_rad", .25),
    ("running_guards", "max_tracking_error_rad", .60),
    ("running_guards", "max_measured_speed_rad_s", 1.),
    ("running_guards", "tracking_warning_rad", .15),
])
@pytest.mark.parametrize("invalid", [True, False, "0.1", None, float("nan"),
                                    float("inf"), 0., -.01, "over_limit"])
def test_invalid_config_rejected_before_backend_initializes(group, field, maximum, invalid):
    config = teleop_config()
    config[group][field] = maximum + .001 if invalid == "over_limit" else invalid
    initialized = []
    class RecordingBase(Base):
        def __init__(self, **kwargs):
            initialized.append(True)
            super().__init__(**kwargs)
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=RecordingBase))
    with pytest.raises(ValueError): cls(config=config, start_monitor=False)
    assert initialized == []


@pytest.mark.parametrize("change", ["missing", "unknown", "schema_bool", "schema_version", "bad_group"])
def test_config_schema_is_explicit(change):
    config = teleop_config()
    if change == "missing": del config["arms"]["window_rad"]
    if change == "unknown": config["max_velocity"] = 5.
    if change == "schema_bool": config["schema_version"] = True
    if change == "schema_version": config["schema_version"] = 2
    if change == "bad_group": config["waist"] = [.025, .1]
    with pytest.raises(ValueError): configured_board(config)


def test_cli_requires_config_file_before_importing_unitree(tmp_path):
    from g1_move.teleop_board import main
    with pytest.raises(FileNotFoundError): main(["--config", str(tmp_path / "missing.json")])


def test_config_loader_rejects_nonfinite_json_and_unknown_fields(tmp_path):
    from g1_move.teleop_board import load_teleop_config
    path = tmp_path / "teleop.json"
    path.write_text(json.dumps(teleop_config()))
    assert load_teleop_config(path) == teleop_config()
    path.write_text(path.read_text().replace("0.15", "NaN"))
    with pytest.raises(ValueError): load_teleop_config(path)


def test_startup_and_get_state_never_create_writer(board):
    b, c = board
    for _ in range(20): b.monitor_once(); c.advance(.02); state = b.snapshot()
    assert b.calls == [] and b._writer is None
    assert state["control_released"] and not state["hardware_ready"]
    assert state["positions"]["left_shoulder_pitch_joint"] == .4
    assert state["lift_measured"] is False
    with pytest.raises(ValueError): b.command({"action": "enable", "client_id": "page", "epoch": state["epoch"]})


def test_arm_requires_current_epoch_and_explicit_site_confirmation(board):
    b, _ = board
    for payload in ({"epoch": 0}, {"epoch": 0, "physical_ready": 1},
                    {"epoch": -1, "physical_ready": True}):
        with pytest.raises(ValueError): b.arm(payload)
    assert not b.calls


def test_out_of_limit_measured_pose_is_visible_but_cannot_arm(board):
    b, _ = board; b.q[14] = -.1
    assert b.snapshot()["positions"]["Yaw_Joint"] == -.1
    with pytest.raises(ValueError): b.arm({"epoch": 0, "physical_ready": True})
    assert not b.calls


def test_arm_captures_held_pose_and_limits_without_automatic_lease(board):
    b, c = board
    b.arm({"epoch": 0, "physical_ready": True}); b._mode_thread.join(1)
    for _ in range(30): c.advance(.01); b.monitor_once()
    state = b.snapshot()
    assert state["backend_state"] == "ARMED" and state["status"] == "locked"
    assert state["owner"] is None and b._writer.writes == []
    a = next(a for a in state["axes"] if a["name"] == "left_shoulder_pitch_joint")
    assert (a["min"], a["max"], a["home"], a["velocity"]) == pytest.approx((-.2, 1., .4, .15))
    waist = next(a for a in state["axes"] if a["name"] == "Yaw_Joint")
    assert (waist["min"], waist["max"], waist["window"], waist["velocity"]) == pytest.approx((-.04363, .25, .25, .075))


def test_rate_window_and_measured_pose_are_distinct(board):
    b, c = board; lease = armed(b)
    for seq in range(1, 100):
        intent(b, lease, seq, axis="left_shoulder_pitch_joint", direction=1, speed_scale=1)
        for _ in range(5):
            c.advance(.01); b.monitor_once()
            # Simulated feedback follows the target with a small measured lag.
            b.q[15] = b._writer.get_targets()[15] - .01
    state = b.snapshot()
    assert state["positions"]["left_shoulder_pitch_joint"] == pytest.approx(.99)
    assert state["commanded_positions"]["left_shoulder_pitch_joint"] == pytest.approx(1.)
    assert all(0 <= update[15]-.4 <= .6000001 for update in b._writer.writes)
    assert b._writer.writes[0][15]-.4 == pytest.approx(.0015)


def test_stop_preserves_actual_command_and_monitor_continues(board):
    b, c = board; lease = armed(b)
    intent(b, lease, 1, axis="left_shoulder_pitch_joint", direction=1)
    c.advance(.05); b.monitor_once(); before = b._writer.get_targets()
    b.command({"action": "stop"})
    assert b.snapshot()["backend_state"] == "RECOVERY_REQUIRED"
    b.age = .2; c.advance(.01); b.monitor_once()
    assert b._writer.get_targets() == before
    assert "LowState" in b.snapshot()["reason"]
    with pytest.raises(ValueError): intent(b, lease, 2, axis="left_shoulder_pitch_joint", direction=1)


@pytest.mark.parametrize("fault", ["stale", "speed", "tracking", "writer", "stall"])
def test_board_watchdog_retains_last_targets(board, fault):
    b, c = board; lease = armed(b); before = b._writer.get_targets()
    if fault == "stale": b.age = .11
    if fault == "speed": b.dq[22] = 1.01
    if fault == "tracking": b.q[16] = .61
    if fault == "writer": b._writer.error = "DDS failure"
    c.advance(.2 if fault == "stall" else .01); b.monitor_once()
    assert b.snapshot()["backend_state"] == "RECOVERY_REQUIRED"
    assert b._writer.get_targets() == before


def test_intent_timeout_even_with_heartbeat_and_no_restart(board):
    b, c = board; lease = armed(b)
    intent(b, lease, 1, axis="left_shoulder_pitch_joint", direction=1)
    for seq in range(2, 11):
        for _ in range(4): c.advance(.01); b.monitor_once()
        if b.snapshot()["backend_state"] == "ARMED": intent(b, lease, seq, "heartbeat")
    assert b.snapshot()["backend_state"] == "RECOVERY_REQUIRED"
    with pytest.raises(ValueError): b.command({"action": "enable", "client_id": "page", "epoch": b.snapshot()["epoch"]})


def test_stop_during_delayed_arm_does_not_create_motion_lease(board):
    b, c = board; b.arm_gate = threading.Event()
    b.arm({"epoch": 0, "physical_ready": True})
    assert b.arm_entered.wait(.5)
    stopped = b.command({"action": "stop"})
    b.arm_gate.set(); b._mode_thread.join(1)
    state = b.snapshot()
    assert state["epoch"] >= stopped["epoch"]
    assert state["backend_state"] == "RECOVERY_REQUIRED" and state["owner"] is None
    assert b._writer.writes == []


def test_halt_and_home_use_this_arm_pose_and_disarm_releases(board):
    b, c = board; lease = armed(b)
    intent(b, lease, 2, axis="left_shoulder_pitch_joint", direction=1)
    c.advance(.05); b.monitor_once()
    intent(b, lease, 3, "halt"); held = b._writer.get_targets()
    with pytest.raises(ValueError): intent(b, lease, 1, axis="left_shoulder_pitch_joint", direction=1)
    c.advance(.03); b.monitor_once(); assert b._writer.get_targets() == held
    intent(b, lease, 4, "home", group="left", speed_scale=1)
    c.advance(.05); b.monitor_once()
    assert b._writer.get_targets()[15] == pytest.approx(.4)
    b.disarm({"epoch": b.snapshot()["epoch"]}); b._mode_thread.join(1)
    assert b.snapshot()["control_released"] and b._writer is None


def test_state_reads_do_not_renew_idle_owner_lease(board):
    b, c = board; armed(b)
    for _ in range(70):
        c.advance(.01); b.snapshot(); b.monitor_once()
    assert b.snapshot()["backend_state"] == "RECOVERY_REQUIRED"


def test_failed_preflight_never_calls_arm(board):
    b, _ = board
    def fail(): raise RuntimeError("another LowCmd publisher")
    b._preflight = fail
    b.arm({"epoch": 0, "physical_ready": True}); b._mode_thread.join(1)
    assert not b.calls and b.snapshot()["control_released"]
    assert "publisher" in b.snapshot()["reason"]


def test_cancel_before_preflight_completes_does_not_call_arm(board):
    b, _ = board; entered, release = threading.Event(), threading.Event()
    def preflight():
        entered.set(); release.wait(1)
        return {"lowcmd_publishers": 0, "lowcmd_subscriptions": 1, "preflight_monotonic": 100.}
    b._preflight = preflight
    b.arm({"epoch": 0, "physical_ready": True}); assert entered.wait(.5)
    b.command({"action": "stop"}); release.set(); b._mode_thread.join(1)
    assert not b.calls and b.snapshot()["control_released"]


def test_real_monitor_thread_joins_before_release():
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    b = cls(preflight=lambda: {"lowcmd_publishers": 0, "lowcmd_subscriptions": 1,
                              "preflight_monotonic": time.monotonic()})
    b.arm({"epoch": 0, "physical_ready": True}); b._mode_thread.join(1)
    worker = b._execution_thread
    assert worker is not None and worker.is_alive()
    b.command({"action": "stop"})
    assert worker.is_alive()  # Holding remains monitored after stop.
    b.disarm({"epoch": b.snapshot()["epoch"]}); b._mode_thread.join(1)
    assert not worker.is_alive() and b.snapshot()["control_released"]


def test_loopback_http_requires_token_and_state_is_readonly(board):
    b, _ = board; server = make_server(b, "test-secret", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    base = "http://127.0.0.1:%d" % server.server_port
    try:
        assert server.server_address[0] == "127.0.0.1"
        with pytest.raises(HTTPError) as error: urlopen(base + "/state", timeout=1)
        assert error.value.code == 403
        request = Request(base + "/state", headers={"Authorization": "Bearer test-secret"})
        state = json.load(urlopen(request, timeout=1))
        assert state["backend_state"] == "DISARMED" and b.calls == []
        assert state["sample_monotonic"] == 100.
        request = Request(base + "/arm", data=b'{"epoch":0,"physical_ready":true}',
                          headers={"Content-Type": "application/json", "Authorization": "Bearer bad"})
        with pytest.raises(HTTPError) as error: urlopen(request, timeout=1)
        assert error.value.code == 403 and b.calls == []
    finally:
        server.shutdown(); server.server_close(); thread.join(1)


def test_token_file_is_private_and_not_followed_through_symlink(tmp_path):
    path = tmp_path / "teleop.token"
    token = write_token_file(path)
    assert path.read_text().strip() == token and os.stat(path).st_mode & 0o777 == 0o600
    other = tmp_path / "other"; other.write_text("keep")
    link = tmp_path / "link"; link.symlink_to(other)
    with pytest.raises(OSError): write_token_file(link)
    assert other.read_text() == "keep"


def test_monitor_period_includes_processing_and_does_not_catch_up(board, monkeypatch):
    from g1_move import teleop_board
    b, _ = board
    wall = [0.]
    starts, waits = [], []
    work = iter((.004, .024, .002))

    class Cancel:
        def is_set(self):
            return len(waits) == 3

        def wait(self, timeout):
            waits.append(timeout)
            wall[0] += timeout

    def monitor():
        starts.append(wall[0])
        wall[0] += next(work)

    b._cancel_event = Cancel()
    b.monitor_once = monitor
    monkeypatch.setattr(teleop_board.time, "perf_counter", lambda: wall[0])
    b._monitor_loop()
    assert starts == pytest.approx([0., .01, .034])
    assert waits == pytest.approx([.006, 0., .008])


def test_legacy_schema_one_gets_explicit_ordinary_defaults():
    from g1_move.teleop_board import validate_teleop_config
    legacy = teleop_config()
    del legacy["running_guards"]
    assert validate_teleop_config(legacy) == teleop_config()


@pytest.mark.parametrize("change", ["missing", "extra", "not_dict", "warning_above_hard"])
def test_running_guard_schema_rejects_ambiguous_values(change):
    config = teleop_config()
    if change == "missing": del config["running_guards"]["max_tracking_error_rad"]
    if change == "extra": config["running_guards"]["disable"] = True
    if change == "not_dict": config["running_guards"] = []
    if change == "warning_above_hard": config["running_guards"]["max_tracking_error_rad"] = .1
    with pytest.raises(ValueError): configured_board(config)


@pytest.mark.parametrize("trajectory", [False, True])
@pytest.mark.parametrize("fault", [None, "tracking", "speed"])
def test_ordinary_jog_and_trajectory_share_running_guards(board, trajectory, fault):
    b, clock = board
    armed(b)
    ticks = []
    if trajectory:
        b._control.stop("isolated trajectory fixture")
        b._had_lease = False
        b._trajectory.active = {"goal_id": "isolated-no-robot"}
        b._trajectory.tick = lambda: ticks.append(True)
    held = b._writer.get_targets()
    b.q[16] = .20
    b.dq[16] = .80
    if fault == "tracking": b.q[16] = .61
    if fault == "speed": b.dq[16] = 1.01
    clock.advance(.01)
    b.monitor_once()
    state = b.snapshot()
    assert state["running_guard_scope"] == "ordinary_motion"
    assert state["running_guards"] == teleop_config()["running_guards"]
    assert b._writer.get_targets() == held
    if fault is None:
        assert state["backend_state"] == "ARMED"
        assert state["last_fault"] is None
        assert state["tracking_warning"]["error_rad"] == pytest.approx(.20)
        assert state["tracking_warning"]["stops_motion"] is False
        assert bool(ticks) == trajectory
    else:
        assert state["backend_state"] == "RECOVERY_REQUIRED"
        assert not ticks
        assert state["last_fault"]["kind"] == ("tracking_error" if fault == "tracking" else "speed_limit")
        key = "threshold_rad" if fault == "tracking" else "threshold_rad_s"
        assert state["last_fault"][key] == (.60 if fault == "tracking" else 1.)


@pytest.mark.parametrize("fault", ["tracking", "speed"])
def test_registered_precision_profile_keeps_strict_outer_guards_even_when_idle(fault):
    from g1_move.precision_experiment import ExperimentPolicy
    clock = Clock()
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    b = cls(clock=clock, start_monitor=False, precision_policy=ExperimentPolicy(),
            preflight=lambda: dict(lowcmd_publishers=0, lowcmd_subscriptions=1,
                                   preflight_monotonic=clock()))
    armed(b)
    assert not b._precision.active
    before = b._writer.get_targets()
    if fault == "tracking": b.q[16] = .16
    if fault == "speed": b.dq[16] = .26
    clock.advance(.01)
    b.monitor_once()
    state = b.snapshot()
    assert state["running_guard_scope"] == "precision_profile"
    assert state["running_guards"]["max_tracking_error_rad"] == .15
    assert state["running_guards"]["max_measured_speed_rad_s"] == .25
    assert state["backend_state"] == "RECOVERY_REQUIRED"
    assert b._writer.get_targets() == before


def test_custom_running_guards_are_captured_and_cannot_grow_in_session():
    config = teleop_config()
    config["running_guards"]["max_tracking_error_rad"] = .30
    b, clock = configured_board(config)
    config["running_guards"]["max_tracking_error_rad"] = .60
    b.snapshot()["running_guards"]["max_tracking_error_rad"] = .60
    armed(b)
    b.q[16] = .31
    clock.advance(.01)
    b.monitor_once()
    assert b.snapshot()["last_fault"]["threshold_rad"] == .30


def test_local_named_guard_precedes_base_guard_but_preserves_base_checks(board):
    b, clock = board
    armed(b)
    calls = []
    def base_check(writer):
        calls.append(True)
        raise RuntimeError("inherited transport fault")
    b._check_running_safety = base_check
    b.q[16] = .61
    clock.advance(.01)
    b.monitor_once()
    assert b.snapshot()["last_fault"]["kind"] == "tracking_error"
    assert not calls
    b.q[16] = 0.
    clock.advance(.01)
    b.monitor_once()
    assert calls == [True]
    assert "inherited transport fault" in b.snapshot()["reason"]
