"""Exact reviewed full-pose policy, using no robot, publisher or network."""
import copy
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from g1_move.joints import UPPER_JOINTS
from g1_move.model import load_model
from g1_move.precision_strategy import UpperPrecisionStrategy
from g1_move.upper_commissioning import (
    EXACT_BUDGETS, LEFT, MODEL_REVISION, PHASE_TIMEOUTS, ReviewedUpperPilot, load_upper_pilot)


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config/commissioning/left_roll_gravity.candidate.json"
NOW = datetime(2026, 10, 20, 8, 0, tzinfo=timezone.utc)


def config():
    result = json.loads(TEMPLATE.read_text())
    result.update(activation="reviewed_manual_session",
        review=dict(reference="isolated synthetic review only",
                    reviewed_at=(NOW-timedelta(minutes=1)).isoformat()),
        expires_at=(NOW+timedelta(hours=1)).isoformat())
    return result


def setup(tmp_path, cfg=None):
    policy = ReviewedUpperPilot(config() if cfg is None else cfg,
                                use_marker=tmp_path/"used.json", utcnow=lambda: NOW)
    commands = {n: dict(q=.1, dq=0., kp=policy._gains(n)[0], kd=policy._gains(n)[1], tau=0., mode=1)
                for n in UPPER_JOINTS}
    snapshot = dict(commands=commands, writer_instance="isolated-writer")
    board = SimpleNamespace(_control=SimpleNamespace(epoch=4,
        axes={n: dict(min=-.5, max=.6) for n in UPPER_JOINTS}),
        _writer=SimpleNamespace(_writer_instance="isolated-writer",
            get_joint_command_snapshot=lambda: copy.deepcopy(snapshot)),
        _clock=lambda: 100.)
    return policy, board, snapshot


def test_candidate_is_disabled_and_model_identity_is_actual_upper_model():
    assert MODEL_REVISION == load_model(ROOT, group="upper_body")["model_id"]
    with pytest.raises(ValueError, match="candidate profile is disabled"):
        load_upper_pilot(TEMPLATE)


def test_exact_spec_preserves_arm_window_full_pose_gain_contract_and_no_learning(tmp_path):
    policy, board, snapshot = setup(tmp_path)
    spec = policy.prepare_spec(board)
    assert set(spec) == UpperPrecisionStrategy.spec_fields
    assert spec["selected_joints"] == [LEFT] and spec["ki_by_joint"] == {LEFT: 0.}
    assert spec["phase_timeouts_s"] == PHASE_TIMEOUTS
    assert spec["context"]["model_revision"] == MODEL_REVISION
    assert spec["max_actual_excursion_rad"][LEFT] == math.radians(6.)
    description = policy.describe()
    assert description["entry_kind"] == "bounded_support_transfer"
    assert description["entry_q_span_budget_rad"] == .001
    assert description["entry_raw_speed_limits_rad_s"] == dict.fromkeys(UPPER_JOINTS, .075)
    assert description["selected_settle_speed_limit_rad_s"] == .03
    assert policy.entry_settings() == dict(q_span_budget_rad=.001,
        raw_speed_limits=description["entry_raw_speed_limits_rad_s"])
    assert not description["physical_stop_verified"] and not description["identification_verified"]
    for n in UPPER_JOINTS:
        lim = spec["limits"][n]
        assert lim["model_lower"] == lim["q_lower"] == -.5
        assert lim["model_upper"] == lim["q_upper"] == .6
        assert lim["observed_torque_rate_nm_s"] is None
        assert lim["command_torque_rate_nm_s"] == .2
        if n != LEFT:
            assert spec["max_actual_excursion_rad"][n] == math.radians(1.)
    assert not policy.describe()["physical_precision_verified"]
    assert not list(tmp_path.iterdir())


def test_previous_strict_profile_cannot_silently_acquire_bounded_admission(tmp_path):
    cfg = config()
    cfg["kind"] = "left_roll_complete_gravity_v1"
    with pytest.raises(ValueError, match="unsupported upper-gravity profile"):
        setup(tmp_path, cfg)


@pytest.mark.parametrize("key", list(EXACT_BUDGETS))
def test_exact_numeric_budgets_cannot_be_reconfigured(tmp_path, key):
    cfg = config()
    cfg[key] += .0001
    with pytest.raises(ValueError, match="reviewed profile"):
        setup(tmp_path, cfg)


@pytest.mark.parametrize("change", ["expired", "future", "over12h", "integral", "wrong_model", "other_axis"])
def test_review_and_scope_reject_unreviewed_extensions(tmp_path, change):
    cfg = config()
    if change == "expired": cfg["expires_at"] = (NOW-timedelta(seconds=1)).isoformat()
    if change == "future": cfg["review"]["reviewed_at"] = (NOW+timedelta(seconds=1)).isoformat()
    if change == "over12h": cfg["expires_at"] = (NOW+timedelta(hours=13)).isoformat()
    if change == "integral": cfg["ki_by_joint"][LEFT] = .1
    if change == "wrong_model": cfg["model_revision"] = "left-arm-only"
    if change == "other_axis": cfg["selected_joints"].append("right_shoulder_roll_joint")
    with pytest.raises(ValueError):
        setup(tmp_path, cfg)


def test_initial_zero_then_bipolar_selected_feedforward_only_and_spec_is_exact(tmp_path):
    policy, board, snapshot = setup(tmp_path)
    spec = policy.prepare_spec(board)
    for tau in (-4., 4.):
        snapshot["commands"][LEFT]["tau"] = tau
        policy.authorize(spec=spec, writer_snapshot=snapshot, board=board, now=100.)
        with pytest.raises(ValueError, match="initial feedforward"):
            policy.prepare_spec(board)
    snapshot["commands"][LEFT]["tau"] = 4.001
    with pytest.raises(ValueError, match="single-axis"):
        policy.authorize(spec=spec, writer_snapshot=snapshot, board=board, now=100.)
    snapshot["commands"][LEFT]["tau"] = 0.
    snapshot["commands"]["right_shoulder_roll_joint"]["tau"] = .001
    with pytest.raises(ValueError, match="single-axis"):
        policy.authorize(spec=spec, writer_snapshot=snapshot, board=board, now=100.)
    snapshot["commands"]["right_shoulder_roll_joint"]["tau"] = 0.
    spec["limits"][LEFT]["hard_speed_rad_s"] = .076
    with pytest.raises(ValueError, match="differs"):
        policy.authorize(spec=spec, writer_snapshot=snapshot, board=board, now=100.)


def test_manual_session_marker_is_per_arm_and_durable(tmp_path):
    policy, board, snapshot = setup(tmp_path)
    first = policy.prepare_spec(board)
    policy.claim_run(spec=first, board=board)
    with pytest.raises(ValueError, match="already consumed"):
        policy.claim_run(spec=first, board=board)
    assert len(list(tmp_path.glob("used.*.json"))) == 1
    board._control.epoch += 1
    second = policy.prepare_spec(board)
    assert second["experiment_id"] != first["experiment_id"]
    policy.claim_run(spec=second, board=board)
    assert len(list(tmp_path.glob("used.*.json"))) == 2


def test_fixed_pose_worst_transfer_fits_deadline_with_budget_unchanged(tmp_path):
    policy, board, snapshot = setup(tmp_path)
    spec = policy.prepare_spec(board)
    now = [100.]
    positions = {n: 0. if n == LEFT else .1 for n in UPPER_JOINTS}

    def state():
        return dict(sample_monotonic=now[0], now_monotonic=now[0],
                    positions=dict(positions), velocities=dict.fromkeys(UPPER_JOINTS, 0.))

    def gravity(*, state, context):
        return dict(context=context, sample_monotonic=state["sample_monotonic"],
                    computed_monotonic=state["now_monotonic"], positions=state["positions"],
                    gravity_nm={n: 2. if n == LEFT else 0. for n in UPPER_JOINTS},
                    gravity_frame="AGV_link", backend="synthetic", source="isolated fixed pose")

    strategy = UpperPrecisionStrategy(gravity)
    candidate = strategy.create(spec, snapshot["commands"], state(), True, lambda: now[0])
    before = copy.deepcopy(snapshot["commands"])
    for _ in range(1100):
        now[0] += .02
        strategy.step(candidate, candidate.commands, state(), spec["context"], lambda: now[0], ())
        assert candidate.fault is None
        if candidate.phase == "ready_to_track":
            break
    assert candidate.phase == "ready_to_track"
    assert now[0]-100. < PHASE_TIMEOUTS["support_transfer"]
    assert candidate.commands[LEFT]["tau"] == pytest.approx(4.)
    assert candidate.commands[LEFT]["q"] == pytest.approx(0., abs=1e-12)
    assert candidate.residual_bias[LEFT] == pytest.approx(2.)
    for n in UPPER_JOINTS:
        if n != LEFT:
            assert candidate.commands[n] == before[n]
