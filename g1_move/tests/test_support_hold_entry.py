"""Real cache callbacks and interval queries, without SDK or a command sender."""
import copy
import json
import math

import pytest

from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.precision_feedback import make_precision_cache_class
from g1_move.support_hold_entry import evaluate_support_hold_entry
from test_precision_feedback import Clock, OriginalCacheFacade, message


AXIS = "left_shoulder_roll_joint"


def capture(q=None, dq=None, mutate=None, count=161, dt=.02):
    clock = Clock()
    cache = make_precision_cache_class(OriginalCacheFacade, clock=clock)()
    for index in range(count):
        t = index*dt
        clock.now = 100.+t
        sample = message(tick=round(clock()*1000))
        sample.motor_state[MOTOR_INDICES[AXIS]].q = q(t, index) if q else 0.
        sample.motor_state[MOTOR_INDICES[AXIS]].dq = dq(t, index) if dq else .01
        if mutate is not None:
            mutate(sample, t, index)
        cache.callback(sample)
    current = cache.precision_snapshot()
    raw = cache.precision_snapshot(since_sequence=1, cache_instance=current["cache_instance"])
    return raw, cache, clock


def evaluate(raw, **kwargs):
    values = dict(now_monotonic=raw["now_monotonic"], q_span_budget_rad=.001,
                  raw_speed_limits={n: .075 for n in UPPER_JOINTS})
    values.update(kwargs)
    return evaluate_support_hold_entry(raw, **values)


def assert_no_authority(result):
    for field in ("execution_allowed", "physical_stop_verified", "identification_verified",
                  "compensation_enabled", "command_history_verified", "owner_epoch_verified"):
        assert result[field] is False
    json.dumps(result, allow_nan=False)


def test_quiet_encoder_with_inconsistent_raw_dq_is_only_feedback_evidence():
    raw, _, _ = capture(q=lambda t, i: (i % 2)*.00008,
                         dq=lambda t, i: .056 if i % 2 else -.056)
    assert raw["raw_static"]["qualified"] is False
    before = copy.deepcopy(raw)
    result = evaluate(raw)
    assert result["feedback_window_ok"]
    assert result["joints"][AXIS]["q_span_rad"] == .00008
    assert result["velocity_position_consistency"] == "not_established_by_this_check"
    assert raw == before
    assert_no_authority(result)


@pytest.mark.parametrize("q", [
    lambda t, i: .0005*t,  # Slow creep: final span exceeds the explicit budget.
    lambda t, i: .002*max(0., 1.-abs(t-1.6)/.4),  # Forward, then reverse.
    lambda t, i: .0007*math.sin(2*math.pi*2*t),  # Oscillation, nearly zero net change.
    lambda t, i: .002 if i == 55 else 0.,  # Single raw callback excursion.
    lambda t, i: .0011 if 30 <= i <= 35 or 90 <= i <= 95 else 0.,  # Intermittent.
])
def test_all_raw_position_excursions_are_retained(q):
    raw, _, _ = capture(q=q)
    result = evaluate(raw)
    assert not result["feedback_window_ok"]
    assert "encoder_position_span_exceeds_budget" in result["joints"][AXIS]["reasons"]
    assert_no_authority(result)


def test_small_motion_inside_declared_budget_is_not_claimed_physically_static():
    raw, _, _ = capture(q=lambda t, i: .0001*t)
    result = evaluate(raw)
    assert result["feedback_window_ok"] and result["joints"][AXIS]["q_span_rad"] > 0
    assert_no_authority(result)


@pytest.mark.parametrize("name", UPPER_JOINTS)
def test_single_raw_speed_spike_on_any_axis_cannot_disappear(name):
    def mutation(sample, t, index):
        if index == 70: sample.motor_state[MOTOR_INDICES[name]].dq = -.075001
    raw, _, _ = capture(mutate=mutation)
    assert abs(raw["velocities"][name]) < .075
    result = evaluate(raw)
    assert not result["feedback_window_ok"]
    assert "raw_speed_peak_exceeds_declared_limit" in result["joints"][name]["reasons"]


@pytest.mark.parametrize("name", UPPER_JOINTS)
def test_single_raw_position_excursion_on_any_axis_cannot_disappear(name):
    def mutation(sample, t, index):
        if index == 70: sample.motor_state[MOTOR_INDICES[name]].q = -.00101
    raw, _, _ = capture(mutate=mutation)
    assert raw["positions"][name] == 0.
    result = evaluate(raw)
    assert not result["feedback_window_ok"]
    assert "encoder_position_span_exceeds_budget" in result["joints"][name]["reasons"]


@pytest.mark.parametrize("defect", ["q", "dq", "flag", "missing", "mode", "tick"])
def test_bad_raw_frame_recovered_before_read_still_denies(defect):
    def mutation(sample, t, index):
        if index != 50: return
        motor = sample.motor_state[MOTOR_INDICES[AXIS]]
        if defect == "q": motor.q = float("nan")
        elif defect == "dq": motor.dq = float("nan")
        elif defect == "flag": motor.motorstate = 1
        elif defect == "missing": del motor.q
        elif defect == "mode": sample.mode_pr = 1
        else: sample.tick = 1
    raw, _, _ = capture(mutate=mutation)
    result = evaluate(raw)
    assert not result["feedback_window_ok"]
    assert_no_authority(result)


def test_insufficient_span_gap_eviction_and_read_invalidations_fail_closed():
    short, _, _ = capture(count=150)
    assert not evaluate(short)["feedback_window_ok"]
    gap, _, _ = capture(count=60, dt=.06)
    assert not evaluate(gap)["feedback_window_ok"]
    raw, cache, clock = capture(count=4101, dt=.001,
                               q=lambda t, i: .1 if i == 0 else 0.)
    assert not evaluate(raw)["feedback_window_ok"]  # Requested first sample was evicted.
    kept = cache.precision_snapshot(since_sequence=raw["raw_interval"]["retained_first_sequence"],
                                    cache_instance=raw["cache_instance"])
    assert evaluate(kept)["feedback_window_ok"]  # Evicted extreme cannot leak from a partial block.
    cache.precision_snapshot(now=clock()+.11)  # Invalidates the actual retained last frame.
    clock.now += .02
    cache.callback(message(tick=round(clock()*1000)))
    after = cache.precision_snapshot(since_sequence=kept["raw_interval"]["first_sequence"]+1,
                                     cache_instance=raw["cache_instance"])
    assert after["valid"] and not evaluate(after)["feedback_window_ok"]


@pytest.mark.parametrize("path,value", [
    (("schema_version",), True), (("valid",), 1), (("tick",), None),
    (("mode_pr",), True), (("age_s",), float("nan")),
    (("now_monotonic",), 99.), (("sample_monotonic",), 104.),
    (("positions", AXIS), True), (("motor_flags", AXIS), None),
    (("raw_interval", "requested_cache_instance"), "other"),
    (("raw_interval", "requested_since_sequence"), 2),
    (("raw_interval", "last_sequence"), 2),
    (("raw_interval", "sample_count"), 2),
    (("raw_interval", "capacity"), 8192),
    (("raw_interval", "block_size"), 32),
    (("raw_interval", "retained_first_sequence"), 2),
    (("raw_interval", "statistics_complete"), 1),
    (("raw_interval", "invalid_samples"), 1),
    (("raw_interval", "reasons"), ["bad"]),
    (("raw_interval", "end_monotonic"), 102.),
    (("raw_interval", "q_min", AXIS), .1),
    (("raw_interval", "q_max", AXIS), -.1),
    (("raw_interval", "max_abs_dq", AXIS), .001),
    (("raw_interval", "q_min", AXIS), float("inf")),
])
def test_malformed_or_inconsistent_summary_is_denied(path, value):
    raw, _, _ = capture()
    target = raw
    for part in path[:-1]: target = target[part]
    target[path[-1]] = value
    result = evaluate(raw)
    assert not result["feedback_window_ok"]
    assert_no_authority(result)


@pytest.mark.parametrize("field", ["raw_interval", "motor_flags", "velocities", "positions",
                                   "cache_instance", "max_sample_age_s"])
def test_required_missing_fields_are_not_invented(field):
    raw, _, _ = capture()
    del raw[field]
    assert not evaluate(raw)["feedback_window_ok"]


def test_explicit_budgets_and_current_clock_cannot_relax_health_or_fill_axes():
    raw, _, _ = capture()
    for budget in (None, True, 0., -1., float("nan")):
        assert not evaluate(raw, q_span_budget_rad=budget)["feedback_window_ok"]
    for speed in (True, 0., -.1, .250001, float("inf")):
        limits = {name: .075 for name in UPPER_JOINTS}; limits[AXIS] = speed
        assert not evaluate(raw, raw_speed_limits=limits)["feedback_window_ok"]
    assert not evaluate(raw, raw_speed_limits={AXIS: .075})["feedback_window_ok"]
    assert not evaluate(raw, now_monotonic=104.)["feedback_window_ok"]
    assert not evaluate(raw, now_monotonic=100.)["feedback_window_ok"]


def test_exact_budget_boundary_and_output_are_detached():
    raw, _, _ = capture(q=lambda t, i: .001 if i % 2 else 0., dq=lambda t, i: -.075)
    result = evaluate(raw)
    assert result["feedback_window_ok"]
    result["joints"][AXIS]["reasons"].append("external")
    result["window"]["first_sequence"] = -1
    assert evaluate(raw)["feedback_window_ok"]
