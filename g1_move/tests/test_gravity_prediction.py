"""Only injected numeric candidates; no Pinocchio or hardware dependencies."""
import copy

import pytest

from g1_move.gravity_prediction import CompletePoseGravityProvider
from g1_move.joints import UPPER_JOINTS


CONTEXT = dict(epoch=1, model_revision="test-model", payload_revision="test-empty")


def state():
    return dict(sample_monotonic=10., now_monotonic=10.005,
                positions={n: i*.01 for i, n in enumerate(UPPER_JOINTS)},
                velocities=dict.fromkeys(UPPER_JOINTS, 0.))


class Candidate:
    def __init__(self, effect=None):
        self.calls = []
        self.effect = effect

    def gravity_only(self, positions):
        self.calls.append(dict(positions))
        if self.effect is not None:
            return self.effect(positions)
        return [positions[n]*2. for n in UPPER_JOINTS]


def provider(candidate, ticks=(10.01, 10.02), context=None):
    times = iter(ticks)
    return CompletePoseGravityProvider(candidate, context=CONTEXT if context is None else context,
                                       clock=lambda: next(times))


def test_exact_complete_pose_packet_keeps_original_sample_and_detached_values():
    raw = state()
    original = copy.deepcopy(raw)
    candidate = Candidate()
    packet = provider(candidate)(state=raw, context=CONTEXT)
    assert set(packet) == {"context", "sample_monotonic", "computed_monotonic", "positions",
                           "gravity_nm", "gravity_frame", "backend", "source"}
    assert packet["sample_monotonic"] == 10.
    assert packet["computed_monotonic"] == 10.02
    assert packet["positions"] == raw["positions"] == candidate.calls[0]
    assert packet["gravity_nm"] == {n: raw["positions"][n]*2. for n in UPPER_JOINTS}
    assert packet["gravity_frame"] == "AGV_link"
    assert packet["backend"] == __name__ + ".Candidate.gravity_only"
    assert "not measured torque or verified calibration" in packet["source"]
    assert raw == original
    packet["positions"][UPPER_JOINTS[0]] = 99.
    packet["context"]["epoch"] = 99
    assert raw == original and CONTEXT["epoch"] == 1


def test_context_is_bound_by_copy_and_changes_before_or_during_compute_are_rejected():
    original = dict(CONTEXT)
    candidate = Candidate()
    bound = provider(candidate, context=original)
    original["model_revision"] = "changed after construction"
    assert bound.predict(state(), dict(CONTEXT))["context"] == CONTEXT
    for key, value in (("epoch", 2), ("model_revision", "new-model"),
                       ("payload_revision", "new-load")):
        current = dict(CONTEXT, **{key: value})
        candidate = Candidate()
        with pytest.raises(ValueError, match="context changed"):
            provider(candidate).predict(state(), current)
        assert not candidate.calls
    current = dict(CONTEXT)

    def switch_load(positions):
        current["payload_revision"] = "changed while computing"
        return [0.]*16

    with pytest.raises(ValueError, match="context changed during"):
        provider(Candidate(switch_load)).predict(state(), current)


def test_old_future_slow_and_invalid_numeric_predictions_are_rejected():
    for ticks, count in (((10.11,), 0), ((10.02, 10.11), 1), ((10.02, 10.01), 1),
                         ((9.99,), 0)):
        candidate = Candidate()
        with pytest.raises(ValueError):
            provider(candidate, ticks).predict(state(), CONTEXT)
        assert len(candidate.calls) == count
    for result in ([0.]*15, [float("nan")]+[0.]*15, [float("inf")]+[0.]*15):
        with pytest.raises(ValueError):
            provider(Candidate(lambda positions: result)).predict(state(), CONTEXT)
    raw = state()
    del raw["positions"][UPPER_JOINTS[0]]
    with pytest.raises(ValueError, match="exact declared joint names"):
        provider(Candidate()).predict(raw, CONTEXT)
    with pytest.raises(ValueError, match="within"):
        CompletePoseGravityProvider(Candidate(), context=CONTEXT, max_age_s=.101)
