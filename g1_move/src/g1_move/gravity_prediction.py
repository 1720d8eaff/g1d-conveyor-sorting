"""Bind an injected dynamics candidate to one complete measured pose.

No dynamics library, transport or robot service is imported here. The candidate
owns its fixed model/load/station and exposes ``gravity_only(positions)`` in
UPPER_JOINTS order. A packet is a model prediction, not measured torque or a
calibration claim. Replace the provider when that candidate context changes.
"""
import time

from .joints import UPPER_JOINTS
from .support_transfer import _context, _names, _number


class CompletePoseGravityProvider:
    """Compute a fresh eight-field packet in the caller's monotonic clock.

    The caller must pass a stable raw-state snapshot and use an evaluation time
    after this call when validating the packet. This class never rewrites the
    raw sample timestamp or mutates that snapshot.
    """

    def __init__(self, candidate, *, context, clock=time.monotonic, max_age_s=.1):
        if not callable(getattr(candidate, "gravity_only", None)):
            raise ValueError("candidate requires gravity_only(positions)")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self._candidate = candidate
        self._context = _context(context)
        self._clock = clock
        self.max_age_s = _number(max_age_s, "max_age_s")
        if not 0. < self.max_age_s <= .1:
            raise ValueError("prediction age must be within (0, 0.1] seconds")
        kind = type(candidate)
        self.backend = kind.__module__ + "." + kind.__qualname__ + ".gravity_only"

    def predict(self, state, context):
        if _context(context) != self._context:
            raise ValueError("gravity model/payload/session context changed")
        if not isinstance(state, dict):
            raise ValueError("gravity requires a raw-state mapping")
        sample = _number(state["sample_monotonic"], "sample_monotonic")
        evaluated = _number(state["now_monotonic"], "now_monotonic")
        started = _number(self._clock(), "gravity start time")
        if sample < 0. or not sample <= evaluated <= started:
            raise ValueError("gravity state receipt/evaluation time is invalid")
        if not 0. <= started - sample <= self.max_age_s:
            raise ValueError("gravity state is stale before computation")
        _names(state["positions"], UPPER_JOINTS, "gravity positions")
        positions = {n: _number(state["positions"][n], n + " position") for n in UPPER_JOINTS}
        values = list(self._candidate.gravity_only(dict(positions)))
        if len(values) != len(UPPER_JOINTS):
            raise ValueError("gravity result must contain exactly 16 torques")
        gravity = {n: _number(v, n + " gravity torque") for n, v in zip(UPPER_JOINTS, values)}
        computed = _number(self._clock(), "gravity computation time")
        if computed < started or not 0. <= computed - sample <= self.max_age_s:
            raise ValueError("gravity computation exceeded state freshness or clock regressed")
        if _context(context) != self._context:
            raise ValueError("gravity model/payload/session context changed during computation")
        return dict(context=dict(self._context), sample_monotonic=sample,
                    computed_monotonic=computed, positions=positions, gravity_nm=gravity,
                    gravity_frame="AGV_link", backend=self.backend,
                    source="same-process candidate prediction; not measured torque or verified calibration")

    def __call__(self, *, state, context):
        return self.predict(state, context)
