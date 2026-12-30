# Source: G1D_Grasp_Project/onboard/trajectory_bridge/g1_d_trajectory_bridge/shoulder_support_transfer.py
# Copied for reuse without importing or editing the old project. Local adaptation:
# explicit raw-speed budget; the historical 0.03 rad/s default is preserved.
"""Offline shoulder support allocation experiment; NOT a hardware controller.

Transfers a fixed command's proportional support into feedforward without
changing total ideal PD+feedforward torque (unchanged gains and dq target).
It deliberately does not implement trajectory tracking or an emergency stop.
No backend imports this module. Limits are supplied by the offline caller and
are not hardware approvals. A fault latches the last pair for inspection only;
that is not a safe physical response to stale telemetry.
"""
import math


class SupportTransfer:
    def __init__(self, *, kp, held_q, initial_tau, cap_nm, rate_nm_s,
                 lower_q, upper_q, raw_speed_limit_rad_s=.03):
        values = (kp, held_q, initial_tau, cap_nm, rate_nm_s, lower_q, upper_q, raw_speed_limit_rad_s)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('nonfinite transfer configuration')
        if kp <= 0 or cap_nm <= 0 or rate_nm_s <= 0:
            raise ValueError('gain, cap and rate must be positive')
        if type(raw_speed_limit_rad_s) not in (float, int) or not 0 < raw_speed_limit_rad_s <= .25:
            raise ValueError('explicit raw speed bound must be positive and within production guard')
        self.raw_speed_limit = raw_speed_limit_rad_s
        if not lower_q < upper_q or not lower_q <= held_q <= upper_q:
            raise ValueError('invalid position limits or initial command')
        if abs(initial_tau) > cap_nm:
            raise ValueError('initial support exceeds cap')
        self.kp, self.anchor_q, self.initial_tau = kp, held_q, initial_tau
        self.cap, self.rate = cap_nm, rate_nm_s
        self.lower, self.upper = lower_q, upper_q
        self.q, self.tau, self.fault = held_q, initial_tau, None

    def snapshot(self):
        return dict(q_cmd=self.q, tau_nm=self.tau, fault=self.fault,
                    live_compensation_allowed=False)

    def step(self, *, target_nm, dt, age, dq):
        if self.fault is not None:
            return self.snapshot()
        if not all(math.isfinite(v) for v in (target_nm, dt, age, dq)):
            self.fault = 'nonfinite sample'
        elif not 0 < dt <= .1:
            self.fault = 'invalid update interval'
        elif not 0 <= age <= .1:
            self.fault = 'stale or invalid state age'
        elif abs(dq) > self.raw_speed_limit:
            self.fault = 'stationary transfer speed exceeded'
        elif abs(target_nm) > self.cap:
            self.fault = 'requested support exceeds experiment cap'
        if self.fault is not None:
            return self.snapshot()
        delta = max(-self.rate*dt, min(self.rate*dt, target_nm-self.tau))
        proposed_tau = self.tau + delta
        proposed_q = self.anchor_q - (proposed_tau-self.initial_tau)/self.kp
        if not self.lower <= proposed_q <= self.upper:
            self.fault = 'transferred position command exceeds limits'
        else:
            self.q, self.tau = proposed_q, proposed_tau
        return self.snapshot()
