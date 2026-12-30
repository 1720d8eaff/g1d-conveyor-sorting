# Source: G1D_Grasp_Project/onboard/trajectory_bridge/g1_d_trajectory_bridge/shoulder_precision.py
# Local adaptations: relative SupportTransfer import and explicit bounded-hold
# preparation speed. Omitted preparation speed retains the original strict gate.
"""Offline shoulder precision candidate. No ROS, DDS, deployment or live enable.

Position remains the nominal reference. Feedforward supplies estimated load;
bounded integral torque handles a small residual. Output limits concern an
ideal PD model, not measured actuator torque. A fault preserves the last pair
for inspection and forbids subsequent updates; it is NOT a physical stop.
"""
from dataclasses import dataclass, fields
import math

from ._legacy_support_transfer import SupportTransfer


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clip(value, lower, upper):
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class PrecisionLimits:
    # All values must be supplied by the offline caller; none are robot defaults.
    q_lower: float
    q_upper: float
    model_lower: float
    model_upper: float
    ff_cap_nm: float
    ff_rate_nm_s: float
    torque_cap_nm: float
    reference_rate_rad_s: float
    integral_cap_nm: float
    integral_rate_nm_s: float
    integral_speed_rad_s: float
    hard_speed_rad_s: float
    max_age_s: float
    max_dt_s: float
    error_tolerance_rad: float
    settle_time_s: float

    def validate(self):
        if not all(_finite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError('limits must be finite numbers, not booleans')
        if not self.q_lower <= self.model_lower < self.model_upper <= self.q_upper:
            raise ValueError('model domain must lie inside position limits')
        for f in fields(self):
            if f.name not in ('q_lower', 'q_upper', 'model_lower', 'model_upper'):
                if getattr(self, f.name) <= 0:
                    raise ValueError(f'{f.name} must be positive')
        if self.integral_speed_rad_s > self.hard_speed_rad_s:
            raise ValueError('integration speed exceeds hard speed limit')
        if self.max_age_s > .1 or self.max_dt_s > .1:
            raise ValueError('transfer permits state age and interval at most 0.1 s')


class ShoulderPrecision:
    def __init__(self, *, kp, kd, ki, limits, support_curve, posture_id,
                 initial_q_cmd, initial_tau):
        limits.validate()
        if not all(_finite(v) for v in (kp, kd, ki, initial_q_cmd, initial_tau)):
            raise ValueError('nonfinite gain or initial command')
        if kp <= 0 or kd < 0 or ki < 0:
            raise ValueError('invalid gains')
        if not limits.q_lower <= initial_q_cmd <= limits.q_upper:
            raise ValueError('initial position command outside limits')
        if abs(initial_tau) > limits.ff_cap_nm:
            raise ValueError('initial feedforward outside limits')
        if not callable(support_curve) or not isinstance(posture_id, str) or not posture_id.strip():
            raise ValueError('a support curve and a declared fixed posture are required')
        self.kp, self.kd, self.ki, self.limits = kp, kd, ki, limits
        self.curve, self.posture_id = support_curve, posture_id
        self.q_cmd, self.tau_nm = float(initial_q_cmd), float(initial_tau)
        self.nominal_target = None
        self.integral_nm = 0.
        self.phase, self.fault = 'disabled', None
        self.ideal_torque_nm = None
        self._stable_s = 0.
        self._transfer = None
        self._transfer_target = None

    def snapshot(self):
        return dict(q_cmd=self.q_cmd, tau_nm=self.tau_nm,
                    nominal_target=self.nominal_target, integral_nm=self.integral_nm,
                    ideal_torque_nm=self.ideal_torque_nm, phase=self.phase, fault=self.fault,
                    command_update_allowed=self.phase not in ('disabled', 'recovery_required'),
                    live_execution_allowed=False)

    def _fail(self, reason):
        self.phase, self.fault = 'recovery_required', str(reason)
        return self.snapshot()

    def _state_ok(self, q, dq, age, posture_id):
        if not all(_finite(v) for v in (q, dq, age)):
            self._fail('nonfinite state')
        elif posture_id != self.posture_id:
            self._fail('declared posture changed')
        elif not 0 <= age <= self.limits.max_age_s:
            self._fail('stale or invalid state age')
        elif not self.limits.model_lower <= q <= self.limits.model_upper:
            self._fail('measured angle outside identified domain')
        elif abs(dq) > self.limits.hard_speed_rad_s:
            self._fail('hard speed limit exceeded')
        return self.fault is None

    def _support(self, q):
        try:
            value = self.curve(q)
            if not _finite(value):
                raise ValueError('nonfinite support prediction')
            return float(value)
        except Exception as exc:
            self._fail(f'invalid support prediction: {exc}')
            return None

    def prepare(self, *, q, dq, age, posture_id, transfer_raw_speed_limit_rad_s=None):
        if self.phase != 'disabled':
            raise RuntimeError('preparation is only allowed once on a fresh candidate')
        if not self._state_ok(q, dq, age, posture_id):
            return self.snapshot()
        transfer_speed = (min(.03, self.limits.integral_speed_rad_s)
                          if transfer_raw_speed_limit_rad_s is None else transfer_raw_speed_limit_rad_s)
        if not _finite(transfer_speed) or not 0 < transfer_speed <= min(.25, self.limits.hard_speed_rad_s):
            return self._fail('invalid explicit support transfer raw speed limit')
        if abs(dq) > transfer_speed:
            return self._fail('preparation requires a stationary hold')
        model = self._support(q)
        if model is None:
            return self.snapshot()
        required = self.tau_nm + self.kp*(self.q_cmd - q)
        initial_i = required - model
        total = required - self.kd*dq
        if not all(_finite(v) for v in (required, initial_i, total)):
            return self._fail('support arithmetic overflow')
        if abs(required) > self.limits.ff_cap_nm:
            return self._fail('existing support cannot fit feedforward cap')
        if abs(initial_i) > self.limits.integral_cap_nm:
            return self._fail('model mismatch exceeds residual integral budget')
        if abs(total) > self.limits.torque_cap_nm:
            return self._fail('existing ideal torque exceeds limit')
        self._transfer = SupportTransfer(
            kp=self.kp, held_q=self.q_cmd, initial_tau=self.tau_nm,
            cap_nm=self.limits.ff_cap_nm,
            rate_nm_s=min(self.limits.ff_rate_nm_s,
                          self.kp*self.limits.reference_rate_rad_s),
            lower_q=self.limits.q_lower, upper_q=self.limits.q_upper,
            raw_speed_limit_rad_s=transfer_speed)
        self._transfer_target = required
        self.nominal_target, self.integral_nm = float(q), initial_i
        self.phase, self.ideal_torque_nm = 'preparing', total
        return self.snapshot()

    def set_target(self, q):
        if self.phase not in ('ready', 'tracking', 'holding'):
            raise RuntimeError('candidate must complete support transfer first')
        if not _finite(q) or not self.limits.model_lower <= q <= self.limits.model_upper:
            raise ValueError('nominal target outside identified domain')
        self.nominal_target = float(q)
        self.phase, self._stable_s = 'tracking', 0.
        return self.snapshot()

    def cancel(self, reason='offline candidate cancelled'):
        if self.fault is None:
            return self._fail(reason)
        return self.snapshot()

    def step(self, *, q, dq, age, dt, posture_id):
        if self.phase in ('disabled', 'recovery_required'):
            return self.snapshot()
        if not self._state_ok(q, dq, age, posture_id):
            return self.snapshot()
        if not _finite(dt) or not 0 < dt <= self.limits.max_dt_s:
            return self._fail('invalid update interval')
        if self.phase == 'preparing':
            return self._step_transfer(q, dq, age, dt)
        return self._step_tracking(q, dq, dt)

    def _step_transfer(self, q, dq, age, dt):
        proposal = self._transfer.step(target_nm=self._transfer_target, dt=dt, age=age, dq=dq)
        if proposal['fault']:
            return self._fail(proposal['fault'])
        total = self.kp*(proposal['q_cmd'] - q) - self.kd*dq + proposal['tau_nm']
        if not _finite(total) or abs(total) > self.limits.torque_cap_nm:
            return self._fail('ideal transfer torque exceeds limit')
        self.q_cmd, self.tau_nm = proposal['q_cmd'], proposal['tau_nm']
        self.ideal_torque_nm = total
        complete = abs(self.tau_nm - self._transfer_target) < 1e-10
        self._stable_s = self._stable_s + dt if complete and self._settled(q, dq) else 0.
        if self._stable_s + 1e-12 >= self.limits.settle_time_s:
            self.phase, self._stable_s = 'ready', 0.
        return self.snapshot()

    def _settled(self, q, dq):
        return (abs(self.nominal_target - q) <= self.limits.error_tolerance_rad
                and abs(dq) <= self.limits.integral_speed_rad_s)

    def _step_tracking(self, q, dq, dt):
        model = self._support(q)
        if model is None:
            return self.snapshot()
        lim = self.limits
        q_ref = self.q_cmd + _clip(self.nominal_target - self.q_cmd,
                                  -lim.reference_rate_rad_s*dt, lim.reference_rate_rad_s*dt)
        pd = self.kp*(q_ref - q) - self.kd*dq  # desired dq remains zero
        lower = max(-lim.ff_cap_nm, -lim.torque_cap_nm-pd,
                    self.tau_nm-lim.ff_rate_nm_s*dt)
        upper = min(lim.ff_cap_nm, lim.torque_cap_nm-pd,
                    self.tau_nm+lim.ff_rate_nm_s*dt)
        if not all(_finite(v) for v in (q_ref, pd, lower, upper)):
            return self._fail('command arithmetic overflow')
        if lower > upper:
            return self._fail('torque and feedforward slew limits cannot both be met')
        integral = self.integral_nm
        reference_arrived = abs(q_ref - self.nominal_target) < 1e-12
        if reference_arrived and abs(dq) <= lim.integral_speed_rad_s:
            delta = self.ki*(self.nominal_target - q)*dt
            if not _finite(delta):
                return self._fail('integral arithmetic overflow')
            integral = _clip(integral + _clip(delta, -lim.integral_rate_nm_s*dt,
                                             lim.integral_rate_nm_s*dt),
                             -lim.integral_cap_nm, lim.integral_cap_nm)
            change = integral - self.integral_nm
            # Freeze outward accumulation at every actuator/rate limit; allow unwind.
            if (change > 0 and model+integral > upper) or (change < 0 and model+integral < lower):
                integral = self.integral_nm
        wanted = model + integral
        if not _finite(wanted):
            return self._fail('feedforward arithmetic overflow')
        tau = _clip(wanted, lower, upper)
        self.q_cmd, self.tau_nm, self.integral_nm = q_ref, tau, integral
        self.ideal_torque_nm = pd + tau
        settled = reference_arrived and self._settled(q, dq)
        self._stable_s = self._stable_s + dt if settled else 0.
        self.phase = ('holding' if self._stable_s + 1e-12 >= lim.settle_time_s else 'tracking')
        return self.snapshot()
