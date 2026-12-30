"""Offline reference controller for shoulder support lifecycle validation.

NOT wired into DDS or the backend. 'ready'/'holding' describe software gates,
not a certified physical stop. All limits passed here are experiment inputs.
A recovery_required result forbids further reference evolution; the hardware
handover policy is deliberately unresolved and must not be replaced by simply
publishing the last pair forever. No auto ARM, DISARM, or recovery.
"""
import math


def slew(value, target, step):
    if abs(target-value) <= step + 1e-12:
        return target
    return value + max(-step, min(step, target-value))


class SupportLifecycle:
    def __init__(self, *, kp, q_command, tau, torque_cap, torque_rate,
                 reference_rate, lower, upper):
        values=(kp,q_command,tau,torque_cap,torque_rate,reference_rate,lower,upper)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('nonfinite configuration')
        if min(kp,torque_cap,torque_rate,reference_rate)<=0:
            raise ValueError('nonpositive gain or limit')
        if not lower<upper or not lower<=q_command<=upper or abs(tau)>torque_cap:
            raise ValueError('initial command outside limits')
        self.kp,self.cap,self.tau_rate,self.q_rate=kp,torque_cap,torque_rate,reference_rate
        self.lower,self.upper=lower,upper
        self.q_command,self.tau=q_command,tau
        self.reference=q_command
        self.target=q_command
        self.support=tau
        self.invariant=kp*q_command+tau
        self.phase='disabled'
        self.reason=None
        self.stable=0.
        self.elapsed=0.

    def snapshot(self):
        return dict(phase=self.phase,reason=self.reason,q_command=self.q_command,
                    tau_nm=self.tau,reference=self.reference,
                    live_compensation_allowed=False)

    def _state(self,q,dq,age):
        if not all(math.isfinite(v) for v in (q,dq,age)):
            raise ValueError('nonfinite state')
        if not 0<=age<=.1:
            raise ValueError('state stale or invalid age')
        if not self.lower<=q<=self.upper:
            raise ValueError('measured position outside limits')
        if abs(dq)>.1:
            raise ValueError('hard speed threshold exceeded')

    def _request(self,reference,support):
        if not all(math.isfinite(v) for v in (reference,support)):
            raise ValueError('nonfinite request')
        if not self.lower<=reference<=self.upper or abs(support)>self.cap:
            raise ValueError('request outside limits')

    def prepare(self,*,q_measured,dq,age,support_nm):
        if self.phase!='disabled':raise ValueError('prepare requires disabled')
        self._state(q_measured,dq,age)
        self._request(q_measured,support_nm)
        if abs(dq)>.03:raise ValueError('prepare requires stationary sample')
        transferred=(self.kp*self.q_command+self.tau-support_nm)/self.kp
        if not self.lower<=transferred<=self.upper:
            raise ValueError('transfer exceeds position limits')
        if abs(transferred-q_measured)>.015:
            raise ValueError('support inconsistent with held command and measured position')
        self.invariant=self.kp*self.q_command+self.tau
        self.target,self.support=q_measured,support_nm
        self.phase='preparing';self.elapsed=self.stable=0.

    def track(self,*,reference,support_nm):
        if self.phase not in ('ready','tracking','holding'):
            raise ValueError('tracking requires ready/holding')
        self._request(reference,support_nm)
        self.target,self.support=reference,support_nm
        self.phase='tracking';self.elapsed=self.stable=0.

    def cancel(self,*,q,dq,age):
        if self.phase not in ('ready','tracking','holding'):
            raise ValueError('cancel requires active reference')
        self._state(q,dq,age)
        # Remove proportional drive immediately; preserve the existing
        # feedforward support. Total torque is intentionally NOT preserved.
        # This requires trustworthy support estimation, and is only a stop
        # request: settling still has to be observed.
        self.q_command=self.reference=q
        self.target,self.support=q,self.tau
        self.phase='stopping';self.elapsed=self.stable=0.

    def withdraw(self):
        if self.phase not in ('ready','holding'):
            raise ValueError('withdraw requires stationary ready/holding')
        self.invariant=self.kp*self.q_command+self.tau
        self.support=0.
        self.phase='withdrawing';self.elapsed=self.stable=0.

    def step(self,*,dt,q,dq,age):
        if self.phase in ('disabled','recovery_required'):return self.snapshot()
        try:
            self._state(q,dq,age)
            if not math.isfinite(dt) or not 0<dt<=.1:
                raise ValueError('invalid update interval')
            if self.phase in ('preparing','withdrawing') and abs(dq)>.03:
                raise ValueError('support transfer no longer stationary')
            if self.phase=='stopping' and self.elapsed+dt>8.:
                raise ValueError('stop settling timeout')
            tau=slew(self.tau,self.support,self.tau_rate*dt)
            if self.phase in ('preparing','withdrawing'):
                command=(self.invariant-tau)/self.kp
                reference=command
            else:
                reference=slew(self.reference,self.target,self.q_rate*dt)
                command=reference
            if not self.lower<=command<=self.upper or abs(tau)>self.cap:
                raise ValueError('output outside limits')
            self.q_command,self.tau,self.reference=command,tau,reference
            self.elapsed+=dt
            if self.phase in ('preparing','stopping'):
                settled=(abs(q-self.target)<=.015 and abs(dq)<=.03
                         and abs(tau-self.support)<1e-9
                         and abs(command-self.target)<=.015)
                self.stable=self.stable+dt if settled else 0.
                if self.stable>=.25:
                    if self.phase=='preparing':
                        self.target=command
                    self.phase='ready' if self.phase=='preparing' else 'holding'
            elif self.phase=='withdrawing' and abs(tau)<1e-12:
                self.phase='disabled'
        except ValueError as exc:
            self.phase='recovery_required';self.reason=str(exc)
        return self.snapshot()
