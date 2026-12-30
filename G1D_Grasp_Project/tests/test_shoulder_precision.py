"""Pure controller checks; all limits below are synthetic, not robot settings."""
import dataclasses
import math
import unittest

from onboard.trajectory_bridge.g1_d_trajectory_bridge.shoulder_precision import (
    PrecisionLimits, ShoulderPrecision,
)


def make_controller(**overrides):
    limits = PrecisionLimits(
        q_lower=-.2, q_upper=1.5, model_lower=0., model_upper=1.3,
        ff_cap_nm=12., ff_rate_nm_s=10., torque_cap_nm=20.,
        reference_rate_rad_s=.1, integral_cap_nm=2., integral_rate_nm_s=.5,
        integral_speed_rad_s=.03, hard_speed_rad_s=.3,
        max_age_s=.1, max_dt_s=.1, error_tolerance_rad=.005, settle_time_s=.05,
    )
    options = dict(kp=40., kd=1., ki=2., limits=limits,
                   support_curve=lambda q: 8., posture_id='synthetic-fixed',
                   initial_q_cmd=.9, initial_tau=0.)
    options.update(overrides)
    return ShoulderPrecision(**options)


def tick(c, **overrides):
    args = dict(q=.7, dq=0., age=0., dt=.01, posture_id='synthetic-fixed')
    args.update(overrides)
    return c.step(**args)


def ready(c):
    c.prepare(q=.7, dq=0., age=0., posture_id='synthetic-fixed')
    for _ in range(400):
        result = tick(c)
        if result['phase'] == 'ready':
            return result
    raise AssertionError(result)


class PrecisionTests(unittest.TestCase):
    def test_transfer_keeps_support_and_recovers_nominal_reference(self):
        c = make_controller()
        self.assertFalse(c.snapshot()['command_update_allowed'])
        c.prepare(q=.7, dq=0., age=0., posture_id='synthetic-fixed')
        previous = c.snapshot()
        for _ in range(400):
            s = tick(c)
            self.assertAlmostEqual(40*s['q_cmd'] + s['tau_nm'], 36., places=10)
            self.assertLessEqual(abs(s['q_cmd'] - previous['q_cmd']), .001000001)
            self.assertLessEqual(abs(s['tau_nm'] - previous['tau_nm']), .100000001)
            self.assertFalse(s['live_execution_allowed'])
            previous = s
            if s['phase'] == 'ready':
                break
        self.assertEqual(s['phase'], 'ready')
        self.assertAlmostEqual(s['q_cmd'], .7)
        self.assertAlmostEqual(s['tau_nm'], 8.)
        self.assertAlmostEqual(s['nominal_target'], .7)

    def test_target_reference_rate_and_integral_waits_for_reference(self):
        c = make_controller()
        ready(c)
        c.set_target(.8)
        previous = .7
        for _ in range(80):
            s = tick(c)
            self.assertLessEqual(s['q_cmd'] - previous, .001000001)
            self.assertLessEqual(s['q_cmd'], .8)
            self.assertAlmostEqual(s['integral_nm'], 0.)
            self.assertEqual(s['nominal_target'], .8)
            previous = s['q_cmd']
        for _ in range(250):
            s = tick(c)
        self.assertAlmostEqual(s['q_cmd'], .8)
        self.assertGreater(s['integral_nm'], 0.)
        self.assertEqual(s['phase'], 'tracking')

    def test_holding_depends_on_measured_goal_not_command(self):
        c = make_controller()
        ready(c)
        c.set_target(.8)
        for _ in range(200):
            s = tick(c)
        self.assertNotEqual(s['phase'], 'holding')
        for _ in range(10):
            s = tick(c, q=.8)
        self.assertEqual(s['phase'], 'holding')

    def test_saturation_freezes_integral_and_allows_unwinding(self):
        base = make_controller()
        c = make_controller(limits=dataclasses.replace(base.limits, ff_cap_nm=8.05))
        ready(c)
        c.set_target(.8)
        for _ in range(2000):
            s = tick(c)
            self.assertLessEqual(s['tau_nm'], 8.05)
            self.assertLessEqual(s['integral_nm'], .05000001)
        before = s['integral_nm']
        s = tick(c, q=.81)
        self.assertLess(s['integral_nm'], before)

    def test_integral_rate_cap_and_motion_freeze(self):
        c = make_controller()
        ready(c)
        c.set_target(.8)
        for _ in range(110):
            tick(c)
        before = c.snapshot()['integral_nm']
        s = tick(c, dq=.04)
        self.assertEqual(s['integral_nm'], before)
        for _ in range(3000):
            prev = s['integral_nm']
            s = tick(c)
            self.assertLessEqual(abs(s['integral_nm']-prev), .00500001)
        self.assertAlmostEqual(s['integral_nm'], 2.)

    def test_negative_saturation_freezes_and_unwinds(self):
        base = make_controller()
        limits = dataclasses.replace(base.limits, q_lower=-1.5, q_upper=.2,
                                     model_lower=-1.3, model_upper=0., ff_cap_nm=8.05)
        c = make_controller(limits=limits, support_curve=lambda q: -8., initial_q_cmd=-.9)
        c.prepare(q=-.7, dq=0., age=0., posture_id='synthetic-fixed')
        for _ in range(400):
            s = tick(c, q=-.7)
            if s['phase'] == 'ready':
                break
        self.assertEqual(s['phase'], 'ready')
        c.set_target(-.8)
        for _ in range(2000):
            s = tick(c, q=-.7)
            self.assertGreaterEqual(s['tau_nm'], -8.05)
            self.assertGreaterEqual(s['integral_nm'], -.05000001)
        before = s['integral_nm']
        self.assertLess(before, 0.)
        self.assertGreater(tick(c, q=-.81)['integral_nm'], before)

    def test_total_torque_cap_with_feasible_output_freezes_outward_integral(self):
        base = make_controller()
        c = make_controller(limits=dataclasses.replace(base.limits, torque_cap_nm=9.))
        ready(c)
        before = c.snapshot()
        s = tick(c, q=.674)
        self.assertTrue(s['command_update_allowed'])
        self.assertAlmostEqual(s['ideal_torque_nm'], 9.)
        self.assertAlmostEqual(s['tau_nm'], 7.96)
        self.assertEqual(s['integral_nm'], before['integral_nm'])
        self.assertAlmostEqual(tick(c)['tau_nm'], 8.)

    def test_incompatible_rate_and_total_torque_limits_latch_without_update(self):
        base = make_controller()
        c = make_controller(limits=dataclasses.replace(base.limits, torque_cap_nm=9.))
        ready(c)
        old = c.snapshot()
        s = tick(c, q=.6)
        self.assertEqual(s['phase'], 'recovery_required')
        self.assertEqual((s['q_cmd'], s['tau_nm']), (old['q_cmd'], old['tau_nm']))
        self.assertFalse(s['command_update_allowed'])
        self.assertEqual(tick(c), s)

    def test_model_jump_is_slewed_and_nominal_stays_fixed(self):
        curve = {'nm': 8.}
        c = make_controller(support_curve=lambda q: curve['nm'])
        ready(c)
        curve['nm'] = 10.
        before = c.snapshot()
        s = tick(c)
        self.assertAlmostEqual(s['tau_nm'] - before['tau_nm'], .1)
        self.assertEqual(s['q_cmd'], before['q_cmd'])

    def test_bad_state_and_cancel_latch_last_pair(self):
        bad = [dict(q=math.nan), dict(dq=math.inf), dict(dq=.31),
               dict(age=-.01), dict(age=.101), dict(dt=0), dict(dt=.101),
               dict(q=1.4), dict(posture_id='changed'), dict(q=True)]
        for values in bad:
            with self.subTest(values=values):
                c = make_controller()
                ready(c)
                old = c.snapshot()
                s = tick(c, **values)
                self.assertEqual(s['phase'], 'recovery_required')
                self.assertFalse(s['command_update_allowed'])
                self.assertEqual((s['q_cmd'], s['tau_nm']), (old['q_cmd'], old['tau_nm']))
                self.assertEqual(tick(c), s)
        c = make_controller()
        ready(c)
        s = c.cancel('operator cancelled offline test')
        self.assertEqual(tick(c), s)
        with self.assertRaises(RuntimeError):
            c.set_target(.8)

    def test_bad_model_output_faults(self):
        value = {'nm': 8.}
        c = make_controller(support_curve=lambda q: value['nm'])
        ready(c)
        value['nm'] = math.nan
        self.assertFalse(tick(c)['command_update_allowed'])

    def test_rejected_target_preserves_reference_and_integral(self):
        c = make_controller()
        ready(c)
        old = c.snapshot()
        for target in (1.4, -.01, math.nan, True):
            with self.assertRaises(ValueError):
                c.set_target(target)
            self.assertEqual(c.snapshot(), old)

    def test_initial_model_mismatch_and_motion_reject_preparation(self):
        c = make_controller(support_curve=lambda q: 4.)
        s = c.prepare(q=.7, dq=0., age=0., posture_id='synthetic-fixed')
        self.assertFalse(s['command_update_allowed'])
        self.assertEqual(s['phase'], 'recovery_required')
        c = make_controller()
        s = c.prepare(q=.7, dq=.04, age=0., posture_id='synthetic-fixed')
        self.assertFalse(s['command_update_allowed'])

    def test_invalid_configuration_rejected(self):
        base = make_controller()
        for change in (dict(kp=0), dict(kd=-1), dict(ki=math.nan),
                       dict(initial_q_cmd=2), dict(initial_tau=13),
                       dict(posture_id=''), dict(ki=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                make_controller(**change)
        for field, value in [('ff_cap_nm', 0), ('max_age_s', .2),
                             ('model_upper', 2), ('settle_time_s', -1),
                             ('q_lower', math.nan), ('max_dt_s', True)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                make_controller(limits=dataclasses.replace(base.limits, **{field: value}))
