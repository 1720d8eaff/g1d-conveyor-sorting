"""Shadow-only feature observer tests; no transport or hardware imports."""
import json
import math
import unittest
from g1_move.joints import UPPER_JOINTS
from g1_move.motion_observer import MotionObserver, ObserverConfig

LEFT='left_shoulder_roll_joint';RIGHT='right_shoulder_roll_joint'


def state(t, q=0., dq=0., target=0., epoch='a', contact='clear'):
    return dict(sample_monotonic=t,positions={j:q for j in UPPER_JOINTS},
        velocities={j:dq for j in UPPER_JOINTS},commanded_positions={j:target for j in UPPER_JOINTS},
        motor_flags={j:0 for j in UPPER_JOINTS},tick=round(t*1000),
        context=dict(epoch=epoch,mode_machine=5,mode_pr=0,contact_status=contact))


def feed(observer, fn=None, duration=4., step=.025):
    report=None
    for i in range(round(duration/step)+1):
        t=i*step;s=state(t) if fn is None else fn(t)
        report=observer.update(s,now=t+.001)
    return report


class MotionObserverTests(unittest.TestCase):
    def assert_shadow(self,r):
        for item in [r,*r['joints'].values()]:
            self.assertFalse(item['execution_allowed']);self.assertFalse(item['physical_stop_verified']);self.assertFalse(item['compensation_enabled'])
        json.dumps(r,allow_nan=False)

    def test_complete_quiet_features_never_enable_execution(self):
        r=feed(MotionObserver());self.assertEqual(r['joints'][LEFT]['evidence_label'],'encoder_quiet_candidate')
        self.assertEqual(r['joints'][LEFT]['features']['long']['position_span_rad'],0.)
        self.assert_shadow(r)

    def test_quiet_q_biased_velocity_stays_unknown(self):
        r=feed(MotionObserver(),lambda t:state(t,dq=-.003))
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'encoder_quiet_velocity_inconsistent')
        self.assertGreater(abs(r['joints'][LEFT]['features']['long']['integral_dq_minus_q_change_rad']),.008)
        self.assert_shadow(r)

    def test_slow_creep_below_old_span_and_speed_is_motion(self):
        r=feed(MotionObserver(),lambda t:state(t,q=.001*t,dq=.001))
        self.assertLess(r['joints'][LEFT]['features']['long']['position_span_rad'],.005)
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'observed_motion')

    def test_oscillation_with_zero_mean_is_motion(self):
        r=feed(MotionObserver(),lambda t:state(t,q=.004*math.sin(2*math.pi*t),dq=.008*math.pi*math.cos(2*math.pi*t)))
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'observed_motion')

    def test_short_motion_inside_small_overall_span_remains_visible(self):
        def sample(t):
            q=max(0.,.002*(1-abs(t-2.1)/.1))
            return state(t,q=q,dq=0.)
        r=feed(MotionObserver(),sample)
        self.assertLess(r['joints'][LEFT]['features']['long']['position_span_rad'],.005)
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'observed_motion')

    def test_command_motion_with_stuck_encoder_is_not_quiet(self):
        r=feed(MotionObserver(),lambda t:state(t,target=.0001*t))
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'commanded_motion')

    def test_missing_command_flags_epoch_modes_contact_are_unknown(self):
        for missing in ('commanded_positions','motor_flags','epoch','mode_machine','contact_status'):
            def sample(t):
                s=state(t)
                if missing in ('commanded_positions','motor_flags'):s[missing]=None
                else:s['context'].pop(missing)
                return s
            with self.subTest(missing=missing):
                r=feed(MotionObserver(),sample)
                self.assertTrue(r['joints'][LEFT]['evidence_label'].startswith('unknown'))
                self.assert_shadow(r)

    def test_unknown_or_known_contact_is_not_quiet_and_change_resets(self):
        for contact in ('unknown','contact'):
            o=MotionObserver();r=feed(o,lambda t:state(t,contact=contact))
            self.assertEqual(r['joints'][LEFT]['evidence_label'],'unknown_contact')
            r=o.update(state(4.01,contact='clear'),now=4.011)
            self.assertEqual(r['joints'][LEFT]['evidence_label'],'insufficient_history')
            self.assertIn('contact_context_changed',r['reset_reasons'])

    def test_stale_future_time_reversal_gap_and_duplicate_time_reset(self):
        for kind in ('stale','future','reversal','gap','duplicate'):
            o=MotionObserver();feed(o)
            t,now={'stale':(4.01,4.2),'future':(4.1,4.05),'reversal':(3.99,4.01),'gap':(4.1,4.101),'duplicate':(4.,4.01)}[kind]
            with self.subTest(kind=kind):
                r=o.update(state(t),now=now)
                self.assertNotEqual(r['joints'][LEFT]['evidence_label'],'encoder_quiet_candidate')
                self.assertLessEqual(r['joints'][LEFT]['history_samples'],1)
                self.assertTrue(r['reset_reasons'])

    def test_epoch_and_mode_changes_reset(self):
        for kind in ('epoch','mode'):
            o=MotionObserver();feed(o);s=state(4.01)
            if kind=='epoch':s['context']['epoch']='b'
            else:s['context']['mode_machine']=0
            r=o.update(s,now=4.011)
            self.assertNotEqual(r['joints'][LEFT]['evidence_label'],'encoder_quiet_candidate')
            self.assertTrue(r['reset_reasons'])

    def test_one_invalid_axis_does_not_erase_other_axes_history(self):
        for invalid in ('nan','missing_flag','fault'):
            o=MotionObserver();feed(o);s=state(4.01)
            if invalid=='nan':s['positions'][RIGHT]=math.nan
            elif invalid=='missing_flag':s['motor_flags'].pop(RIGHT)
            else:s['motor_flags'][RIGHT]=1
            r=o.update(s,now=4.011)
            self.assertEqual(r['joints'][RIGHT]['evidence_label'],'unknown_data')
            self.assertEqual(r['joints'][LEFT]['evidence_label'],'encoder_quiet_candidate')
            self.assert_shadow(r)

    def test_repeated_ticks_with_changed_values_not_deduplicated(self):
        def sample(t):
            s=state(t);s['tick']=1
            if abs(t-2)<.0001:s['positions'][LEFT]=.00001;s['velocities'][LEFT]=.004
            return s
        r=feed(MotionObserver(),sample)
        self.assertGreater(r['joints'][LEFT]['history_samples'],100)
        self.assertGreater(r['joints'][LEFT]['features']['long']['same_tick_changed_fields_pairs'],0)
        self.assertNotIn('tick_reversal',r['reset_reasons'])

    def test_tick_reversal_and_hidden_command_revision_change_reset(self):
        for kind in ('tick','command'):
            o=MotionObserver()
            def sample(t):
                s=state(t);s['context']['command_revision']=0;return s
            feed(o,sample);s=sample(4.01)
            if kind=='tick':s['tick']=0
            else:s['context']['command_revision']=1
            r=o.update(s,now=4.011)
            self.assertLessEqual(r['joints'][LEFT]['history_samples'],1)
            self.assertNotEqual(r['joints'][LEFT]['evidence_label'],'encoder_quiet_candidate')

    def test_capacity_bound_cannot_fake_three_seconds(self):
        o=MotionObserver(ObserverConfig(max_samples_per_axis=20));r=feed(o)
        self.assertEqual(r['joints'][LEFT]['history_samples'],20)
        self.assertGreater(r['joints'][LEFT]['capacity_evictions'],0)
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'insufficient_history')

    def test_isolated_dq_spike_preserves_q_history_but_is_unknown(self):
        def sample(t):
            s=state(t)
            if abs(t-3)<.0001:s['velocities'][RIGHT]=.04
            return s
        r=feed(MotionObserver(),sample)
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'encoder_quiet_candidate')
        self.assertEqual(r['joints'][RIGHT]['evidence_label'],'encoder_quiet_velocity_inconsistent')
        self.assertGreater(r['joints'][RIGHT]['history_samples'],100)
        self.assert_shadow(r)

    def test_missing_metadata_keeps_features_but_never_becomes_quiet(self):
        def sample(t):
            s=state(t,dq=-.003,contact='unknown')
            s['commanded_positions']=None;s['motor_flags']=None;s['context'].pop('epoch')
            return s
        r=feed(MotionObserver(),sample)
        j=r['joints'][LEFT]
        self.assertTrue(j['features_valid'])
        self.assertFalse(j['required_evidence_complete'])
        self.assertTrue(j['evidence_label'].startswith('unknown'))
        self.assertGreater(j['history_samples'],100)
        self.assertLess(j['features']['long']['integral_dq_minus_q_change_rad'],-.008)
        self.assert_shadow(r)

    def test_metadata_availability_change_resets_once_then_retains_unknown_features(self):
        o=MotionObserver();feed(o)
        for i in range(161):
            t=4.025+i*.025;s=state(t);s['motor_flags']=None
            r=o.update(s,now=t+.001)
            if i==0:
                self.assertEqual(r['joints'][LEFT]['history_samples'],1)
                self.assertIn('metadata_availability_changed',r['joints'][LEFT]['reset_reasons'])
        self.assertTrue(r['joints'][LEFT]['features_valid'])
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'unknown_data')
        self.assertGreater(r['joints'][LEFT]['history_samples'],100)

    def test_silent_full_rate_ingest_preserves_a_spike_for_later_snapshot(self):
        o=MotionObserver()
        for i in range(801):
            t=i*.005;s=state(t)
            if i==600:s['velocities'][LEFT]=.04
            r=o.update(s,now=t+.001,emit=i==800)
            if i<800:self.assertIsNone(r)
        j=r['joints'][LEFT]
        self.assertGreater(j['history_samples'],750)
        self.assertEqual(j['features']['long']['raw_dq_reference_exceedances'],1)
        self.assertEqual(j['evidence_label'],'encoder_quiet_velocity_inconsistent')
        self.assert_shadow(r)

    def test_extreme_finite_values_do_not_emit_infinite_features(self):
        o=MotionObserver();o.update(state(0.,q=1e308,dq=1e308),now=.001,emit=False)
        r=o.update(state(.01,q=-1e308,dq=1e308),now=.011)
        self.assertEqual(r['joints'][LEFT]['evidence_label'],'unknown_data')
        self.assertIn('invalid_derived_numeric',r['joints'][LEFT]['reasons'])
        self.assert_shadow(r)
        s=state(0.);s['sample_monotonic']=-1e308
        r=MotionObserver().update(s,now=1e308)
        self.assert_shadow(r)

    def test_config_is_frozen_and_rejects_invalid_budgets(self):
        c=ObserverConfig()
        with self.assertRaises(Exception):c.max_age_s=10
        with self.assertRaises(ValueError):MotionObserver(ObserverConfig(max_age_s=math.nan))
        with self.assertRaises(ValueError):MotionObserver(ObserverConfig(max_samples_per_axis=1))


if __name__=='__main__':unittest.main()
