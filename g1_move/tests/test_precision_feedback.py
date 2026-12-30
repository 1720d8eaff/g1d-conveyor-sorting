"""In-process tests only: no SDK imports, subscriber or hardware endpoints."""
import ast
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from typing import List, Tuple

from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.precision_feedback import make_precision_cache_class, RAW_HISTORY_CAPACITY


class OriginalCacheFacade:
    """The original lock/event/storage contract, without SDK dependencies."""
    def __init__(self):
        self._lock = threading.Lock()
        self._received = threading.Event()
        self._q = []
        self._dq = []
        self._mode_machine = -1
        self._mode_pr = -1
        self._receive_time = 0.0

    def wait(self, timeout):
        return self._received.wait(timeout)


class Clock:
    def __init__(self): self.now = 100.0
    def __call__(self): return self.now


def message(q=0., dq=0., tick=100000):
    return SimpleNamespace(motor_state=[SimpleNamespace(q=q, dq=dq, motorstate=0)
        for _ in range(35)], mode_machine=5, mode_pr=0, tick=tick)


class PrecisionFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.cache = make_precision_cache_class(OriginalCacheFacade, clock=self.clock)()

    def push(self, offset, msg=None):
        self.clock.now = 100. + offset
        self.cache.callback(msg if msg is not None else message(tick=100000+round(offset*1000)))
        return self.cache.precision_snapshot()

    def fill(self):
        for k in range(151): self.push(k * .02)
        return self.cache.precision_snapshot()

    def assert_denied(self, result):
        for field in ('execution_allowed', 'physical_stop_verified', 'compensation_enabled',
                      'command_history_verified', 'owner_epoch_verified'):
            self.assertIs(result[field], False)
        json.dumps(result, allow_nan=False)

    def test_ready_raw_window_is_evidence_only_and_legacy_tuple_compatible(self):
        self.assertFalse(self.cache.wait(0))
        result = self.fill()
        self.assertTrue(self.cache.wait(0))
        self.assertTrue(result['valid'])
        self.assertTrue(result['raw_static']['qualified'])
        self.assertEqual(result['raw_static']['samples'], 151)
        self.assertEqual(result['raw_static']['continuous_duration_s'], 3.)
        self.assertEqual(result['sample_sequence'], 151)
        q, dq, machine, mode, age = self.cache.snapshot()
        self.assertEqual((len(q), len(dq), machine, mode, age), (35, 35, 5, 0, 0.))
        self.assertEqual(list(result['positions']), UPPER_JOINTS)
        self.assert_denied(result)

    def test_duration_does_not_accumulate_from_polling(self):
        self.push(0)
        for k in range(1, 10):
            result = self.cache.precision_snapshot(now=100+k*.01)
            self.assertEqual(result['raw_static']['continuous_duration_s'], 0.)
            self.assertEqual(result['sample_sequence'], 1)
            self.assertFalse(result['raw_static']['qualified'])

    def test_raw_spike_between_monitor_polls_resets_even_after_recovery(self):
        ready = self.fill()
        self.clock.now = 103.01
        msg = message(tick=103010)
        msg.motor_state[MOTOR_INDICES[UPPER_JOINTS[-1]]].dq = .0300001
        self.cache.callback(msg)  # No monitor read at this sample.
        result = self.push(3.02)
        self.assertTrue(result['valid'])
        self.assertFalse(result['raw_static']['qualified'])
        self.assertEqual(result['raw_static']['stationary_since_monotonic'], 103.02)
        self.assertGreater(result['raw_static']['violation_generation'], ready['raw_static']['violation_generation'])
        self.assertEqual(result['invalid_generation'], ready['invalid_generation'])
        self.assertEqual(result['raw_static']['continuous_duration_s'], 0.)

    def test_abs_dq_exact_boundary_and_every_upper_axis(self):
        for name, index in MOTOR_INDICES.items():
            with self.subTest(name=name):
                msg = message(dq=.03)
                self.cache = make_precision_cache_class(OriginalCacheFacade, clock=self.clock)()
                self.assertTrue(self.push(0, msg)['raw_static']['valid'])
                msg.motor_state[index].dq = -.0300001
                self.assertFalse(self.push(.01, msg)['raw_static']['valid'])
        # Uncontrolled slots are copied and finite, not included in 16-axis speed AND.
        msg = message(); msg.motor_state[0].dq = 1.
        self.cache = make_precision_cache_class(OriginalCacheFacade, clock=self.clock)()
        self.assertTrue(self.push(0, msg)['raw_static']['valid'])

    def test_missing_flag_never_becomes_zero_and_invalid_generation_survives(self):
        ready = self.fill()
        msg = message(tick=103010)
        del msg.motor_state[16].motorstate
        self.clock.now = 103.01; self.cache.callback(msg)
        result = self.cache.precision_snapshot()
        self.assertIsNone(result['motor_flags']['left_shoulder_roll_joint'])
        self.assertFalse(result['valid'])
        self.assertFalse(result['raw_static']['qualified'])
        recovered = self.push(3.02)
        self.assertGreater(recovered['invalid_generation'], ready['invalid_generation'])
        self.assertFalse(recovered['raw_static']['qualified'])
        self.assertEqual(recovered['health']['invalid_callbacks'], 1)

    def test_fault_mode_and_missing_tick_cannot_hide_between_reads(self):
        for defect in ('flag', 'machine', 'pr', 'tick'):
            with self.subTest(defect=defect):
                self.setUp(); ready = self.fill(); msg = message(tick=103010)
                if defect == 'flag': msg.motor_state[28].motorstate = 1
                elif defect == 'machine': msg.mode_machine = 0
                elif defect == 'pr': msg.mode_pr = 1
                else: del msg.tick
                self.clock.now = 103.01; self.cache.callback(msg)
                recovered = self.push(3.02)
                self.assertGreater(recovered['invalid_generation'], ready['invalid_generation'])
                self.assertFalse(recovered['raw_static']['qualified'])
                self.assertTrue(recovered['valid'])

    def test_repeated_tick_retains_changed_values_and_raw_spike(self):
        first = self.push(0, message(tick=7))
        msg = message(q=.001, tick=7); msg.motor_state[16].dq = .04
        result = self.push(.01, msg)
        self.assertTrue(result['valid'])
        self.assertEqual(result['sample_sequence'], first['sample_sequence']+1)
        self.assertEqual(result['positions']['left_shoulder_roll_joint'], .001)
        self.assertEqual(result['health']['repeated_tick_callbacks'], 1)
        self.assertFalse(result['raw_static']['valid'])

    def test_tick_regression_requires_new_cache_not_inferred_rollover(self):
        self.push(0, message(tick=100))
        result = self.push(.01, message(tick=5))
        self.assertFalse(result['valid'])
        self.assertIn('tick_regression_requires_new_cache_epoch', result['reasons'])
        self.assertFalse(self.push(.02, message(tick=6))['valid'])
        caught_up = self.push(.03, message(tick=101))
        self.assertFalse(caught_up['valid'])
        self.assertFalse(caught_up['raw_static']['valid'])
        self.assertEqual(caught_up['cache_instance'], result['cache_instance'])
        self.assertIn('tick_regression_requires_new_cache_epoch', caught_up['reasons'])
        new = make_precision_cache_class(OriginalCacheFacade, clock=self.clock)()
        self.assertNotEqual(new.precision_snapshot()['cache_instance'], result['cache_instance'])
        new.callback(message(tick=6))
        self.assertTrue(new.precision_snapshot()['valid'])

    def test_gap_duplicate_or_reversed_receipt_resets(self):
        for offset, reason in ((3.06, 'raw_receive_gap'), (3., 'receive_time_not_strictly_increasing'),
                               (2.99, 'receive_time_not_strictly_increasing')):
            with self.subTest(offset=offset):
                self.setUp(); ready = self.fill(); result = self.push(offset, message(tick=103000))
                self.assertFalse(result['valid'])
                self.assertIn(reason, result['reasons'])
                self.assertFalse(result['raw_static']['qualified'])
                self.assertGreater(result['invalid_generation'], ready['invalid_generation'])

    def test_stale_read_clears_window_once_and_cannot_recover_old_sample(self):
        ready = self.fill()
        result = self.cache.precision_snapshot(now=103.11)
        self.assertFalse(result['valid'])
        generation = result['invalid_generation']
        self.assertGreater(generation, ready['invalid_generation'])
        self.assertIsNone(result['raw_static']['stationary_since_monotonic'])
        self.assertEqual(self.cache.precision_snapshot(now=103.12)['invalid_generation'], generation)
        self.assertFalse(self.cache.precision_snapshot(now=103.)['valid'])
        result = self.push(3.02)
        self.assertTrue(result['valid'])
        self.assertFalse(result['raw_static']['qualified'])

    def test_invalid_and_future_read_clock_cannot_qualify(self):
        for now in (math.nan, 102.99, 10**1000):
            with self.subTest(now_type=type(now).__name__):
                self.setUp(); self.fill()
                self.assertFalse(self.cache.precision_snapshot(now=now)['valid'])
                self.assertFalse(self.cache.precision_snapshot(now=103.)['raw_static']['qualified'])

    def test_bad_message_invalidates_legacy_and_precision_no_old_good_sample(self):
        for defect in ('none', 'short', 'nan', 'huge', 'string', 'badmode'):
            with self.subTest(defect=defect):
                self.setUp(); self.fill(); msg = message(tick=103010)
                if defect == 'none': msg = None
                elif defect == 'short': msg.motor_state.pop()
                elif defect == 'nan': msg.motor_state[16].q = math.nan
                elif defect == 'huge': msg.motor_state[16].q = 10**1000
                elif defect == 'string': msg.motor_state[16].dq = '0'
                else: msg.mode_machine = '5'
                result = self.push(3.01, msg) if msg is not None else None
                if defect == 'none':
                    self.clock.now = 103.01; self.cache.callback(None); result = self.cache.precision_snapshot()
                self.assertFalse(result['valid'])
                self.assertEqual(self.cache.snapshot()[0], [])
                self.assertFalse(result['raw_static']['qualified'])
                self.assert_denied(result)

    def test_snapshot_copies_cannot_mutate_internal_state(self):
        self.fill(); result = self.cache.precision_snapshot()
        result['positions'][UPPER_JOINTS[0]] = 50
        result['raw_slots']['q'][12] = 50
        result['health']['last_invalid_reasons'].append('external')
        q = self.cache.snapshot()[0]; q[12] = 50
        next_result = self.cache.precision_snapshot()
        self.assertEqual(next_result['positions'][UPPER_JOINTS[0]], 0)
        self.assertEqual(next_result['raw_slots']['q'][12], 0)
        self.assertNotIn('external', next_result['health']['last_invalid_reasons'])

    def test_callback_and_precision_snapshot_share_one_commit_lock(self):
        # Block inside a motor getter while the callback holds the original lock.
        entered, release, read_done = threading.Event(), threading.Event(), threading.Event()
        class BlockingMotor:
            @property
            def q(self):
                entered.set(); release.wait(2); return .123
            dq = 0.; motorstate = 0
        msg = message(q=.123, tick=100)
        msg.motor_state[0] = BlockingMotor()
        writer = threading.Thread(target=lambda: self.cache.callback(msg))
        result = []
        def read(): result.append(self.cache.precision_snapshot()); read_done.set()
        writer.start(); self.assertTrue(entered.wait(1))
        reader = threading.Thread(target=read); reader.start()
        self.assertFalse(read_done.wait(.02))
        release.set(); writer.join(1); reader.join(1)
        self.assertTrue(read_done.is_set())
        self.assertEqual(result[0]['sample_sequence'], 1)
        self.assertEqual(result[0]['positions'][UPPER_JOINTS[0]], .123)
        self.assertEqual(result[0]['raw_slots']['q'], self.cache.snapshot()[0])
        self.assertEqual(result[0]['sample_monotonic'], self.cache._receive_time)

    def test_out_of_order_concurrent_callback_is_not_newer_good_evidence(self):
        old_started, allow_old = threading.Event(), threading.Event()
        def source_clock():
            if threading.current_thread().name == 'old-callback':
                old_started.set(); allow_old.wait(2); return 100.
            return 100.01
        cache = make_precision_cache_class(OriginalCacheFacade, clock=source_clock)()
        old = threading.Thread(name='old-callback', target=lambda: cache.callback(message(q=1., tick=100)))
        old.start(); self.assertTrue(old_started.wait(1))
        cache.callback(message(q=2., tick=100))
        good = cache.precision_snapshot()
        allow_old.set(); old.join(1)
        result = cache.precision_snapshot()
        self.assertEqual(result['sample_sequence'], 2)
        self.assertEqual(result['sample_monotonic'], 100.)
        self.assertFalse(result['valid'])
        self.assertIn('receive_time_not_strictly_increasing', result['reasons'])
        self.assertGreater(result['invalid_generation'], good['invalid_generation'])
        self.assertFalse(result['raw_static']['qualified'])

    def test_all_35_slots_are_copied_and_missing_outside_upper_is_invalid(self):
        msg = message()
        for i, motor in enumerate(msg.motor_state): motor.q = i*.01
        result = self.push(0, msg)
        self.assertEqual(result['raw_slots']['q'], [i*.01 for i in range(35)])
        del msg.motor_state[0].motorstate
        result = self.push(.01, msg)
        self.assertFalse(result['valid'])
        self.assertIn('missing_or_invalid_motorstate_slot_0', result['reasons'])
        self.assertIsNone(result['raw_slots']['motorstate'][0])

    def interval(self, sequence, instance=None, now=None):
        if instance is None: instance = self.cache._precision_instance
        return self.cache.precision_snapshot(now=now, since_sequence=sequence, cache_instance=instance)

    def test_interval_covers_inclusive_endpoints_and_between_poll_spikes(self):
        self.push(0, message(q=-.2, dq=-.4, tick=100))
        self.clock.now = 100.001
        msg = message(q=.3, dq=.8, tick=101)
        self.cache.callback(msg)  # No monitor read.
        self.push(.002, message(q=.1, dq=0., tick=102))
        result = self.interval(1); interval = result['raw_interval']
        self.assertTrue(interval['complete']); self.assertTrue(interval['valid'])
        self.assertTrue(interval['statistics_complete'])
        self.assertEqual((interval['first_sequence'], interval['last_sequence'], interval['sample_count']), (1, 3, 3))
        self.assertEqual(interval['start_monotonic'], 100.)
        self.assertEqual(interval['end_monotonic'], result['sample_monotonic'])
        for name in UPPER_JOINTS:
            self.assertEqual(interval['q_min'][name], -.2)
            self.assertEqual(interval['q_max'][name], .3)
            self.assertEqual(interval['max_abs_dq'][name], .8)
        self.assertFalse(result['raw_static']['qualified'])
        self.assert_denied(result)
        for key in ('execution_allowed', 'physical_stop_verified', 'compensation_enabled'):
            self.assertIs(interval[key], False)

    def test_interval_starting_with_current_sample_has_one_full16_sample(self):
        self.push(0, message(q=.4, dq=-.07))
        interval = self.interval(1)['raw_interval']
        self.assertEqual(interval['sample_count'], 1)
        self.assertEqual(interval['start_monotonic'], interval['end_monotonic'])
        self.assertEqual(interval['max_abs_dq'][UPPER_JOINTS[0]], .07)
        self.assertTrue(interval['valid'])  # Explicit hard speed is an owner decision.

    def test_interval_multiple_readers_and_external_mutation_do_not_consume_history(self):
        for index in range(5): self.push(index*.001, message(q=index*.1, tick=index+1))
        first = self.interval(1)['raw_interval']
        other = self.interval(3)['raw_interval']
        repeated = self.interval(1)['raw_interval']
        self.assertEqual(first, repeated)
        self.assertEqual(other['sample_count'], 3)
        first['q_max'][UPPER_JOINTS[0]] = 100.
        first['reasons'].append('not internal')
        self.assertEqual(self.interval(1)['raw_interval'], repeated)
        self.assertEqual(self.cache.precision_snapshot()['sample_sequence'], 5)

    def test_interval_requires_matching_cache_identity_and_positive_existing_sequence(self):
        self.push(0)
        for sequence, instance in ((1, 'other-cache'), (0, None), (-1, None), (2, None), (True, None), ('1', None), (1.0, None)):
            with self.subTest(sequence=sequence, instance=instance):
                result = self.interval(sequence, instance)
                interval = result['raw_interval']
                self.assertFalse(interval['complete']); self.assertFalse(interval['valid'])
                self.assertEqual(interval['sample_count'], 0)
                self.assertTrue(all(v is None for v in interval['q_max'].values()))
                self.assert_denied(result)
        missing_id = self.cache.precision_snapshot(since_sequence=1)['raw_interval']
        self.assertIn('cache_instance_mismatch', missing_id['reasons'])

    def test_interval_invalid_raw_sample_stays_invalid_after_latest_recovery(self):
        self.push(0, message(tick=1))
        msg = message(tick=2); del msg.motor_state[16].motorstate
        self.push(.001, msg)
        self.push(.002, message(tick=3))
        result = self.interval(1); interval = result['raw_interval']
        self.assertTrue(result['valid']); self.assertTrue(interval['complete'])
        self.assertFalse(interval['valid']); self.assertEqual(interval['invalid_samples'], 1)
        self.assertIn('missing_or_invalid_motorstate_slot_16', interval['reasons'])
        self.assertTrue(self.interval(3)['raw_interval']['valid'])

    def test_interval_missing_numeric_field_is_null_not_understated_peak(self):
        self.push(0, message(tick=1))
        msg = message(tick=2); msg.motor_state[16].dq = math.nan
        self.push(.001, msg); self.push(.002, message(tick=3))
        result = self.interval(1); interval = result['raw_interval']
        self.assertTrue(interval['complete']); self.assertFalse(interval['statistics_complete'])
        self.assertFalse(interval['valid'])
        self.assertIsNone(interval['max_abs_dq']['left_shoulder_roll_joint'])
        self.assertEqual(interval['max_abs_dq']['right_shoulder_roll_joint'], 0.)
        self.assert_denied(result)

    def test_interval_read_invalid_mark_is_retained_without_clearing_raw_history(self):
        self.push(0, message(q=.1, tick=1))
        stale = self.interval(1, now=100.11)['raw_interval']
        self.assertTrue(stale['complete']); self.assertFalse(stale['valid'])
        self.push(.001, message(q=.2, tick=2))
        result = self.interval(1); interval = result['raw_interval']
        self.assertTrue(result['valid']); self.assertTrue(interval['complete'])
        self.assertFalse(interval['valid']); self.assertEqual(interval['sample_count'], 2)
        self.assertEqual(interval['invalid_samples'], 1)
        self.assertEqual(interval['q_min'][UPPER_JOINTS[0]], .1)
        self.assertEqual(interval['q_max'][UPPER_JOINTS[0]], .2)
        self.assertIn('stale_raw_sample', interval['reasons'])
        self.assertTrue(self.interval(2)['raw_interval']['valid'])

    def test_interval_capacity_wrap_fails_old_request_without_truncating(self):
        for index in range(RAW_HISTORY_CAPACITY + 65):
            self.clock.now = 100. + index*.001
            self.cache.callback(message(q=index*.001, dq=(index%9)*.01, tick=index+1))
        latest = RAW_HISTORY_CAPACITY+65; retained = 66
        old = self.interval(retained-1)['raw_interval']
        self.assertFalse(old['complete']); self.assertFalse(old['valid'])
        self.assertEqual(old['sample_count'], 0)
        self.assertIn('history_start_evicted', old['reasons'])
        interval = self.interval(retained)['raw_interval']
        self.assertTrue(interval['complete']); self.assertTrue(interval['valid'])
        self.assertEqual(interval['sample_count'], RAW_HISTORY_CAPACITY)
        self.assertEqual(interval['retained_first_sequence'], retained)
        self.assertEqual(interval['last_sequence'], latest)
        for name in UPPER_JOINTS:
            self.assertAlmostEqual(interval['q_min'][name], .065)
            self.assertAlmostEqual(interval['q_max'][name], (latest-1)*.001)
            self.assertEqual(interval['max_abs_dq'][name], .08)
        self.assertEqual(len(self.cache._precision_raw_history.frames), RAW_HISTORY_CAPACITY)
        self.assertLessEqual(len(self.cache._precision_raw_history.blocks), 65)
        # A non-aligned start checks that a pre-start block extremum is excluded.
        subset = self.interval(latest-2)['raw_interval']
        self.assertEqual(subset['sample_count'], 3)
        self.assertEqual(subset['q_min'][UPPER_JOINTS[0]], (latest-3)*.001)

    def test_interval_partial_block_excludes_earlier_invalid_and_peak(self):
        for index in range(70):
            msg = message(q=.9 if index==0 else .1, dq=.7 if index==0 else .01, tick=index+1)
            if index == 0: msg.mode_pr = 1
            self.push(index*.001, msg)
        whole = self.interval(1)['raw_interval']; subset = self.interval(2)['raw_interval']
        self.assertFalse(whole['valid']); self.assertTrue(subset['valid'])
        self.assertEqual(subset['sample_count'], 69)
        self.assertEqual(subset['max_abs_dq'][UPPER_JOINTS[0]], .01)
        self.assertEqual(subset['q_max'][UPPER_JOINTS[0]], .1)
        self.assertNotIn('mode_pr_not_0', subset['reasons'])

    def test_interval_repeated_tick_changed_fields_and_gap_not_dropped(self):
        self.push(0, message(q=0., dq=.01, tick=1))
        self.push(.001, message(q=.05, dq=.09, tick=1))
        self.push(.06, message(q=0., dq=0., tick=2))
        interval = self.interval(1)['raw_interval']
        self.assertTrue(interval['complete']); self.assertFalse(interval['valid'])
        self.assertEqual(interval['sample_count'], 3)
        self.assertEqual(interval['max_abs_dq'][UPPER_JOINTS[0]], .09)
        self.assertEqual(interval['q_max'][UPPER_JOINTS[0]], .05)
        self.assertIn('raw_receive_gap', interval['reasons'])

    def test_original_cache_class_can_be_injected_without_sdk_import(self):
        source = (Path(__file__).resolve().parents[2] / 'G1D_Grasp_Project/onboard/trajectory_bridge/g1_d_trajectory_bridge/trajectory_backend.py')
        if not source.exists(): self.skipTest('original optional read-only source unavailable')
        node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'LowStateCache')
        module = ast.Module(body=[node], type_ignores=[])
        namespace = dict(threading=threading, time=time, List=List, Tuple=Tuple, LowState_=object)
        exec(compile(module, str(source), 'exec'), namespace)
        original = namespace['LowStateCache']
        cache = make_precision_cache_class(original, clock=self.clock)()
        self.assertIsInstance(cache, original)
        self.assertFalse(cache.wait(0))
        cache.callback(message())
        self.assertTrue(cache.wait(0))
        self.assertEqual(cache.snapshot(), ([0.] * 35, [0.] * 35, 5, 0, 0.))
        self.assertTrue(cache.precision_snapshot()['valid'])

    def test_module_parses_as_python38_and_has_no_sdk_or_transport_imports(self):
        path = Path(__file__).parents[1] / 'src/g1_move/precision_feedback.py'
        tree = ast.parse(path.read_text(), feature_version=(3, 8))
        modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        self.assertEqual(set(modules), {'collections', 'math', 'numbers', 'time', 'uuid', 'joints'})


if __name__ == '__main__': unittest.main()
