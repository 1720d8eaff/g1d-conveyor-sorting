"""Pure scheduling tests: simulated timing is not hardware grip feedback."""
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HandActionTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('g1_move.conveyor_hand_action'),
                             'The pure hand-action scheduler must exist')
        from g1_move.conveyor_hand_action import HandAction
        self.hand = HandAction()

    def advance_steps(self, count, allowed=True, captured=False):
        state = self.hand.snapshot()
        for _ in range(count):
            state = self.hand.advance(.01, closing_allowed=allowed, captured=captured)
        return state

    def test_reset_returns_open_and_cancels_all_timers(self):
        initial = self.hand.snapshot()
        self.assertEqual(initial['phase'], 'open')
        self.assertEqual(initial['close_fraction'], 0.)
        self.assertEqual(initial['target_width_m'], .07)
        self.assertEqual(initial['hold_elapsed_s'], 0.)
        self.assertFalse(initial['ready_to_capture'])
        self.advance_steps(75)
        self.hand.advance(.01, closing_allowed=False, captured=True)
        self.assertEqual(self.hand.reset(), initial)

    def test_close_takes_half_second_then_holds_quarter_second(self):
        state = self.advance_steps(25)
        self.assertEqual(state['phase'], 'closing')
        self.assertAlmostEqual(state['close_fraction'], .5)
        self.assertAlmostEqual(state['target_width_m'], .0575)
        self.assertEqual(state['hold_elapsed_s'], 0.)
        self.assertFalse(state['ready_to_capture'])
        state = self.advance_steps(25)
        self.assertEqual(state['phase'], 'holding')
        self.assertEqual(state['close_fraction'], 1.)
        self.assertAlmostEqual(state['target_width_m'], .045)
        self.assertEqual(state['hold_elapsed_s'], 0.)
        self.assertFalse(state['ready_to_capture'])
        state = self.advance_steps(24)
        self.assertAlmostEqual(state['hold_elapsed_s'], .24)
        self.assertFalse(state['ready_to_capture'])
        state = self.advance_steps(1)
        self.assertAlmostEqual(state['hold_elapsed_s'], .25)
        self.assertTrue(state['ready_to_capture'])

    def test_loss_of_alignment_reopens_continuously_and_clears_hold(self):
        self.advance_steps(74)
        state = self.advance_steps(1, allowed=False)
        self.assertEqual(state['phase'], 'reopening')
        self.assertAlmostEqual(state['close_fraction'], .98)
        self.assertEqual(state['hold_elapsed_s'], 0.)
        self.assertFalse(state['ready_to_capture'])
        state = self.advance_steps(24, allowed=False)
        self.assertAlmostEqual(state['close_fraction'], .5)
        state = self.advance_steps(25, allowed=False)
        self.assertEqual(state['phase'], 'open')
        self.assertEqual(state['close_fraction'], 0.)

    def test_alignment_reacquisition_reverses_without_jumping(self):
        self.advance_steps(25)
        state = self.advance_steps(10, allowed=False)
        self.assertAlmostEqual(state['close_fraction'], .3)
        state = self.advance_steps(1)
        self.assertEqual(state['phase'], 'closing')
        self.assertAlmostEqual(state['close_fraction'], .32)
        self.assertFalse(state['ready_to_capture'])
        self.advance_steps(34)
        self.assertFalse(self.hand.snapshot()['ready_to_capture'])
        self.assertTrue(self.advance_steps(25)['ready_to_capture'])

    def test_captured_hand_latches_closed_until_reset(self):
        self.advance_steps(75)
        state = self.hand.advance(.01, closing_allowed=False, captured=True)
        self.assertEqual(state['phase'], 'held')
        self.assertEqual(state['close_fraction'], 1.)
        self.assertTrue(state['ready_to_capture'])
        self.assertEqual(self.advance_steps(100, allowed=False), state)

    def test_premature_capture_rejects_without_forcing_closure(self):
        self.advance_steps(20)
        before = self.hand.snapshot()
        with self.assertRaises(ValueError):
            self.hand.advance(.01, closing_allowed=True, captured=True)
        self.assertEqual(self.hand.snapshot(), before)
        self.advance_steps(30)
        before = self.hand.snapshot()
        with self.assertRaises(ValueError):
            self.hand.advance(.01, closing_allowed=True, captured=True)
        self.assertEqual(self.hand.snapshot(), before)

    def test_invalid_inputs_reject_without_mutating_state(self):
        self.advance_steps(20)
        invalid = [
            dict(dt=0, closing_allowed=True), dict(dt=-.01, closing_allowed=True),
            dict(dt=float('nan'), closing_allowed=True),
            dict(dt=float('inf'), closing_allowed=True),
            dict(dt=True, closing_allowed=True), dict(dt='.01', closing_allowed=True),
            dict(dt=None, closing_allowed=True), dict(dt=.01, closing_allowed=1),
            dict(dt=.01, closing_allowed='true'), dict(dt=.01, closing_allowed=None),
            dict(dt=.01, closing_allowed=True, captured=1),
            dict(dt=.01, closing_allowed=True, captured='false'),
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                before = self.hand.snapshot()
                with self.assertRaises((TypeError, ValueError)):
                    self.hand.advance(**kwargs)
                self.assertEqual(self.hand.snapshot(), before)

    def test_elapsed_time_not_call_count_controls_progress(self):
        # A caller can integrate a larger valid interval without losing the
        # hold remainder; real conveyor playback continues to use .01 s.
        state = self.hand.advance(.6, closing_allowed=True)
        self.assertEqual(state['close_fraction'], 1.)
        self.assertAlmostEqual(state['hold_elapsed_s'], .1)
        self.assertFalse(state['ready_to_capture'])
        self.assertTrue(self.hand.advance(.15, closing_allowed=True)['ready_to_capture'])

    def test_snapshot_reads_and_external_mutation_do_not_advance_or_corrupt(self):
        before = self.advance_steps(20)
        for _ in range(10):
            self.assertEqual(self.hand.snapshot(), before)
        returned = self.hand.snapshot()
        returned['legacy_command']['preopen_target'][2] = -999
        returned['close_fraction'] = .99
        self.assertEqual(self.hand.snapshot(), before)
        json.dumps(self.hand.snapshot(), allow_nan=False)

    def test_legacy_metadata_preserves_untouched_fingers_and_device_domain(self):
        profile = json.loads((ROOT / 'config/conveyor_legacy_hand.json').read_text())
        legacy = self.hand.snapshot()['legacy_command']
        self.assertEqual(legacy['preopen_target'], [None, None, 1491, 1491, 1350, 880])
        self.assertEqual(legacy['close_target'], [None, None, 1307, 1307, 1350, 880])
        self.assertEqual(legacy['angle_unit'], '0.1_degree')
        self.assertEqual(legacy['controlled_finger_ids'], [3, 4, 5, 6])
        self.assertEqual(legacy['unchanged_finger_ids'], [1, 2])
        self.assertEqual(legacy['channel_order'], ['pinky', 'ring', 'middle', 'index',
                                                 'thumb_flexion', 'thumb_abduction'])
        self.assertIn('rh56h1_virtual_gripper_mapper_v5.py', legacy['source']['mapper'])
        self.assertFalse(legacy['hardware_command_sent'])
        self.assertFalse(legacy['measured_device_state'])
        self.assertFalse(legacy['model_joint_angles'])
        self.assertEqual(profile['commands']['PREOPEN']['six_channel_values'], legacy['preopen_target'])
        self.assertEqual(profile['commands']['CLOSE']['six_channel_values'], legacy['close_target'])
        self.assertEqual(profile['simulation_timing']['source'], 'simulation_assumption')


if __name__ == '__main__':
    unittest.main()
