"""Pure environmental placement tests: no renderer, network or robot."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from g1_move.conveyor_spawn import SpawnSampler


def geometry(yaw=.31):
    c, s = np.cos(yaw), np.sin(yaw)
    return dict(belt_center_m=[.4, .02, .8], belt_dimensions_m=[.2, 1., .07],
                belt_long_axis_world=[s, -c, 0.], belt_normal_world=[c, s, 0.],
                belt_surface_height_m=.835, cube_side_m=.05)


class SpawnSamplerTests(unittest.TestCase):
    def test_fixed_left_entry_with_only_belt_y_random_on_rotated_belt(self):
        geo = geometry()
        sampler = SpawnSampler(geo)
        long_axis = np.array(geo['belt_long_axis_world'])
        width_axis = np.array(geo['belt_normal_world'])
        laterals = []
        for seed in range(200):
            sampler.reset(seed=seed)
            sample = sampler.sample(preparation_complete=True)
            delta = np.array(sample['position_world_m'])-geo['belt_center_m']
            longitudinal, lateral = delta@long_axis, delta@width_axis
            self.assertAlmostEqual(longitudinal, -.47)
            self.assertAlmostEqual(sample['center_distance_from_left_end_m'], .03)
            self.assertLessEqual(abs(lateral), .04+1e-12)
            laterals.append(lateral)
            self.assertAlmostEqual(sample['position_world_m'][2], .86)
            self.assertGreaterEqual(sample['minimum_footprint_edge_clearance_m'], .005-1e-12)
            self.assertEqual(sample['entry_side'], 'robot_left')
            self.assertFalse(sample['tracking_approval_granted'])
        self.assertGreater(np.ptp(laterals), .07)
        self.assertEqual(sampler.public_config()['random_axes'], ['belt_y'])

    def test_preparation_guard_does_not_draw_a_hidden_early_sample(self):
        first = SpawnSampler(geometry(), seed=8)
        second = SpawnSampler(geometry(), seed=8)
        with self.assertRaises(RuntimeError):
            first.sample(preparation_complete=False)
        with self.assertRaises(ValueError):
            first.sample(preparation_complete=1)
        self.assertEqual(first.sample(preparation_complete=True), second.sample(preparation_complete=True))

    def test_once_per_episode_and_explicit_test_seed_replay(self):
        sampler = SpawnSampler(geometry(), seed=19)
        first = sampler.sample(preparation_complete=True)
        with self.assertRaises(RuntimeError):
            sampler.sample(preparation_complete=True)
        sampler.reset(seed=19)
        self.assertEqual(sampler.sample(preparation_complete=True), first)
        sampler.reset(seed=20)
        self.assertNotEqual(sampler.sample(preparation_complete=True)['position_world_m'], first['position_world_m'])

    def test_reset_without_seed_uses_fresh_entropy_even_after_seeded_episode(self):
        with patch('g1_move.conveyor_spawn.np.random.default_rng', wraps=np.random.default_rng) as factory:
            sampler = SpawnSampler(geometry(), seed=12)
            sampler.sample(preparation_complete=True)
            sampler.reset()
            sampler.reset()
        self.assertEqual([call.args for call in factory.call_args_list], [(12,), (None,), (None,)])

    def test_public_configuration_never_contains_seed_rng_or_sampled_position(self):
        sampler = SpawnSampler(geometry(), seed=456)
        before = sampler.public_config()
        sampler.sample(preparation_complete=True)
        self.assertEqual(sampler.public_config(), before)
        encoded = json.dumps(before)
        for key in ('seed', 'rng', 'position_world', 'center_longitudinal', '456'):
            self.assertNotIn(key, encoded)
        self.assertFalse(before['opens_tracking_approval'])

    def test_random_left_is_fixed_in_world_not_reversed_with_belt_direction(self):
        first = SpawnSampler(geometry(), legacy_direction=1, seed=9).sample(preparation_complete=True)
        second = SpawnSampler(geometry(), legacy_direction=-1, seed=9).sample(preparation_complete=True)
        self.assertEqual(first, second)

    def test_legacy_exact_entry_positions_and_lane_offset_are_preserved(self):
        geo = geometry()
        for direction in (-1, 1):
            sample = SpawnSampler(geo, mode='fixed_legacy', legacy_direction=direction,
                                  lateral_center_m=.02).sample(preparation_complete=True)
            expected = np.array(geo['belt_center_m'])-np.array(geo['belt_long_axis_world'])*.475*direction
            expected += np.array(geo['belt_normal_world'])*.02
            expected[2] = .86
            np.testing.assert_allclose(sample['position_world_m'], expected, atol=1e-12)
            self.assertAlmostEqual(sample['minimum_footprint_edge_clearance_m'], 0., places=12)

    def test_no_input_geometry_mutation_or_shared_array_reference(self):
        geo = geometry()
        original = copy.deepcopy(geo)
        sampler = SpawnSampler(geo, seed=3)
        expected = SpawnSampler(geometry(), seed=3).sample(preparation_complete=True)
        self.assertEqual(geo, original)
        geo['belt_center_m'][0] = 100.
        self.assertEqual(sampler.sample(preparation_complete=True), expected)

    def test_invalid_regions_and_geometry_fail_without_clipping(self):
        invalid_options = [dict(mode='unknown'), dict(edge_clearance_m=.6),
                           dict(lateral_half_range_m=.08), dict(lateral_center_m=.08),
                           dict(edge_clearance_m=-1.), dict(seed=True),
                           dict(legacy_direction=True), dict(seed=-1)]
        for options in invalid_options:
            with self.subTest(options=options), self.assertRaises(ValueError):
                SpawnSampler(geometry(), **options)
        for key, value in [('belt_dimensions_m', [.04, 1., .07]),
                           ('belt_long_axis_world', [0., -2., 0.]),
                           ('belt_normal_world', [1., 0., .1]),
                           ('belt_surface_height_m', float('nan'))]:
            geo = geometry()
            geo[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                SpawnSampler(geo)


if __name__ == '__main__':
    unittest.main()
