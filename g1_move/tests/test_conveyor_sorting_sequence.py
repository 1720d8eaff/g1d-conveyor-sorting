"""Sorting lifecycle tests using the real MuJoCo model, without hardware I/O."""
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from g1_move.conveyor_sorting_sequence import SortingConveyorSequence
from g1_move.conveyor_network_sequence import NetworkConveyorSequence

ROOT = Path(__file__).resolve().parents[1]


class PassiveVision:
    def __init__(self, *args): pass
    def reset(self): pass
    def close(self): pass
    def observation(self, now): return None
    def snapshot(self, now): return {}


class SortingSequenceTests(unittest.TestCase):
    def setUp(self):
        self.sim = SortingConveyorSequence(ROOT, vision_factory=PassiveVision)

    def tearDown(self):
        self.sim.close()

    def approve_color(self, color):
        self.sim._read_observation = lambda: dict(object_color=color, capture_time_s=1.,
            age_s=0., position_m=[.4, 0., .9], velocity_m_s=[0., 0., 0.], track_confirmed=True)
        with patch.object(NetworkConveyorSequence, 'approve_tracking', return_value={}):
            self.sim.approve_tracking()

    def test_color_is_visual_and_reset_does_not_reuse_previous_zone(self):
        self.sim.config['cube_color'] = 'yellow'
        self.approve_color('green')
        self.assertEqual(self.sim.snapshot()['sorting']['selected_zone']['id'], 'green')
        self.sim.reset({'cube_color': 'yellow'})
        self.assertIsNone(self.sim.snapshot()['sorting']['selected_zone'])
        self.assertFalse(self.sim.snapshot()['sorting']['release_command_sent'])

    def test_unknown_color_never_falls_back_to_environment_color(self):
        self.sim.config['cube_color'] = 'yellow'
        with self.assertRaisesRegex(ValueError, '未知颜色'):
            self.approve_color('unknown')

    def test_failed_transfer_keeps_hand_closed_and_blocks_without_release(self):
        self.approve_color('yellow')
        self.sim.stage, self.sim.status = 'planning_transfer', 'running'
        self.sim._transfer_planner = lambda *args: dict(ok=False, reason='unreachable')
        with patch.object(self.sim.hand_bridge, 'command') as command:
            self.sim._active()
            command.assert_not_called()
        self.assertEqual(self.sim.status, 'blocked')
        self.assertFalse(self.sim.snapshot()['sorting']['release_command_sent'])

    def test_release_is_once_after_arrival_and_does_not_claim_success(self):
        self.approve_color('green')
        sim = self.sim
        # A held stationary endpoint exercises dispatch and the fixed release
        # dwell. Spatial path feasibility is covered by the planner tests.
        names = ['torso_Joint']
        q = float(sim.data.qpos[sim.model.joint(names[0]).qposadr[0]])
        plan = dict(ok=True, joint_names=names, joint_path=[[q], [q]], times_s=[0., .1],
            tcp_goal_m=sim.data.site_xpos[sim.core.site].tolist(),
            fixed_rotation=sim.data.site_xmat[sim.core.site].reshape(3, 3).tolist(),
            release_cube_center_m=sim.core.cube.tolist(), diagnostics={})
        sim._transfer_planner = lambda *args: plan
        sim.stage, sim.status = 'planning_transfer', 'running'
        # Model is in natural pose with the cube parked, no simulated grasp.
        sim._check_collisions = lambda: dict(self_collisions=[], world_collisions=[])
        with patch.object(sim.hand_bridge, 'command', wraps=sim.hand_bridge.command) as command:
            for _ in range(205):
                sim.time_s += .01
                if sim.status == 'running': sim._active()
            command.assert_called_once_with(False)
        self.assertEqual(sim.terminal_reason, 'sorting_action_completed_unverified')
        self.assertTrue(sim.snapshot()['sorting']['action_completed'])
        self.assertFalse(sim.snapshot()['sorting']['physical_placement_verified'])
        self.assertFalse(sim.snapshot()['sorting']['grasp_success_detection_enabled'])


if __name__ == '__main__':
    unittest.main()
