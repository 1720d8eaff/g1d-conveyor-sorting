"""Network approval and pose contracts, with no simulator or GPU construction."""
import copy
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


class FakeInference:
    def __init__(self, root=None, backend='anygrasp'):
        self.backend = backend
        self.closed = False
        self.requests = []
        self.state = dict(state='running', stage='inference', wall_elapsed_s=.2)

    def submit(self, **request):
        self.requests.append(copy.deepcopy(request))
        return True

    def poll(self):
        return copy.deepcopy(self.state)

    def close(self):
        self.closed = True


class NetworkSequenceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import existing types only; object.__new__ avoids MuJoCo scene creation.
        from g1_move.conveyor_network_sequence import NetworkConveyorSequence, split_backend
        from g1_move.conveyor_visual_sequence import VisualConveyorSequence
        cls.sequence_type = NetworkConveyorSequence
        cls.visual_type = VisualConveyorSequence
        cls.split_backend = staticmethod(split_backend)

    def make(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        sim = object.__new__(self.sequence_type)
        sim.root = root
        sim._closed = False
        sim._network_constructed = True
        sim._grasp_backend = 'anygrasp'
        sim._network_worker = FakeInference()
        sim._selected_grasp = None
        sim._network_anchor = None
        sim._network_state = dict(status='pending', backend='anygrasp')
        sim._inference_factory = FakeInference
        sim.config = dict(grasp_backend='anygrasp')
        sim.time_s, sim.ticks = 12.31, 1231
        sim.status, sim.stage = 'running', 'watching'
        sim.approval = dict(required=True, pending=False, approved=False)
        sim._measurement = dict(position_m=[.4, -.15, .6], velocity_m_s=[0., .15, 0.],
            shape_yaw_rad=.2, capture_time_s=12.2, available_time_s=12.3,
            track_confirmed=True, age_s=.11)
        frame = dict(rgb=np.full((12, 12, 3), [200, 100, 20], dtype=np.uint8),
            depth=np.ones((12, 12), dtype=np.float32), camera_position=np.array([1., 2., 3.]),
            camera_rotation=np.eye(3), fovy_deg=60., capture_time_s=12.2)
        sim.vision = SimpleNamespace(raw_capture=lambda: copy.deepcopy(frame))
        rotation = np.array([[math.cos(.2), 0., math.sin(.2)], [0., 1., 0.],
                             [-math.sin(.2), 0., math.cos(.2)]])
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = [.408, -.153, .679]
        selected = dict(candidate_id=0, T_world_tcp=pose.tolist(),
                        offset_from_observed_center_world=[.008, -.003, .079])
        sim._network_adapter = SimpleNamespace(select=Mock(return_value=dict(
            accepted=True, candidates=[selected], selected=selected, adapter={'simulation_only': True},
            rejections={})))
        sim._make_adapter = Mock(return_value=sim._network_adapter)
        def clearance_pass(candidates):
            return dict(accepted=bool(candidates), selected=candidates[0] if candidates else None,
                        candidates=copy.deepcopy(candidates), rejections=[],
                        evaluated_candidates=1 if candidates else 0, metadata={'test_fake': True})
        sim._network_clearance = SimpleNamespace(filter_candidates=Mock(side_effect=clearance_pass))
        sim._make_clearance = Mock(return_value=sim._network_clearance)
        sim.core = SimpleNamespace(target=np.zeros(3), target_rotation=np.eye(3))
        sim._emit = Mock()
        sim.snapshot = Mock(side_effect=lambda: dict(status=sim.status, stage=sim.stage,
            time_s=sim.time_s, approval=copy.deepcopy(sim.approval)))
        return sim, root

    def ready(self, sim, directory):
        sim._offer_approval()
        cloud_dir = directory/'clouds'
        cloud_dir.mkdir()
        transform = np.eye(4)
        transform[:3, 3] = [1., 2., 3.]
        np.savez(cloud_dir/'object_camera.npz', points=np.array([[.1, .2, .3], [.3, .1, .2]]),
                 T_world_camera=transform)
        pose = np.eye(4)
        pose[:3, 3] = [.01, .02, .6]
        candidate = dict(score=.8, width_m=.06, height_m=.03, depth_m=.02,
                         T_camera_grasp=pose.tolist())
        sim._network_worker.state = dict(state='ready', stage='complete', wall_elapsed_s=3.2,
            output_dir=str(directory), result_file=str(directory/'result.json'),
            result=dict(observation=copy.deepcopy(sim._network_anchor), candidates=[candidate],
                        timing={'inference_s': .6}))

    def test_network_submission_uses_same_frame_and_defers_approval(self):
        sim, _ = self.make()
        sim._offer_approval()
        self.assertEqual(sim.status, 'awaiting_grasp')
        self.assertEqual(sim.stage, 'planning_grasp')
        self.assertFalse(sim.approval['pending'])
        self.assertFalse(sim.approval['approved'])
        request = sim._network_worker.requests[0]
        self.assertEqual(request['capture_time_s'], request['observation']['capture_time_s'])
        self.assertEqual(request['observation']['position_m'], [.4, -.15, .6])
        self.assertNotIn('age_s', request['observation'])
        self.assertEqual(set(request)-{'observation', 'frame_id'},
            {'rgb', 'depth', 'camera_position', 'camera_rotation', 'fovy_deg', 'capture_time_s'})

    def test_network_candidate_keeps_observed_color_and_rejects_color_switch(self):
        sim, directory = self.make()
        sim._measurement['object_color'] = 'green'
        self.ready(sim, directory)
        request = sim._network_worker.requests[0]
        self.assertEqual(request['observation']['object_color'], 'green')
        self.assertEqual(sim._network_anchor['object_color'], 'green')
        self.assertEqual(sim._network_state['object_color'], 'green')
        sim.poll_external()
        sim._read_observation = Mock(return_value=dict(object_color='yellow'))
        with self.assertRaisesRegex(ValueError, 'color'):
            sim.approve_tracking()
        self.assertFalse(sim.approval['approved'])

    def test_waiting_does_not_advance_simulation_or_call_visual_step(self):
        sim, _ = self.make()
        sim._offer_approval()
        with patch.object(self.visual_type, 'step', side_effect=AssertionError('must stay frozen')):
            for _ in range(5):
                state = sim.step()
        self.assertEqual((sim.time_s, sim.ticks), (12.31, 1231))
        self.assertEqual(state['status'], 'awaiting_grasp')
        self.assertIsNone(sim._selected_grasp)

    def test_ready_enables_manual_approval_but_does_not_execute(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        self.assertTrue(sim.poll_external())
        self.assertEqual(sim.status, 'awaiting_approval')
        self.assertTrue(sim.approval['pending'])
        self.assertFalse(sim.approval['approved'])
        np.testing.assert_allclose(sim.core.target, 0.)
        self.assertEqual(sim._network_state['inference_s'], .6)
        rows, transform, points, center = sim._network_adapter.select.call_args.args
        self.assertEqual(rows.shape, (1, 17))
        np.testing.assert_allclose(rows[0, :4], [.8, .06, .03, .02])
        np.testing.assert_allclose(points, [[1.1, 2.2, 3.3], [1.3, 2.1, 3.2]])
        self.assertEqual(center, [.4, -.15, .6])

    def test_hand_selection_prefers_all_audited_pre_nms_rows_over_display_candidates(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        rows = np.zeros((3, 17))
        rows[:, 0] = [.1, .2, .3]
        rows[:, 1:4] = [.07, .03, .02]
        rows[:, 4:13] = np.eye(3).reshape(1, 9)
        rows[:, 13:16] = [[.1, .2, .3], [.2, .2, .3], [.3, .2, .3]]
        path = directory/'usable_parallel_jaw_rows.npy'
        np.save(path, rows)
        sim._network_worker.state['result'].update(usable_parallel_jaw_rows_file=str(path),
            hand_selection_pool='all_parallel_jaw_scene_audit_passed_rows_before_nms', distinct_count=1)
        sim.poll_external()
        supplied = sim._network_adapter.select.call_args.args[0]
        np.testing.assert_array_equal(supplied, rows)
        self.assertEqual(sim._network_state['candidate_count'], 3)
        self.assertEqual(sim._network_state['display_distinct_count'], 1)
        self.assertEqual(sim.status, 'awaiting_approval')
        self.assertFalse(sim.approval['approved'])

    def test_hand_pool_from_another_job_is_rejected_before_adapter(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        sim._network_worker.state['result']['usable_parallel_jaw_rows_file'] = str(
            directory/'another_job'/'usable_parallel_jaw_rows.npy')
        sim.poll_external()
        self.assertEqual(sim.status, 'blocked')
        self.assertIn('another network job', sim.block_reason)
        sim._network_adapter.select.assert_not_called()
        self.assertIsNone(sim._selected_grasp)

    def test_refused_submission_blocks_and_cancels_instead_of_waiting_forever(self):
        sim, _ = self.make()
        sim._network_worker.submit = Mock(return_value=False)
        sim._offer_approval()
        self.assertEqual(sim.status, 'blocked')
        self.assertFalse(sim.approval['pending'])
        self.assertIsNone(sim._network_anchor)
        self.assertTrue(sim._network_worker.closed)
        self.assertIn('refused', sim._network_state['diagnostics']['error'])

    def test_submission_exception_blocks_and_revokes_candidate_admission(self):
        sim, _ = self.make()
        sim._network_worker.submit = Mock(side_effect=ValueError('invalid capture fixture'))
        sim._offer_approval()
        self.assertEqual(sim.status, 'blocked')
        self.assertFalse(sim.approval['approved'])
        self.assertIsNone(sim._network_anchor)
        self.assertTrue(sim._network_worker.closed)
        self.assertIn('invalid capture fixture', sim._network_state['diagnostics']['error'])

    def test_cannot_approve_before_network_ready(self):
        sim, _ = self.make()
        sim._offer_approval()
        with self.assertRaises(ValueError):
            sim.approve_tracking()
        self.assertFalse(sim.approval['approved'])

    def test_approval_applies_both_selected_position_and_rotation(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        sim.poll_external()
        position, velocity = np.array([.5, -.1, .6]), np.array([0., .15, 0.])
        sim._tracking_observation = Mock(return_value=(position, velocity))
        def approved(instance):
            instance.approval = dict(required=True, pending=False, approved=True)
            instance.status = 'running'
        with patch.object(self.visual_type, 'approve_tracking', approved):
            sim.approve_tracking()
        np.testing.assert_allclose(sim.core.target, position+[.008, -.003, .079])
        np.testing.assert_allclose(sim.core.target_rotation,
                                  np.array(sim._selected_grasp['T_world_tcp'])[:3, :3])
        self.assertFalse(np.allclose(sim.core.target_rotation, np.eye(3)))
        self.assertTrue(sim.approval['approved'])

    def test_target_follows_visual_translation_and_square_yaw_without_losing_network_orientation(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        sim.poll_external()
        # Ninety-degree square symmetry plus a measurable 0.1 rad change.
        sim._measurement['shape_yaw_rad'] += math.pi/2.+.1
        rotation = np.array([[math.cos(.1), -math.sin(.1), 0.],
                             [math.sin(.1), math.cos(.1), 0.], [0., 0., 1.]])
        position, velocity = np.array([.6, 0., .6]), np.array([0., .15, 0.])
        target, orientation, feedforward = sim._tracking_target(position, velocity)
        np.testing.assert_allclose(target, position+rotation@np.array([.008, -.003, .079]))
        np.testing.assert_allclose(orientation, rotation@np.array(sim._selected_grasp['T_world_tcp'])[:3, :3])
        np.testing.assert_allclose(feedforward, velocity)
        np.testing.assert_allclose(sim._occlusion_target_offset(), target-position)

    def test_error_blocks_episode_without_geometric_fallback(self):
        sim, _ = self.make()
        sim._offer_approval()
        sim._network_worker.state = dict(state='error', error='model fixture failed')
        sim.poll_external()
        self.assertEqual(sim.status, 'blocked')
        self.assertEqual(sim.terminal_reason, 'network_grasp_unavailable')
        self.assertEqual(sim._grasp_backend, 'anygrasp')
        self.assertIsNone(sim._selected_grasp)
        self.assertFalse(sim.approval['approved'])
        self.assertFalse(sim.approval['pending'])

    def test_adapter_rejection_also_blocks_without_geometric_fallback(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        sim._network_adapter.select.return_value.update(accepted=False, selected=None, candidates=[])
        sim.poll_external()
        self.assertEqual(sim.status, 'blocked')
        self.assertEqual(sim._network_state['status'], 'rejected')
        self.assertIsNone(sim._selected_grasp)

    def test_all_static_hand_clearance_rejected_never_offers_approval(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        sim._network_clearance.filter_candidates = Mock(return_value=dict(
            accepted=False, selected=None, candidates=[], rejections=[{'candidate_id': 0}],
            evaluated_candidates=1, metadata={'test_fake': True}))
        sim.poll_external()
        self.assertEqual(sim.status, 'blocked')
        self.assertEqual(sim._network_state['status'], 'rejected')
        self.assertIn('2 mm', sim.block_reason)
        self.assertFalse(sim.approval['pending'])
        self.assertFalse(sim.approval['approved'])
        self.assertIsNone(sim._selected_grasp)
        self.assertFalse(sim._network_state['static_hand_screen']['accepted'])
        with self.assertRaises(ValueError):
            sim.approve_tracking()

    def test_static_hand_clearance_can_skip_first_ranked_candidate(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        first = sim._network_adapter.select.return_value['selected']
        second = copy.deepcopy(first)
        second['candidate_id'] = 22
        second['offset_from_observed_center_world'] = [.003, .004, .081]
        sim._network_adapter.select.return_value['candidates'] = [first, second]
        sim._network_clearance.filter_candidates = Mock(return_value=dict(
            accepted=True, selected=second, candidates=[second],
            rejections=[{'candidate_id': first['candidate_id']}],
            evaluated_candidates=2, metadata={'test_fake': True}))
        sim.poll_external()
        self.assertEqual(sim.status, 'awaiting_approval')
        self.assertTrue(sim.approval['pending'])
        self.assertFalse(sim.approval['approved'])
        self.assertEqual(sim._selected_grasp['candidate_id'], 22)
        self.assertEqual(sim._network_state['selected_candidate_id'], 22)
        supplied = sim._network_clearance.filter_candidates.call_args.args[0]
        self.assertEqual([item['candidate_id'] for item in supplied], [0, 22])
        position, _, _ = sim._tracking_target(np.array([.4, -.15, .6]), np.zeros(3))
        np.testing.assert_allclose(position, [.403, -.146, .681])

    def test_mismatched_capture_is_not_submitted(self):
        sim, _ = self.make()
        sim._measurement['capture_time_s'] = 10.
        sim._offer_approval()
        self.assertEqual(sim.status, 'blocked')
        self.assertFalse(sim._network_worker.requests)

    def test_result_from_other_observation_is_rejected(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        sim._network_worker.state['result']['observation']['capture_time_s'] -= .1
        sim.poll_external()
        self.assertEqual(sim.status, 'blocked')
        self.assertIn('another visual observation', sim.block_reason)
        sim._network_adapter.select.assert_not_called()

    def test_reset_closes_old_worker_and_removes_selected_candidate(self):
        sim, directory = self.make()
        self.ready(sim, directory)
        sim.poll_external()
        previous = sim._network_worker
        with patch.object(self.visual_type, 'reset', lambda instance, config: None):
            sim.reset({'grasp_backend': 'graspnet'})
        self.assertTrue(previous.closed)
        self.assertIsNone(sim._selected_grasp)
        self.assertIsNone(sim._network_anchor)
        self.assertEqual(sim._network_worker.backend, 'graspnet')
        self.assertIsNot(sim._network_worker, previous)
        self.assertEqual(sim._network_state['status'], 'pending')

    def test_close_stops_worker(self):
        sim, _ = self.make()
        with patch.object(self.visual_type, 'close', lambda instance: setattr(instance, '_closed', True)):
            sim.close()
        self.assertTrue(sim._network_worker.closed)
        self.assertTrue(sim._closed)

    def test_backend_split_preserves_other_config_and_rejects_unknown_backend(self):
        source = dict(grasp_backend='anygrasp', motion_speed_scale=3)
        self.assertEqual(self.split_backend(source), ({'motion_speed_scale': 3}, 'anygrasp'))
        self.assertEqual(source['grasp_backend'], 'anygrasp')
        self.assertEqual(self.split_backend(None, 'graspnet'), ({}, 'graspnet'))
        with self.assertRaises(ValueError):
            self.split_backend({'grasp_backend': 'made_up'})
        with self.assertRaises(ValueError):
            self.split_backend([])


if __name__ == '__main__':
    unittest.main()
