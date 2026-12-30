"""Offline-only registration, held-cube geometry, and release gates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from g1_move.conveyor_sorting_hardware import (
    SortingPayloadModel, _stationary_joint_feedback, capture_object_in_tcp,
    check_release_footprint, execute_sort_after_lift, plan_sort_path,
    register_existing_sorting_scene, release_target,
    validate_hardware_sorting_layout)
from g1_move.conveyor_real_hand import RealHandStream
from g1_move.conveyor_dynamic_model import STREAM_JOINTS
from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))


def prepared_fixture():
    left = [-.5914565277099609, 1.5207982063293457, -.8965585708618165,
            -.47354995369911196, -.027376285269856453, .29691349625587465,
            -.11595361053943634]
    right = [.17534120380878448, .055211324244737625, -.037462688982486725,
             1.2545326948165894, -.011720572598278522, .30743134021759033,
             -.15285879373550415]
    q = dict(zip(LEFT_JOINTS, left))
    q.update(zip(RIGHT_JOINTS, right))
    q.update(torso_Joint=-.0027683561202138662, Yaw_Joint=0.,
             LZ_mt_Joint=.07462185107639623, LZ_it_Joint=.07462185107639623)
    scene = {}
    for name, center, size in [
        ('work_table', [.38555083534132173, .000167718, .672], [.204, 1.104, .074]),
        ('support_table', [.6055508353413217, .000167718, .622], [.704, 1.104, .174]),
    ]:
        scene[name] = dict(header={'frame_id': 'AGV_link'},
            pose=dict(position=dict(zip('xyz', center)), orientation=dict(x=0., y=0., z=0., w=1.)),
            primitives=[dict(type=1, dimensions=size)],
            primitive_poses=[dict(position=dict(x=0., y=0., z=0.),
                                  orientation=dict(x=0., y=0., z=0., w=1.))])
    return dict(measured_state=q, scene_readback=scene,
        operator_confirmed_stationary_baseline=dict(
            right_joint_reference={n: q[n] for n in RIGHT_JOINTS},
            binding_tolerance_rad=.008)), q


def registered(prepared):
    boxes = []
    heights = {}
    for name, row in prepared['scene_readback'].items():
        center = [row['pose']['position'][key] for key in 'xyz']
        size = row['primitives'][0]['dimensions']
        boxes.append(dict(name=name, position=center, size=size,
                          quaternion_xyzw=[0., 0., 0., 1.]))
        heights[name] = center[2]+size[2]/2
    return dict(schema_version=1, frame_id='AGV_link',
                physical_layout_verified=True,
                measurement_source='offline_test_fixture_only',
                boxes=boxes, surface_height_agv_m=heights)


class HardwareSortingOfflineTests(unittest.TestCase):
    def setUp(self):
        self.prepared, self.q = prepared_fixture()

    def test_missing_registration_fails_before_motion(self):
        with self.assertRaisesRegex(ValueError, '缺少 config/hardware_sorting_layout.json'):
            validate_hardware_sorting_layout(Path('/offline/unregistered-layout'), self.prepared)

    def test_current_registered_layout_matches_prepared_scene(self):
        layout = validate_hardware_sorting_layout(ROOT, self.prepared)
        self.assertTrue(layout['operator_approved'])
        self.assertFalse(layout['physical_layout_verified'])
        self.assertTrue(layout['release_reference_is_conservative_upper_bound'])

    def test_registered_layout_has_two_fitting_zones(self):
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        self.assertTrue(layout['physical_layout_verified'])
        self.assertFalse(layout['simulation_only'])
        self.assertEqual([zone['id'] for zone in layout['zones']], ['yellow', 'green'])
        self.assertAlmostEqual(layout['table_surface_height_world_m'], .709)
        self.assertAlmostEqual(layout['between_zone_gap_m'], .01)

    def test_nominal_registration_preserves_provenance_padding_and_height_bound(self):
        registration = register_existing_sorting_scene(self.prepared,
            approve_existing_scene=True, approval_source='explicit_operator_approval_fixture',
            reference_source='offline_saved_scene_fixture')
        layout = validate_hardware_sorting_layout(ROOT, self.prepared, registration)
        self.assertFalse(layout['physical_layout_verified'])
        self.assertFalse(layout['surface_height_is_measured'])
        self.assertIsNone(layout['measurement_source'])
        self.assertTrue(layout['release_reference_is_conservative_upper_bound'])
        self.assertEqual(layout['frame'], 'AGV_link')
        self.assertEqual(layout['zones'][0]['frame'], 'AGV_link')
        self.assertAlmostEqual(layout['zones'][0]['center_world_m'][0], .5655508353413217)
        self.assertAlmostEqual(layout['zones'][1]['center_world_m'][0], .5655508353413217)
        self.assertAlmostEqual(layout['zones'][0]['center_world_m'][1], -.019832282)
        self.assertAlmostEqual(layout['zones'][1]['center_world_m'][1], .070167718)
        # 4 cm is measured from the nominal 20 cm belt, not its padded CAD edge.
        self.assertAlmostEqual(layout['belt_edge_gap_m'], .04)
        self.assertAlmostEqual(layout['belt_dimensions_m'][0], .2)
        self.assertAlmostEqual(layout['registered_boxes'][0]['size'][0], .204)
        self.assertAlmostEqual(layout['table_surface_height_world_m'], .709)
        self.assertEqual(layout['approval_source'], 'explicit_operator_approval_fixture')

    def test_nominal_registration_requires_explicit_approval_and_truthful_labels(self):
        with self.assertRaisesRegex(ValueError, '明确批准'):
            register_existing_sorting_scene(self.prepared)
        registration = register_existing_sorting_scene(self.prepared,
            approve_existing_scene=True, approval_source='operator_fixture', reference_source='fixture')
        for key, value in [('operator_approved', False), ('physical_layout_verified', True),
                           ('measurement_source', 'pretend_measured'), ('collision_padding_m', 0.)]:
            invalid = dict(registration, **{key: value})
            with self.assertRaisesRegex(ValueError, '尚未明确批准|来源标记无效'):
                validate_hardware_sorting_layout(ROOT, self.prepared, invalid)
        with self.assertRaisesRegex(ValueError, '来源'):
            validate_hardware_sorting_layout(ROOT, self.prepared,
                                             dict(registration, approval_source=''))

    def test_nominal_registration_still_rejects_changed_collision_scene(self):
        registration = register_existing_sorting_scene(self.prepared,
            approve_existing_scene=True, approval_source='operator_fixture', reference_source='fixture')
        registration['boxes'][0]['position'][0] += .01
        with self.assertRaisesRegex(ValueError, '超过 5 mm'):
            validate_hardware_sorting_layout(ROOT, self.prepared, registration)

    def test_height_or_collision_scene_mismatch_rejected(self):
        registration = registered(self.prepared)
        registration['surface_height_agv_m']['support_table'] += .01
        with self.assertRaisesRegex(ValueError, '超过 5 mm'):
            validate_hardware_sorting_layout(ROOT, self.prepared, registration)
        registration = registered(self.prepared)
        registration['boxes'][1]['position'][0] += .01
        with self.assertRaisesRegex(ValueError, '超过 5 mm'):
            validate_hardware_sorting_layout(ROOT, self.prepared, registration)

    def test_release_target_respects_cube_bottom_and_current_lift(self):
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        zone = layout['zones'][0]
        current_tcp = dict(position_m=np.array([.4, .0, .75]), rotation=np.eye(3))
        payload = capture_object_in_tcp(current_tcp, [.42, .0, .75], [0., 0., 0., 1.])
        target = release_target(layout, 'yellow', current_tcp, payload)
        self.assertAlmostEqual(target['cube_bottom_agv_m'], .779)
        self.assertAlmostEqual(target['release_clearance_m'], .07)
        self.assertAlmostEqual(target['tcp_position_agv_m'][0], zone['center_world_m'][0]-.02)
        high_tcp = dict(position_m=np.array([.4, .0, .85]), rotation=np.eye(3))
        high = release_target(layout, 'yellow', high_tcp, payload)
        self.assertAlmostEqual(high['cube_bottom_agv_m'], .825)
        self.assertGreater(high['release_clearance_m'], .07)

    def test_payload_cad_rejects_cube_inside_table(self):
        model = None
        try:
            base = SortingPayloadModel(ROOT, self.prepared,
                {'conveyor_grasp_control_mode': 'coordinated'},
                dict(center_in_tcp_m=[0., 0., 0.],
                     rotation_in_tcp=np.eye(3).tolist(), cube_side_m=.05))
            model = base
            tcp = model.observe(self.q)
            # Nominally attach the cube inside the registered support table.
            center = np.array([.6055508353413217, 0., .70])
            model.payload['center_in_tcp_m'] = (
                tcp['rotation'].T@(center-tcp['position_m'])).tolist()
            model._apply(model._resolve(self.q))
            report, _, _ = model._cad()
            self.assertFalse(report['passed'])
            self.assertTrue(any('held_5cm_cube' in item['links']
                                for item in report['payload']['failures']))
        finally:
            if model is not None:
                model.close()

    def test_release_stability_requires_all_finite_velocity_feedback(self):
        names = LEFT_JOINTS+['torso_Joint']
        self.assertFalse(_stationary_joint_feedback({}, names))
        self.assertFalse(_stationary_joint_feedback({'velocities': {}}, names))
        values = {name: 0. for name in names}
        self.assertTrue(_stationary_joint_feedback({'velocities': values}, names))
        values[names[0]] = float('nan')
        self.assertFalse(_stationary_joint_feedback({'velocities': values}, names))

    def test_measured_cube_footprint_catches_small_tcp_error_near_rotated_corner(self):
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        center = np.asarray(layout['zones'][0]['center_world_m'])
        angle = np.pi/4
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        payload = dict(center_in_tcp_m=[0., 0., 0.], rotation_in_tcp=np.eye(3).tolist())
        pose = dict(position_m=center+np.array([0., 0., .1]), rotation=rotation)
        passed, detail = check_release_footprint(layout, 'yellow', pose, payload)
        self.assertTrue(passed)
        self.assertAlmostEqual(detail['minimum_footprint_margin_m'], .04-.025*np.sqrt(2))
        # This TCP error still meets the old 5 mm arrival gate, but one cube
        # corner is outside the patch. Do not release solely on TCP tolerance.
        pose['position_m'][0] += .0049
        passed, detail = check_release_footprint(layout, 'yellow', pose, payload)
        self.assertFalse(passed)
        self.assertLess(detail['minimum_footprint_margin_m'], 0.)

    def test_measured_footprint_uses_frozen_payload_offset(self):
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        center = np.asarray(layout['zones'][0]['center_world_m'])
        payload = dict(center_in_tcp_m=[.02, 0., 0.], rotation_in_tcp=np.eye(3).tolist())
        pose = dict(position_m=center+np.array([0., 0., .1]), rotation=np.eye(3))
        passed, detail = check_release_footprint(layout, 'yellow', pose, payload)
        self.assertFalse(passed)
        self.assertAlmostEqual(detail['minimum_footprint_margin_m'], -.005)

    def test_planning_uses_measured_height_but_preserves_writer_cad_seam(self):
        names = LEFT_JOINTS+['torso_Joint']
        measured = {name: 0. for name in names}
        measured[names[0]] = .1
        command = dict(measured)
        command[names[1]] = .07  # Writer FK is 7 cm higher, as in the field log.

        class Model:
            waist_held = False
            joint_names = names
            lower, upper = np.full(8, -3.), np.full(8, 3.)
            payload = dict(center_in_tcp_m=[0., 0., 0.], rotation_in_tcp=np.eye(3).tolist())
            seam_blocked = False

            def _resolve(self, value): return dict(value)

            def propose_joint_step(self, positions, waypoint, dt, previous):
                np.testing.assert_array_equal(waypoint, [command[name] for name in names])
                assert previous == command and positions == measured
                return dict(blocked=self.seam_blocked, positions=previous,
                            report=dict(reason='command_seam_cad_fixture', seam_samples=5))

        class Planner:
            def __init__(self, model, **kwargs): self.model = model

            def _pose_only(self, q):
                pose = np.eye(4)
                pose[:3, 3] = [q[0], 0., 1.+q[1]]
                return pose

            def _valid(self, q):
                return bool(np.all(q >= self.model.lower) and np.all(q <= self.model.upper))

            def _cartesian(self, q, start, end, rotation):
                goal = q.copy()
                goal[0] = end[0]
                return [q.copy(), goal]

        model = Model()
        target = dict(tcp_position_agv_m=[.12, 0., 1.], tcp_rotation=np.eye(3).tolist())
        with patch('g1_move.conveyor_sorting_hardware.GraspStagePlanner', Planner):
            plan = plan_sort_path(model, measured, command, target)
            self.assertEqual(plan['status'], 'planned')
            self.assertEqual(plan['geometry_start_source'], 'measured_feedback')
            self.assertAlmostEqual(plan['held_cube_minimum_bottom_m'], .972)
            np.testing.assert_array_equal(plan['joint_path'][0], [measured[name] for name in names])
            model.seam_blocked = True
            blocked = plan_sort_path(model, measured, command, target)
            self.assertEqual(blocked['reason'], 'measured_to_writer_seam')
            self.assertEqual(blocked['blocker']['reason'], 'command_seam_cad_fixture')


class FakeHand(RealHandStream):
    def __init__(self):
        self.release_count = 0

    def read_latest(self):
        return dict(ready=True, command_acks={1: dict(status='controller_ack')}
                    if self.release_count else {})

    def stop(self):
        self.release_count += 1
        return self.release_count


class FakeModel:
    def __init__(self, *args):
        self.joint_names = LEFT_JOINTS+['torso_Joint']
        self.speed_profile = 'legacy'
        self.closed = False

    def set_hand_closure(self, value):
        assert value == 1.

    def observe(self, positions):
        return dict(position_m=np.array([.4, 0., .75]), rotation=np.eye(3))

    def close(self):
        self.closed = True


class FakeSession:
    session_id = 'fake-sort-session'
    finish_timeout_s = 1.
    active = False

    def __init__(self, board, *, speed_profile, max_duration_s=60.):
        self.active = False
        self.positions = None

    def start(self):
        self.active = True
        self.positions = dict(FakeSortingExecutionTests.command)
        return dict(self.positions)

    def update(self, positions):
        assert self.active, 'A finished sorting stream must hold without writer updates'
        self.positions = dict(positions)

    def sync_writer_snapshot(self, stream):
        return self.positions

    def finish(self):
        pass

    def confirm_finished(self, state):
        self.active = False
        return True

    def stop(self):
        self.active = False


class FakeReader:
    def __init__(self, *, reboot=False):
        self.reboot = reboot
        self.read_count = 0

    def read(self, stage, *, motion_active):
        self.read_count += 1
        return dict(board_clock_id='reboot' if self.reboot else 'boot',
                    feedback_received_monotonic_s=self.read_count * .06,
                    sample_monotonic=self.read_count * .06 + .001,
                    velocities={name: 0. for name in LEFT_JOINTS+['torso_Joint']},
                    stream=dict(session_id=FakeSession.session_id,
                                stream_token='fake-sort-token',
                                finished=stage == 'sorting_finish',
                                completed=stage == 'sorting_finish', active=False,
                                joint_names=STREAM_JOINTS,
                                positions=[FakeSortingExecutionTests.command[name]
                                           for name in STREAM_JOINTS]))


FAKE_PREPARED, FAKE_Q = prepared_fixture()


class FakeSortingExecutionTests(unittest.TestCase):
    prepared, q = FAKE_PREPARED, FAKE_Q
    command = {name: FAKE_Q[name] for name in LEFT_JOINTS+WAIST_JOINTS}

    def _call(self, hand, reader):
        events = []
        result = execute_sort_after_lift(root=ROOT, prepared=self.prepared,
            config={'conveyor_grasp_control_mode': 'coordinated'}, color='yellow',
            close_tcp_pose=dict(position_m=[.4, 0., .70], rotation=np.eye(3).tolist()),
            close_cube_center_agv_m=[.4, 0., .70], board=object(),
            state_reader=reader, record={}, frozen=self.q,
            first_live=dict(board_clock_id='boot'), hand=hand,
            last_command=self.command,
            event=lambda name, **fields: events.append((name, fields)))
        return result, events

    def test_no_checked_path_keeps_hand_closed(self):
        hand = FakeHand()
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        with (patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout',
                    return_value=layout),
              patch('g1_move.conveyor_sorting_hardware.SortingPayloadModel', FakeModel),
              patch('g1_move.conveyor_sorting_hardware.plan_sort_path',
                    return_value=dict(status='blocked', reason='no_path', blocker=None)),
              patch('run_conveyor_dynamic_grasp.check_live', return_value=self.q) as checked):
            result, events = self._call(hand, FakeReader())
        self.assertEqual(result['status'], 'blocked_holding')
        self.assertFalse(result['release_command_sent'])
        self.assertEqual(hand.release_count, 0)
        self.assertEqual(events[-1][0], 'sorting_blocked_holding')
        self.assertTrue(checked.call_args_list)
        self.assertTrue(all(call.kwargs['ignore_sorting_right_roll_held']
                            for call in checked.call_args_list))
        self.assertEqual(events[0][0], 'sorting_right_roll_held_reference_ignored')

    def test_cartesian_feedback_reaches_zone_despite_persistent_writer_offset(self):
        hand = FakeHand()
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        measured_start = dict(self.q)
        command_start = dict(self.command)
        command_start[LEFT_JOINTS[0]] += .10
        plant = dict(measured=measured_start, proposals=0)
        goal = dict(measured_start)
        zone = np.asarray(layout['zones'][0]['center_world_m'])
        goal[LEFT_JOINTS[0]] += zone[0]-.4
        goal[LEFT_JOINTS[1]] += zone[1]
        names = LEFT_JOINTS+['torso_Joint']
        plan = dict(status='planned', joint_path=[[row[name] for name in names]
                    for row in (measured_start, goal)], planner='offset_fixture',
                    cad_queries=1, minimum_distance_m=.02)

        class PDModel(FakeModel):
            def observe(self, positions):
                return dict(position_m=np.array([
                    .4+positions[LEFT_JOINTS[0]]-measured_start[LEFT_JOINTS[0]],
                    positions[LEFT_JOINTS[1]]-measured_start[LEFT_JOINTS[1]], .90]),
                    rotation=np.eye(3))

            def propose(self, positions, target, rotation, velocity, dt, command, *, captured):
                assert captured
                plant['proposals'] += 1
                error = np.asarray(target)-self.observe(positions)['position_m']
                result = dict(command)
                for axis in (0, 1):
                    result[LEFT_JOINTS[axis]] += float(np.clip(3.*error[axis]*dt, -.01, .01))
                return dict(blocked=False, positions=result, report={'reason': 'accepted_fixture'})

            def propose_joint_step(self, *args, **kwargs):
                raise AssertionError('Runtime must follow measured TCP, not raw joint waypoints')

        class PDSession(FakeSession):
            def update(self, positions):
                super().update(positions)
                plant['measured'] = {**measured_start, **positions}
                plant['measured'][LEFT_JOINTS[0]] -= .10

        class PDReader(FakeReader):
            def read(self, stage, *, motion_active):
                return {**super().read(stage, motion_active=motion_active),
                        'positions': dict(plant['measured'])}

        with (patch.object(FakeSortingExecutionTests, 'command', command_start),
              patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout', return_value=layout),
              patch('g1_move.conveyor_sorting_hardware.SortingPayloadModel', PDModel),
              patch('g1_move.conveyor_sorting_hardware.plan_sort_path', return_value=plan),
              patch('g1_move.conveyor_stream_client.ContinuousArmSession', PDSession),
              patch('run_conveyor_dynamic_grasp.check_live',
                    side_effect=lambda live, *args, **kwargs: live['positions']),
              patch('run_conveyor_dynamic_grasp.check_live_with_right_recheck',
                    side_effect=lambda live, *args, **kwargs: (live, live['positions'], None)),
              patch('g1_move.conveyor_sorting_hardware.time.sleep', return_value=None)):
            result, _ = self._call(hand, PDReader())
        self.assertEqual(result['status'], 'release_command_acknowledged')
        self.assertGreater(plant['proposals'], 2)
        self.assertLess(result['arrival']['position_error_m'], .005)
        self.assertTrue(result['footprint']['whole_cube_projection_inside_zone'])
        self.assertEqual(hand.release_count, 1)

    def _call_at_release(self, hand, reader):
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        path = [list(self.command[name] for name in LEFT_JOINTS+['torso_Joint'])]*2
        plan = dict(status='planned', joint_path=path, planner='offline_fake',
                    cad_queries=1, minimum_distance_m=.02)
        now = 0.

        def sleep(seconds):
            nonlocal now
            now += seconds

        with (patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout',
                    return_value=layout),
              patch('g1_move.conveyor_sorting_hardware.SortingPayloadModel', FakeModel),
              patch('g1_move.conveyor_sorting_hardware.plan_sort_path', return_value=plan),
              patch('g1_move.conveyor_sorting_hardware._check_arrival',
                    return_value=(True, dict(position_error_m=0., rotation_error_rad=0., measured_tcp_agv_m=[.4, 0., .75]))),
              patch('g1_move.conveyor_sorting_hardware.CartesianTransportFollower.step',
                    return_value=dict(position_m=np.array([.4, 0., .75]), velocity_m_s=np.zeros(3),
                                      finished=True, reference_progress_m=1., measured_progress_m=1.,
                                      path_length_m=1.)),
              patch('g1_move.conveyor_sorting_hardware.check_release_footprint',
                    return_value=(True, dict(minimum_footprint_margin_m=.015))),
              patch('g1_move.conveyor_stream_client.ContinuousArmSession', FakeSession),
              patch('g1_move.conveyor_sorting_hardware.time.monotonic', side_effect=lambda: now),
              patch('g1_move.conveyor_sorting_hardware.time.sleep', side_effect=sleep),
              patch('run_conveyor_dynamic_grasp.check_live', return_value=self.q),
              patch('run_conveyor_dynamic_grasp.check_live_with_right_recheck',
                    side_effect=lambda live, *args, **kwargs: (live, self.q, None)) as checked):
            result, events = self._call(hand, reader)
        self.assertTrue(checked.call_args_list)
        self.assertTrue(all(call.kwargs['ignore_sorting_right_roll_held']
                            for call in checked.call_args_list))
        return result, events

    def test_confirmed_arrival_sends_release_once(self):
        hand = FakeHand()
        result, events = self._call_at_release(hand, FakeReader())
        self.assertEqual(result['status'], 'release_command_acknowledged')
        self.assertEqual(hand.release_count, 1)
        self.assertFalse(result['object_landed_verified'])
        self.assertEqual(result['release_arm_hold'], dict(
            stream_session_id=FakeSession.session_id,
            held_joint_positions=self.command))
        self.assertNotIn('sorting_release_settle_wait', [name for name, _ in events])

    def test_transient_overspeed_after_finish_waits_for_fresh_stable_feedback(self):
        hand = FakeHand()
        finish_receipts = []
        overspeed_joint = 'left_wrist_roll_joint'

        class TransientReader(FakeReader):
            def read(self, stage, *, motion_active):
                live = super().read(stage, motion_active=motion_active)
                if stage == 'sorting_finish':
                    assert hand.release_count == 0
                    finish_receipts.append(live['feedback_received_monotonic_s'])
                    if len(finish_receipts) == 1:
                        live['velocities'][overspeed_joint] = -.04
                return live

        result, events = self._call_at_release(hand, TransientReader())
        self.assertEqual(result['status'], 'release_command_acknowledged')
        self.assertEqual(hand.release_count, 1)
        self.assertGreaterEqual(finish_receipts[-1] - finish_receipts[1], .25)
        names = [name for name, _ in events]
        wait = next(details for name, details in events if name == 'sorting_release_settle_wait')
        self.assertEqual(wait['joints_above_speed_limit'], {overspeed_joint: -.04})
        self.assertLess(names.index('sorting_release_settle_wait'),
                        names.index('sorting_release_settled'))
        self.assertLess(names.index('sorting_release_settled'),
                        names.index('sorting_release_acknowledged'))

    def test_persistent_overspeed_after_finish_blocks_release_and_holds_pose(self):
        hand = FakeHand()

        class MovingReader(FakeReader):
            def read(self, stage, *, motion_active):
                live = super().read(stage, motion_active=motion_active)
                if stage == 'sorting_finish':
                    live['velocities']['torso_Joint'] = .04
                return live

        result, events = self._call_at_release(hand, MovingReader())
        self.assertEqual(result['status'], 'blocked_holding')
        self.assertFalse(result['release_command_sent'])
        self.assertEqual(hand.release_count, 0)
        self.assertEqual(result['release_feedback']['joints_above_speed_limit'], {'torso_Joint': .04})
        self.assertEqual(events[-1][0], 'sorting_blocked_holding')

    def test_repeated_finish_feedback_cannot_authorize_release(self):
        hand = FakeHand()
        last_transport_receipt = None

        class RepeatedReader(FakeReader):
            def read(self, stage, *, motion_active):
                nonlocal last_transport_receipt
                live = super().read(stage, motion_active=motion_active)
                if stage == 'sorting_transport':
                    last_transport_receipt = live['feedback_received_monotonic_s']
                if stage == 'sorting_finish':
                    live['feedback_received_monotonic_s'] = last_transport_receipt
                return live

        result, events = self._call_at_release(hand, RepeatedReader())
        self.assertEqual(result['status'], 'blocked_holding')
        self.assertFalse(result['release_command_sent'])
        self.assertEqual(hand.release_count, 0)
        self.assertFalse(result['release_feedback']['new_feedback'])
        self.assertEqual(events[-1][0], 'sorting_blocked_holding')

    def test_release_recheck_rejects_changed_stream_hold(self):
        hand = FakeHand()

        class ChangedHoldReader(FakeReader):
            def __init__(self):
                super().__init__()
                self.finish_reads = 0

            def read(self, stage, *, motion_active):
                live = super().read(stage, motion_active=motion_active)
                if stage == 'sorting_finish':
                    self.finish_reads += 1
                    if self.finish_reads == 1:
                        live['velocities']['torso_Joint'] = .04
                    else:
                        live['stream']['stream_token'] = 'replaced-sort-token'
                return live

        with self.assertRaisesRegex(RuntimeError, '放置保持状态改变'):
            self._call_at_release(hand, ChangedHoldReader())
        self.assertEqual(hand.release_count, 0)

    def test_cartesian_online_collision_rejection_does_not_release(self):
        hand = FakeHand()
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        path = [[self.command[name] for name in LEFT_JOINTS+['torso_Joint']]]*2
        plan = dict(status='planned', joint_path=path, planner='offline_fake',
                    cad_queries=1, minimum_distance_m=.02)
        with (patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout', return_value=layout),
              patch('g1_move.conveyor_sorting_hardware.SortingPayloadModel', FakeModel),
              patch('g1_move.conveyor_sorting_hardware.plan_sort_path', return_value=plan),
              patch.object(FakeModel, 'propose', create=True,
                           return_value=dict(blocked=True, positions=None,
                                             report=dict(reason='measured_pose_cad'))) as propose,
              patch('g1_move.conveyor_stream_client.ContinuousArmSession', FakeSession),
              patch('run_conveyor_dynamic_grasp.check_live', return_value=self.q),
              patch('run_conveyor_dynamic_grasp.check_live_with_right_recheck',
                    side_effect=lambda live, *args, **kwargs: (live, self.q, None))):
            with self.assertRaisesRegex(RuntimeError, '实时碰撞复核失败'):
                self._call(hand, FakeReader())
        self.assertTrue(propose.called)
        self.assertEqual(hand.release_count, 0)

    def test_unsettled_lift_times_out_holding_before_path_search(self):
        import itertools
        hand = FakeHand()
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))

        class MovingReader(FakeReader):
            def read(self, stage, *, motion_active):
                live = super().read(stage, motion_active=motion_active)
                live['velocities'][LEFT_JOINTS[0]] = .08
                return live

        with (patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout', return_value=layout),
              patch('g1_move.conveyor_sorting_hardware.plan_sort_path') as plan,
              patch('run_conveyor_dynamic_grasp.check_live', return_value=self.q),
              patch('g1_move.conveyor_sorting_hardware.time.monotonic',
                    side_effect=itertools.count(0., .2)),
              patch('g1_move.conveyor_sorting_hardware.time.sleep', return_value=None)):
            result, _ = self._call(hand, MovingReader())
        self.assertEqual(result['status'], 'blocked_holding')
        self.assertIn('停稳', result['reason'])
        self.assertEqual(hand.release_count, 0)
        plan.assert_not_called()

    def test_measured_footprint_failure_holds_without_release_or_exception_cleanup(self):
        hand = FakeHand()
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        path = [list(self.command[name] for name in LEFT_JOINTS+['torso_Joint'])]*2
        plan = dict(status='planned', joint_path=path, planner='offline_fake',
                    cad_queries=1, minimum_distance_m=.02)
        with (patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout',
                    return_value=layout),
              patch('g1_move.conveyor_sorting_hardware.SortingPayloadModel', FakeModel),
              patch('g1_move.conveyor_sorting_hardware.plan_sort_path', return_value=plan),
              patch('g1_move.conveyor_sorting_hardware._check_arrival',
                    return_value=(True, dict(position_error_m=0., rotation_error_rad=0., measured_tcp_agv_m=[.4, 0., .75]))),
              patch('g1_move.conveyor_sorting_hardware.CartesianTransportFollower.step',
                    return_value=dict(position_m=np.array([.4, 0., .75]), velocity_m_s=np.zeros(3),
                                      finished=True, reference_progress_m=1., measured_progress_m=1.,
                                      path_length_m=1.)),
              patch('g1_move.conveyor_stream_client.ContinuousArmSession', FakeSession),
              patch('run_conveyor_dynamic_grasp.check_live', return_value=self.q),
              patch('run_conveyor_dynamic_grasp.check_live_with_right_recheck',
                    side_effect=lambda live, *args, **kwargs: (live, self.q, None))):
            # FakeModel reports a TCP outside the zone even though the old
            # arrival predicate is mocked true; actual footprint must win.
            result, events = self._call(hand, FakeReader())
        self.assertEqual(result['status'], 'blocked_holding')
        self.assertFalse(result['release_command_sent'])
        self.assertFalse(result['footprint']['whole_cube_projection_inside_zone'])
        self.assertEqual(hand.release_count, 0)
        self.assertEqual(events[-1][0], 'sorting_blocked_holding')

    def test_reboot_or_stop_fault_rejects_before_release(self):
        hand = FakeHand()
        layout = validate_hardware_sorting_layout(ROOT, self.prepared,
                                                  registered(self.prepared))
        with (patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout',
                    return_value=layout),
              patch('run_conveyor_dynamic_grasp.check_live', return_value=self.q)):
            with self.assertRaisesRegex(RuntimeError, '启动会话改变'):
                self._call(hand, FakeReader(reboot=True))
        self.assertEqual(hand.release_count, 0)
        with (patch('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout',
                    return_value=layout),
              patch('run_conveyor_dynamic_grasp.check_live',
                    side_effect=RuntimeError('STOP request changed'))):
            with self.assertRaisesRegex(RuntimeError, 'STOP'):
                self._call(hand, FakeReader())
        self.assertEqual(hand.release_count, 0)
