"""Offline measured-pose model checks; never import a robot transport."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from g1_move.conveyor_dynamic_model import DynamicRobotModel, STREAM_JOINTS, STATIC_RIGHT_PAIRS
from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS


ROOT = Path(__file__).resolve().parents[1]


def test_stationary_right_exceptions_are_limited_to_four_declared_pairs():
    assert STATIC_RIGHT_PAIRS == frozenset(map(frozenset, (
        ('torso_link', 'right_shoulder_roll_link'),
        ('torso_link', 'right_shoulder_yaw_link'),
        ('right_rh56h1_collision_link', 'LZ_mt_Link'),
        ('right_rh56h1_collision_link', 'LZ_it_Link'),
    )))


def prepared_fixture():
    # Successful 2026-10-26 without-waist preparation, reduced to geometry and
    # measured references. This is an offline regression sample, not live state.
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
    plan = dict(measured_state=q, scene_readback=scene,
        operator_confirmed_stationary_baseline=dict(
            right_joint_reference={n: q[n] for n in RIGHT_JOINTS}, binding_tolerance_rad=.008))
    return plan, q


class DynamicRobotModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mujoco  # noqa: F401
        except ImportError:
            raise unittest.SkipTest('MuJoCo runtime unavailable')
        cls.plan, cls.q = prepared_fixture()
        cls.model = DynamicRobotModel(ROOT, cls.plan, {'conveyor_grasp_control_mode': 'fixed',
                                                      'conveyor_tracking_speed_profile': 'legacy'})

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def setUp(self):
        self.model.set_hand_closure(0.)
        self.observation = self.model.observe(self.q)

    def test_original_tcp_fk_and_finite_difference_jacobian(self):
        np.testing.assert_allclose(self.observation['position_m'],
            [.37744025245797075, .14674554730773914, .9415651730936859], atol=1e-10)
        epsilon = 1e-6
        from g1_move.conveyor_sim import _rotation_error
        for i, name in enumerate(LEFT_JOINTS):
            plus, minus = dict(self.q), dict(self.q)
            plus[name] += epsilon
            minus[name] -= epsilon
            a, b = self.model.observe(plus), self.model.observe(minus)
            actual = np.r_[(a['position_m']-b['position_m'])/(2*epsilon),
                            _rotation_error(a['rotation'], b['rotation'])/(2*epsilon)]
            np.testing.assert_allclose(self.observation['jacobian'][:, i], actual, atol=1e-8)

    def test_table_readback_has_no_simulation_height_offset(self):
        self.assertEqual(self.model.sequence.config['belt_height_offset_m'], 0.)
        for box in self.model.sequence.core.boxes:
            source = self.plan['scene_readback'][box['name']]
            np.testing.assert_allclose(box['position'], [source['pose']['position'][a] for a in 'xyz'])
            np.testing.assert_allclose(box['size'], source['primitives'][0]['dimensions'])
        self.assertAlmostEqual(self.observation['T_base_torso'][2, 3], .8827522681527923)

    def test_hold_and_small_tracking_step_keep_waist_and_limit_command_rate(self):
        for delta in ([0., 0., 0.], [.002, 0., 0.]):
            result = self.model.propose(self.q, self.observation['position_m']+delta,
                self.observation['rotation'], [0., 0., 0.], .05, self.q)
            self.assertFalse(result['blocked'], result['report'])
            self.assertEqual(set(result['positions']), set(STREAM_JOINTS))
            self.assertTrue(result['report']['cad']['passed'])
            self.assertGreater(result['report']['cad']['minimum_distance_m'], .002)
            for name in LEFT_JOINTS:
                self.assertLessEqual(abs(result['positions'][name]-self.q[name]), .15*.05+1e-10)
            for name in WAIST_JOINTS:
                self.assertEqual(result['positions'][name], self.q[name])

    def test_old_five_degree_wrist_preference_is_not_a_joint_limit(self):
        self.assertLess(self.observation['lower'][-1], -1.6)
        self.assertGreater(self.observation['upper'][-1], 1.6)
        self.assertGreater(abs(self.q['left_wrist_yaw_joint']), np.deg2rad(5.))

    def test_slow_cycle_preserves_belt_feedforward_without_amplifying_pose_correction(self):
        from g1_move.conveyor_motion_constraints import solve_tracking_velocity
        from g1_move.conveyor_sim import _rotation_error, _quat_rotation
        model = DynamicRobotModel(ROOT, self.plan, {'conveyor_grasp_control_mode': 'fixed',
            'conveyor_tracking_speed_profile': 'grasp_3x'})
        try:
            observed = model.observe(self.q)
            error = np.array([.001, -.001, .001])
            belt_velocity = np.array([0., -.01, 0.])
            rotation = _quat_rotation([0., 0., np.sin(.0025), np.cos(.0025)])@observed['rotation']
            rotation_error = _rotation_error(rotation, observed['rotation'])
            for dt in (.025, .05, .2):
                with patch('g1_move.conveyor_motion_constraints.solve_tracking_velocity',
                           wraps=solve_tracking_velocity) as solve:
                    result = model.propose(self.q, observed['position_m']+error,
                        rotation, belt_velocity, dt, self.q)
                self.assertFalse(result['blocked'], result['report'])
                self.assertTrue(result['report']['cad']['passed'])
                twist = solve.call_args_list[0].args[1]
                # Delayed-pose correction remains one nominal step; conveyor
                # travel remains 1 cm/s across the entire measured interval.
                np.testing.assert_allclose(twist[:3]*dt-belt_velocity*dt,
                                           9.*min(dt, .05)*error, atol=1e-12)
                np.testing.assert_allclose(twist[3:]*dt,
                                           .16*9.*min(dt, .05)*rotation_error, atol=1e-12)
                self.assertEqual(result['report']['feedback_correction_period_s'], min(dt, .05))
                for name in LEFT_JOINTS:
                    self.assertLessEqual(abs(result['positions'][name]-self.q[name]), 2.25*dt+1e-10)
        finally:
            model.close()

    def test_global_step_retains_speed_cad_and_waist_command_validation(self):
        waypoint = np.array([self.q[n] for n in LEFT_JOINTS])
        waypoint[0] += .02
        result = self.model.propose_joint_step(self.q, waypoint, .05, self.q)
        self.assertFalse(result['blocked'], result)
        self.assertLessEqual(abs(result['positions'][LEFT_JOINTS[0]]-self.q[LEFT_JOINTS[0]]), .0075+1e-12)
        invalid = {**self.q, WAIST_JOINTS[0]: float('nan')}
        with self.assertRaises(ValueError):
            self.model.propose_joint_step(self.q, waypoint, .05, invalid)

    def test_changed_right_arm_or_waist_cannot_use_saved_exception(self):
        for name, offset in (('right_shoulder_yaw_joint', .0121), ('torso_Joint', .009)):
            changed = dict(self.q)
            changed[name] += offset
            with self.assertRaises(ValueError):
                self.model.observe(changed)

    def test_right_arm_binding_error_reports_joint_values_without_rebinding(self):
        import re
        reference = dict(self.model.right_reference)
        # The recorded 0.008329 rad passive pitch drift must not abort an
        # otherwise valid left-hand approach; larger motion remains blocked.
        self.model.observe({**self.q, 'right_shoulder_pitch_joint':
                            self.q['right_shoulder_pitch_joint']-.008329041})
        self.model.observe({**self.q, 'right_shoulder_roll_joint':
                            self.q['right_shoulder_roll_joint']+.0081})
        changed = {**self.q, 'right_shoulder_pitch_joint': self.q['right_shoulder_pitch_joint']-.0201,
                   'right_shoulder_roll_joint': self.q['right_shoulder_roll_joint']+.0121}
        with self.assertRaisesRegex(ValueError, '^Stationary right-arm reference changed; old shoulder exception does not apply') as caught:
            self.model.observe(changed)
        fields = re.findall(r'joint=(\w+), ref=([-+0-9.]+), measured=([-+0-9.]+), '
                            r'delta=([-+0-9.]+), tolerance=([-+0-9.]+) rad', str(caught.exception))
        self.assertEqual({row[0] for row in fields},
                         {'right_shoulder_pitch_joint', 'right_shoulder_roll_joint'})
        for name, ref, measured, delta, tolerance in fields:
            self.assertAlmostEqual(float(ref), reference[name], places=8)
            self.assertAlmostEqual(float(measured), changed[name], places=8)
            self.assertAlmostEqual(float(delta), changed[name]-reference[name], places=8)
            self.assertEqual(float(tolerance), .020 if name == 'right_shoulder_pitch_joint' else .012)
        self.assertEqual(self.model.right_reference, reference)
        self.assertEqual(self.model.right_tolerance, .008)
        self.model.observe(self.q)

    def test_sorting_roll_exception_only_skips_held_reference_not_joint_limits(self):
        changed = {**self.q, 'right_shoulder_roll_joint':
                   self.q['right_shoulder_roll_joint']+.03}
        with self.assertRaises(ValueError):
            self.model._resolve(changed)
        self.model.ignore_sorting_right_roll_held = True
        try:
            self.assertEqual(self.model._resolve(changed)['right_shoulder_roll_joint'],
                             changed['right_shoulder_roll_joint'])
            other = {**changed, 'right_elbow_joint': self.q['right_elbow_joint']+.013}
            with self.assertRaises(ValueError):
                self.model._resolve(other)
            outside = {**self.q, 'right_shoulder_roll_joint':
                       self.model._limits['right_shoulder_roll_joint'][1]+.001}
            with self.assertRaises(ValueError):
                self.model._resolve(outside)
        finally:
            self.model.ignore_sorting_right_roll_held = False

    def test_missing_fresh_arm_feedback_is_not_filled_from_saved_preparation(self):
        changed = dict(self.q)
        del changed['left_elbow_joint']
        with self.assertRaises(ValueError):
            self.model.observe(changed)

    def test_a_real_table_intersection_is_blocked_by_unchanged_two_mm_rule(self):
        plan = copy.deepcopy(self.plan)
        wrist = self.model.data.xpos[self.model.model.body('left_wrist_yaw_link').id].copy()
        plan['scene_readback']['work_table']['pose']['position'] = dict(zip('xyz', wrist.tolist()))
        blocked_model = DynamicRobotModel(ROOT, plan, {})
        try:
            result = blocked_model.propose(self.q, self.observation['position_m'],
                self.observation['rotation'], [0., 0., 0.], .05, self.q)
            self.assertTrue(result['blocked'])
            self.assertIsNone(result['positions'])
            self.assertEqual(result['report']['reason'], 'measured_pose_cad')
            self.assertLessEqual(result['report']['cad']['minimum_distance_m'], .002)
        finally:
            blocked_model.close()

    def test_near_field_distance_query_preserves_collisions_and_servo_constraints(self):
        plan = copy.deepcopy(self.plan)
        wrist = self.model.data.xpos[self.model.model.body('left_wrist_yaw_link').id].copy()
        plan['scene_readback']['work_table']['pose']['position'] = dict(zip('xyz', wrist.tolist()))
        blocked_model = DynamicRobotModel(ROOT, plan, {})
        native = self.model._mujoco.mj_geomDistance
        try:
            for model, expected in ((self.model, True), (blocked_model, False)):
                for closure in (0., 1.):
                    model.set_hand_closure(closure)
                    model.observe(self.q)
                    model._distance_cache.clear()
                    caps = []
                    def queried(m, d, a, b, cap, segment):
                        caps.append(cap)
                        return native(m, d, a, b, cap, segment)
                    with patch.object(model._mujoco, 'mj_geomDistance', side_effect=queried):
                        near, gradients, rates = model._cad(constraints=True)
                    self.assertEqual(set(caps), {.02})
                    model._distance_cache.clear()
                    with patch.object(model._mujoco, 'mj_geomDistance',
                            side_effect=lambda m, d, a, b, cap, segment: native(m, d, a, b, .5, segment)):
                        full, full_gradients, full_rates = model._cad(constraints=True)
                    self.assertEqual(near['passed'], expected)
                    self.assertEqual(near['passed'], full['passed'])
                    self.assertEqual(near['failures'], full['failures'])
                    np.testing.assert_allclose(gradients, full_gradients, atol=1e-12)
                    np.testing.assert_allclose(rates, full_rates, atol=1e-12)
                    self.assertAlmostEqual(near['minimum_distance_m'], min(.02, full['minimum_distance_m']))
                    model._distance_cache.clear()
        finally:
            self.model.set_hand_closure(0.)
            blocked_model.close()

    def test_hand_closure_changes_only_left_finger_model(self):
        self.model.set_hand_closure(.5)
        self.model.observe(self.q)
        names = self.model.sequence.hand_model.joint_names
        self.assertTrue(any(abs(self.model.data.qpos[int(self.model.model.joint(n).qposadr[0])]) > 0 for n in names))
        for name in RIGHT_JOINTS:
            self.assertEqual(self.model.data.qpos[int(self.model.model.joint(name).qposadr[0])], self.q[name])

    def test_held_command_lag_has_fixed_bounds_and_full_cad_seam(self):
        model = DynamicRobotModel(ROOT, self.plan, {'conveyor_grasp_control_mode': 'fixed'})
        try:
            model.observe(self.q)
            command = {**self.q, 'torso_Joint': self.q['torso_Joint']+.032, 'Yaw_Joint': .004}
            model._command(command)
            model.observe(command)  # initial measured lag may settle to the old writer command
            with self.assertRaises(ValueError):
                model.observe({**command, 'torso_Joint': command['torso_Joint']+.0081})
            with self.assertRaises(ValueError):
                model._command({**command, 'torso_Joint': command['torso_Joint']+.001})
            checked_pitches = []
            def cad(**kwargs):
                pitch = float(model.data.qpos[model._addresses['Yaw_Joint']])
                checked_pitches.append(pitch)
                return dict(passed=pitch <= .002, minimum_distance_m=.01 if pitch <= .002 else 0.), [], []
            model._cad = cad
            result = model.propose_joint_step(self.q, [self.q[n] for n in LEFT_JOINTS], .05, command)
            self.assertTrue(result['blocked'])
            self.assertAlmostEqual(max(checked_pitches), .004)
        finally:
            model.close()


class ExactCadReportCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mujoco  # noqa: F401
        except ImportError:
            raise unittest.SkipTest('MuJoCo runtime unavailable')
        cls.plan, cls.q = prepared_fixture()
        cls.model = DynamicRobotModel(ROOT, cls.plan,
            {'conveyor_grasp_control_mode': 'fixed', 'conveyor_tracking_speed_profile': 'legacy'})

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def setUp(self):
        self.model._cad_report_cache_limit = 512
        self.model._cad_report_cache.clear()
        self.model.set_hand_closure(0.)
        self.model.observe(self.q)

    def test_exact_state_reused_after_another_pose_and_reports_are_isolated(self):
        model = self.model
        with patch.object(model, '_cad_uncached', wraps=model._cad_uncached) as query:
            first = model._cad()
            expected = copy.deepcopy(first)
            first[0]['failures'].append({'caller_annotation': True})
            model.observe({**self.q, LEFT_JOINTS[0]: self.q[LEFT_JOINTS[0]]+.001})
            model._cad()
            model.observe(self.q)
            repeated = model._cad()
            self.assertEqual(repeated, expected)
            repeated[0]['minimum_pair'] = ['changed by caller']
            self.assertEqual(model._cad(), expected)
            self.assertEqual(query.call_count, 2)

    def test_even_one_ulp_in_either_arm_is_a_different_state(self):
        model = self.model
        with patch.object(model, '_cad_uncached', wraps=model._cad_uncached) as query:
            model._cad()
            for name in (LEFT_JOINTS[0], RIGHT_JOINTS[0]):
                model.observe({**self.q, name: np.nextafter(self.q[name], float('inf'))})
                model._cad()
            self.assertEqual(query.call_count, 3)

    def test_closed_hand_does_not_reuse_open_hand_report(self):
        model = self.model
        with patch.object(model, '_cad_uncached', wraps=model._cad_uncached) as query:
            opened = model._cad()
            model.set_hand_closure(.5)
            model.observe(self.q)
            closed = model._cad()
            self.assertEqual(closed[0]['hand_closure_fraction'], .5)
            model.set_hand_closure(0.)
            model.observe(self.q)
            self.assertEqual(model._cad(), opened)
            self.assertEqual(query.call_count, 2)

    def test_changed_table_geometry_and_world_boxes_invalidate_cached_report(self):
        model = self.model
        geom = model.model.geom('conveyor_work_table')
        original_pos, original_size = geom.pos.copy(), geom.size.copy()
        boxes = copy.deepcopy(model.sequence.core.boxes)
        try:
            for attribute in ('position', 'size', 'proxy_box'):
                with self.subTest(attribute=attribute):
                    model._cad_report_cache.clear()
                    with patch.object(model, '_cad_uncached', wraps=model._cad_uncached) as query:
                        model._cad()
                        if attribute == 'position':
                            geom.pos[0] += .001
                            model.sequence.core.boxes[0]['position'][0] += .001
                        elif attribute == 'size':
                            geom.size[0] += .001
                            model.sequence.core.boxes[0]['size'][0] += .002
                        else:
                            model.sequence.core.boxes[0]['position'][0] += .001
                        model.sequence.core._forward()
                        if attribute == 'proxy_box':
                            # A mismatched registration must be rejected, not
                            # hidden by the previously valid exact-state hit.
                            with self.assertRaisesRegex(ValueError, 'World box dimensions/frame'):
                                model._cad()
                            self.assertEqual(query.call_count, 2)
                            self.assertEqual(len(model._cad_report_cache), 0)
                            continue
                        updated = model._cad()
                        self.assertEqual(query.call_count, 2)
                        self.assertEqual(len(model._cad_report_cache), 1)
                        # Compare against completely fresh proxy/distance work,
                        # including when size changes without any pose change.
                        model._distance_cache.clear()
                        model._proxy_cache = None
                        self.assertEqual(updated, model._cad_uncached())
        finally:
            geom.pos[:], geom.size[:] = original_pos, original_size
            model.sequence.core.boxes[:] = boxes
            model.sequence.core._forward()

    def test_changed_collision_policy_and_proxy_geometry_invalidate(self):
        model = self.model
        pair = next(iter(model._pairs))
        collision = model.sequence.core._collision
        radii = next(iter(collision.groups.values()))[2]
        original_radius = radii[0]
        try:
            with patch.object(model, '_cad_uncached', wraps=model._cad_uncached) as query:
                model._cad()
                model._pairs.remove(pair)
                model._cad()
                radii[0] += .001
                model._cad()
                self.assertEqual(query.call_count, 3)
                self.assertEqual(len(model._cad_report_cache), 1)
        finally:
            model._pairs.add(pair)
            radii[0] = original_radius

    def test_servo_constraints_always_use_original_query(self):
        model = self.model
        model._cad()
        with patch.object(model, '_cad_uncached', wraps=model._cad_uncached) as query:
            first = model._cad(constraints=True)
            second = model._cad(constraints=True)
            self.assertEqual(query.call_count, 2)
            self.assertTrue(all(call.kwargs['constraints'] for call in query.call_args_list))
            self.assertEqual(first[0], second[0])
            np.testing.assert_array_equal(first[1], second[1])
            np.testing.assert_array_equal(first[2], second[2])

    def test_report_cache_is_bounded_lru(self):
        model = self.model
        model._cad_report_cache_limit = 2
        def visit(offset):
            model.observe({**self.q, LEFT_JOINTS[0]: self.q[LEFT_JOINTS[0]]+offset})
            return model._cad()
        with patch.object(model, '_cad_uncached', wraps=model._cad_uncached) as query:
            visit(0.)
            visit(.001)
            visit(0.)  # Make the original pose most recently used.
            visit(.002)
            visit(0.)
            self.assertEqual(query.call_count, 3)
            self.assertEqual(len(model._cad_report_cache), 2)
            visit(.001)  # Evicted pose requires an exact query again.
            self.assertEqual(query.call_count, 4)


class CoordinatedRobotModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mujoco  # noqa: F401
        except ImportError:
            raise unittest.SkipTest('MuJoCo runtime unavailable')
        cls.plan, cls.q = prepared_fixture()
        cls.model = DynamicRobotModel(ROOT, cls.plan, {'conveyor_tracking_speed_profile': 'legacy'})

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def setUp(self):
        self.model.set_hand_closure(0.)
        self.observation = self.model.observe(self.q)

    def test_default_matches_simulation_eight_dofs_and_waist_fk_jacobian(self):
        self.assertEqual(self.model.joint_names, LEFT_JOINTS+['torso_Joint'])
        self.assertEqual(self.observation['jacobian'].shape, (6, 8))
        self.assertFalse(self.observation['waist_held'])
        epsilon = 1e-6
        from g1_move.conveyor_sim import _rotation_error
        a = self.model.observe({**self.q, 'torso_Joint': self.q['torso_Joint']+epsilon})
        b = self.model.observe({**self.q, 'torso_Joint': self.q['torso_Joint']-epsilon})
        actual = np.r_[(a['position_m']-b['position_m'])/(2*epsilon),
                        _rotation_error(a['rotation'], b['rotation'])/(2*epsilon)]
        np.testing.assert_allclose(self.observation['jacobian'][:, -1], actual, atol=1e-8)

    def test_global_step_moves_waist_with_original_real_caps_and_fixed_pitch(self):
        waypoint = np.array([self.q[n] for n in self.model.joint_names])
        waypoint[-1] += .02
        result = self.model.propose_joint_step(self.q, waypoint, .05, self.q)
        self.assertFalse(result['blocked'], result)
        self.assertGreater(result['positions']['torso_Joint'], self.q['torso_Joint'])
        self.assertLessEqual(result['positions']['torso_Joint']-self.q['torso_Joint'], .075*.05+1e-12)
        self.assertEqual(result['positions']['Yaw_Joint'], self.q['Yaw_Joint'])
        self.assertEqual(result['report']['control_dofs'], 8)
        self.assertFalse(result['report']['waist_held'])

    def test_waist_moves_right_arm_geometry_while_right_joint_reference_stays_fixed(self):
        body = self.model.model.body('right_wrist_yaw_link').id
        before = self.model.data.xpos[body].copy()
        changed = {**self.q, 'torso_Joint': self.q['torso_Joint']+.1}
        self.model.observe(changed)
        self.assertGreater(np.linalg.norm(self.model.data.xpos[body]-before), .01)
        for name in RIGHT_JOINTS:
            self.assertEqual(self.model.data.qpos[self.model._addresses[name]], self.q[name])
        self.assertIn(('right_wrist_yaw_link', 'work_table'), self.model._pairs)
        report, gradients, _ = self.model._cad(constraints=True)
        self.assertGreater(report['checked_geom_pairs'], 0)
        for gradient in gradients:
            self.assertEqual(len(gradient), 8)

    def test_pitch_and_right_arm_still_require_unchanged_measured_references(self):
        for name, offset in (('right_shoulder_yaw_joint', .0121), ('Yaw_Joint', .009)):
            with self.assertRaises(ValueError):
                self.model.observe({**self.q, name: self.q[name]+offset})

    def test_tracking_uses_eight_dofs_and_real_speed_caps(self):
        result = self.model.propose(self.q, self.observation['position_m']+[0., .002, 0.],
            self.observation['rotation'], [0., 0., 0.], .05, self.q)
        self.assertFalse(result['blocked'], result)
        self.assertEqual(result['report']['control_dofs'], 8)
        for i, name in enumerate(self.model.joint_names):
            self.assertLessEqual(abs(result['positions'][name]-self.q[name]), self.model.speed_caps[i]*.05+1e-10)

    def test_invalid_modes_profiles_and_above_selected_speed_are_not_accepted(self):
        for config in ({'conveyor_grasp_control_mode': 'anything'}, {'waist_speed_rad_s': .751},
                       {'conveyor_tracking_speed_profile': 'unknown'}):
            with self.assertRaises(ValueError):
                DynamicRobotModel(ROOT, self.plan, config)

    def test_second_step_default_matches_simulation_without_teleop_speed_clamp(self):
        model = DynamicRobotModel(ROOT, self.plan, {'arms': {'velocity_rad_s': .15},
                                                   'waist': {'velocity_rad_s': .075}})
        try:
            self.assertEqual(model.speed_profile, 'simulation_aligned')
            self.assertEqual(model.arm_speed, .75)
            self.assertEqual(model.waist_speed, .75)
            np.testing.assert_array_equal(model.speed_caps, np.full(8, .75))
            waypoint = np.array([self.q[name] for name in model.joint_names])
            waypoint[0] += .1
            waypoint[-1] += .1
            # Isolate the velocity limiter; separate tests cover actual CAD.
            model._cad = lambda **_kwargs: (dict(passed=True, minimum_distance_m=.01), [], {})
            result = model.propose_joint_step(self.q, waypoint, .1, self.q)
            self.assertFalse(result['blocked'])
            self.assertAlmostEqual(result['positions'][LEFT_JOINTS[0]]-self.q[LEFT_JOINTS[0]], .075)
            self.assertAlmostEqual(result['positions']['torso_Joint']-self.q['torso_Joint'], .075)
            self.assertEqual(result['positions']['Yaw_Joint'], self.q['Yaw_Joint'])
        finally:
            model.close()


if __name__ == '__main__':
    unittest.main()
