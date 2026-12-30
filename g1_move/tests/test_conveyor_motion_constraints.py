"""Bounded avoidance mathematics and tiny CAD models; no full robot or renderer."""
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from g1_move.conveyor_motion_constraints import (project_bounded_velocity,
                                                registered_mesh_velocity_constraints,
                                                solve_tracking_velocity)


class MetricProjectionTests(unittest.TestCase):
    def test_single_constraint_matches_analytic_ik_metric_projection(self):
        hessian = np.array([[4., 1.], [1., 2.]])
        nominal = np.array([-.3, .1])
        gradient = np.array([1., 2.])
        minimum = .2
        direction = np.linalg.solve(hessian, gradient)
        expected = nominal+direction*(minimum-gradient@nominal)/(gradient@direction)
        actual, report = project_bounded_velocity(nominal, hessian, [-1., -1.], [1., 1.],
                                                  [gradient], [minimum])
        self.assertTrue(report['feasible'])
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_joint_bounds_and_separation_survive_coupled_projection(self):
        velocity, report = project_bounded_velocity([-.8, .1], [[10., 9.], [9., 10.]],
            [-.2, -.2], [.2, .2], [[1., 1.]], [.15])
        self.assertTrue(report['feasible'])
        self.assertTrue(np.all(velocity >= -.2) and np.all(velocity <= .2))
        self.assertGreaterEqual(velocity.sum(), .15-1e-8)

    def test_conflicting_constraints_never_return_a_clipped_unsafe_velocity(self):
        velocity, report = project_bounded_velocity([0.], [[1.]], [-1.], [1.],
                                                  [[1.], [-1.]], [.1, .1], max_iterations=20)
        self.assertIsNone(velocity)
        self.assertFalse(report['feasible'])

    def test_waist_contribution_can_require_retrying_a_slower_candidate(self):
        arm_gradient, waist_gradient, minimum_rate = np.array([1.]), 1., 0.
        for waist, feasible in ((-.3, False), (0., True)):
            velocity, report = project_bounded_velocity([-.1], [[1.]], [-.2], [.2],
                [arm_gradient], [minimum_rate-waist_gradient*waist])
            self.assertEqual(report['feasible'], feasible)
            if feasible:
                self.assertGreaterEqual(float(arm_gradient@velocity+waist_gradient*waist), -1e-8)

    def test_no_constraint_preserves_already_bounded_tracking_velocity(self):
        nominal = [.1, -.2, .05, 0., .3, -.1, .04]
        velocity, report = project_bounded_velocity(nominal, np.eye(7), [-.5]*7, [.5]*7)
        np.testing.assert_array_equal(velocity, nominal)
        self.assertFalse(report['changed'])

    def test_invalid_metric_or_nonfinite_gradient_cannot_authorize_motion(self):
        with self.assertRaises(np.linalg.LinAlgError):
            project_bounded_velocity([0.], [[-1.]], [-1.], [1.])
        with self.assertRaises(ValueError):
            project_bounded_velocity([0.], [[1.]], [-1.], [1.], [[float('nan')]], [0.])

    def test_negative_active_multiplier_releases_constraint(self):
        velocity, report = project_bounded_velocity([1., 1.], [[1., .9], [.9, 1.]], [0., 0.], [2., 2.])
        np.testing.assert_allclose(velocity, [1., 1.], atol=1e-8)
        self.assertTrue(report['optimal'])
        self.assertGreaterEqual(report['released_constraint_count'], 1)

    def test_iteration_limit_is_not_reported_as_proven_infeasibility(self):
        velocity, report = project_bounded_velocity([1., 1.], [[1., .9], [.9, 1.]], [0., 0.], [2., 2.],
                                                  max_iterations=1)
        self.assertIsNone(velocity)
        self.assertEqual(report['reason'], 'active_set_iteration_limit')
        self.assertEqual(report['feasibility'], 'feasible')  # Zero was a verified feasible start.
        self.assertFalse(report['optimal'])

    def test_single_constraint_proof_and_numerical_failure_are_distinct(self):
        velocity, report = project_bounded_velocity([0.], [[1.]], [-1.], [1.], [[1.]], [2.])
        self.assertIsNone(velocity)
        self.assertEqual(report['feasibility'], 'proven_infeasible')
        velocity, report = project_bounded_velocity([0., 0.], np.diag([1., 1e-15]), [-1., -1.], [1., 1.])
        self.assertIsNone(velocity)
        self.assertEqual(report['feasibility'], 'unknown')
        self.assertEqual(report['reason'], 'ill_conditioned_projection_metric')

    def test_active_set_matches_independent_two_dimensional_face_enumeration(self):
        # In two dimensions the exact optimum is interior, on one edge, or at
        # a vertex. Enumerating these candidates independently checks objective
        # optimality, including cases where a nonzero feasible start is needed.
        rng = np.random.default_rng(20261025)
        for _ in range(30):
            rotation, _ = np.linalg.qr(rng.normal(size=(2, 2)))
            hessian = rotation@np.diag([1., 10.**rng.uniform(0., 4.)])@rotation.T
            nominal = rng.normal(size=2)
            gradients = rng.normal(size=(3, 2))
            gradients /= np.linalg.norm(gradients, axis=1)[:, None]
            rates = gradients@np.array([.2, -.2])-rng.uniform(.04, .25, size=3)
            rows = np.vstack((gradients, np.eye(2), -np.eye(2)))
            limits = np.r_[rates, [-.6, -.6, -.6, -.6]]
            candidates = [nominal]
            for row, limit in zip(rows, limits):
                direction = np.linalg.solve(hessian, row)
                candidates.append(nominal+direction*(limit-row@nominal)/(row@direction))
            for first, second in itertools.combinations(range(len(rows)), 2):
                active = rows[[first, second]]
                if abs(np.linalg.det(active)) > 1e-10:
                    candidates.append(np.linalg.solve(active, limits[[first, second]]))
            costs = [float((v-nominal)@hessian@(v-nominal)) for v in candidates
                     if np.all(rows@v >= limits-1e-8)]
            expected = min(costs)
            velocity, report = project_bounded_velocity(nominal, hessian, [-.6]*2, [.6]*2, gradients, rates)
            self.assertIsNotNone(velocity, report)
            self.assertTrue(np.all(rows@velocity >= limits-1e-8))
            actual = float((velocity-nominal)@hessian@(velocity-nominal))
            self.assertAlmostEqual(actual, expected, delta=1e-5*max(1., expected))


class JointTrackingObjectiveTests(unittest.TestCase):
    def setUp(self):
        # Arm/waist can produce the same world TCP translation, but increasing
        # shoulder clearance prohibits a negative first-arm velocity.
        self.jacobian = np.zeros((1, 8))
        self.jacobian[0, [0, 7]] = 1.
        self.gradient = np.zeros(8)
        self.gradient[0] = 1.

    def test_eighth_dof_preserves_tcp_task_where_fixed_waist_cannot(self):
        fixed, fixed_report = solve_tracking_velocity(self.jacobian[:, :7], [-.1], [-.5]*7, [.5]*7,
            [self.gradient[:7]], [0.])
        joint, joint_report = solve_tracking_velocity(self.jacobian, [-.1], [-.5]*8, [.5]*8,
            [self.gradient], [0.], waist_index=7, waist_preference=.15)
        self.assertTrue(fixed_report['feasible'] and joint_report['feasible'])
        self.assertGreater(fixed_report['task_residual_norm'], .09)
        self.assertLess(joint_report['task_residual_norm'], .0001)
        self.assertGreaterEqual(joint[0], -1e-8)
        self.assertLess(joint[7], -.09)  # Waist may oppose its soft heading bias.
        self.assertEqual(joint_report['dof_count'], 8)
        self.assertEqual(fixed_report['dof_count'], 7)

    def test_waist_position_and_speed_bounds_remain_hard(self):
        current_waist, maximum_waist, dt = .9998, 1., .01
        low, high = np.full(8, -.25), np.full(8, .25)
        high[7] = min(.25, (maximum_waist-current_waist)/dt)
        velocity, report = solve_tracking_velocity(self.jacobian, [.1], low, high,
            [-self.gradient], [0.], waist_index=7, waist_preference=.2)
        self.assertTrue(report['feasible'])
        self.assertTrue(np.all(velocity >= low) and np.all(velocity <= high))
        self.assertLessEqual(current_waist+dt*velocity[7], maximum_waist)
        self.assertLessEqual(velocity[0], 1e-8)
        self.assertGreater(report['task_residual_norm'], .07)

    def test_waist_preference_is_soft_relative_to_world_tcp_task(self):
        jacobian = np.zeros((1, 8)); jacobian[0, 7] = 1.
        velocity, report = solve_tracking_velocity(jacobian, [0.], [-.5]*8, [.5]*8,
            waist_index=7, waist_preference=.2)
        self.assertTrue(report['feasible'])
        self.assertLess(abs(velocity[7]), .00005)
        self.assertEqual(report['regularization'], 1e-4)
        self.assertEqual(report['waist_preference_weight'], 1e-4)

    def test_joint_optimization_does_not_relax_incompatible_constraints(self):
        velocity, report = solve_tracking_velocity(self.jacobian, [-.1], [-.5]*8, [.5]*8,
            [self.gradient, -self.gradient], [.1, .1], waist_index=7)
        self.assertIsNone(velocity)
        self.assertFalse(report['feasible'])

    def test_smaller_trust_region_must_resolve_outward_constraint(self):
        # A previously feasible velocity must not simply be scaled below the
        # required outward rate when nonlinear collision checking requests retry.
        for bound, feasible in ((.1, True), (.01, False)):
            velocity, report = solve_tracking_velocity(self.jacobian, [0.], [-bound]*8, [bound]*8,
                [self.gradient], [.02], waist_index=7)
            self.assertEqual(report['feasible'], feasible)
            if feasible:
                self.assertGreaterEqual(velocity[0], .02-1e-8)
            else:
                self.assertIsNone(velocity)

    def test_episode02_all_four_saved_candidates_converge_without_relaxed_bounds(self):
        case = json.loads((Path(__file__).parent/'fixtures/conveyor_qp_episode02.json').read_text())
        gradient = np.asarray(case['gradients'])
        rates = np.asarray(case['minimum_rates'])
        for scale in case['trust_region_scales']:
            with self.subTest(scale=scale):
                low, high = np.asarray(case['lower'])*scale, np.asarray(case['upper'])*scale
                velocity, report = solve_tracking_velocity(case['jacobian'], case['desired_twist'], low, high,
                    gradient, rates, **case['kwargs'])
                self.assertTrue(report['feasible'] and report['optimal'])
                self.assertEqual(report['feasibility'], 'feasible')
                self.assertLessEqual(report['iterations'], 20)
                self.assertTrue(np.all(velocity >= low) and np.all(velocity <= high))
                self.assertTrue(np.all(gradient@velocity >= rates-1e-10))
                self.assertLessEqual(report['maximum_normalized_violation'], 1e-8)
                self.assertLessEqual(report['stationarity_residual'], 1e-8)
                self.assertGreaterEqual(report['minimum_active_multiplier'], -1e-8)


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'Requires the existing sequence module dependency')
class TrackingHookTests(unittest.TestCase):
    def make_sequence(self, *, mode='coordinated', captured=False, reject_count=0):
        from g1_move.conveyor_sequence import ConveyorSequence

        sim = ConveyorSequence.__new__(ConveyorSequence)
        sim.config = dict(mode=mode, motion_speed_scale=1)
        sim.data = SimpleNamespace(qpos=np.r_[np.zeros(7), .2])
        sim._captured, sim._height = captured, .08
        sim._clearance, sim.baseline = object(), {}
        sim.status, sim.terminal_reason = 'running', None
        sim.collision, sim._collision_limited_ticks = {}, 0
        jacobian = np.zeros((3, 8)); jacobian[0, [0, 7]] = 1.
        sim.forward_positions, sim.collision_checks = [], 0
        sim.core = SimpleNamespace(arm_dofs=np.arange(7), arm_qpos=np.arange(7), waist_dof=7, waist_qpos=7,
            arm_min=np.full(7, -1.), arm_max=np.full(7, 1.), waist_min=-1., waist_max=1.,
            target=np.array([.3, .2, .08]), initial_torso_origin=np.zeros(3),
            _jacobian=lambda: (jacobian, np.zeros((3, 8))),
            _errors=lambda: (np.array([.1, 0., 0.]), np.zeros(3)),
            _forward=lambda: sim.forward_positions.append(sim.data.qpos.copy()))

        def check_collisions():
            sim.collision_checks += 1
            return dict(self_collisions=[], world_collisions=(
                [dict(obstacle='registered_world_collision')] if sim.collision_checks <= reject_count else []))

        sim._check_collisions = check_collisions
        return sim

    def test_only_arm_only_mode_keeps_waist_fixed_after_capture(self):
        for mode, captured, dofs in (('arm_only', False, 7), ('arm_only', True, 7),
                                     ('coordinated', True, 8), ('coordinated', False, 8)):
            with self.subTest(mode=mode, captured=captured):
                sim = self.make_sequence(mode=mode, captured=captured)
                with patch('g1_move.conveyor_motion_constraints.registered_mesh_velocity_constraints',
                           return_value=([], {})) as constraints:
                    self.assertTrue(sim._tracking_motion(np.zeros(3)))
                self.assertEqual(len(constraints.call_args.args[2]), dofs)
                self.assertEqual(sim.collision['active_motion_constraints']['dof_count'], dofs)
                if dofs == 7:
                    self.assertEqual(sim.data.qpos[7], .2)
                self.assertEqual(sim.collision_checks, 1)

    def test_captured_coordinated_waist_remains_available_without_heading_target(self):
        sim = self.make_sequence(captured=True)
        # The world TCP error comes from _errors; no bearing to a conveyor
        # object or even a torso origin may be requested after capture.
        del sim.core.target
        del sim.core.initial_torso_origin
        with patch('g1_move.conveyor_motion_constraints.registered_mesh_velocity_constraints', return_value=([], {})):
            self.assertTrue(sim._tracking_motion(np.zeros(3)))
        report = sim.collision['active_motion_constraints']
        self.assertEqual(report['dof_count'], 8)
        self.assertEqual(report['waist_preference_rad_s'], 0.)
        self.assertNotEqual(sim.data.qpos[7], .2)
        self.assertLessEqual(abs(report['waist_velocity_rad_s']), .075)
        self.assertEqual(sim.collision_checks, 1)

    def test_collision_retry_restores_then_resolves_and_checks_again(self):
        sim = self.make_sequence(reject_count=1)
        original = sim.data.qpos.copy()
        with patch('g1_move.conveyor_motion_constraints.registered_mesh_velocity_constraints', return_value=([], {})):
            self.assertTrue(sim._tracking_motion(np.zeros(3)))
        self.assertEqual(sim.collision_checks, 2)
        np.testing.assert_array_equal(sim.forward_positions[1], original)
        self.assertEqual(sim.collision['active_motion_constraints']['trust_region_scale'], .5)
        self.assertIn('rejected_motion_proposal', sim.collision)
        self.assertTrue(np.all(np.abs(sim.data.qpos[:7]-original[:7]) <= .075*.01+1e-12))
        self.assertLessEqual(abs(sim.data.qpos[7]-original[7]), .0375*.01+1e-12)

    def test_all_nonlinear_candidates_rejected_leave_original_pose(self):
        sim = self.make_sequence(reject_count=4)
        original = sim.data.qpos.copy()
        with patch('g1_move.conveyor_motion_constraints.registered_mesh_velocity_constraints', return_value=([], {})):
            self.assertFalse(sim._tracking_motion(np.zeros(3)))
        self.assertEqual(sim.status, 'blocked')
        self.assertEqual(sim.collision_checks, 4)
        np.testing.assert_array_equal(sim.data.qpos, original)


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'Requires existing MuJoCo for a tiny CAD model')
class TinyRegisteredCadTests(unittest.TestCase):
    def setUp(self):
        import mujoco
        from g1_move.conveyor_clearance import HandMeshClearance

        self.mujoco = mujoco
        # Shared torso motion must cancel from shoulder/torso separation. The
        # arm slider gives an independent, analytically known distance gradient.
        vertices = ' '.join(f'{x} {y} {z}' for x in (-.005, .005)
                            for y in (-.005, .005) for z in (-.005, .005))
        self.model = mujoco.MjModel.from_xml_string(f'''
        <mujoco><asset><mesh name="cad" vertex="{vertices}"/></asset>
        <default><geom type="mesh" mesh="cad" group="1" contype="0" conaffinity="0"/></default>
        <worldbody><body name="torso_link"><joint name="waist" type="slide" axis="0 1 0"/>
          <geom/>
          <body name="left_shoulder_roll_link" pos=".018 0 0">
            <joint name="arm" type="slide" axis="1 0 0"/><geom/></body>
          <body name="left_shoulder_yaw_link" pos="1 0 0"><geom/></body>
          <body name="logo_link" pos="2 0 0"><geom/></body>
          <body name="left_elbow_link" pos="3 0 0"><geom/></body>
          <body name="left_wrist_yaw_link" pos="4 0 0"><geom/></body>
        </body>
        <!-- Keep the additional registered column/right-arm pairs well clear;
             this fixture isolates the left shoulder/torso gradient. -->
        <body name="Pitching_Link" pos="10 0 0"><geom/></body>
        <body name="right_wrist_pitch_link" pos="11 0 0"><geom/></body>
        <body name="right_wrist_roll_link" pos="12 0 0"><geom/></body>
        <body name="right_wrist_yaw_link" pos="13 0 0"><geom/></body>
        <body name="right_elbow_link" pos="14 0 0"><geom/></body>
        </worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        self.clearance = HandMeshClearance(self.model)
        self.arm_qpos = int(self.model.joint('arm').qposadr[0])
        self.dofs = [int(self.model.joint('arm').dofadr[0]), int(self.model.joint('waist').dofadr[0])]
        mujoco.mj_forward(self.model, self.data)

    def test_cad_gradient_matches_finite_difference_and_common_motion_cancels(self):
        constraints, report = registered_mesh_velocity_constraints(self.clearance, self.data, self.dofs)
        self.assertEqual(len(constraints), 1)
        item = constraints[0]
        self.assertAlmostEqual(item['distance_m'], .008, places=7)
        self.assertEqual(report['hard_margin_m'], .002)
        self.assertEqual(report['target_distance_m'], .004)
        values = []
        for offset in (-1e-6, 1e-6):
            self.data.qpos[self.arm_qpos] = offset
            self.mujoco.mj_forward(self.model, self.data)
            values.append(self.clearance._structural_evidence(self.data,
                'left_shoulder_roll_link', 'torso_link')['minimum_distance_m'])
        numerical = (values[1]-values[0])/2e-6
        np.testing.assert_allclose(item['gradient'], [numerical, 0.], atol=1e-6)
        self.assertAlmostEqual(item['minimum_rate_m_s'], -.008, places=7)

    def test_near_hard_margin_requests_outward_motion_without_lowering_margin(self):
        self.data.qpos[self.arm_qpos] = -.0055  # 2.5 mm CAD gap.
        self.mujoco.mj_forward(self.model, self.data)
        constraints, _ = registered_mesh_velocity_constraints(self.clearance, self.data, self.dofs)
        item = constraints[0]
        velocity, report = project_bounded_velocity([-.05], [[1.]], [-.1], [.1],
                                                   [item['gradient'][:1]], [item['minimum_rate_m_s']])
        self.assertTrue(report['feasible'])
        self.assertGreater(velocity[0], 0.)
        self.assertEqual(self.clearance.margin, .002)

    def test_at_hard_margin_or_missing_registration_fails_closed(self):
        self.data.qpos[self.arm_qpos] = -.0061
        self.mujoco.mj_forward(self.model, self.data)
        with self.assertRaises(ValueError):
            registered_mesh_velocity_constraints(self.clearance, self.data, self.dofs)
        self.data.qpos[self.arm_qpos] = 0.
        self.mujoco.mj_forward(self.model, self.data)
        self.model.geom_group[0] = 0
        with self.assertRaises(ValueError):
            registered_mesh_velocity_constraints(self.clearance, self.data, self.dofs)

    def test_distant_registered_meshes_add_no_active_constraints(self):
        self.data.qpos[self.arm_qpos] = .003
        self.mujoco.mj_forward(self.model, self.data)
        constraints, _ = registered_mesh_velocity_constraints(self.clearance, self.data, self.dofs)
        self.assertEqual(constraints, [])


if __name__ == '__main__':
    unittest.main()
