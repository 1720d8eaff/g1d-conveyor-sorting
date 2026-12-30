"""Known-value synthetic calibration checks; never a physical calibration."""
import copy
import importlib.util
import unittest
import numpy as np


def pose(x=0, y=0, z=0, angle=0):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.]])


def dataset(tcp=True):
    binding = dict(hand='left_RH56H1', profile_id='legacy_two_finger', grasp_frame='graspnet_parallel_jaw')
    data = dict(schema_version=1, execution_allowed=False, **binding)
    train, hold = [], []
    camera = pose(.2, -.1, .4, .4)
    offset = pose(.03, .01, -.02, .2)
    for i, width in enumerate([.025, .05, .075, .04]):
        sample = dict(sample_id=f's{i}', evidence_id=f'e{i}', acquisition_id=f'a{i}',
                      provenance='synthetic', aperture_m=width, depth_m=.02 + .001*(i if i < 3 else 1), **binding)
        if tcp:
            grasp = pose(.1*i, .02*i, .3, .3*i)
            sample.update(T_camera_grasp=grasp.tolist(), T_torso_tcp=(camera @ grasp @ offset).tolist())
        else:
            sample['angles'] = {'3': 1000 + 4000*width, '4': 1000 + 4000*width, '5': 1350, '6': 880}
        (train if i < 3 else hold).append(sample)
    data.update(training_samples=train, holdout_samples=hold)
    if tcp:
        data.update(T_torso_camera=camera.tolist(), camera_status='inherited_unverified', camera_evidence_id='camera-file')
    else:
        data.update(angle_unit='0.1_degree', command_domain='rh56h1_angle_0_1_degree', unchanged_channels=[1, 2],
                    channel_directions={'3':'increasing','4':'increasing','5':'constant','6':'constant'}, query_apertures_m=[.04])
    return data


class CalibrationContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('g1_move.grasp_calibration'), 'offline calibration not implemented')
        from g1_move import grasp_calibration
        self.api = grasp_calibration

    def test_tcp_recovers_rotated_known_transform_and_independent_holdout(self):
        data = dataset(); before = copy.deepcopy(data)
        result = self.api.fit_tcp_calibration(data)
        np.testing.assert_allclose(result['candidate']['T_grasp_tcp'], pose(.03,.01,-.02,.2), atol=1e-10)
        self.assertLess(result['holdout']['position_rmse_m'], 1e-10)
        self.assertLess(result['holdout']['angular_rmse_deg'], 1e-5)
        self.assertEqual(result['candidate']['status'], 'inferred')
        self.assertFalse(result['candidate']['verified'])
        self.assertFalse(result['execution_allowed'])
        self.assertEqual(result['camera_status'], 'inherited_unverified')
        self.assertEqual(result['candidate']['applicable_range']['aperture_m'], [.025,.075])
        self.assertEqual(data, before)

    def test_holdout_error_does_not_change_fit(self):
        data = dataset(); data['holdout_samples'][0]['T_torso_tcp'][0][3] += .02
        result = self.api.fit_tcp_calibration(data)
        np.testing.assert_allclose(result['candidate']['T_grasp_tcp'], pose(.03,.01,-.02,.2), atol=1e-10)
        self.assertAlmostEqual(result['holdout']['position_rmse_m'], .02)

    def test_tcp_rejects_duplicate_evidence_and_disguised_observation_leakage(self):
        for field in ['sample_id','evidence_id','acquisition_id']:
            data=dataset(); data['holdout_samples'][0][field]=data['training_samples'][0][field]
            with self.assertRaisesRegex(ValueError, 'independent|duplicate'):
                self.api.fit_tcp_calibration(data)
        data=dataset()
        for field in ['T_camera_grasp','T_torso_tcp']:
            data['holdout_samples'][0][field]=copy.deepcopy(data['training_samples'][0][field])
        with self.assertRaisesRegex(ValueError, 'duplicate|leak'):
            self.api.fit_tcp_calibration(data)

    def test_tcp_rejects_nonrigid_and_mixed_binding_and_missing_holdout(self):
        for mutate in [lambda p:p['training_samples'][0]['T_torso_tcp'][0].__setitem__(0,2),
                       lambda p:p['training_samples'][0].__setitem__('hand','right_RH56H1'),
                       lambda p:p.__setitem__('holdout_samples',[])]:
            data=dataset(); mutate(data)
            with self.assertRaises(ValueError): self.api.fit_tcp_calibration(data)

    def test_hand_fit_interpolates_and_preserves_unchanged_channels(self):
        result = self.api.fit_hand_profile(dataset(False))
        self.assertEqual(result['queries'][0]['angles'], {'3':1160.,'4':1160.,'5':1350.,'6':880.})
        self.assertEqual(result['candidate']['unchanged_channels'], [1,2])
        self.assertLess(result['holdout']['angle_rmse_deci_degree'], 1e-10)
        self.assertFalse(result['candidate']['active_for_offline_preview'])
        self.assertFalse(result['candidate']['verified'])

    def test_noisy_samples_produce_monotonic_bounded_fit(self):
        data=dataset(False)
        for sample, value in zip(data['training_samples'],[1200,1180,1300]): sample['angles']['3']=value
        result=self.api.fit_hand_profile(data)
        angles=result['candidate']['angle_knots']['3']
        self.assertTrue(np.all(np.diff(angles)>=0))
        self.assertAlmostEqual(angles[0],1190)
        self.assertAlmostEqual(angles[1],1190)

    def test_hand_rejects_extrapolation_unsafe_angles_and_normalized_anydex(self):
        for mutate in [lambda p:p.__setitem__('query_apertures_m',[.08]),
                       lambda p:p['training_samples'][0]['angles'].__setitem__('3',1700),
                       lambda p:p.__setitem__('command_domain','anydex_normalized_0_1000_reference_only'),
                       lambda p:p['training_samples'][0]['angles'].__setitem__('1',1200)]:
            data=dataset(False); mutate(data)
            with self.assertRaises(ValueError): self.api.fit_hand_profile(data)

    def test_holdout_outside_training_range_is_not_extrapolated(self):
        data=dataset(False); data['holdout_samples'][0]['aperture_m']=.08
        result=self.api.fit_hand_profile(data)
        self.assertFalse(result['holdout']['within_training_range'])
        self.assertEqual(result['holdout']['evaluated_count'],0)
        self.assertIsNone(result['holdout']['angle_rmse_deci_degree'])

    def test_nonfinite_and_execution_enabled_inputs_are_rejected(self):
        for fitter, tcp in [(self.api.fit_tcp_calibration,True),(self.api.fit_hand_profile,False)]:
            for key,value in [('execution_allowed',True),('schema_version',2)]:
                data=dataset(tcp);data[key]=value
                with self.assertRaises(ValueError): fitter(data)
            data=dataset(tcp);data['training_samples'][0]['aperture_m']=float('nan')
            with self.assertRaises(ValueError): fitter(data)

    def test_tcp_rotation_average_handles_wraparound_at_pi(self):
        data=dataset();camera=np.asarray(data['T_torso_camera'])
        for row,angle in zip(data['training_samples'],np.radians([179,180,-179])):
            row['T_torso_tcp']=(camera @ np.asarray(row['T_camera_grasp']) @ pose(.03,.01,-.02,angle)).tolist()
        data['holdout_samples'][0]['T_torso_tcp']=(camera @ np.asarray(data['holdout_samples'][0]['T_camera_grasp']) @ pose(.03,.01,-.02,np.pi)).tolist()
        result=self.api.fit_tcp_calibration(data)
        np.testing.assert_allclose(np.asarray(result['candidate']['T_grasp_tcp'])[:3,:3],np.diag([-1,-1,1]),atol=1e-10)
        self.assertLess(result['holdout']['angular_rmse_deg'],1e-5)

    def test_query_depth_outside_fit_is_rejected_without_angle_prediction(self):
        data=dataset(False);data['query_depth_m']=.5
        with self.assertRaisesRegex(ValueError,'depth|range'):
            self.api.fit_hand_profile(data)

    def test_per_sample_angle_domain_cannot_contradict_top_level(self):
        for field,value in [('angle_unit','normalized_0_1000'),
                            ('command_domain','anydex_normalized_0_1000_reference_only')]:
            data=dataset(False)
            # Some AnyDex values overlap RH56H1's valid numeric interval;
            # schema consistency must reject before treating those as angles.
            for row in data['training_samples']+data['holdout_samples']:
                row['angles']={'3':1000,'4':1000,'5':1000,'6':1000}
            data['training_samples'][0][field]=value
            with self.assertRaisesRegex(ValueError,'domain|unit|AnyDex'):
                self.api.fit_hand_profile(data)

    def test_declared_matching_sample_domain_is_retained_as_valid_evidence(self):
        data=dataset(False)
        for row in data['training_samples']+data['holdout_samples']:
            row.update(angle_unit='0.1_degree',command_domain='rh56h1_angle_0_1_degree')
        result=self.api.fit_hand_profile(data)
        self.assertEqual(result['queries'][0]['angles']['3'],1160.)

    def test_tcp_rejects_nonunique_proper_rotation_mean_even_when_sum_full_rank(self):
        data=dataset();camera=np.asarray(data['T_torso_camera'])
        rotations=[np.diag([1.,-1.,-1.]),np.diag([-1.,1.,-1.]),np.diag([-1.,-1.,1.])]
        for row,rotation in zip(data['training_samples'],rotations):
            offset=np.eye(4);offset[:3,:3]=rotation
            row['T_torso_tcp']=(camera @ np.asarray(row['T_camera_grasp']) @ offset).tolist()
        with self.assertRaisesRegex(ValueError,'ambiguous|unique|degenerate'):
            self.api.fit_tcp_calibration(data)
