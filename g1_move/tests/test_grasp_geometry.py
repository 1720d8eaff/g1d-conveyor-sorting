"""Offline broad-phase collision policy tests with explicit synthetic geometry."""
import copy
import importlib.util
import unittest
import numpy as np


def request():
    geometry=dict(schema_version=1, hand='left_RH56H1',frame='left_rh56h1_raw_cad',units='metres',verified=False,
                  articulation_complete=False,execution_allowed=False,source={'kind':'synthetic_test'},
                  components=[dict(id='palm',kind='palm',min_m=[-.02,-.02,-.02],max_m=[.02,.02,.02]),
                              dict(id='finger',kind='finger',min_m=[.05,-.01,-.01],max_m=[.1,.01,.01])])
    return dict(schema_version=1, execution_allowed=False, frame='torso_link',hand='left_RH56H1',
                hand_frame='left_rh56h1_raw_cad',target_id='object',geometry=geometry,
                poses=[{'id':'grasp','T_scene_hand':np.eye(4).tolist()}],scene_boxes=[],point_clouds=[])


class GeometryContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('g1_move.grasp_geometry'), 'offline geometry not implemented')
        from g1_move import grasp_geometry
        self.api=grasp_geometry

    def test_unverified_clear_proxy_never_becomes_execution_ready(self):
        data=request();before=copy.deepcopy(data);r=self.api.check_hand_geometry(data)
        self.assertTrue(r['collision_free_for_proxy']);self.assertFalse(r['execution_allowed'])
        self.assertFalse(r['geometry_verified']);self.assertIn('articulation_incomplete',r['blockers'])
        self.assertEqual(data,before)

    def test_palm_environment_box_collision_rejects(self):
        data=request();data['scene_boxes']=[dict(id='table',role='environment',min_m=[0,0,0],max_m=[.01,.01,.01])]
        r=self.api.check_hand_geometry(data)
        self.assertFalse(r['collision_free_for_proxy']);self.assertEqual(r['collisions'][0]['component_id'],'palm')

    def test_finger_target_contact_needs_explicit_region_and_palm_cannot_be_exempted(self):
        data=request();data['point_clouds']=[dict(id='object',role='target',points_scene=[[.075,0,0]])]
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])
        data['contact_policy']=dict(target_id='object',allowed_component_ids=['finger'],allowed_pose_ids=['grasp'],
                                    regions_scene=[dict(min_m=[.06,-.02,-.02],max_m=[.09,.02,.02])])
        r=self.api.check_hand_geometry(data)
        self.assertTrue(r['collision_free_for_proxy']);self.assertEqual(len(r['allowed_contacts']),1)
        data['point_clouds'][0]['points_scene'].append([0,0,0])
        data['contact_policy']['allowed_component_ids'].append('palm')
        data['contact_policy']['regions_scene'][0]=dict(min_m=[-.1]*3,max_m=[.2]*3)
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])

    def test_sweep_detects_obstacle_between_clear_endpoints(self):
        data=request();a=np.eye(4);a[0,3]=1
        data['poses']=[dict(id='start',T_scene_hand=np.eye(4).tolist()),dict(id='end',T_scene_hand=a.tolist())]
        data['scene_boxes']=[dict(id='wall',role='environment',min_m=[.49,-.01,-.01],max_m=[.51,.01,.01])]
        r=self.api.check_hand_geometry(data)
        self.assertFalse(r['collision_free_for_proxy'])
        self.assertTrue(any(c['check']=='swept' for c in r['collisions']))
        self.assertFalse(any(c['check']=='pose' for c in r['collisions']))

    def test_rotating_sweep_contains_arc_extremum(self):
        data=request();r=np.diag([-1.,-1.,1.,1.])
        data['poses'].append(dict(id='rotated',T_scene_hand=r.tolist()))
        data['point_clouds']=[dict(id='wall',role='environment',points_scene=[[0,.075,0]])]
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])

    def test_tcp_poses_require_explicit_raw_mesh_transform(self):
        data=request();data['poses'][0]={'id':'grasp','T_scene_tcp':np.eye(4).tolist()}
        with self.assertRaisesRegex(ValueError,'T_tcp_hand'): self.api.check_hand_geometry(data)
        offset=np.eye(4);offset[0,3]=.5;data['T_tcp_hand']=offset.tolist()
        data['point_clouds']=[dict(id='wall',role='environment',points_scene=[[.5,0,0]])]
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])

    def test_invalid_transforms_points_boxes_and_execution_rejected(self):
        for mutate in [lambda p:p.__setitem__('execution_allowed',True),
                       lambda p:p['poses'][0]['T_scene_hand'][0].__setitem__(0,2),
                       lambda p:p.__setitem__('scene_boxes',[dict(id='wall',role='environment',min_m=[1]*3,max_m=[0]*3)]),
                       lambda p:p.__setitem__('point_clouds',[dict(id='wall',role='environment',points_scene=[[float('nan'),0,0]])])]:
            data=request();mutate(data)
            with self.assertRaises(ValueError):self.api.check_hand_geometry(data)

    def test_default_geometry_uses_recorded_mesh_bounds_and_cannot_claim_complete(self):
        data=request();del data['geometry'];r=self.api.check_hand_geometry(data)
        self.assertEqual(r['geometry_source']['triangle_count'],185555)
        self.assertFalse(r['geometry_verified']);self.assertIn('static_source_posture_only',r['blockers'])

    def test_contact_permission_never_exempts_environment_or_outside_region(self):
        data=request();data['contact_policy']=dict(target_id='object',allowed_component_ids=['finger'],allowed_pose_ids=['grasp'],
          regions_scene=[dict(min_m=[.07,-.01,-.01],max_m=[.08,.01,.01])])
        data['point_clouds']=[dict(id='table',role='environment',points_scene=[[.075,0,0]])]
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])
        data['point_clouds']=[dict(id='object',role='target',points_scene=[[.095,0,0]])]
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])

    def test_target_box_must_fit_entire_overlap_into_contact_region(self):
        data=request();data['contact_policy']=dict(target_id='object',allowed_component_ids=['finger'],allowed_pose_ids=['grasp'],
          regions_scene=[dict(min_m=[.07,-.02,-.02],max_m=[.08,.02,.02])])
        data['scene_boxes']=[dict(id='object',role='target',min_m=[.06,-.005,-.005],max_m=[.09,.005,.005])]
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])

    def test_geometry_retains_synthetic_scene_provenance(self):
        data=request();data['provenance']='synthetic_scene_fixture'
        self.assertEqual(self.api.check_hand_geometry(data)['provenance'],'synthetic_scene_fixture')

    def test_rotated_pose_uses_oriented_bounds_not_only_broad_aabb(self):
        data=request();data['geometry']['components']=[dict(id='finger',kind='finger',min_m=[-.1,-.005,-.005],max_m=[.1,.005,.005])]
        c=2**-.5;r=np.array([[c,-c,0,0],[c,c,0,0],[0,0,1,0],[0,0,0,1]])
        data['poses'][0]['T_scene_hand']=r.tolist()
        data['scene_boxes']=[dict(id='wall',role='environment',min_m=[-.069,.06,-.003],max_m=[-.06,.069,.003])]
        self.assertTrue(self.api.check_hand_geometry(data)['collision_free_for_proxy'])

    def test_tcp_sweep_accounts_for_mesh_offset_rotating_about_tcp(self):
        data=request();data['geometry']['components']=data['geometry']['components'][:1]
        offset=np.eye(4);offset[0,3]=.5
        data['T_tcp_hand']=offset.tolist()
        data['poses']=[dict(id='start',T_scene_tcp=np.eye(4).tolist()),dict(id='end',T_scene_tcp=np.diag([-1.,-1.,1.,1.]).tolist())]
        data['point_clouds']=[dict(id='wall',role='environment',points_scene=[[0,.5,0]])]
        self.assertFalse(self.api.check_hand_geometry(data)['collision_free_for_proxy'])

    def test_path_cannot_mix_hand_and_tcp_interpolation_origins(self):
        data=request();data['T_tcp_hand']=np.eye(4).tolist()
        data['poses'].append(dict(id='next',T_scene_tcp=np.eye(4).tolist()))
        with self.assertRaisesRegex(ValueError,'mix|origin'): self.api.check_hand_geometry(data)

    def test_geometry_requires_explicit_metres_and_rejects_conflicting_units(self):
        for units in [None,'millimetres','mm']:
            data=request()
            if units is None:data['geometry'].pop('units',None)
            else:data['geometry']['units']=units
            with self.assertRaisesRegex(ValueError,'unit|metre'):
                self.api.check_hand_geometry(data)
        data=request();data['units']='millimetres'
        with self.assertRaisesRegex(ValueError,'unit|metre'):
            self.api.check_hand_geometry(data)

    def test_nested_geometry_or_scene_unit_override_is_rejected(self):
        data=request();data['geometry']['components'][0]['units']='millimetres'
        with self.assertRaisesRegex(ValueError,'unit|metre'):
            self.api.check_hand_geometry(data)
        data=request();data['scene_boxes']=[dict(id='table',role='environment',min_m=[0,0,0],max_m=[1,1,1],units='millimetres')]
        with self.assertRaisesRegex(ValueError,'unit|metre'):
            self.api.check_hand_geometry(data)
