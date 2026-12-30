"""Model safety and independent FK contract tests (no CUDA or hardware)."""
import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from g1_move.model import (load_model, forward_kinematics, link_transforms,
                           build_curobo_config, web_geometry, quaternion_xyzw, collision_report)

ROOT = Path(__file__).resolve().parents[1]

class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = load_model(ROOT)
        self.state = json.loads((ROOT / 'config/offline_state.json').read_text())
        self.joints = self.state['joint_positions']

    def test_contract_joint_order_limits_and_unverified(self):
        self.assertEqual(self.model['joint_names'], [f'left_{x}_joint' for x in
            ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']])
        self.assertFalse(any(self.model[k] for k in ['model_verified','tcp_verified','station_verified']))
        self.assertAlmostEqual(self.model['joint_limits']['left_wrist_yaw_joint'][1], 1.614429558)
        self.assertNotIn('right_elbow_joint', self.model['fixed_joint_defaults'])
        self.assertIn('right_elbow_joint', self.model['measured_required_joints'])

    def test_fk_zero_golden_pose_and_unit_quaternion(self):
        q = dict(self.joints)
        q.update({name: 0. for name in self.model['joint_names']})
        p = forward_kinematics(self.model, q)
        # Source joint origins + confirmed -90 degree palm clocking about its own origin.
        np.testing.assert_allclose(p['position'], [0.3872469632798835, 0.17762258612202916, 0.11722448838540561], atol=2e-8)
        self.assertAlmostEqual(sum(v*v for v in p['quaternion_xyzw']), 1., places=12)

    def test_quaternion_xyzw_180_degree_rotations(self):
        np.testing.assert_allclose(quaternion_xyzw(np.diag([1.,-1.,-1.])), [1,0,0,0], atol=1e-14)
        np.testing.assert_allclose(quaternion_xyzw(np.diag([-1.,1.,-1.])), [0,1,0,0], atol=1e-14)

    def test_waist_changes_lower_geometry_not_torso_relative_tcp(self):
        q = dict(self.joints); q['torso_Joint'] += .2
        np.testing.assert_allclose(forward_kinematics(self.model,q)['position'], forward_kinematics(self.model,self.joints)['position'], atol=1e-12)
        self.assertFalse(np.allclose(link_transforms(self.model,q)['AGV_link'], link_transforms(self.model,self.joints)['AGV_link']))

    def test_missing_observed_fixed_joint_is_rejected(self):
        q = dict(self.joints); del q['right_elbow_joint']
        with self.assertRaisesRegex(ValueError, 'right_elbow_joint'):
            web_geometry(self.model,q)
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError,'right_elbow_joint'):
            build_curobo_config(self.model,q,d)

    def test_full_snapshot_matches_independent_fk(self):
        with tempfile.TemporaryDirectory() as d:
            path = build_curobo_config(self.model,self.joints,d)
            cfg = json.loads(Path(path).read_text())['robot_cfg']['kinematics']
            self.assertEqual(cfg['format_version'],2.)
            self.assertEqual(cfg['base_link'],'torso_link')
            self.assertEqual(cfg['tool_frames'],['left_grasp_tcp'])
            self.assertEqual(cfg['cspace']['joint_names'],self.model['joint_names'])
            self.assertTrue({'torso_link','right_elbow_link','left_rh56h1_collision_link','right_rh56h1_collision_link'} <= set(cfg['collision_link_names']))
            snapshot = dict(self.model, urdf_path=cfg['urdf_path'])
            a,b = link_transforms(self.model,self.joints),link_transforms(snapshot,self.joints)
            for link in a: np.testing.assert_allclose(a[link],b[link],atol=1e-12)
            tree=ET.parse(cfg['urdf_path'])
            self.assertEqual({j.get('name') for j in tree.findall('joint') if j.get('type')!='fixed'}, set(self.model['joint_names']))

    def test_no_legacy_finger_geometry_and_full_collision_coverage(self):
        tree=ET.parse(ROOT/self.model['urdf_path'])
        self.assertFalse(any('thumb_' in x.get('name','') for x in tree.findall('link')))
        geom=web_geometry(self.model,self.joints)
        self.assertEqual(geom['frame'],'torso_link')
        names={b['link'] for b in geom['boxes']}
        self.assertTrue({'AGV_link','LZ_mt_Link','LZ_it_Link','torso_link','right_shoulder_roll_link','right_rh56h1_collision_link'} <= names)
        json.dumps(geom,allow_nan=False)


    def test_five_poses_against_original_urdf_quaternion_chain(self):
        # Independent scalar quaternion implementation and original source URDF.
        tree=ET.parse(ROOT/'models/source_g1_d_ros.urdf')
        by_child={j.find('child').get('link'):j for j in tree.findall('joint')}
        chain=[];child='left_grasp_tcp'
        while child!='torso_link':
            joint=by_child[child];chain.append(joint);child=joint.find('parent').get('link')
        chain.reverse()
        def mult(a,b):
            x,y,z,w=a;X,Y,Z,W=b
            return np.array([w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W,w*W-x*X-y*Y-z*Z])
        def rotate(q,v):return mult(mult(q,[*v,0]),[-q[0],-q[1],-q[2],q[3]])[:3]
        poses=[[0]*7,[-.4,.5,0,.8,0,0,0],[-.9,.2,.3,1.2,-.2,.1,.3],[.1,1.,-.7,.5,.8,-.4,-.2],[-1.2,.7,.5,1.5,-.6,.8,-.9]]
        for values in poses:
            qmap=dict(zip(self.model['joint_names'],values));position=np.zeros(3);rotation=np.array([0.,0.,0.,1.])
            for joint in chain:
                origin=joint.find('origin');xyz=[float(v) for v in origin.get('xyz','0 0 0').split()];r,p,y=[float(v) for v in origin.get('rpy','0 0 0').split()]
                if joint.get('name')=='left_hand_palm_joint': r-=math.pi/2
                fixed=mult(mult([0,0,math.sin(y/2),math.cos(y/2)],[0,math.sin(p/2),0,math.cos(p/2)]),[math.sin(r/2),0,0,math.cos(r/2)])
                position+=rotate(rotation,xyz);rotation=mult(rotation,fixed)
                if joint.get('type')!='fixed':
                    axis=np.array([float(v) for v in joint.find('axis').get('xyz').split()]);angle=qmap[joint.get('name')];rotation=mult(rotation,[*(axis*math.sin(angle/2)),math.cos(angle/2)])
            actual=forward_kinematics(self.model,qmap)
            np.testing.assert_allclose(actual['position'],position,atol=2e-15)
            self.assertAlmostEqual(abs(np.dot(actual['quaternion_xyzw'],rotation)),1.,places=13)

    def test_initial_offline_pose_is_clear_of_self_and_tables(self):
        scene=json.loads((ROOT/'config/scene.json').read_text())
        report=collision_report(self.model,self.joints,scene)
        self.assertTrue(report['passed'],report)
        self.assertFalse(report['execution_clearance'])

    def test_torso_collision_is_not_excluded(self):
        q=dict(self.joints);q['left_shoulder_roll_joint']=-1.0
        report=collision_report(self.model,q)
        self.assertFalse(report['passed'])
        self.assertTrue(any('torso_link' in hit['links'] for hit in report['self_collisions']))


    def test_detour_fixture_has_valid_endpoints_and_blocked_midpoint(self):
        folder=ROOT/'config/examples'
        scene=json.loads((folder/'detour_scene.json').read_text())
        reference=json.loads((folder/'detour_reference.json').read_text())
        goal=dict(self.joints);goal.update(zip(self.model['joint_names'],reference['reference_goal_joint_positions']))
        self.assertTrue(collision_report(self.model,self.joints,scene)['passed'])
        self.assertTrue(collision_report(self.model,goal,scene)['passed'])
        mid=dict(self.joints);mid.update({n:(self.joints[n]+goal[n])/2 for n in self.model['joint_names']})
        report=collision_report(self.model,mid,scene)
        self.assertFalse(report['passed'])
        self.assertTrue(any(h['obstacle']=='offline_detour_obstacle' for h in report['world_collisions']))

    def test_goal_collision_fixture_does_not_block_start(self):
        folder=ROOT/'config/examples';scene=json.loads((folder/'goal_collision_scene.json').read_text());reference=json.loads((folder/'goal_collision_reference.json').read_text())
        goal=dict(self.joints);goal.update(zip(self.model['joint_names'],reference['reference_goal_joint_positions']))
        self.assertTrue(collision_report(self.model,self.joints,scene)['passed'])
        report=collision_report(self.model,goal,scene)
        self.assertFalse(report['passed'])
        self.assertTrue(any(h['link']=='left_rh56h1_collision_link' and h['obstacle']=='offline_goal_blocker' for h in report['world_collisions']))


    def test_station_file_is_authoritative_and_confirmation_requires_both_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp=Path(directory);(tmp/'config').mkdir();(tmp/'models').symlink_to(ROOT/'models',target_is_directory=True)
            model=json.loads((ROOT/'config/model.json').read_text());station=json.loads((ROOT/'config/station.json').read_text())
            model['station_verified']=True;station['station_verified']=False;station['joint_positions']['LZ_mt_Joint']=.08
            (tmp/'config/model.json').write_text(json.dumps(model));(tmp/'config/station.json').write_text(json.dumps(station))
            effective=load_model(tmp)
            self.assertEqual(effective['fixed_joint_defaults']['LZ_mt_Joint'],.08)
            self.assertFalse(effective['station_verified'])
            self.assertNotEqual(effective['model_signature'],self.model['model_signature'])

    def test_invalid_measured_or_station_angles_are_rejected(self):
        q=dict(self.joints);q['right_elbow_joint']=10.
        with self.assertRaisesRegex(ValueError,'right_elbow_joint'): web_geometry(self.model,q)
        with self.assertRaisesRegex(ValueError,'seven'): forward_kinematics(self.model,[0]*8)
        q=dict(self.joints);q['LZ_mt_Joint']=0.
        with self.assertRaisesRegex(ValueError,'station joint'): web_geometry(self.model,q)

if __name__=='__main__': unittest.main()
