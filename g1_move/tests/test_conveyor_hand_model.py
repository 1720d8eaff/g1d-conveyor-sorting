"""CAD-preserving left-hand articulation, explicitly kinematic and offline."""
import importlib.util
import os
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(os.environ.get('G1_MOVE_ASSET_ROOT', Path(__file__).resolve().parents[1]))
HAS_MUJOCO = importlib.util.find_spec('mujoco') is not None


@unittest.skipUnless(HAS_MUJOCO, 'Requires existing MuJoCo Python')
class ArticulatedH1Tests(unittest.TestCase):
    def _model(self):
        self.assertIsNotNone(importlib.util.find_spec('g1_move.conveyor_hand_model'),
                             'Missing CAD-preserving H1 articulation module')
        from g1_move.conveyor_hand_model import augment_hand, ArticulatedH1Hand
        import mujoco
        xml = ET.fromstring('''<mujoco><compiler angle="radian"/><asset>
        <mesh name="rh56h1_left" file="HAND_STL" scale=".001 .001 .001"/>
        </asset><worldbody><body name="driver"><joint name="unrelated" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <body name="left_rh56h1_visual" pos=".2 .3 .4" quat=".5 -.5 -.5 .5">
        <geom type="mesh" mesh="rh56h1_left" density="0" contype="0" conaffinity="0"/>
        </body></body><body name="right_rh56h1_visual" pos="-.2 0 0"><geom type="box" size=".01 .01 .01"/></body></worldbody></mujoco>'''.replace('HAND_STL', str(ROOT.parent / 'Documents/MuJoCo/models/rh56h1_left.stl')))
        before = dict(xml.find('.//body[@name="left_rh56h1_visual"]').attrib)
        augment_hand(xml, ROOT)
        self.assertEqual(before, xml.find('.//body[@name="left_rh56h1_visual"]').attrib)
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data, ArticulatedH1Hand(model)

    def test_source_cad_assembly_open_pose_and_truthful_metadata(self):
        model, data, hand = self._model()
        self.assertTrue(hand.metadata['original_cad_preserved'])
        self.assertFalse(hand.metadata['kinematics_verified'])
        self.assertFalse(hand.metadata['contact_dynamics'])
        self.assertIn('RH56H1', hand.metadata['name'])
        self.assertGreaterEqual(len(hand.joint_names), 3)
        self.assertTrue(all(n.startswith('left_h1_') for n in hand.joint_names))
        root_id = model.body('left_rh56h1_visual').id
        points=[]
        for gid in hand.geom_ids:
            mid=int(model.geom_dataid[gid]); start=int(model.mesh_vertadr[mid]); count=int(model.mesh_vertnum[mid])
            points.extend(model.mesh_vert[start:start+count] @ data.geom_xmat[gid].reshape(3,3).T + data.geom_xpos[gid])
        local=(np.asarray(points)-data.xpos[root_id])@data.xmat[root_id].reshape(3,3)
        self.assertTrue(np.allclose(local.min(axis=0),[-.012963,-.181757,-.075200],atol=.0002))
        self.assertTrue(np.allclose(local.max(axis=0),[.091117,-.076954,.103329],atol=.0002))

    def test_close_moves_only_left_fingers_and_reference_center_stays_fixed(self):
        import mujoco
        model,data,hand=self._model()
        data.qpos[model.joint('unrelated').qposadr[0]]=.23
        mujoco.mj_forward(model,data)
        before=data.qpos.copy(); root=data.xpos[model.body('left_rh56h1_visual').id].copy()
        right=data.xpos[model.body('right_rh56h1_visual').id].copy()
        tips0=hand.fingertips(data); center=hand.grasp_center(data).copy()
        hand.apply(data,1.)
        mujoco.mj_forward(model,data)
        changed=set(np.flatnonzero(data.qpos!=before))
        allowed={int(model.joint(n).qposadr[0]) for n in hand.joint_names}
        self.assertTrue(changed); self.assertTrue(changed.issubset(allowed))
        self.assertTrue(np.allclose(root,data.xpos[model.body('left_rh56h1_visual').id]))
        self.assertTrue(np.allclose(right,data.xpos[model.body('right_rh56h1_visual').id]))
        self.assertTrue(np.allclose(center,hand.grasp_center(data)))
        tips1=hand.fingertips(data)
        for name in ('index','middle','thumb'):
            self.assertGreater(np.linalg.norm(np.array(tips1[name])-tips0[name]),.002)
        for invalid in (float('nan'), float('inf'), -.01, 1.01, True, '1'):
            previous=data.qpos.copy()
            with self.assertRaises(ValueError): hand.apply(data,invalid)
            self.assertTrue(np.array_equal(previous,data.qpos))

    def test_closed_three_finger_geometry_encloses_cube_without_mesh_intersection(self):
        import mujoco
        model,data,hand=self._model()
        # Independent measured current-model FK orientation at the predecessor's
        # manual endpoint, with the real 0.116 rad conveyor cube orientation.
        rotation=np.array([[-.24542288999934772,-.42375987614144944,-.871891720592042],
            [.967323667539711,-.16611147365994372,-.1915513000113665],
            [-.06365946341189777,-.8904125704925248,.4506805154729945]])
        quat=np.empty(4);mujoco.mju_mat2Quat(quat,rotation.ravel())
        body=model.body('left_rh56h1_visual');body.pos[:]=0.;body.quat[:]=quat
        mujoco.mj_forward(model,data)
        center=hand.grasp_center(data)
        cube_body=model.body('right_rh56h1_visual');cube_body.pos[:]=center
        cube=int(cube_body.geomadr[0]);model.geom_size[cube]=.025
        model.geom_quat[cube]=[.9983184714677967,0.,0.,.057967486802535]
        model.geom_sameframe[cube]=mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        for fraction in np.linspace(0.,1.,11):
            hand.apply(data,float(fraction));mujoco.mj_forward(model,data)
            distances=[mujoco.mj_geomDistance(model,data,g,cube,.3,None) for g in hand.geom_ids]
            self.assertGreater(min(distances),.0003, f'CAD intersects cube at closure {fraction}')
            # All source parts, including unused fingers, must remain above the
            # actual horizontal belt beneath the upright 50 mm cube.
            bottoms=[]
            for gid in hand.geom_ids:
                mid=int(model.geom_dataid[gid]);start=int(model.mesh_vertadr[mid]);count=int(model.mesh_vertnum[mid])
                vertices=model.mesh_vert[start:start+count]
                bottoms.append(float((vertices @ data.geom_xmat[gid].reshape(3,3)[2,:]+data.geom_xpos[gid,2]).min()))
            self.assertGreaterEqual(min(bottoms)-(center[2]-.025),.004,
                                    f'Hand reaches belt at closure {fraction}')
        for solid in (14,7,6):
            gap=mujoco.mj_geomDistance(model,data,model.geom(f'left_h1_cad_part_{solid:02d}').id,cube,.3,None)
            self.assertLess(gap,.0015, f'Distal finger {solid} does not surround cube')

        self.assertTrue(callable(getattr(hand,'cube_geometry',None)), 'Missing explicit geometric capture gate')
        report=hand.cube_geometry(data,cube)
        self.assertTrue(report['geometry_ready'])
        self.assertFalse(report['physical_grasp_verified'])
        self.assertGreater(report['minimum_hand_cube_distance_m'],.0003)
        self.assertEqual(set(report['finger_min_distances_m']),{'index','middle','thumb'})
        cube_body.pos[0]+=.2;mujoco.mj_forward(model,data)
        self.assertFalse(hand.cube_geometry(data,cube)['geometry_ready'])
        # Failed distance computation must fail shut, never use stale evidence.
        from unittest.mock import patch
        with patch.object(mujoco,'mj_geomDistance',return_value=float('nan')):
            failed=hand.cube_geometry(data,cube)
        self.assertFalse(failed['geometry_ready']);self.assertIn('error',failed)


if __name__=='__main__': unittest.main()
