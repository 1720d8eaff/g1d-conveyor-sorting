"""A split side face must not veto its own valid measured cube."""
import copy
from pathlib import Path
import unittest
import cv2
import numpy as np
from cube_grasp.core import load_settings
from cube_grasp.perception import detect_cubes

class FragmentTests(unittest.TestCase):
    def detect(self, shift=0., only_fragment=False):
        cfg,geom,_=load_settings(Path(__file__).resolve().parents[1],require_verified=False)
        cfg=copy.deepcopy(cfg);geom=copy.deepcopy(geom)
        cfg['measured_cube_edges_m']['red']=.05
        geom['work_table']['top_z_m']=-.12
        geom['work_table']['center_xyz_m'][2]=-.18
        hsv=np.zeros((150,300,3),np.uint8)
        hsv[10:101,10:101]=[1,230,230];hsv[105:145,160:200]=[1,230,230]
        x,y=np.meshgrid(np.linspace(-.024,.024,31),np.linspace(-.024,.024,31))
        top=np.c_[x.ravel()+.45,y.ravel()+.15,np.full(x.size,-.07)]
        u,v=np.meshgrid(np.linspace(15,95,31),np.linspace(15,95,31));pix=np.c_[u.ravel().astype(int),v.ravel().astype(int)]
        u,v=np.meshgrid(np.arange(166,190,3),np.arange(111,129,3));sidepix=np.c_[u.ravel(),v.ravel()]
        side=np.c_[np.full(u.size,.424+shift),np.linspace(.13,.17,u.size),np.linspace(-.108,-.082,u.size)]
        torso=side if only_fragment else np.vstack((top,side));pixels=sidepix if only_fragment else np.vstack((pix,sidepix))
        t=np.array(cfg['T_torso_color_optical']);pc=(torso-t[:3,3])@t[:3,:3]
        return detect_cubes(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),pc,pixels,cfg,geom)

    def test_split_side_preserves_valid_cube(self):
        cubes,rejected=self.detect()
        self.assertEqual([c['color'] for c in cubes],['red'])
        self.assertNotIn('red',rejected)

    def test_separate_failed_component_still_rejects(self):
        cubes,rejected=self.detect(shift=.12)
        self.assertEqual(cubes,[])
        self.assertIn('red',rejected)

    def test_fragment_alone_is_not_a_cube(self):
        cubes,rejected=self.detect(only_fragment=True)
        self.assertEqual(cubes,[])
        self.assertIn('red',rejected)
