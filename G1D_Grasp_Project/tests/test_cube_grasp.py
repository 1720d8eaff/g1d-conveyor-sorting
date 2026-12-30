"""Offline geometry/transport tests. No ROS graph, camera or robot required."""
import copy
import json
import math
from pathlib import Path
import unittest

import cv2
import numpy as np

from cube_grasp.core import (SCHEMA, FRAME, StableScene, candidates, check_hand_width,
    compare_scenes, create_template, decode_packet, load_settings, qmatrix, rz, validate_cube, yaw_delta)
from cube_grasp.perception import detect_cubes, fit_cube, registered_color_points

ROOT = Path(__file__).resolve().parents[1]


def top_points(center=(.45, .15), edge=.05, yaw=.0, noise=0):
    x, y = np.meshgrid(np.linspace(-edge/2, edge/2, 31), np.linspace(-edge/2, edge/2, 31))
    p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)] @ rz(yaw).T
    p += [*center, -.12+edge]
    if noise:
        p += np.random.default_rng(17).normal(0, noise, p.shape)
    return p


def sample_cube(yaw=0):
    return {"color": "red", "center_m": [.45, .15, -.095], "edge_m": .05, "yaw_rad": yaw}


class CubeGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config, self.geometry, self.settings_hash = load_settings(ROOT, require_verified=False)
        # Synthetic fixtures predate the onsite candidate and use a -0.12 m table.
        self.geometry = copy.deepcopy(self.geometry)
        self.geometry["work_table"]["top_z_m"] = -.12
        self.geometry["work_table"]["center_xyz_m"][2] = -.18

    def test_onsite_candidate_geometry_blocks_motion(self):
        self.assertFalse(self.geometry["verified"])
        with self.assertRaisesRegex(ValueError, "observation-only"):
            load_settings(ROOT)

    def test_rotated_table_footprint_uses_table_local_axes(self):
        geometry = copy.deepcopy(self.geometry)
        table = geometry["work_table"]
        table.update(center_xyz_m=[.36,0.,-.18], size_xyz_m=[.2,1.,.12],
                     top_z_m=-.12, yaw_rad=.116)
        inside = {"color":"yellow", "center_m":[.367,.0885,-.09525],
                  "edge_m":.0495, "yaw_rad":.1}
        validate_cube(inside, self.config, geometry)
        outside = copy.deepcopy(inside)
        outside["center_m"][:2] = [.455,.49]
        with self.assertRaisesRegex(ValueError, "outside modeled table"):
            validate_cube(outside, self.config, geometry)

    def packet(self, seq=1, color="red", capture=100):
        cube = sample_cube()
        cube["color"] = color
        return {"schema": SCHEMA, "frame_id": FRAME, "session": "camera-session",
                "seq": seq, "capture_unix_s": capture, "settings_sha256": self.settings_hash,
                "cubes": [cube], "rejected": {}}

    def decode(self, packet, now=100):
        return decode_packet(json.dumps(packet).encode(), self.config, self.geometry, self.settings_hash, now)

    def test_top_fit_rotated_cubes_with_depth_noise(self):
        for yaw in np.linspace(-math.pi, math.pi, 17):
            for edge in (.03, .05, .065, .08):
                cube = fit_cube(top_points(edge=edge, yaw=yaw, noise=.0003), "red", self.config, self.geometry)
                self.assertLess(np.linalg.norm(np.array(cube["center_m"])-[.45, .15, -.12+edge/2]), .002)
                self.assertAlmostEqual(cube["edge_m"], edge, delta=.003)
                self.assertLess(abs(yaw_delta(cube["yaw_rad"], yaw)), .035)

    def test_top_fit_with_visible_side_faces(self):
        top = top_points(yaw=.38)
        x, z = np.meshgrid(np.linspace(-.025,.025,31), np.linspace(-.12,-.075,15))
        side = np.c_[x.ravel(), np.full(x.size,-.025), z.ravel()+.07] @ rz(.38).T + [.45,.15,-.07]
        fitted = fit_cube(np.vstack((top,side)), "blue", self.config, self.geometry)
        self.assertAlmostEqual(fitted["center_m"][2], -.095, delta=.003)
        self.assertLess(abs(yaw_delta(fitted["yaw_rad"], .38)), .025)

    def test_measured_yellow_edge_survives_partial_top_but_checks_height(self):
        top = top_points()
        center = np.array([.45, .15])
        partial = top[np.all(np.abs(top[:, :2]-center) < .019, axis=1)]
        fitted = fit_cube(partial, "yellow", self.config, self.geometry)
        self.assertAlmostEqual(fitted["edge_m"], .0495)
        self.assertEqual(fitted["edge_source"], "measured")
        self.assertLess(max(fitted["visible_top_span_m"]), .0495)
        with self.assertRaisesRegex(ValueError, "measured cube size disagrees"):
            fit_cube(top_points(edge=.038), "yellow", self.config, self.geometry)
        sparse = top[np.all(np.abs(top[:, :2]-center) < .016, axis=1)]
        with self.assertRaisesRegex(ValueError, "visible top footprint inconsistent"):
            fit_cube(sparse, "yellow", self.config, self.geometry)

    def test_background_tilt_partial_top_and_wrong_size_rejected(self):
        tilted = top_points()
        tilted[:,2] += (tilted[:,0]-.45)*.5
        for cloud in (top_points(edge=.14), top_points()+[0,0,-.08],
                      top_points()[:15], top_points()*[1,.25,1], tilted):
            with self.assertRaises(ValueError):
                fit_cube(cloud, "red", self.config, self.geometry)

    def test_realsense_column_major_extrinsics_and_uv_edges(self):
        p = np.array([[0.,0.,.5], [.1,0,.5], [0,0,0], [0,0,.5]])
        uv = np.array([[.5,.5], [0,0], [.2,.2], [1,1]])
        rotation, translation = rz(.7), [.01,.02,.03]
        converted, pixels = registered_color_points(p, uv, rotation.flatten(order="F"), translation, (480,640,3))
        np.testing.assert_allclose(converted, p[:2]@rotation.T+translation)
        np.testing.assert_array_equal(pixels, [[320,240],[0,0]])

    def test_rgb_component_to_cube_all_colors(self):
        for name, intervals in self.config["colors"].items():
            hsv = np.zeros((120,160,3), dtype=np.uint8)
            hsv[20:101,30:111] = [(intervals[0][0]+intervals[0][1])//2,220,230]
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            xx, yy = np.meshgrid(np.linspace(34,106,31),np.linspace(24,96,31))
            pixels = np.c_[xx.ravel().astype(int),yy.ravel().astype(int)]
            torso = top_points(yaw=.2)
            transform = np.array(self.config["T_torso_color_optical"])
            pc = (torso-transform[:3,3])@transform[:3,:3]
            cubes, rejected = detect_cubes(bgr, pc, pixels, self.config, self.geometry)
            self.assertEqual(rejected, {}, name)
            self.assertEqual([c["color"] for c in cubes], [name])

    def test_duplicate_color_components_are_not_arbitrarily_selected(self):
        hsv = np.zeros((120,300,3), dtype=np.uint8)
        hsv[10:101,10:101] = [1,230,230]
        hsv[10:101,160:251] = [1,230,230]
        xx, yy = np.meshgrid(np.linspace(15,95,31),np.linspace(15,95,31))
        pixels = np.c_[xx.ravel().astype(int), yy.ravel().astype(int)]
        pixels = np.vstack((pixels,pixels+[150,0]))
        torso = np.vstack((top_points(),top_points(center=(.45,-.15))))
        t = np.array(self.config["T_torso_color_optical"])
        pc = (torso-t[:3,3])@t[:3,:3]
        cubes, rejected = detect_cubes(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR),pc,pixels,self.config,self.geometry)
        self.assertEqual(cubes,[])
        self.assertIn("duplicate",rejected["red"])

    def test_same_color_table_is_removed_by_depth_before_components(self):
        hsv=np.zeros((120,160,3),dtype=np.uint8);hsv[:]=[60,220,230]
        xx,yy=np.meshgrid(np.linspace(34,106,31),np.linspace(24,96,31))
        pixels=np.c_[xx.ravel().astype(int),yy.ravel().astype(int)]
        bx,by=np.meshgrid(np.arange(0,160,3),np.arange(0,120,3))
        background_pixels=np.c_[bx.ravel(),by.ravel()]
        top=top_points()
        ground=np.c_[.30+bx.ravel()/160*.3,-.3+by.ravel()/120*.6,np.full(bx.size,-.12)]
        torso=np.vstack((top,ground))
        t=np.array(self.config["T_torso_color_optical"])
        pc=(torso-t[:3,3])@t[:3,:3]
        cubes,rejected=detect_cubes(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),pc,np.vstack((pixels,background_pixels)),self.config,self.geometry)
        self.assertEqual(rejected,{})
        self.assertEqual([c["color"] for c in cubes],["green"])

    def test_packet_rejects_frame_hash_stale_future_nan_and_duplicate(self):
        self.decode(self.packet())
        bad = []
        for key, value in (("frame_id","camera"),("settings_sha256","old"),("capture_unix_s",98),
                           ("capture_unix_s",101),("seq",True),("schema","legacy")):
            p = self.packet(); p[key]=value; bad.append(p)
        p=self.packet();p["cubes"][0]["center_m"][0]=float("nan");bad.append(p)
        p=self.packet();p["cubes"].append(copy.deepcopy(p["cubes"][0]));bad.append(p)
        for p in bad:
            with self.assertRaises(ValueError): self.decode(p)

    def test_stability_handles_quarter_turn_equivalence_but_not_replay(self):
        tracker = StableScene(self.config)
        for i in range(10):
            p=self.packet(i,capture=100+i*.04)
            p["cubes"][0]["yaw_rad"] = .12+(i%4)*math.pi/2
            tracker.push(p,i*.04)
        result=tracker.snapshot("red",.4)
        self.assertAlmostEqual(result["cubes"][0]["yaw_rad"],.12)
        tracker.reset()
        for _ in range(20):tracker.push(p,.4)
        with self.assertRaises(ValueError):tracker.snapshot("red",.4)

    def test_stability_rejects_drift_missing_frame_gap_or_ambiguous_scene(self):
        for mode in ("drift","missing","gap","ambiguous"):
            tracker=StableScene(self.config)
            for i in range(10):
                p=self.packet(i,capture=100+i*.04)
                if mode=="drift":p["cubes"][0]["center_m"][0]+=i*.002
                if i==9 and mode=="missing":p["cubes"]=[]
                if i==9 and mode=="ambiguous":p["rejected"]={"blue":"occluded"}
                tracker.push(p,i*.04+(1 if i==9 and mode=="gap" else 0))
            with self.assertRaises(ValueError):tracker.snapshot("red",1.4 if mode=="gap" else .4)

    def test_no_wrong_color_selection_and_no_stale_snapshot(self):
        tracker=StableScene(self.config)
        for i in range(10):tracker.push(self.packet(i,capture=100+i*.04),i*.04)
        with self.assertRaises(ValueError):tracker.snapshot("blue",.4)
        with self.assertRaises(ValueError):tracker.snapshot("red",3)

    def test_non_target_color_artifact_does_not_block_yellow(self):
        tracker=StableScene(self.config)
        tracker.select_color("yellow")
        for i in range(10):
            p=self.packet(i,color="yellow",capture=100+i*.04)
            p["rejected"]={"orange":"too few object depth points"}
            self.assertTrue(tracker.push(p,i*.04))
        self.assertEqual(tracker.snapshot("yellow",.4)["selected_color"],"yellow")
        p=self.packet(11,color="yellow",capture=100.44)
        p["rejected"]={"yellow":"duplicate color"}
        self.assertFalse(tracker.push(p,.44))
        with self.assertRaises(ValueError):tracker.snapshot("yellow",.45)

    def test_scene_change_checks_non_target_cubes_too(self):
        before=self.packet();before["selected_color"]="red"
        other=sample_cube();other.update(color="blue",center_m=[.45,-.15,-.095])
        before["cubes"].append(other)
        compare_scenes(before,copy.deepcopy(before),self.config)
        for field in ("position","yaw","membership"):
            after=copy.deepcopy(before)
            if field=="position":after["cubes"][1]["center_m"][0]+=.02
            if field=="yaw":after["cubes"][1]["yaw_rad"]+=.2
            if field=="membership":after["cubes"].pop()
            with self.assertRaises(ValueError):compare_scenes(before,after,self.config)

    def test_registered_template_follows_translation_and_cube_rotation(self):
        cube=sample_cube(.1)
        tcp=[.47,.14,-.10];q=[0,0,0,1]
        template=create_template(cube,tcp,q,self.settings_hash,{})
        with self.assertRaises(ValueError):candidates(cube,template,self.settings_hash,self.config)
        template["status"]="operator_verified"
        own=candidates(cube,template,self.settings_hash,self.config)[0]
        np.testing.assert_allclose(own["position_m"],tcp)
        moved=sample_cube(.4);moved["center_m"]=[.49,.10,-.095]
        predicted=candidates(moved,template,self.settings_hash,self.config)[0]
        np.testing.assert_allclose(predicted["position_m"],np.array(moved["center_m"])+rz(.3)@(np.array(tcp)-cube["center_m"]))
        np.testing.assert_allclose(qmatrix(predicted["quaternion_xyzw"]),rz(.3),atol=1e-12)
        self.assertEqual(len(candidates(moved,template,self.settings_hash,self.config)),4)
        with self.assertRaises(ValueError):candidates(moved,template,"changed",self.config)
        moved["edge_m"] = .07
        with self.assertRaises(ValueError):candidates(moved,template,self.settings_hash,self.config)

    def test_inherited_hand_limits_are_not_clipped_silently(self):
        self.assertEqual(check_hand_width(.05,self.config),.05)
        for width in (.01,.068,.08,float("nan")):
            with self.assertRaises(ValueError):check_hand_width(width,self.config)


if __name__ == "__main__":
    unittest.main()
