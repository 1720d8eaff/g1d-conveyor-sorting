"""Small native CAD fixtures only; no full robot, renderer or GPU."""
import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import unittest

from g1_move.conveyor_grasp_clearance import StaticHandClearance, profile_joint_positions


def config():
    return dict(joints=[dict(name='index_proximal', parent=None, closed=np.pi,
                            range=[0., np.pi])],
                cad_open_angles=[1491, 1491, 1491, 1491, 1350, 880],
                fit_closed_angles=[1307, 1307, 1307, 1307, 1235, 880],
                default_open_angles=[1491, 1491, 1491, 1491, 1350, 880],
                default_grasp_angles=[1491, 1491, 1491, 1307, 1350, 880])


class ProfileTests(unittest.TestCase):
    def test_actual_profile_leaves_ring_little_open_and_closes_active_fingers(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root/'config/rh56h1_physics.json').read_text())
        values = profile_joint_positions(cfg, 1.)
        specs = {item['name']: item for item in cfg['joints']}
        assert values['little_proximal'] == values['little_distal'] == 0.
        assert values['ring_proximal'] == values['ring_distal'] == 0.
        for name in ('index_proximal', 'index_distal', 'middle_proximal', 'middle_distal', 'thumb_flexion'):
            np.testing.assert_allclose(values[name], specs[name]['closed'])


def make_scene():
    import mujoco
    vertices = ' '.join(f'{x} {y} {z}' for x in (-.005, .005)
                       for y in (-.005, .005) for z in (-.005, .005))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><compiler angle="radian"/>
      <asset><mesh name="cad" vertex="{vertices}"/></asset>
      <worldbody>
       <geom name="conveyor_work_table" type="box" size="1 1 .02" pos="0 0 -.02"/>
       <geom name="conveyor_support_table" type="box" size=".3 .3 .02" pos="3 0 -.02"/>
       <body name="hand" pos="0 0 .2">
        <site name="conveyor_tcp"/>
        <body name="finger">
         <joint name="left_h1_index_proximal" type="hinge" axis="0 1 0" range="0 3.1416"/>
         <geom name="hand_cad" type="mesh" mesh="cad" pos=".04 0 0" mass=".1"/>
        </body>
       </body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[0] = .2
    mujoco.mj_forward(model, data)
    return mujoco, model, data


def screen(scene):
    _, model, data = scene
    return StaticHandClearance.from_scene(model, data, [model.geom('hand_cad').id],
                                         model.site('conveyor_tcp').id, config())


def pose(z, x=0.):
    result = np.eye(4)
    result[:3, 3] = [x, 0., z]
    return result


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'Requires existing MuJoCo Python')
class StaticHandClearanceTests(unittest.TestCase):
    def setUp(self):
        self.scene = make_scene()

    def test_cache_and_queries_restore_current_qpos_and_all_geometry(self):
        scene = self.scene
        _, _, data = scene
        saved = [data.qpos.copy(), data.geom_xpos.copy(), data.geom_xmat.copy()]
        check = screen(scene)
        for value, expected in zip((data.qpos, data.geom_xpos, data.geom_xmat), saved):
            np.testing.assert_allclose(value, expected, atol=1e-14)
        assert check.evaluate(pose(.08))['passed']
        for value, expected in zip((data.qpos, data.geom_xpos, data.geom_xmat), saved):
            np.testing.assert_allclose(value, expected, atol=1e-14)


    def test_middle_closure_collision_is_caught_despite_clear_endpoints(self):
        scene = self.scene
        check = screen(scene)
        # Finger centre is at z=.03 at both endpoints, but rotates down at halfway.
        result = check.evaluate(pose(.03))
        assert not result['passed']
        assert result['minimum_closure_fraction'] in (.25, .5, .75)
        assert result['minimum_distance_m'] < .002
        assert result['reason'] == 'hand_table_clearance_at_or_below_2mm'


    def test_native_distance_uses_candidate_rotation_and_position(self):
        scene = self.scene
        check = screen(scene)
        tilted = pose(.03)
        tilted[:3, :3] = np.diag([1., -1., -1.])
        assert not check.evaluate(pose(.03))['passed']
        assert check.evaluate(tilted)['passed']
        assert check.evaluate(pose(.08))['passed']


    def test_query_error_and_nonfinite_distance_fail_closed_and_restore(self):
        scene = self.scene
        mujoco, _, data = scene
        check = screen(scene)
        before = [data.geom_xpos.copy(), data.geom_xmat.copy()]
        for kwargs in (dict(side_effect=RuntimeError('test')), dict(return_value=float('nan'))):
            with patch.object(mujoco, 'mj_geomDistance', **kwargs):
                result = check.evaluate(pose(.08))
            assert not result['passed'] and result['reason'] == 'geometry_query_failed'
            np.testing.assert_array_equal(data.geom_xpos, before[0])
            np.testing.assert_array_equal(data.geom_xmat, before[1])


    def test_margin_is_not_relaxed_and_unknown_geometry_rejected(self):
        scene = self.scene
        mujoco, _, data = scene
        check = screen(scene)
        with patch.object(mujoco, 'mj_geomDistance', return_value=.002):
            assert not check.evaluate(pose(.08))['passed']
        data.geom_xpos[check.obstacle_ids[0], 2] += .01
        assert check.evaluate(pose(.08))['reason'] == 'static_geometry_changed_rebuild_screen'


    def test_select_skips_unsafe_pose_without_modifying_candidates(self):
        scene = self.scene
        check = screen(scene)
        candidates = [dict(candidate_id=8, T_world_tcp=pose(.03).tolist()),
                      dict(candidate_id=9, T_world_tcp=pose(.08).tolist())]
        before = copy.deepcopy(candidates)
        result = check.filter_candidates(candidates)
        assert result['accepted'] and result['selected']['candidate_id'] == 9
        assert result['evaluated_candidates'] == 2
        assert result['selected']['static_hand_clearance']['completed_closure_samples'] == 5
        assert result['selected']['static_hand_clearance']['ik_checked'] is False
        assert result['selected']['static_hand_clearance']['path_checked'] is False
        assert candidates == before


    def test_invalid_pose_rejected_before_native_call(self):
        scene = self.scene
        mujoco, _, _ = scene
        check = screen(scene)
        invalid = pose(.08)
        invalid[0, 0] = 2.
        with patch.object(mujoco, 'mj_geomDistance') as query:
            assert check.evaluate(invalid)['reason'] == 'invalid_candidate_pose'
            query.assert_not_called()


if __name__ == '__main__':
    unittest.main()
