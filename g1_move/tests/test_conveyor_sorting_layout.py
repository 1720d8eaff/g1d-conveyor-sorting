"""Geometry and isolation checks for the optional sorting scene."""
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HAS_MUJOCO = importlib.util.find_spec('mujoco') is not None


@unittest.skipUnless(HAS_MUJOCO, 'Requires the existing MuJoCo environment')
class SortingLayoutTests(unittest.TestCase):
    def test_two_regions_follow_fixed_belt_axes_and_fit_the_table(self):
        from g1_move.conveyor_sorting_layout import SortingLayoutPreview
        with SortingLayoutPreview(ROOT) as preview:
            result = preview.snapshot()
            layout = result['layout']
            yellow, green = layout['zones']
            outward = np.array(layout['belt_outward_world'])
            motion = np.array(layout['belt_motion_world'])
            belt = np.array(layout['belt_center_world_m'])
            self.assertEqual([zone['id'] for zone in layout['zones']], ['yellow', 'green'])
            self.assertEqual(layout['conveyor_direction'], 'robot_left_to_robot_right')
            self.assertFalse(layout['physical_layout_verified'])
            self.assertTrue(layout['release_height_is_simulation_assumption'])
            self.assertAlmostEqual(layout['release_cube_bottom_clearance_m'], .07)
            self.assertAlmostEqual(layout['belt_edge_gap_m'], .04)
            self.assertEqual(layout['release_height_policy'],
                             'maintain_lift_or_minimum_clearance')
            self.assertFalse(result['placement_motion_enabled'])
            self.assertFalse(result['hardware_enabled'])
            screen = result['reachability_screen']
            self.assertTrue(screen['placement_feasibility_not_proven'])
            self.assertTrue(screen['object_tcp_offset_not_modeled'])
            self.assertEqual([item['zone_id'] for item in screen['zones']], ['yellow', 'green'])
            for zone, along in ((yellow, .02), (green, -.07)):
                center = np.array(zone['center_world_m'])
                self.assertTrue(np.allclose(zone['size_m'], [.08, .08]))
                self.assertAlmostEqual((center-belt)@outward, .18, places=9)
                self.assertAlmostEqual((center-belt)@motion, along, places=9)
                self.assertAlmostEqual(center[2], layout['table_surface_height_world_m'])
                self.assertAlmostEqual(zone['nominal_5cm_cube_center_world_m'][2],
                                       center[2]+.025)
                self.assertAlmostEqual(zone['release_cube_bottom_world_m'], center[2]+.07)
                self.assertTrue(np.allclose(zone['nominal_5cm_cube_release_center_world_m'],
                                            center + np.array([0., 0., .095])))
            self.assertAlmostEqual((np.array(yellow['center_world_m'])-
                                    np.array(green['center_world_m']))@motion, .09, places=9)
            self.assertEqual([box['name'] for box in preview.core.boxes],
                             ['work_table', 'support_table'])
            for color in ('yellow', 'green'):
                geom = preview.core.model.geom('sorting_'+color+'_zone')
                self.assertEqual(geom.contype, 0)
                self.assertEqual(geom.conaffinity, 0)
                self.assertTrue(np.allclose(geom.size, [.04, .04, .0005]))
                zone = next(item for item in layout['zones'] if item['id'] == color)
                self.assertTrue(np.allclose(geom.pos, np.array(zone['center_world_m']) +
                                            np.array([0., 0., .0005])))

    def test_contact_scene_preserves_six_drive_hand_and_can_sync_markers(self):
        from g1_move.conveyor_sorting_layout import SortingContactScene, sorting_layout, load_sorting_spec
        from g1_move.conveyor_sim import ConveyorSimulation
        core = ConveyorSimulation(ROOT, scene_factory=SortingContactScene)
        try:
            self.assertEqual(core.scene.hand.metadata['actuator_count'], 6)
            self.assertEqual(len(core.scene.hand.joint_names),
                             core.scene.hand.metadata['model_joint_count'])
            for name in core.scene.hand.joint_names:
                core.model.joint(name)
            layout = sorting_layout(core.boxes, load_sorting_spec(ROOT))
            core.scene.sync_sorting_markers(layout)
            for zone in layout['zones']:
                geom = core.model.geom('sorting_' + zone['id'] + '_zone')
                self.assertTrue(np.allclose(geom.pos, np.array(zone['center_world_m']) +
                                            np.array([0., 0., .0005])))
                self.assertEqual(geom.contype, 0)
                self.assertEqual(geom.conaffinity, 0)
        finally:
            core.close()

    def test_center_coordinates_are_configurable_along_the_belt(self):
        from g1_move.conveyor_sorting_layout import SortingLayoutPreview, sorting_layout
        with SortingLayoutPreview(ROOT) as preview:
            shifted = copy.deepcopy(preview.spec)
            for color in ('yellow', 'green'):
                shifted['zone_centers_longitudinal_m'][color] += .03
            new_layout = sorting_layout(preview.core.boxes, shifted)
            along = np.array(preview.layout['belt_motion_world'])
            outward = np.array(preview.layout['belt_outward_world'])
            for previous, moved in zip(preview.layout['zones'], new_layout['zones']):
                delta = np.array(moved['center_world_m']) - np.array(previous['center_world_m'])
                self.assertAlmostEqual(delta @ along, .03, places=9)
                self.assertAlmostEqual(delta @ outward, 0., places=9)

    def test_column_height_does_not_move_fixed_regions_and_belt_adjust_does(self):
        from g1_move.conveyor_sorting_layout import SortingLayoutPreview
        with SortingLayoutPreview(ROOT) as preview:
            initial = np.array([z['center_world_m'] for z in preview.layout['zones']])
            preview.reset({'column_raise_m': 0.})
            lowered_robot = np.array([z['center_world_m'] for z in preview.layout['zones']])
            self.assertTrue(np.allclose(initial, lowered_robot, atol=1e-9))
            preview.reset({'belt_height_offset_m': .10})
            raised_station = np.array([z['center_world_m'] for z in preview.layout['zones']])
            self.assertTrue(np.allclose(raised_station-initial, [0., 0., .015], atol=1e-9))


if __name__ == '__main__':
    unittest.main()
