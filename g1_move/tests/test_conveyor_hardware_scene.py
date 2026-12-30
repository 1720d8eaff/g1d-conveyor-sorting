"""The real workbench must move both planning representations together."""
import json
from pathlib import Path

import pytest

from g1_move.conveyor_hardware_scene import (apply_scene_settings, normalize_scene_settings,
                                              scene_baseline)


REFERENCE = (Path(__file__).parents[1]/'runs/hardware_baseline_20261026'
             /'waist_outward_preaction/moveit_preaction_plan.json')


def test_operator_translation_reaches_preaction_and_grasp_scene_without_moving_robot():
    reference = json.loads(REFERENCE.read_text())
    baseline = scene_baseline(reference)
    settings = dict(shoulder_gap_m=baseline['shoulder_gap_m']+.03,
                    lateral_offset_m=-.04, belt_height_adjust_m=.055)
    changed = apply_scene_settings(reference, settings)
    assert changed['operator_scene_translation_m'] == pytest.approx([.03, -.04, .055])
    assert changed['model_shoulder_world_m'] == reference['model_shoulder_world_m']
    assert changed['model_torso_world_m'] == reference['model_torso_world_m']
    for original, moved in zip(reference['candidate_geometry'], changed['candidate_geometry']):
        assert moved['center'] == pytest.approx([a+b for a, b in
            zip(original['center'], [.03, -.04, .055])])
        assert moved['padded_size'] == original['padded_size']
        old = reference['scene_readback'][original['id']]['pose']['position']
        new = changed['scene_readback'][original['id']]['pose']['position']
        assert [new[axis]-old[axis] for axis in 'xyz'] == pytest.approx([.03, -.04, .055])
    assert reference['candidate_geometry'][0]['center'] != changed['candidate_geometry'][0]['center']
    assert baseline['belt_top_agv_m'] == pytest.approx(.709)


@pytest.mark.parametrize('invalid', [
    {}, dict(shoulder_gap_m=.23, lateral_offset_m=0., belt_height_adjust_m=.0, unknown=True),
    dict(shoulder_gap_m='0.23', lateral_offset_m=0., belt_height_adjust_m=0.),
    dict(shoulder_gap_m=.23, lateral_offset_m=float('nan'), belt_height_adjust_m=0.),
    dict(shoulder_gap_m=.23, lateral_offset_m=0., belt_height_adjust_m=.21),
])
def test_invalid_scene_settings_are_rejected(invalid):
    with pytest.raises(ValueError):
        normalize_scene_settings(invalid)
