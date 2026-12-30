"""Operator-adjustable table placement for the real conveyor workbench.

The saved preaction scene is the immutable reference. An adjustment translates
both table boxes in the planner's world frame and its AGV collision readback;
it never changes the measured robot joints, camera extrinsics or real table.
"""
from copy import deepcopy
import math

TABLE_PADDING_M = .002  # Saved world boxes add 2 mm on each face.


def scene_baseline(reference):
    boxes = {row['id']: row for row in reference['candidate_geometry']}
    belt = boxes['work_table']
    shoulder = reference['model_shoulder_world_m']
    if (set(boxes) != {'work_table', 'support_table'} or belt['frame'] != 'world'
            or len(belt['center']) != 3 or len(belt['padded_size']) != 3
            or len(shoulder) != 3):
        raise ValueError('预动作参考工位几何不完整')
    gap = float(belt['center'][0] - (belt['padded_size'][0]/2-TABLE_PADDING_M)
                - shoulder[0])
    world_top = float(belt['center'][2] + belt['padded_size'][2]/2)
    readback = reference['scene_readback']['work_table']
    agv_top = float(readback['pose']['position']['z']
                    + readback['primitives'][0]['dimensions'][2]/2)
    if not all(math.isfinite(value) for value in (gap, world_top, agv_top)):
        raise ValueError('预动作参考工位含非有限坐标')
    return dict(shoulder_gap_m=gap, lateral_offset_m=0., belt_height_adjust_m=0.,
                belt_top_world_m=world_top, belt_top_agv_m=agv_top)


def normalize_scene_settings(value):
    if not isinstance(value, dict) or set(value) != {
            'shoulder_gap_m', 'lateral_offset_m', 'belt_height_adjust_m'}:
        raise ValueError('工位设置需要肩距、左右偏移和带面模型高度修正')
    limits = dict(shoulder_gap_m=(.1, .8), lateral_offset_m=(-.2, .2),
                  belt_height_adjust_m=(-.2, .2))
    result = {}
    for name, (lower, upper) in limits.items():
        number = value[name]
        if (type(number) not in (int, float) or not math.isfinite(number)
                or not lower <= number <= upper):
            raise ValueError(f'{name} 需要为 {lower}～{upper} m 的有限数字')
        result[name] = float(number)
    return result


def apply_scene_settings(reference, settings):
    settings = normalize_scene_settings(settings)
    baseline = scene_baseline(reference)
    delta = (settings['shoulder_gap_m']-baseline['shoulder_gap_m'],
             settings['lateral_offset_m'], settings['belt_height_adjust_m'])
    result = deepcopy(reference)
    for row in result['candidate_geometry']:
        for axis, amount in enumerate(delta):
            row['center'][axis] += amount
    for row in result['scene_readback'].values():
        for axis, amount in zip('xyz', delta):
            row['pose']['position'][axis] += amount
    result['operator_scene_settings'] = dict(settings)
    result['operator_scene_translation_m'] = list(delta)
    return result
