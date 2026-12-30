#!/usr/bin/env python3
"""Repeatable synthetic visible-surface replay; no sensors or control services."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

import numpy as np
from g1_move.core import save_json, utc_now
from g1_move.perception_scene import build_scene, compare_scenes


TABLE_CENTER = np.array([.6, 0., -.2])
PRISM_CENTER = np.array([.44, -.12, -.145])
CYLINDER_CENTER = np.array([.77, .12, -.13])


def rotation_z(angle_degrees):
    angle = math.radians(angle_degrees)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def table_surface(length=.8, width=.6):
    x, y = np.meshgrid(np.linspace(-length/2, length/2, 81), np.linspace(-width/2, width/2, 61))
    return np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) + TABLE_CENTER


def prism_visible_surfaces(yaw_degrees=0.):
    """Top, near x face and near y face of a 180x60x90 mm long prism."""
    xx, yy = np.meshgrid(np.linspace(-.09, .09, 37), np.linspace(-.03, .03, 15))
    top = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, .045)))
    yy, zz = np.meshgrid(np.linspace(-.03, .03, 15), np.linspace(-.045, .045, 23))
    near_x = np.column_stack((np.full(yy.size, -.09), yy.ravel(), zz.ravel()))
    xx, zz = np.meshgrid(np.linspace(-.09, .09, 37), np.linspace(-.045, .045, 23))
    near_y = np.column_stack((xx.ravel(), np.full(xx.size, -.03), zz.ravel()))
    return np.vstack((top, near_x, near_y)) @ rotation_z(yaw_degrees).T + PRISM_CENTER


def cylinder_visible_surfaces():
    """Circular top and one visible half-side, with no filled-volume points."""
    radius, angle = np.meshgrid(np.linspace(0., .035, 10), np.linspace(0., 2*np.pi, 48, endpoint=False))
    top = np.column_stack((radius.ravel()*np.cos(angle.ravel()), radius.ravel()*np.sin(angle.ravel()), np.full(radius.size, .07)))
    angle, height = np.meshgrid(np.linspace(np.pi, 2*np.pi, 49), np.linspace(-.07, .07, 31))
    side = np.column_stack((.035*np.cos(angle.ravel()), .035*np.sin(angle.ravel()), height.ravel()))
    return np.vstack((top, side)) + CYLINDER_CENTER


def observed_scene(prism_yaw=0.):
    table = table_surface()
    # Omit table points underneath the synthetic objects. Object data are visible
    # surfaces rather than full-volume or cube-completed point clouds.
    local_prism = (table-PRISM_CENTER) @ rotation_z(prism_yaw)
    under_prism = (np.abs(local_prism[:, 0]) <= .092) & (np.abs(local_prism[:, 1]) <= .032)
    under_cylinder = np.linalg.norm((table-CYLINDER_CENTER)[:, :2], axis=1) <= .037
    return np.vstack((table[~(under_prism | under_cylinder)], prism_visible_surfaces(prism_yaw), cylinder_visible_surfaces()))


def summarize(report):
    return {'provenance': report['provenance'], 'execution_allowed': report['execution_allowed'],
            'support_plane': report['support_plane'], 'registration': report['registration'],
            'object_count': len(report['objects']),
            'objects': [{key: value for key, value in obj.items() if key != 'points_torso'} for obj in report['objects']],
            'blockers': report['blockers'], 'diagnostics': report['diagnostics']}


def run_replay():
    points = observed_scene()
    baseline = build_scene(points)
    result = {
        'schema_version': 1, 'created_at': utc_now(), 'provenance': 'synthetic_visible_surfaces',
        'execution_allowed': False, 'hardware_connected': False, 'robot_commands_sent': 0,
        'live_stop_invoked': False, 'source': str(Path(__file__).resolve()),
        'seed': 0, 'frame': 'torso_link', 'units': 'metres',
        'baseline': summarize(baseline), 'cases': [],
        'limits': ['Only visible geometry is compared; no scene is a complete registration.',
                   'An unchanged partial plane does not prove unchanged hidden table or object geometry.',
                   'Rectangle 180-degree and square 90-degree rotations may be geometrically indistinguishable.',
                   'Robot-relative motion here is a known coordinate transform, not measured robot motion.',
                   'Instance IDs are spatial ordering within one frame, not a temporal tracking identity.'],
    }

    def record(name, current_points, description, *, expected_invalidated, reference=baseline, reference_points=None):
        current = build_scene(current_points)
        comparison = compare_scenes(reference, current)
        checks = {
            'execution_disabled': current['execution_allowed'] is False and comparison['execution_allowed'] is False,
            'no_complete_registration_claim': current['registration']['full_pose_observed'] is False,
            'support_observed': current['support_plane'] is not None,
        }
        if expected_invalidated is not None:
            checks['expected_old_plan_invalidation'] = comparison['old_plan_invalidated'] is expected_invalidated
        if reference is baseline:
            checks['two_non_cube_instances_preserved'] = len(current['objects']) == 2
        record = {'name': name, 'description': description,
                  'expected_old_plan_invalidated': expected_invalidated, 'comparison': comparison,
                  'current': summarize(current), 'checks': checks, 'checks_passed': all(checks.values())}
        if reference is not baseline:
            record['reference'] = summarize(reference)
        if reference_points is not None:
            # A physically symmetric full point set can be identical after a
            # nominal rotation. The detector cannot infer a label/heading absent
            # from input. Use a set distance only for this known-truth evidence.
            a = set(map(tuple, np.round(reference_points, 8)))
            b = set(map(tuple, np.round(current_points, 8)))
            record['known_truth_same_unlabelled_point_set'] = a == b
        result['cases'].append(record)

    record('unchanged', points, 'Repeat identical visible geometry.', expected_invalidated=False)
    record('table_height_plus_50mm', points+[0., 0., .05],
           'Raise table and both objects together by 50 mm.', expected_invalidated=True)
    record('table_translation', points+[.06, .04, 0.],
           'Translate table and objects by torso x=60 mm, y=40 mm.', expected_invalidated=True)
    record('table_yaw_20deg', (points-TABLE_CENTER) @ rotation_z(20.).T+TABLE_CENTER,
           'Rotate table and objects 20 degrees about table-center gravity axis.', expected_invalidated=True)
    angle = math.radians(6.)
    tilt = np.array([[math.cos(angle), 0., math.sin(angle)], [0., 1., 0.], [-math.sin(angle), 0., math.cos(angle)]])
    record('table_tilt_6deg', (points-TABLE_CENTER) @ tilt.T+TABLE_CENTER,
           'Tilt support normal and both objects by 6 degrees around torso y.', expected_invalidated=True)
    record('robot_relative_motion', (points-[.08, .03, 0.]) @ rotation_z(-12.).T,
           'Keep world geometry fixed; represent robot moving +80 mm x,+30 mm y and +12 degrees yaw by the inverse torso transform.',
           expected_invalidated=True)
    record('long_object_yaw_90deg', observed_scene(prism_yaw=90.),
           'Rotate only the long prism in place by 90 degrees; center and side lengths remain nominally unchanged.',
           expected_invalidated=True)
    rectangular = table_surface()
    reference = build_scene(rectangular)
    record('rectangular_table_180deg_ambiguity', (rectangular-TABLE_CENTER) @ rotation_z(180.).T+TABLE_CENTER,
           'Table-only rectangle rotated 180 degrees has identical unlabelled point geometry; unchanged comparison is not unique heading evidence.',
           expected_invalidated=False, reference=reference, reference_points=rectangular)
    square_x, square_y = np.meshgrid(np.linspace(-.3, .3, 61), np.linspace(-.3, .3, 61))
    square = np.column_stack((square_x.ravel(), square_y.ravel(), np.zeros(square_x.size)))+TABLE_CENTER
    square_reference = build_scene(square)
    record('square_table_90deg_ambiguity', (square-TABLE_CENTER) @ rotation_z(90.).T+TABLE_CENTER,
           'Table-only square rotated 90 degrees has identical unlabelled geometry. PCA may change numerically; no unique heading inference is allowed.',
           expected_invalidated=None, reference=square_reference, reference_points=square)
    partial = rectangular[rectangular[:, 0] > .65]
    record('partial_table_view', partial,
           'Remove one side of the table view without moving the table; visible-center displacement can be occlusion rather than physical motion.',
           expected_invalidated=True, reference=reference)
    result['all_checks_passed'] = len(baseline['objects']) == 2 and all(case['checks_passed'] for case in result['cases'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/grasp_generalization_20261022/scene_changes.json')
    args = parser.parse_args()
    result = run_replay()
    save_json(args.output, result)
    print(f"{len(result['cases'])} synthetic cases; all_checks_passed={result['all_checks_passed']}; output={args.output.resolve()}")
    return 0 if result['all_checks_passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
