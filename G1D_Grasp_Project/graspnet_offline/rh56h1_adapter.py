"""Offline RH56H1 adaptation drafts. No ROS, hardware I/O or executable trajectories.

T_A_B maps B into A. A candidate is the GraspNet origin, NOT object centre.
Missing transforms stay null. No automatic jaw flip or roll correction is applied.
"""
import argparse
import ast
import copy
import datetime as dt
import hashlib
import html
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {'g1d_offline_parallel_jaw_candidates_v1', 'g1d_offline_refit_candidates_v1'}
SOURCES = {'graspnet', 'graspnet_observed_envelope_refit', 'known_cube_contact_hypothesis', 'cube_geometry_side_proxy'}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def transform(value):
    a = np.asarray(value, dtype=float)
    if (a.shape != (4, 4) or not np.isfinite(a).all() or
            not np.allclose(a[3], [0, 0, 0, 1], atol=1e-8) or
            not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-5)):
        raise ValueError('invalid rigid transform (metres, right-handed rotation required)')
    return a


def pose(a, frame):
    return {'frame_id': frame, 'position_m': a[:3, 3].tolist(),
            'rotation_matrix': a[:3, :3].tolist(), 'T_frame_tcp': a.tolist()}


def literal_constants(path, class_name):
    """Read the deployed-source calibration constants without importing ROS modules."""
    tree = ast.parse(Path(path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    values = {}
    for node in cls.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return values


def load_hand_profile(*, verify_artifacts=False):
    mapper = ROOT/'hand/onboard/rh56h1_virtual_gripper_mapper_v5.py'
    controller = ROOT/'hand/onboard/rh56h1_virtual_gripper_controller_v4.py'
    m = literal_constants(mapper, 'RH56H1VirtualGripperMapper')
    c = literal_constants(controller, 'RH56H1VirtualGripperController')
    g = read(ROOT/'config/cube_grasp.json')['grasp']
    if not (m['MIN_WIDTH_M'] == c['WIDTH_MIN'] == g['width_min_m'] and
            m['MAX_SAFE_WIDTH_M'] == c['WIDTH_MAX'] == g['width_max_m'] and
            c['PREOPEN_WIDTH'] == g['inherited_preopen_m']):
        raise ValueError('hand mapper/controller/cube aperture policies disagree')
    xs = np.asarray(m['WIDTHS_M'], float)
    if (len(xs) < 2 or not np.isfinite(xs).all() or not np.all(np.diff(xs) > 0) or
            xs[0] > c['WIDTH_MIN'] or xs[-1] < c['WIDTH_MAX']):
        raise ValueError('invalid hand interpolation domain')
    for key in ('INDEX_CMD', 'MIDDLE_RAW_CMD'):
        if len(m[key]) != len(xs) or not np.isfinite(m[key]).all():
            raise ValueError('invalid hand interpolation values')
    sources = (mapper, controller, ROOT/'config/cube_grasp.json')
    profile = dict(mapper=m, controller=c, clearance_m=g['preopen_clearance_m'],
                   source_files=[str(p.relative_to(ROOT)) for p in sources])
    if verify_artifacts:
        profile['source_sha256'] = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    return profile


def finger_preview(width, profile):
    m, c = profile['mapper'], profile['controller']
    if not np.isfinite(width) or not c['WIDTH_MIN'] <= width <= c['WIDTH_MAX']:
        raise ValueError('virtual width outside inherited hand range; not clamped')
    index = int(round(float(np.interp(width, m['WIDTHS_M'], m['INDEX_CMD']))))
    middle = int(round(float(np.interp(width, m['WIDTHS_M'], m['MIDDLE_RAW_CMD'])))) + m['MIDDLE_CONTACT_OFFSET']
    values = [middle, index, m['THUMB_FLEX_CMD'], m['THUMB_ABDUCTION_CMD']]
    if not all(850 <= v <= 1600 for v in values):
        raise ValueError('mapped finger value outside driver limits; not clamped')
    return {'virtual_width_m': width, 'finger_ids': [3, 4, 5, 6], 'angles_preview': values,
            'units': 'mapper register units; NOT radians or degrees',
            'uncommanded_finger_ids': [1, 2], 'execution_allowed': False}


def validate_calibration(cal):
    if (cal.get('schema') != 'g1d_rh56h1_adapter_calibration_v1' or
            not cal.get('calibration_id') or type(cal.get('version')) is not int or cal['version'] < 1 or
            cal.get('transform_convention') != 'T_A_B maps coordinates in B into A; column vectors; metres'):
        raise ValueError('invalid calibration contract/version')
    for name, parent, child in [('camera', 'torso_link', 'color_optical_frame'),
                                ('tcp', 'parallel_jaw_grasp', 'left_grasp_tcp')]:
        item = cal[name]
        if (item['parent_frame'], item['child_frame']) != (parent, child):
            raise ValueError('calibration frame mismatch')
        if item['status'] not in {'missing', 'inherited_unverified', 'unverified', 'verified'}:
            raise ValueError('unknown calibration status')
        if item['T_parent_child'] is not None:
            transform(item['T_parent_child'])
        if item['status'] == 'verified' and (item['T_parent_child'] is None or not item.get('evidence')):
            raise ValueError('verified calibration requires transform and evidence reference')
    if cal['tcp'].get('hand') != 'left_RH56H1':
        raise ValueError('only left RH56H1 supported')
    for field in ('candidate_width_range_m', 'candidate_depth_range_m'):
        limits = cal['tcp'][field]
        if limits is not None:
            a = np.asarray(limits, float)
            if a.shape != (2,) or not np.isfinite(a).all() or not 0 < a[0] <= a[1]:
                raise ValueError('invalid calibrated candidate range')
        elif cal['tcp']['status'] == 'verified':
            raise ValueError('verified TCP mapping requires width and depth ranges')


def candidate_transform(c):
    if c.get('source') not in SOURCES:
        raise ValueError('unsupported candidate source')
    rotation, position = np.asarray(c['rotation_matrix'], float), np.asarray(c['position_m'], float)
    if rotation.shape != (3, 3) or position.shape != (3,):
        raise ValueError('candidate rotation/position must be 3x3 and length 3')
    a = np.eye(4)
    a[:3, :3] = rotation
    a[:3, 3] = position
    transform(a)
    dimensions = np.asarray([c['width_m'], c['height_m'], c['depth_m']], float)
    if not np.isfinite(dimensions).all() or np.any(dimensions <= 0) or dimensions[0] > .1001:
        raise ValueError('invalid candidate dimensions')
    if c.get('execution_allowed', False) is not False:
        raise ValueError('only offline candidate input supported')
    for value in c.get('checks', {}).values():
        if type(value) is not bool:
            raise ValueError('candidate checks must be booleans')
    return a


def contact_extent(c, a):
    """Only analytic opposing cube face centres encode directional object width here.

    Network jaw aperture and observed envelope width NEVER become object_width.
    """
    contact = c.get('contact_hypothesis')
    if c['source'] != 'known_cube_contact_hypothesis' or not contact:
        return None
    pts = np.asarray(contact['centres_camera_m'], float)
    normals = np.asarray(contact['outward_normals_camera'], float)
    if pts.shape != (2, 3) or normals.shape != (2, 3) or not np.isfinite([pts, normals]).all():
        raise ValueError('invalid analytic contacts')
    delta = (pts[1] - pts[0]) @ a[:3, :3]
    if abs(delta[0]) > 1e-5 or abs(delta[2]) > 1e-5 or abs(delta[1]) <= 0:
        raise ValueError('contacts do not define the candidate closing extent')
    if not np.allclose(normals @ a[:3, :3], [[0, -1, 0], [0, 1, 0]], atol=1e-5):
        raise ValueError('contact normals differ from directed closing faces')
    return {'closing_extent_m': float(abs(delta[1])), 'status': 'analytic_cube_hypothesis_unverified',
            'source': 'candidate.contact_hypothesis', 'measured_opposing_contacts': False}


def mapping_preserves_axes(mapping):
    """The existing adapter preserves directed approach and the closing axis."""
    g = transform(mapping)
    return bool(np.allclose(g[:3, 0], [1, 0, 0], atol=1e-5) and
                np.isclose(abs(g[1, 1]), 1, atol=1e-5))


def adapt_candidate(c, cal, profile, approach_distance):
    a = candidate_transform(c)
    blocks, checks = [], c.get('checks', {})
    expected = {'offline_usable': True, 'target_associated': True,
                'observed_cloud_collision': False, 'empty_closing_volume': False}
    if c['source'] in {'known_cube_contact_hypothesis', 'graspnet_observed_envelope_refit'}:
        expected['sampled_opening_sweep_clear'] = True
    if any(checks.get(k) is not v for k, v in expected.items()):
        blocks.append('source_offline_checks_failed_or_missing')
    if checks.get('sampled_opening_sweep_clear') is False:
        blocks.append('source_opening_sweep_failed')
    ctrl = profile['controller']
    w = c['width_m']
    aperture_ok = ctrl['WIDTH_MIN'] <= w <= min(ctrl['WIDTH_MAX'], ctrl['PREOPEN_WIDTH']-profile['clearance_m'])
    if not aperture_ok:
        blocks.append('candidate_aperture_outside_inherited_preopen_envelope')
    result = {'candidate_id': c['candidate_id'], 'source_candidate': copy.deepcopy(c),
              'execution_allowed': False, 'planning_allowed': False, 'rh56h1_adapted': False,
              'hand_commands': None, 'left_grasp_tcp_pose': None,
              'approach_direction_camera': a[:3, 0].tolist(),
              'closing_axis_camera': a[:3, 1].tolist(),
              'candidate_aperture_m': w, 'object_extent': contact_extent(c, a),
              'tcp_draft': None, 'calibration_blockers': [], 'candidate_blockers': blocks}
    cam, tcp = cal['camera'], cal['tcp']
    for name, item in [('camera', cam), ('tcp', tcp)]:
        if item['status'] != 'verified':
            result['calibration_blockers'].append(name+'_calibration_'+item['status'])
    mapping = tcp['T_parent_child']
    if mapping is not None:
        g = transform(mapping)
        # Directed approach must remain +X; the closing axis may be +/-Y.
        axes_ok = mapping_preserves_axes(g)
        if not axes_ok:
            result['calibration_blockers'].append('tcp_axes_change_checked_grasp_requires_new_candidates')
        ranges_ok = True
        for field, value in [('candidate_width_range_m', w), ('candidate_depth_range_m', c['depth_m'])]:
            limits = tcp[field]
            if limits is None or not limits[0] <= value <= limits[1]:
                result['calibration_blockers'].append('tcp_mapping_outside_'+field)
                ranges_ok = False
        if axes_ok and ranges_ok:
            camera_tcp = a @ g
            pre = camera_tcp.copy()
            pre[:3, 3] -= approach_distance*a[:3, 0]
            draft = {'status': 'kinematic_draft_not_collision_checked',
                     'camera_grasp': pose(camera_tcp, 'color_optical_frame'),
                     'camera_pregrasp': pose(pre, 'color_optical_frame'),
                     'thumb_direction_camera': (-camera_tcp[:3, 1]).tolist(),
                     'approach_distance_m': approach_distance,
                     'pregrasp_semantics': 'straight retreat hypothesis, not an approved path',
                     'torso_grasp': None, 'torso_pregrasp': None}
            if cam['T_parent_child'] is not None:
                t = transform(cam['T_parent_child'])
                draft.update(torso_grasp=pose(t@camera_tcp, 'torso_link'), torso_pregrasp=pose(t@pre, 'torso_link'),
                             thumb_direction_torso=(-(t@camera_tcp)[:3, 1]).tolist(),
                             approach_direction_torso=(t[:3, :3]@a[:3, 0]).tolist())
            result['tcp_draft'] = draft
    extent = result['object_extent']
    close = None
    if extent is not None:
        width = extent['closing_extent_m']
        if (ctrl['WIDTH_MIN'] <= width <= ctrl['WIDTH_MAX'] and width <= w and
                width+profile['clearance_m'] <= ctrl['PREOPEN_WIDTH']):
            close = finger_preview(max(ctrl['WIDTH_MIN'], width-ctrl['CLOSE_MARGIN']), profile)
        else:
            blocks.append('object_extent_incompatible_with_candidate_or_hand')
    result['hand_stage_draft'] = {
        'status': 'inherited_mapping_preview_not_command',
        'PREOPEN': finger_preview(ctrl['PREOPEN_WIDTH'], profile),
        'CLOSE': close, 'RELEASE': finger_preview(ctrl['RELEASE_WIDTH'], profile),
        'close_reason': 'requires_confirmed_directional_object_extent_and_successful_approach',
        'pinky_ring_pose': 'unknown; requires current state and collision geometry',
        'feedback_required': ['WIDTH_READY', 'PREOPEN_COMMAND_SENT', 'arm_actual_endpoint_verified',
                              'CLOSE_COMMAND_SENT', 'physical_grasp_verified'],
        'note': 'COMMAND_SENT acknowledges a sent command, not physical contact or grasp success'}
    result['remaining_requirements'] = [
        'physical_hand_geometry_and_full_opening_sweep_collision_check',
        'thumb_orientation_review_against_left_hand_model',
        'current_scene_and_robot_state_with_calibration_identity',
        'IK_and_complete_approach_lift_path_validation',
        'fresh_scene_recheck_RViz_review_explicit_ARM_and_execution_confirmation']
    if extent is None:
        result['remaining_requirements'].append('directional_object_extent_unknown_no_CLOSE_draft')
    else:
        result['remaining_requirements'].append('confirm_analytic_object_extent_and_contact_hypothesis')
    result['status'] = 'candidate_rejected' if blocks else ('calibration_pending' if result['calibration_blockers'] else 'kinematic_draft_only')
    return result


def adapt_bundle(bundle, cal, profile, approach_distance=.05):
    # Reject nonfinite values even in provenance/optional fields before writing.
    json.dumps([bundle, cal, profile], allow_nan=False)
    if (bundle.get('schema') not in SCHEMAS or bundle.get('frame_id') != 'color_optical_frame' or
            bundle.get('units') != 'metres' or bundle.get('execution_allowed') is not False or
            bundle.get('rh56h1_adapted') is not False or
            bundle.get('rotation_convention') != 'columns are gripper axes in camera frame' or
            bundle.get('gripper_axes') != '+x approach, y closing, z finger height' or
            bundle.get('position_semantics') != 'GraspNet gripper origin; not RH56H1 TCP or object centre'):
        raise ValueError('incompatible parallel-jaw candidate contract')
    if not np.isfinite(approach_distance) or not 0 < approach_distance <= .20:
        raise ValueError('invalid offline approach distance')
    validate_calibration(cal)
    seen, results = set(), []
    for c in bundle['candidates']:
        cid = c['candidate_id']
        if type(cid) is not int or cid in seen:
            raise ValueError('duplicate/invalid candidate id')
        seen.add(cid)
        results.append(adapt_candidate(c, cal, profile, approach_distance))
    return {'schema': 'g1d_rh56h1_adaptation_drafts_v1', 'execution_allowed': False,
            'planning_allowed': False, 'calibration': copy.deepcopy(cal),
            'hand_profile': profile, 'candidates': results,
            'semantics': 'Offline interface draft. Passing old parallel-jaw checks is not RH56H1 collision validation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, action='append', required=True)
    parser.add_argument('--calibration', type=Path, default=ROOT/'config/rh56h1_candidate_adapter.json')
    parser.add_argument('--approach-distance-m', type=float, default=.05)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--verify-artifacts', action='store_true', help='Also record legacy file SHA-256 values')
    args = parser.parse_args()
    cal, profile = read(args.calibration), load_hand_profile(verify_artifacts=args.verify_artifacts)
    # Validate all input before creating outputs; never overwrite source candidates.
    results = [(path, adapt_bundle(read(path), cal, profile, args.approach_distance_m)) for path in args.candidates]
    out = args.output_dir or ROOT/'runs'/('rh56h1-adapter-'+dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True, exist_ok=False)
    index = {'schema': 'g1d_rh56h1_adapter_report_v1', 'execution_allowed': False, 'cases': []}
    body = ['<!doctype html><meta charset="utf-8"><title>RH56H1 离线适配</title>',
            '<style>body{font:16px sans-serif;max-width:1200px;margin:40px auto}td,th{padding:8px;border:1px solid #ccc}table{border-collapse:collapse}pre{white-space:pre-wrap}</style>',
            '<h1>RH56H1 候选转换草案</h1><p>纯离线。TCP 未标定时为空；开口预览不是命令；所有规划和执行状态均为 false。</p>',
            '<p>TCP +X 接近，物理拇指 -Y。保留每条原始候选及其拒绝结果，不自动翻转、滚转或夹紧。</p>']
    for i, (path, result) in enumerate(results):
        name = f'adaptation_{i:02d}.json'
        result['provenance'] = {'candidate_file': str(path.resolve()),
                                'calibration_file': str(args.calibration.resolve()),
                                'hand_sources': profile['source_files']}
        if args.verify_artifacts:
            result['provenance'].update(candidate_sha256=digest(path),
                calibration_sha256=digest(args.calibration), adapter_sha256=digest(Path(__file__)),
                hand_source_sha256=profile['source_sha256'])
        save(out/name, result)
        counts = {s: sum(c['status'] == s for c in result['candidates']) for s in
                  ('candidate_rejected', 'calibration_pending', 'kinematic_draft_only')}
        index['cases'].append({'input': str(path.resolve()), 'output': str((out/name).resolve()), 'counts': counts})
        body += [f'<h2>{html.escape(path.parent.name)}</h2><p><a href="{name}">完整转换结果</a></p>',
                 '<table><tr><th>ID</th><th>状态</th><th>候选开口 mm</th><th>物体厚度假设 mm</th><th>闭合预览 mm</th><th>TCP</th><th>原因</th></tr>']
        for c in result['candidates']:
            extent, close = c['object_extent'], c['hand_stage_draft']['CLOSE']
            vals = [c['candidate_id'], c['status'], round(c['candidate_aperture_m']*1000, 2),
                    round(extent['closing_extent_m']*1000, 2) if extent else '未知',
                    round(close['virtual_width_m']*1000, 2) if close else '不生成',
                    '位姿草案' if c['tcp_draft'] else '待标定',
                    '; '.join(c['candidate_blockers']+c['calibration_blockers'])]
            body.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in vals)+'</tr>')
        body.append('</table>')
        print(json.dumps(index['cases'][-1], ensure_ascii=False))
    save(out/'report.json', index)
    (out/'report.html').write_text('\n'.join(body))
    print('REPORT='+str(out/'report.html'))
    return 0
