"""Build an unverified grasp-to-TCP mapping from existing paired capture records.

Reuses g1d-cube register output; does not move, capture, approve, or invent poses.
The candidate and the recorded hand must refer to the same stationary object
and intended grasp. A single pair does not establish a range of valid grasps.
"""
import argparse
import copy
from pathlib import Path

import numpy as np

from cube_grasp.core import finite, qmatrix, rz
from .rh56h1_adapter import (ROOT, adapt_bundle, candidate_transform,
                            load_hand_profile, mapping_preserves_axes, read, save,
                            transform, validate_calibration)


def from_cube_template(bundle, candidate_id, template, calibration, note):
    if (template.get('schema') != 'g1d_cube_tcp_template_v1' or
            template.get('frame_id') != 'torso_link' or
            template.get('tcp_link') != 'left_grasp_tcp' or
            template.get('status') not in {'captured_unreviewed', 'operator_verified'}):
        raise ValueError('expected a recorded cube TCP template, not legacy AnyGrasp offsets')
    if not isinstance(note, str) or not note.strip():
        raise ValueError('describe how the candidate and TCP capture are paired')
    # Reuse the existing candidate contract and geometric checks.
    adapted = adapt_bundle(bundle, calibration, load_hand_profile())
    matches = [c for c in adapted['candidates'] if c['candidate_id'] == candidate_id]
    if len(matches) != 1 or matches[0]['candidate_blockers']:
        raise ValueError('candidate missing or rejected by existing grasp checks')
    candidate = matches[0]['source_candidate']
    camera = calibration['camera']['T_parent_child']
    if camera is None:
        raise ValueError('a camera transform is needed to pair the two frames')
    cube = template['reference_cube']
    torso_tcp = np.eye(4)
    torso_tcp[:3, :3] = qmatrix(template['reference_tcp_quaternion_xyzw'])
    torso_tcp[:3, 3] = (finite(cube['center_m'], (3,)) +
                        rz(float(finite(cube['yaw_rad'], ()))) @ finite(template['tcp_in_cube_m'], (3,)))
    torso_grasp = transform(camera) @ candidate_transform(candidate)
    grasp_tcp = transform(np.linalg.solve(torso_grasp, torso_tcp))
    result = copy.deepcopy(calibration)
    result['calibration_id'] = calibration['calibration_id'] + '_paired_draft'
    result['version'] += 1
    result['tcp'].update(status='unverified', T_parent_child=grasp_tcp.tolist(),
        candidate_width_range_m=[candidate['width_m']]*2,
        candidate_depth_range_m=[candidate['depth_m']]*2,
        evidence=dict(method='paired_candidate_and_registered_TCP', candidate_id=candidate_id, note=note),
        note='Single captured pair only. Width/depth ranges are not expanded; physical review is still required.')
    validate_calibration(result)
    review = dict(execution_allowed=False, planning_allowed=False,
        status='paired_mapping_unverified', candidate_id=candidate_id,
        T_torso_grasp=torso_grasp.tolist(), T_torso_tcp=torso_tcp.tolist(),
        T_grasp_tcp=grasp_tcp.tolist(), adapter_axes_compatible=mapping_preserves_axes(grasp_tcp),
        translation_m=float(np.linalg.norm(grasp_tcp[:3, 3])),
        limitations=['Same object pose and intended contact must be established from the captures.',
                     'The camera transform and registered FK may themselves be unverified.',
                     'One pair does not validate accuracy, finger closure, or a width/depth interval.',
                     'Incompatible axes are reported, never rotated or flipped automatically.'])
    return result, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--candidate-id', type=int, required=True)
    parser.add_argument('--tcp-template', type=Path, required=True,
                        help='Existing g1d-cube register output from the paired contact pose')
    parser.add_argument('--calibration', type=Path, default=ROOT/'config/rh56h1_candidate_adapter.json')
    parser.add_argument('--note', required=True, help='Explain the paired scene and contact capture')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    calibration, review = from_cube_template(read(args.candidates), args.candidate_id,
        read(args.tcp_template), read(args.calibration), args.note)
    sources = dict(candidate_file=str(args.candidates.resolve()),
                   tcp_template_file=str(args.tcp_template.resolve()),
                   source_calibration_file=str(args.calibration.resolve()))
    calibration['tcp']['evidence'].update(sources)
    review.update(sources)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save(args.output_dir/'calibration.json', calibration)
    save(args.output_dir/'review.json', review)
    print('CALIBRATION_DRAFT=' + str((args.output_dir/'calibration.json').resolve()))
    print('AXES_COMPATIBLE=' + str(review['adapter_axes_compatible']))
    print('未批准、未写入活动配置；单个样本的适用范围没有扩展。')
    return 0
