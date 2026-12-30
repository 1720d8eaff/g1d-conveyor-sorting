"""Compile RH56H1 drafts into pregrasp-only planning requests; never execution."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .rh56h1_adapter import read, save, adapt_bundle, load_hand_profile, transform, ROOT


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def quaternion(rotation):
    """Proper rotation to xyzw, using the symmetric eigenproblem (no SciPy)."""
    r = np.asarray(rotation, float)
    t = np.eye(4)
    t[:3, :3] = r
    transform(t)
    xx, xy, xz = r[0]
    yx, yy, yz = r[1]
    zx, zy, zz = r[2]
    k = np.array([[xx-yy-zz, xy+yx, xz+zx, zy-yz],
                  [xy+yx, yy-xx-zz, yz+zy, xz-zx],
                  [xz+zx, yz+zy, zz-xx-yy, yx-xy],
                  [zy-yz, xz-zx, yx-xy, xx+yy+zz]]) / 3
    values, vectors = np.linalg.eigh(k)
    q = vectors[:, np.argmax(values)]
    return q if q[3] >= 0 else -q


def validate_context(context):
    if context.get('schema') != 'g1d_offline_moveit_context_v1':
        raise ValueError('invalid planning context')
    if context.get('namespace') != '/offline_graspnet':
        raise ValueError('only /offline_graspnet planning namespace is accepted')
    scene = context['scene']
    if fingerprint(scene) != context['scene_sha256']:
        raise ValueError('scene hash mismatch')
    joints = scene['robot_state']['joint_state']
    if (not joints['name'] or len(set(joints['name'])) != len(joints['name']) or
            len(joints['name']) != len(joints['position']) or not np.isfinite(joints['position']).all()):
        raise ValueError('invalid full robot state')
    if scene['robot_state'].get('attached_collision_objects'):
        raise ValueError('start state already has an attached object')
    ids = [obj['id'] for obj in scene['world']['collision_objects']]
    if len(ids) != len(set(ids)) or not {'work_table', 'support_table'}.issubset(ids):
        raise ValueError('missing/duplicate two-layer table collision objects')
    if not any(i.startswith('color_cube_') for i in ids):
        raise ValueError('target cube collision object missing')
    if len(context['robot_model_sha256']) != 64:
        raise ValueError('missing robot model identity')


def prepare(candidates, calibration, context):
    validate_context(context)
    # Recompute from original candidates; never trust a hand-edited adapted draft flag.
    adapted = adapt_bundle(candidates, calibration, load_hand_profile())
    checks = []
    if context.get('source_candidates_sha256') != fingerprint(candidates):
        checks.append('scene_candidate_source_mismatch')
    for name in ('camera', 'tcp', 'hand_geometry'):
        item = calibration[name]
        if item.get('status') != 'verified' or not item.get('evidence'):
            checks.append(name+'_verification_missing')
    if context.get('calibration_id') != calibration['calibration_id']:
        checks.append('scene_calibration_identity_mismatch')
    if context.get('adapter_calibration_sha256') != fingerprint(calibration):
        checks.append('scene_calibration_content_mismatch')
    if context.get('hand_model_reviewed') is not True:
        checks.append('hand_collision_geometry_review_missing')
    result = dict(schema='g1d_pregrasp_plan_request_v1', execution_allowed=False,
                  complete_grasp_validated=False, scope='pregrasp_only', context=context,
                  calibration=calibration, source_candidates=candidates,
                  blockers=checks, candidates=[],
                  unchecked_stages=['straight_approach', 'finger_opening_and_closure', 'attached_object_lift',
                                    'fresh_real_scene_and_joint_state', 'physical_grasp'])
    for c in adapted['candidates']:
        blocked = checks+c['candidate_blockers']+c['calibration_blockers']
        draft = c['tcp_draft']
        if not draft or not draft['torso_pregrasp']:
            blocked += ['pregrasp_TCP_missing']
        result['candidates'].append(dict(candidate_id=c['candidate_id'], blockers=blocked,
                                        goal=draft['torso_pregrasp'] if draft else None,
                                        status='blocked' if blocked else 'ready_for_pregrasp_service'))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', type=Path, required=True)
    p.add_argument('--calibration', type=Path, default=ROOT/'config/rh56h1_candidate_adapter.json')
    p.add_argument('--context', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    result = prepare(read(args.candidates), read(args.calibration), read(args.context))
    result['input_files'] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in (args.candidates, args.calibration, args.context)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save(args.output_dir/'request.json', result)
    print('REQUEST='+str(args.output_dir/'request.json'))
    return 0 if any(not c['blockers'] for c in result['candidates']) else 2
