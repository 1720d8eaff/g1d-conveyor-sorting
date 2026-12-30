#!/usr/bin/env python3
"""Prepare a traceable, offline G1-D hand replacement; never guess missing mass properties.

The mass-only hand representation is a rigid equivalent at one declared hand
posture. Generated files contain no visual/collision geometry and are not a
MoveIt replacement. This tool has no robot, ROS, DDS, or network interface.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIDES = ('left', 'right')
INERTIA_FIELDS = ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')


def finite_vector(value, count, label):
    values = np.asarray(value, dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError('invalid ' + label)
    return values


def inertia_values(value, label):
    a, b, c, d, e, f = finite_vector(value, 6, label)
    matrix = np.array([[a, b, c], [b, d, e], [c, e, f]])
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] <= 0 or eigenvalues[2] > eigenvalues[0] + eigenvalues[1] + 1e-12:
        raise ValueError('nonphysical inertia: ' + label)
    return matrix


def validate_tree(robot):
    links = [x.get('name') for x in robot.findall('link')]
    joints = [x.get('name') for x in robot.findall('joint')]
    if (not links or any(not name for name in links + joints) or
            len(links) != len(set(links)) or len(joints) != len(set(joints))):
        raise ValueError('missing or duplicate URDF names')
    parents, children = {}, {}
    for joint in robot.findall('joint'):
        parent, child = joint.find('parent'), joint.find('child')
        if parent is None or child is None:
            raise ValueError('missing joint endpoints')
        parent, child = parent.get('link'), child.get('link')
        if parent not in links or child not in links or child in parents:
            raise ValueError('invalid reference or multiple parents')
        parents[child] = parent
        children.setdefault(parent, []).append(child)
    roots = set(links) - set(parents)
    if len(roots) != 1:
        raise ValueError('URDF must have one root')
    visited, pending = set(), list(roots)
    while pending:
        node = pending.pop()
        if node in visited:
            raise ValueError('URDF cycle')
        visited.add(node)
        pending.extend(children.get(node, []))
    if visited != set(links):
        raise ValueError('URDF is disconnected or contains a cycle')


def audit_inertials(robot):
    """Check SI mass properties; this checks numbers, not physical provenance."""
    masses = {}
    for link in robot.findall('link'):
        name = link.get('name')
        inertial = link.find('inertial')
        if inertial is None or inertial.find('mass') is None or inertial.find('inertia') is None:
            raise ValueError('missing source inertial: ' + name)
        mass = float(inertial.find('mass').get('value'))
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError('nonpositive source mass: ' + name)
        pose = inertial.find('origin')
        for field in ('xyz', 'rpy'):
            finite_vector((pose.get(field, '0 0 0') if pose is not None else '0 0 0').split(), 3, name)
        inertia_values([inertial.find('inertia').get(key) for key in INERTIA_FIELDS], name)
        masses[name] = mass
    return masses


def serialize(robot, label):
    tree = copy.deepcopy(robot)
    tree.set('name', label)
    tree.insert(0, ET.Comment(' Offline numeric artifact. Not installed-robot verified. '
                             'No visual/collision geometry. See audit.json. '))
    return ET.tostring(tree, encoding='unicode') + '\n'


def prepare(source_bytes, manifest):
    if manifest.get('schema') != 'g1d_rh56h1_load_model/v1':
        raise ValueError('unsupported manifest schema')
    digest = hashlib.sha256(source_bytes).hexdigest()
    if digest != manifest['source']['sha256']:
        raise ValueError('source checksum mismatch')
    if b'<!DOCTYPE' in source_bytes or b'<!ENTITY' in source_bytes:
        raise ValueError('URDF entities are not accepted')
    # This task explicitly uses direct installation, with no added adapter.
    if manifest.get('additional_mount_mass_kg') != 0:
        raise ValueError('this builder requires the declared direct mount with zero added mass')
    if set(manifest['hands']) != set(SIDES):
        raise ValueError('left and right hand entries are required')

    robot = ET.fromstring(source_bytes)
    validate_tree(robot)
    masses = audit_inertials(robot)
    original_joints = robot.findall('joint')
    removed, removed_mass = {}, {}
    for side in SIDES:
        palm = side + '_hand_palm_link'
        wrist = side + '_wrist_yaw_link'
        palm_joint = robot.find("joint[@name='%s_hand_palm_joint']" % side)
        if (palm not in masses or wrist not in masses or palm_joint is None or
                palm_joint.find('parent').get('link') != wrist or
                palm_joint.find('child').get('link') != palm):
            raise ValueError('unexpected source hand boundary: ' + side)
        descendants = {palm}
        while True:
            expanded = descendants | {j.find('child').get('link') for j in original_joints
                                      if j.find('parent').get('link') in descendants}
            if expanded == descendants:
                break
            descendants = expanded
        if any(not name.startswith(side + '_hand_') for name in descendants):
            raise ValueError('unexpected link inside legacy hand subtree: ' + side)
        removed[side] = sorted(descendants)
        removed_mass[side] = sum(masses[name] for name in descendants)
        for element in list(robot):
            if ((element.tag == 'link' and element.get('name') in descendants) or
                    (element.tag == 'joint' and element.find('child').get('link') in descendants)):
                robot.remove(element)
    # The numeric model is self-contained and does not retain missing STL paths.
    for element in list(robot):
        if element.tag not in ('link', 'joint'):
            robot.remove(element)
        elif element.tag == 'link':
            for child in list(element):
                if child.tag in ('visual', 'collision'):
                    element.remove(child)
    arm_xml = serialize(robot, 'G1_D_WITHOUT_HANDS_INCOMPLETE')

    missing = []
    for side in SIDES:
        hand = manifest['hands'][side]
        for field in ('finger_posture', 'hand_base_frame_definition',
                      'mass_properties_source', 'mount_transform_source'):
            if not isinstance(hand.get(field), str) or not hand[field].strip():
                missing.append(side + '.' + field)
        for field in ('mass_kg', 'com_in_hand_base_m', 'wrist_to_hand', 'inertia_at_com_kg_m2'):
            if hand.get(field) is None:
                missing.append(side + '.' + field)
        if hand.get('mass_kg') is not None:
            mass = float(hand['mass_kg'])
            if not np.isfinite(mass) or mass <= 0:
                raise ValueError('invalid hand mass: ' + side)
        if hand.get('com_in_hand_base_m') is not None:
            finite_vector(hand['com_in_hand_base_m'], 3, side + ' COM')
        if hand.get('wrist_to_hand') is not None:
            for field in ('xyz_m', 'rpy_rad'):
                finite_vector(hand['wrist_to_hand'][field], 3, side + ' mount ' + field)
        if hand.get('inertia_at_com_kg_m2') is not None:
            inertia_values(hand['inertia_at_com_kg_m2'], side)

    static_complete = not any(not field.endswith('inertia_at_com_kg_m2') for field in missing)
    report = {
        'schema': 'g1d_rh56h1_load_audit/v1',
        'status': 'awaiting_hand_parameters' if missing else 'offline_candidate',
        'source': copy.deepcopy(manifest['source']),
        'source_sha256': digest,
        'source_link_count': len(masses),
        'source_joint_count': len(original_joints),
        'source_mass_kg': sum(masses.values()),
        'removed_links': removed,
        'removed_mass_kg': removed_mass,
        'robot_without_hands_mass_kg': sum(masses.values()) - sum(removed_mass.values()),
        'candidate_mass_kg': None,
        'additional_mount_mass_kg': 0.0,
        'missing_fields': missing,
        'static_gravity_inputs_complete': static_complete,
        'dynamic_inputs_complete': not missing,
        'model_verified': False,
        'gravity_frame_verified': False,
        'execution_allowed': False,
        'warnings': [
            'Numeric input completeness does not verify physical parameters or installed mounting.',
            'The no-hand file is an incomplete assembly and underestimates installed arm load.',
            'Static gravity requires mass, COM and mounting transform; inertia is additionally needed for a full URDF.',
            'Equivalent rigid hand parameters apply only to their documented finger posture and payload.',
            'Torso gravity direction, TCP, collision geometry and motor limits are not calibrated here.',
        ],
    }
    candidate = None
    if not missing:
        for side in SIDES:
            hand = manifest['hands'][side]
            fmt = lambda values: ' '.join(format(float(v), '.17g') for v in values)
            name = side + '_rh56h1_payload_link'
            link = ET.SubElement(robot, 'link', name=name)
            inertial = ET.SubElement(link, 'inertial')
            ET.SubElement(inertial, 'origin', xyz=fmt(hand['com_in_hand_base_m']), rpy='0 0 0')
            ET.SubElement(inertial, 'mass', value=format(float(hand['mass_kg']), '.17g'))
            ET.SubElement(inertial, 'inertia', **dict(zip(INERTIA_FIELDS,
                          (format(float(v), '.17g') for v in hand['inertia_at_com_kg_m2']))))
            joint = ET.SubElement(robot, 'joint', name=side + '_rh56h1_mount_joint', type='fixed')
            ET.SubElement(joint, 'parent', link=side + '_wrist_yaw_link')
            ET.SubElement(joint, 'child', link=name)
            ET.SubElement(joint, 'origin', xyz=fmt(hand['wrist_to_hand']['xyz_m']),
                          rpy=fmt(hand['wrist_to_hand']['rpy_rad']))
        validate_tree(robot)
        candidate = serialize(robot, 'G1_D_RH56H1_OFFLINE_CANDIDATE')
        report['candidate_mass_kg'] = sum(audit_inertials(robot).values())
        report['candidate_sha256'] = hashlib.sha256(candidate.encode()).hexdigest()
    report['arm_only_sha256'] = hashlib.sha256(arm_xml.encode()).hexdigest()
    return arm_xml, candidate, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
                        default=ROOT / 'config/rh56h1_load_model.json')
    parser.add_argument('--output-dir', required=True, type=Path,
                        help='new output directory; existing directories are rejected')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    source_path = (args.manifest.resolve().parent / manifest['source']['local_path']).resolve()
    arm_xml, candidate, report = prepare(source_path.read_bytes(), manifest)
    if args.output_dir.exists():
        parser.error('output directory already exists; select a new directory')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'g1d_without_hands.incomplete.urdf').write_text(arm_xml)
    if candidate is not None:
        (args.output_dir / 'g1d_rh56h1.candidate.urdf').write_text(candidate)
    (args.output_dir / 'audit.json').write_text(json.dumps(report, ensure_ascii=False,
                                                         indent=2, allow_nan=False) + '\n')
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False,
                                                            indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'output_dir': str(args.output_dir.resolve()),
                      'missing_fields': report['missing_fields'], 'execution_allowed': False},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
