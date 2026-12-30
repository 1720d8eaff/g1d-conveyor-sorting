"""Compiled geometry must retain the original measured URDF kinematics."""
from pathlib import Path
import xml.etree.ElementTree as ET
from unittest.mock import patch

import numpy as np
import pytest

from g1_move.conveyor_dynamic_model import DynamicRobotModel
from g1_move.joints import LEFT_JOINTS
from g1_move.model import _joint_transform, _origin, _xyz


URDF = (Path(__file__).resolve().parents[2]/'G1D_Grasp_Project/tracks/predecessor_anygrasp/'
        'runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf')


def reference_fk(model, chain, positions, jacobian=False):
    # The former XML evaluator is the oracle, independently of the compiled
    # constants and vectorized Jacobian now used by the production model.
    transform, axes = np.eye(4), {}
    for joint in chain:
        name = joint.get('name')
        origin = transform@_origin(joint.find('origin'))
        if name in model.joint_names:
            axis = _xyz(joint.find('axis').get('xyz'))
            axis /= np.linalg.norm(axis)
            axes[name] = (origin[:3, 3].copy(), origin[:3, :3]@axis)
        transform = transform@_joint_transform(joint, positions.get(name, 0.))
    if not jacobian:
        return transform
    jac = np.zeros((6, len(model.joint_names)))
    for index, name in enumerate(model.joint_names):
        point, axis = axes[name]
        jac[:3, index] = np.cross(axis, transform[:3, 3]-point)
        jac[3:, index] = axis
    return transform, jac


def kinematic_model(coordinated=True):
    tree = ET.parse(URDF)
    model = DynamicRobotModel.__new__(DynamicRobotModel)
    model.joint_names = list(LEFT_JOINTS)+(['torso_Joint'] if coordinated else [])
    model._parent_joints = {j.find('child').get('link'): j for j in tree.findall('joint')}
    model._fk_chains = {}
    model._tcp_chain = model._chain('left_grasp_tcp')
    model._torso_chain = model._chain('torso_link')
    limits = {j.get('name'): [float(j.find('limit').get(k)) for k in ('lower', 'upper')]
              for j in tree.findall('joint') if j.find('limit') is not None}
    return model, limits


@pytest.mark.parametrize('coordinated', [False, True])
def test_real_urdf_pose_and_jacobian_match_xml_at_limits_and_varied_joints(coordinated):
    model, limits = kinematic_model(coordinated)
    rng = np.random.default_rng(1102)
    for fraction in [0., 1., .5]+list(rng.uniform(0., 1., 40)):
        positions = {name: lo+(hi-lo)*fraction for name, (lo, hi) in limits.items()}
        # Vary each active coordinate independently as well as the column and
        # held pitch, instead of evaluating a single repeated arm geometry.
        if 0. < fraction < 1.:
            for name in model.joint_names:
                lo, hi = limits[name]
                positions[name] = rng.uniform(lo, hi)
        expected_pose, expected_jac = reference_fk(model, model._tcp_chain, positions, True)
        pose, jac = model._fk(model._tcp_chain, positions, jacobian=True)
        np.testing.assert_allclose(pose, expected_pose, rtol=0., atol=1e-12)
        np.testing.assert_allclose(jac, expected_jac, rtol=0., atol=1e-12)
        np.testing.assert_allclose(model._fk(model._tcp_chain, positions), pose, rtol=0., atol=1e-12)
        np.testing.assert_allclose(model._fk(model._torso_chain, positions),
            reference_fk(model, model._torso_chain, positions), rtol=0., atol=1e-12)


def test_repeated_fk_reuses_only_geometry_and_observes_each_new_joint_value():
    model, limits = kinematic_model()
    positions = {name: (lo+hi)/2 for name, (lo, hi) in limits.items()}
    first, first_jac = model._fk(model._tcp_chain, positions, jacobian=True)
    original = first.copy()
    first[:] = 99.; first_jac[:] = 99.
    changed = {**positions, 'torso_Joint': positions['torso_Joint']+.1,
               'left_elbow_joint': positions['left_elbow_joint']-.2,
               'LZ_mt_Joint': positions['LZ_mt_Joint']+.01}
    with patch('g1_move.conveyor_dynamic_model._origin', side_effect=AssertionError('XML reparse')):
        after, jac = model._fk(model._tcp_chain, changed, jacobian=True)
        repeated = model._fk(model._tcp_chain, positions)
    expected, expected_jac = reference_fk(model, model._tcp_chain, changed, True)
    np.testing.assert_allclose(after, expected, rtol=0., atol=1e-12)
    np.testing.assert_allclose(jac, expected_jac, rtol=0., atol=1e-12)
    np.testing.assert_allclose(repeated, original, rtol=0., atol=1e-12)
    assert not np.allclose(after, original)
