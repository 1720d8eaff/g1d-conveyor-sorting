"""Prevent accidental cross-frame point-cloud or target substitution in reviews."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def module():
    path = Path(__file__).resolve().parents[1]/'tools/review_conveyor_grasps.py'
    spec = importlib.util.spec_from_file_location('conveyor_grasp_review', path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_cloud_from_another_capture_or_camera_is_rejected(tmp_path):
    mod = module()
    source = tmp_path/'12.20.npz'
    cloud = dict(points=np.array([[.1, .2, .6]]), colors=np.ones((1, 3)),
                 pixel_uv=np.array([[2, 3]]), region=np.ones(1, bool), K=np.eye(3),
                 T_world_camera=np.eye(4), frame=np.array('color_optical_frame'), sim_timestamp_s=np.array(12.2))
    metadata = dict(source_rgbd=str(source), frame='color_optical_frame', units='metres',
                    sim_timestamp_s=12.2, K=np.eye(3).tolist(), T_world_camera=np.eye(4).tolist())
    path = tmp_path/'cloud.npz'
    np.savez(path, **cloud, metadata=json.dumps(metadata))
    mod.bound_cloud(path, source, np.eye(3), np.eye(4))
    with pytest.raises(ValueError, match='bound'):
        mod.bound_cloud(path, tmp_path/'12.30.npz', np.eye(3), np.eye(4))
    cloud['T_world_camera'][0, 3] = .1
    np.savez(path, **cloud, metadata=json.dumps(metadata))
    with pytest.raises(ValueError, match='bound'):
        mod.bound_cloud(path, source, np.eye(3), np.eye(4))


def test_target_membership_accepts_ordering_but_rejects_changed_point():
    mod = module()
    scene = dict(points=np.array([[0., 0., 1.], [.1, 0., 1.], [.2, 0., 1.]]),
                 colors=np.ones((3, 3)), pixel_uv=np.array([[1, 2], [2, 2], [3, 2]]),
                 region=np.array([True, False, True]))
    target = {key: scene[key][[2, 0]].copy() for key in ('points', 'colors', 'pixel_uv')}
    mod.validate_target_membership(scene, target)
    target['points'][0, 0] += .01
    with pytest.raises(ValueError, match='match'):
        mod.validate_target_membership(scene, target)
