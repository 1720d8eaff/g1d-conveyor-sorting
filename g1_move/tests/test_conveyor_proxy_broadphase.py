"""Batched broad-phase reports equal an unculled sphere oracle, offline only."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_sim import _CollisionEnvelopes, _quat_rotation


def brute_force_report(collision, data, boxes):
    """Evaluate every declared pair: no AABB culling or cached transforms."""
    packed = {}
    for name, (bid, local, radii) in collision.groups.items():
        packed[name] = (local @ data.xmat[bid].reshape(3, 3).T + data.xpos[bid], radii)
    self_hits, world_hits = [], []
    for a, b in collision.pairs:
        pa, ra = packed[a]
        pb, rb = packed[b]
        gap = float((np.linalg.norm(pa[:, None, :]-pb[None, :, :], axis=-1)
                     -ra[:, None]-rb[None, :]).min())
        if gap < 0:
            self_hits.append(dict(links=[a, b], penetration_m=-gap))
    for box in boxes:
        rotation = _quat_rotation(box['quaternion_xyzw'])
        center, half = np.array(box['position']), np.array(box['size'])/2
        for name, (points, radii) in packed.items():
            delta = np.abs((points-center) @ rotation)-half
            gap = float((np.linalg.norm(np.maximum(delta, 0), axis=-1)
                         +np.minimum(delta.max(axis=-1), 0)-radii).min())
            if gap < 0:
                world_hits.append(dict(link=name, obstacle=box['name'], penetration_m=-gap))
    return dict(passed=not self_hits and not world_hits, self_collisions=self_hits,
                world_collisions=world_hits, execution_clearance=False, model_verified=False,
                method='model.py conservative sphere covers, declared mechanical exclusions; cube excluded')


def synthetic_collision(tmp_path, *, names=('zeta', 'alpha', 'middle'), exclusions=()):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/model.json').write_text(json.dumps({'collision_geometry_path': 'spheres.json'}))
    groups = {name: dict(spheres=[dict(center=[0., 0., 0.], radius=.1)]) for name in names}
    (tmp_path/'spheres.json').write_text(json.dumps(dict(links=groups,
        self_collision_exclusions=[dict(links=pair) for pair in exclusions])))
    ids = {name: index for index, name in enumerate(names)}
    model = SimpleNamespace(body=lambda name: SimpleNamespace(id=ids[name]))
    collision = _CollisionEnvelopes(tmp_path, model)
    data = SimpleNamespace(xpos=np.zeros((len(names), 3)),
                           xmat=np.repeat(np.eye(3).reshape(1, 9), len(names), axis=0))
    return collision, data


def box(name='table', *, position=(0., 0., 0.), size=(.2, .2, .2), yaw=0.):
    return dict(name=name, position=list(position), size=list(size),
                quaternion_xyzw=[0., 0., np.sin(yaw/2), np.cos(yaw/2)])


@pytest.mark.parametrize('separation', [.2-1e-8, .2, .2+1e-8])
def test_self_contact_boundary_keeps_original_strict_penetration_rule(tmp_path, separation):
    collision, data = synthetic_collision(tmp_path, names=('zeta', 'alpha'))
    data.xpos[1, 0] = separation
    actual = collision.check(data, [])
    assert actual == brute_force_report(collision, data, [])
    assert bool(actual['self_collisions']) == (separation < .2)


@pytest.mark.parametrize('separation', [.2-1e-8, .2, .2+1e-8])
def test_world_contact_boundary_keeps_original_strict_penetration_rule(tmp_path, separation):
    collision, data = synthetic_collision(tmp_path, names=('zeta',))
    boxes = [box(position=(separation, 0., 0.))]
    actual = collision.check(data, boxes)
    assert actual == brute_force_report(collision, data, boxes)
    assert bool(actual['world_collisions']) == (separation < .2)


def test_reports_preserve_declared_pair_and_box_then_link_order(tmp_path):
    collision, data = synthetic_collision(tmp_path, exclusions=[('zeta', 'middle')])
    boxes = [box('second_lexically'), box('first_lexically')]
    report = collision.check(data, boxes)
    assert report == brute_force_report(collision, data, boxes)
    assert [hit['links'] for hit in report['self_collisions']] == [['zeta', 'alpha'], ['alpha', 'middle']]
    assert [(hit['obstacle'], hit['link']) for hit in report['world_collisions']] == [
        (obstacle['name'], name) for obstacle in boxes for name in collision.groups]


def test_box_size_translation_and_rotation_are_read_on_every_call(tmp_path):
    collision, data = synthetic_collision(tmp_path, names=('zeta',))
    boxes = [box(position=(.25, 0., 0.), size=(.4, .04, .04))]
    changes = [dict(), dict(quaternion_xyzw=[0., 0., np.sin(np.pi/4), np.cos(np.pi/4)]),
               dict(position=[.05, 0., 0.]), dict(position=[.3, 0., 0.], size=[.02, .02, .02]),
               dict(size=[.8, .8, .8])]
    hit_counts = []
    for change in changes:
        boxes[0].update(change)
        actual = collision.check(data, boxes)
        assert actual == brute_force_report(collision, data, boxes)
        hit_counts.append(len(actual['world_collisions']))
    assert hit_counts == [1, 0, 1, 0, 1]


def test_body_translation_and_rotation_refresh_transformed_spheres(tmp_path):
    collision, data = synthetic_collision(tmp_path, names=('zeta', 'alpha'))
    bid, _, radii = collision.groups['zeta']
    collision.groups['zeta'] = (bid, np.array([[.15, 0., 0.]]), radii)
    data.xpos[1] = [.32, 0., 0.]
    before = collision.check(data, [])
    data.xmat[0] = _quat_rotation([0., 0., 1., 0.]).ravel()
    after_rotation = collision.check(data, [])
    data.xpos[0] = [.4, 0., 0.]
    after_translation = collision.check(data, [])
    assert [bool(report['self_collisions']) for report in [before, after_rotation, after_translation]] == [True, False, True]
    assert after_translation == brute_force_report(collision, data, [])


def test_real_robot_poses_and_hand_fk_match_unculled_proxy_oracle():
    from test_conveyor_dynamic_model import prepared_fixture
    from g1_move.conveyor_dynamic_model import DynamicRobotModel
    root = Path(__file__).resolve().parents[1]
    prepared, q = prepared_fixture()
    model = DynamicRobotModel(root, prepared, {'conveyor_grasp_control_mode': 'coordinated'})
    rng = np.random.default_rng(1102)
    findings = 0
    try:
        collision = model.sequence.core._collision
        poses = [np.array([q[name] for name in model.joint_names])]
        poses.extend(rng.uniform(model.lower, model.upper, (12, len(model.joint_names))))
        hand_geometries = []
        for closure in (0., .5, 1.):
            model.set_hand_closure(closure)
            for pose in poses:
                values = {**q, **dict(zip(model.joint_names, pose))}
                model._apply(values)
                actual = collision.check(model.data, model.sequence.core.boxes)
                assert actual == brute_force_report(collision, model.data, model.sequence.core.boxes)
                findings += len(actual['self_collisions']) + len(actual['world_collisions'])
            hand_geometries.append(model.data.geom_xpos.copy())
        assert findings > 0
        assert not np.array_equal(hand_geometries[0], hand_geometries[-1])
    finally:
        model.close()
