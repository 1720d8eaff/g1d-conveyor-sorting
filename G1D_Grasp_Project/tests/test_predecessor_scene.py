"""Runtime scene adaptation, using ROS messages without starting ROS nodes."""
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import pytest

RUNTIME = Path(__file__).resolve().parents[1] / 'tracks/predecessor_anygrasp/runtime'


def load(relative, name, monkeypatch):
    pytest.importorskip('rclpy')
    for key in ('ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'RMW_IMPLEMENTATION', 'CYCLONEDDS_URI'):
        monkeypatch.setenv(key, os.environ.get(key, ''))
    monkeypatch.syspath_prepend(str(RUNTIME/'laptop/pipeline'))
    spec = importlib.util.spec_from_file_location(name, RUNTIME/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile(tmp_path):
    data = {'profile_id': 'recorded-operator-review', 'verified': True,
            'work_table': {'id': 'work_table', 'frame_id': 'torso_link',
                           'size_xyz_m': [.2,1.,.07], 'center_xyz_m': [.364,0.,-.169], 'yaw_rad': .116},
            'support_table': {'id': 'support_table', 'frame_id': 'torso_link',
                              'size_xyz_m': [.7,1.,.1], 'center_xyz_m': [.565,0.,-.254], 'yaw_rad': .116}}
    path=tmp_path/'geometry.json'; path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize('key, size', [('work_table',[.2,1.,.07]),('support_table',[.7,1.,.1])])
def test_both_tables_use_the_recorded_geometry(tmp_path, monkeypatch, key, size):
    module=load('laptop/moveit/add_g1_table_collision.py','predecessor_table',monkeypatch)
    data, table, dimensions, center=module.load_profile(profile(tmp_path), table_key=key)
    node=SimpleNamespace(table=table, table_size=dimensions, table_center=center)
    scene=module.AddTableCollision.make_scene(node)
    obj=scene.world.collision_objects[0]
    assert obj.id == key
    assert list(obj.primitives[0].dimensions) == size
    assert obj.primitive_poses[0].orientation.z == pytest.approx(math.sin(.116/2))
    assert obj.primitive_poses[0].orientation.w == pytest.approx(math.cos(.116/2))


def test_pipeline_uses_profile_dimensions_instead_of_old_table(tmp_path, monkeypatch):
    module=load('laptop/pipeline/execute_left_taught_with_auto_start.py','predecessor_base',monkeypatch)
    from moveit_msgs.msg import CollisionObject, PlanningScene
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    monkeypatch.setenv('G1D_GEOMETRY_PROFILE', str(profile(tmp_path)))
    monkeypatch.setattr(module.rclpy,'spin_until_future_complete',lambda *a,**kw:None)
    scene=PlanningScene()
    obj=CollisionObject(id='work_table')
    obj.primitives=[SolidPrimitive(type=SolidPrimitive.BOX,dimensions=[.2,1.,.07])]
    obj.primitive_poses=[Pose()]; scene.world.collision_objects=[obj]
    node=SimpleNamespace(scene_client=SimpleNamespace(wait_for_service=lambda **kw:True,
       call_async=lambda req:SimpleNamespace(result=lambda:SimpleNamespace(scene=scene))),
       get_logger=lambda:SimpleNamespace(info=lambda msg:None))
    module.TaughtReplay.validate_scene(node)
    obj.primitives[0].dimensions[0]=.4
    with pytest.raises(RuntimeError,match='尺寸'):
        module.TaughtReplay.validate_scene(node)
