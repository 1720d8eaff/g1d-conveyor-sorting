"""Pure table geometry checks for the isolated predecessor planner."""
import time
import numpy as np
from cube_grasp.core import qmatrix
from graspnet_offline.rh56h1_adapter import transform


def pose_matrix(pose):
    result=np.eye(4)
    result[:3,3]=[pose.position.x,pose.position.y,pose.position.z]
    result[:3,:3]=qmatrix([pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w])
    return transform(result)


def table_spec(profile,key="work_table"):
    """Parse geometry without treating archived verification as current approval."""
    table=profile.get(key,{})
    yaw=float(table.get('yaw_rad',0.))
    size=np.asarray(table.get('size_xyz_m'),float)
    center=np.asarray(table.get('center_xyz_m'),float)
    if (key not in ('work_table','support_table') or table.get('id')!=key or
            table.get('frame_id')!='torso_link' or not np.isfinite(yaw) or
            size.shape!=(3,) or center.shape!=(3,) or not np.isfinite([size,center]).all() or
            np.any(size<=0) or not np.isclose(float(table.get('top_z_m',float('nan'))),
                                            center[2]+size[2]/2,atol=1e-8,rtol=0)):
        raise ValueError('invalid inherited table profile geometry')
    return dict(id=key,frame_id='torso_link',size_xyz_m=size.tolist(),center_xyz_m=center.tolist(),yaw_rad=yaw)


def table_specs(profile):
    return [table_spec(profile,key) for key in ('work_table','support_table') if key=='work_table' or key in profile]


def table_matrix(spec):
    result=np.eye(4);result[:3,3]=spec['center_xyz_m']
    yaw=spec.get('yaw_rad',0.);c,s=np.cos(yaw),np.sin(yaw)
    result[:2,:2]=[[c,-s],[s,c]]
    return result


def table_in_fixed_frame(spec,fixed_from_torso):
    """Freeze the table using the captured waist pose, independent of live TF."""
    return transform(fixed_from_torso)@table_matrix(spec)


def verify_table_world(actual,spec,frame_to_torso,preserved_ids=()):
    """Check dimensions and composed pose, including MoveIt's frame normalization."""
    objects=actual.world.collision_objects
    found={obj.id:obj for obj in objects}
    if len(found)!=len(objects):
        raise RuntimeError('duplicate world object id')
    if not set(preserved_ids).issubset(found):
        raise RuntimeError('unobserved collision obstacle disappeared from planning scene')
    obj=found.get(spec['id'])
    if obj is None or len(obj.primitives)!=1 or len(obj.primitive_poses)!=1 or obj.meshes or obj.planes:
        raise RuntimeError('table geometry readback missing')
    if obj.primitives[0].type!=1 or not np.allclose(obj.primitives[0].dimensions,spec['size_xyz_m'],atol=1e-8,rtol=0):
        raise RuntimeError('table dimensions readback mismatch')
    actual_pose=pose_matrix(obj.pose)@pose_matrix(obj.primitive_poses[0])
    if obj.header.frame_id!='torso_link':
        actual_pose=transform(frame_to_torso(obj.header.frame_id))@actual_pose
    expected=table_matrix(spec)
    if not np.allclose(actual_pose,expected,atol=1e-6,rtol=0):
        raise RuntimeError('table pose readback mismatch')


def read_verified_tables(read_scene,specs,frame_to_torso,preserved_ids=(),*,attempts=41,pause=time.sleep):
    """Wait at most 40 short intervals for the accepted scene to become visible.

    ApplyPlanningScene acknowledgement can precede GetPlanningScene visibility.
    Only an exact geometry readback permits planning; do not reapply the scene.
    """
    for attempt in range(attempts):
        actual=read_scene()
        try:
            for spec in specs:
                verify_table_world(actual,spec,frame_to_torso,preserved_ids)
        except RuntimeError:
            if attempt==attempts-1: raise
            pause(.05)
        else:
            return actual,attempt+1
