import copy
import numpy as np

from g1_move.conveyor_frame_consistency import support_plane_scene_audit


def test_same_frame_plane_transform_reports_residual_without_mutating_inputs():
    transform = np.eye(4)
    transform[2, 3] = 1.2
    request = dict(T_torso_camera=transform.tolist(), belt_normal_camera=[0., 0., 1.],
                   support_plane_offset_m=.44, observed_object_center_camera_m=[.4, 0., -.39])
    scene = dict(work_table=dict(pose=dict(position={'z': .672},
                 orientation=dict(x=0., y=0., z=0., w=1.)), primitives=[dict(dimensions=[1., 1., .074])]))
    original = copy.deepcopy((request, scene))
    audit = support_plane_scene_audit(request, np.eye(4), scene)
    assert audit['status'] == 'measured'
    assert abs(audit['planes'][0]['height_residual_m']-.051) < 1e-10
    assert (request, scene) == original
    assert not audit['calibration_modified'] and not audit['target_modified']


def test_missing_plane_offset_never_invented_from_object_height():
    audit = support_plane_scene_audit(dict(T_torso_camera=np.eye(4).tolist(),
        belt_normal_camera=[0, 0, 1], observed_object_center_camera_m=[0, 0, 1]), np.eye(4), {})
    assert audit['status'] == 'unavailable'
