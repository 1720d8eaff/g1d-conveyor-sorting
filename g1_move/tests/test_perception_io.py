import json
import numpy as np
import pytest
from PIL import Image


def snapshot(tmp_path):
    Image.fromarray(np.full((2, 3, 3), 128, dtype=np.uint8)).save(tmp_path/'color.png')
    Image.fromarray(np.array([[1000, 0, 1000], [500, 500, 500]], dtype=np.uint16)).save(tmp_path/'depth_raw.png')
    metadata={'color_shape':[2,3,3],'depth_shape':[2,3], 'depth_scale_m_per_unit':.001,
              'color_intrinsics':{'fx':2.,'fy':2.,'ppx':1.,'ppy':0.,'coeffs':[0]*5},
              'captured_unix_s':100.,'camera_serial':'test-camera'}
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    return metadata


def test_raw_depth_deprojection_preserves_camera_units_and_pixel_selection(tmp_path):
    from g1_move.perception_io import load_observation
    snapshot(tmp_path)
    data=load_observation(tmp_path)
    assert np.allclose(data['points_camera'][0],[-.5,0,1])
    assert len(data['points_camera'])==5
    assert np.allclose(data['colors'][0],[128/255]*3)
    assert data['execution_allowed'] is False
    assert data['metadata']['captured_unix_s']==100.


def test_crop_is_pixel_geometry_and_does_not_depend_on_object_color(tmp_path):
    from g1_move.perception_io import load_observation
    snapshot(tmp_path)
    result=load_observation(tmp_path,roi=[0,1,3,2])
    assert len(result['points_camera'])==3
    assert np.allclose(result['points_camera'][:,2],.5)


def test_live_frame_matches_saved_depth_deprojection_without_changing_metadata(tmp_path):
    from g1_move.perception_io import load_observation, observation_from_rgbd
    metadata = snapshot(tmp_path)
    with Image.open(tmp_path/'color.png') as image:
        rgb = np.asarray(image)
    with Image.open(tmp_path/'depth_raw.png') as image:
        depth = np.asarray(image)
    live = observation_from_rgbd(rgb, depth, metadata, roi=[0, 1, 3, 2])
    saved = load_observation(tmp_path, roi=[0, 1, 3, 2])
    np.testing.assert_array_equal(live['points_camera'], saved['points_camera'])
    np.testing.assert_array_equal(live['colors'], saved['colors'])
    assert live['metadata']['provenance'] == 'live_rgbd'
    assert saved['metadata']['provenance'] == 'recorded_rgbd'
    assert 'provenance' not in metadata


@pytest.mark.parametrize('field,value', [('depth_scale_m_per_unit',0),('depth_scale_m_per_unit',float('nan')),('color_shape',[3,2,3])])
def test_inconsistent_depth_metadata_is_rejected(tmp_path,field,value):
    from g1_move.perception_io import load_observation
    metadata=snapshot(tmp_path);metadata[field]=value
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError):load_observation(tmp_path)


def test_distorted_depth_is_not_silently_treated_as_rectified(tmp_path):
    from g1_move.perception_io import load_observation
    metadata=snapshot(tmp_path);metadata['color_intrinsics']['coeffs'][0]=.1
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='rectif|畸变'):load_observation(tmp_path)


def test_npz_requires_declared_camera_frame_and_non_executable_provenance(tmp_path):
    from g1_move.perception_io import load_observation,save_cloud
    path=tmp_path/'cloud.npz'
    np.savez(path,points=np.ones((5,3)),colors=np.zeros((5,3)))
    with pytest.raises(ValueError,match='frame|坐标'):load_observation(path)
    save_cloud(path,np.array([[.1,0,.5],[.2,0,.6]]),np.zeros((2,3)),metadata={'provenance':'synthetic'})
    result=load_observation(path)
    assert result['metadata']['provenance']=='synthetic'
    assert result['execution_allowed'] is False


def test_transform_is_rigid_and_direction_is_camera_to_torso():
    from g1_move.perception_io import transform_points,validate_transform
    transform=[[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]]
    assert np.allclose(transform_points([[1,0,0]],transform),[[1,3,3]])
    transform[0][0]=2
    with pytest.raises(ValueError):validate_transform(transform)


def test_npz_rejects_nonfinite_or_millimetres(tmp_path):
    from g1_move.perception_io import load_observation
    path=tmp_path/'cloud.npz'
    for points,units in [(np.array([[np.nan,0,1]]),'metres'),(np.array([[0,0,500]]),'millimetres')]:
        np.savez(path,points=points,colors=np.zeros((1,3)),metadata=json.dumps({'frame':'color_optical_frame','units':units}))
        with pytest.raises(ValueError):load_observation(path)


@pytest.mark.parametrize('field,value',[('parent_frame','unrelated_frame'),('child_frame','right_grasp_tcp'),('hand','right_RH56H1')])
def test_legacy_calibration_cannot_relabel_another_hand_or_source(tmp_path,field,value):
    from g1_move.perception_io import read_calibration
    identity=np.eye(4).tolist()
    original={'camera':{'parent_frame':'torso_link','child_frame':'color_optical_frame','T_parent_child':identity},
              'tcp':{'parent_frame':'parallel_jaw_grasp','child_frame':'left_grasp_tcp','hand':'left_RH56H1','T_parent_child':identity}}
    original['tcp'][field]=value
    path=tmp_path/'cal.json';path.write_text(json.dumps(original))
    with pytest.raises(ValueError,match='TCP|hand'):read_calibration(path)
