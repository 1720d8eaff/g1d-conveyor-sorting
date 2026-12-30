from pathlib import Path
import sys
import numpy as np
import pytest
from graspnet_offline.collision_audit import masks_and_volumes, exact_voxel_sources, attribution, audit_state


def detector_module():
    root=Path.home()/'.local/share/g1d-graspnet/graspnet-baseline/utils'
    if not root.exists():pytest.skip('requires installed official detector')
    sys.path.insert(0,str(root))
    pytest.importorskip('open3d')
    from collision_detector import ModelFreeCollisionDetector
    return ModelFreeCollisionDetector


def test_trace_keeps_mixed_sources_without_double_counting():
    Detector=detector_module()
    points=np.array([[0,0,.5],[.0001,0,.5],[.02,0,.5],[.0201,0,.5]])
    labels=np.array([0,3,1,1])
    d=Detector(points,.005)
    counts=exact_voxel_sources(points,labels,d.scene_points)
    assert len(counts)==2
    result=attribution(np.ones(2,bool),counts)
    assert result['mixed_source_voxels']==1
    assert result['pure_source_voxels']['observed_near_table_plane']==1
    assert sum(result['pure_source_voxels'].values())+result['mixed_source_voxels']==result['voxels']
    assert result['raw_source_point_counts']==dict(observed_target=1,observed_near_table_plane=2,observed_other=0,inferred_cube=1)
    with pytest.raises(ValueError,match='centroids'):
        exact_voxel_sources(points,labels,d.scene_points+.001)


def test_body_parts_are_disjoint_and_approach_is_separate():
    row=np.r_[0,.05,.02,.02,np.eye(3).ravel(),[0,0,.5],-1]
    points=np.array([[0,-.03,.5],[0,.03,.5],[-.045,0,.5],[-.08,0,.5],[0,0,.5]])
    masks,_=masks_and_volumes(points,row)
    np.testing.assert_array_equal(masks[:,:4],np.eye(4,dtype=bool))
    assert not masks[:,4].any()
    assert np.all(masks.sum(axis=0)<=1)


def test_audit_reproduces_official_on_rotated_geometry():
    Detector=detector_module()
    angle=.47
    r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    translation=np.array([.1,.2,.5])
    cloud=np.random.default_rng(4).uniform([-.13,-.05,-.02],[.04,.05,.02],(5000,3))@r.T+translation
    row=np.r_[0,.0535,.02,.02,r.ravel(),translation,-1]
    labels=np.zeros(len(cloud),int);d=Detector(cloud,.005)
    counts=exact_voxel_sources(cloud,labels,d.scene_points)
    shape=dict(center_camera_m=translation.tolist(),rotation_camera=r.tolist(),edge_m=.0495)
    summary,masks=audit_state(row,d,counts,cloud,labels,shape)
    assert summary['collision']
    assert summary['global_attribution']['voxels']==int(masks.any(axis=0).sum())
    assert sum(v['voxels'] for v in summary['parts'].values())==summary['global_attribution']['voxels']
