import numpy as np
import pytest
from graspnet_offline.completion import (plane_frame, grow_target, fit_cube, surface_samples,
                                        side_candidates, zrotation, yaw_difference)
from graspnet_offline.shortlist import ROOT, read


def config():
    return read(ROOT/'config/graspnet_cube_completion.json')


def visible_cube(edge=.0495,yaw=.23):
    grid=np.linspace(-edge/2,edge/2,22)
    a,b=np.meshgrid(grid,grid)
    top=np.c_[a.ravel(),b.ravel(),np.full(a.size,edge/2)]
    side=np.c_[np.full(a.size,-edge/2),a.ravel(),b.ravel()*.9]
    second=np.c_[a.ravel(),np.full(a.size,-edge/2),b.ravel()*.9]
    r=zrotation(yaw);c=np.array([.4,.1,edge/2])
    points=np.r_[top,side,second]@r.T+c
    return points,c,r


def test_known_cube_recovery_from_partial_faces():
    points,c,r=visible_cube()
    points=points+np.random.default_rng(21).normal(0,.0003,points.shape)
    fitted,orientation,q=fit_cube(points,.0495,config())
    np.testing.assert_allclose(fitted,c,atol=.001)
    assert abs(yaw_difference(np.arctan2(orientation[1,0],orientation[0,0]),.23))<.02
    assert q['inlier_fraction']>.95 and q['top_coverage']>.9
    assert q['face_point_counts'][4]==0  # bottom is inferred despite perfect known-size prior


def test_wrong_size_cannot_be_forced_into_known_cube():
    points,_,_=visible_cube(edge=.075)
    with pytest.raises(ValueError):fit_cube(points,.0495,config())


def test_top_patch_alone_is_not_enough_to_invent_full_pose():
    x,y=np.meshgrid(np.linspace(.39,.41,15),np.linspace(.09,.11,15))
    pts=np.c_[x.ravel(),y.ravel(),np.full(x.size,.0495)]
    with pytest.raises(ValueError):fit_cube(pts,.0495,config())


def test_depth_growth_includes_noncolour_marker_but_not_table_or_invalid_depth():
    xyz=np.zeros((30,30,3));u,v=np.meshgrid(np.arange(30),np.arange(30))
    xyz[:,:,0]=u*.002;xyz[:,:,1]=v*.002;xyz[:,:,2]=.5
    xyz[10:20,10:20,2]=.5495
    seed=np.zeros((30,30),bool);seed[10:20,10:20]=True
    seed[12:16,12:16]=False # non-green sticker is still valid depth
    # Enlarge seed threshold requirement with a larger object footprint.
    xyz[6:23,6:23,2]=.5495;seed[6:23,6:23]=True;seed[10:18,10:18]=False
    xyz[13,13,2]=0
    mask,_,metrics=grow_target({'xyz':xyz},seed,np.eye(3),np.array([0,0,.5]),.0495,config())
    assert mask[11,11] and not mask[13,13] and not mask[0,0]
    assert metrics['non_colour_points_added']>0 and not metrics['missing_depth_filled']


def test_inferred_contacts_have_no_network_score_or_verified_normals():
    _,c,r=visible_cube()
    rows,contacts=side_candidates(c,r,.0495,.002,[100,0,100,0,0,200])
    assert len(rows)==4
    for row,contact in zip(rows,contacts):
        assert row[1]==pytest.approx(.0535)
        assert np.linalg.det(row[4:13].reshape(3,3))==pytest.approx(1)
        normal=np.array(contact['outward_normals_camera'])
        np.testing.assert_allclose(normal[0],-normal[1])
        assert not contact['opposing_normals_measured'] and not contact['contacts_observed']
        assert not contact['execution_allowed']
    filled=surface_samples(c,r,.0495,.0025)
    local=(filled-c)@r
    np.testing.assert_allclose(np.max(np.abs(local),axis=1),.0495/2,atol=1e-10)


def test_plane_frame_respects_tilt_and_camera_transform():
    t=np.eye(4);t[:3,:3]=zrotation(.3);t[:3,3]=[.1,-.2,.3]
    rotation,origin=plane_frame([.01,-.02,-.13],t)
    sample=origin+rotation@np.array([.4,.2,0.])
    torso=t[:3,:3]@sample+t[:3,3]
    assert torso[2]==pytest.approx(.01*torso[0]-.02*torso[1]-.13)
    assert np.linalg.det(rotation)==pytest.approx(1)
