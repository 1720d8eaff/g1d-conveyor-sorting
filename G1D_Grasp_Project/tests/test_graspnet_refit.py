from pathlib import Path
import sys
import numpy as np
import pytest
from graspnet_offline.refit import refit_envelope, refit_policy, recheck, export_refits
from graspnet_offline.shortlist import policy


def sample():
    original=np.r_[.9,.09,.02,.02,np.eye(3).ravel(),[0,.01,.5],-1]
    x,y=np.meshgrid(np.linspace(-.03,.015,30),np.linspace(-.025,.025,40))
    target=np.c_[x.ravel(),y.ravel(),np.full(x.size,.5)]
    return original,target


def test_refit_measures_width_and_recentre_without_changing_approach():
    old,target=sample()
    new,evidence=refit_envelope(old,target,refit_policy(),policy()['aperture'])
    assert new[1]==pytest.approx(.054)
    np.testing.assert_allclose(new[13:16],[0,0,.5],atol=1e-12)
    np.testing.assert_array_equal(new[4:13],old[4:13])
    assert new[3]==old[3]
    assert evidence['opposing_normals_verified'] is False
    assert evidence['hidden_geometry_verified'] is False


def test_does_not_trim_far_target_points_to_fit_hand():
    old,target=sample()
    target=np.r_[target,[[0,.09,.5]]]
    with pytest.raises(ValueError,match='shift|aperture'):
        refit_envelope(old,target,refit_policy(),policy()['aperture'])


def test_no_invented_second_boundary_when_only_one_support_visible():
    old,target=sample()
    # One far boundary point establishes the envelope but cannot establish support.
    target=target[target[:,1]<0]
    target=np.r_[target,[[0,.025,.5]]]
    with pytest.raises(ValueError,match='boundary'):
        refit_envelope(old,target,refit_policy(),policy()['aperture'])


def test_refit_equivariant_in_camera_frame():
    old,target=sample()
    new,_=refit_envelope(old,target,refit_policy(),policy()['aperture'])
    a=.7
    R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    t=np.array([.1,-.3,.2])
    changed=old.copy();changed[4:13]=R.ravel();changed[13:16]=R@old[13:16]+t
    after,_=refit_envelope(changed,target@R.T+t,refit_policy(),policy()['aperture'])
    assert after[1]==pytest.approx(new[1])
    np.testing.assert_allclose(after[13:16],R@new[13:16]+t,atol=1e-12)


def collision_setup():
    repo=Path.home()/'.local/share/g1d-graspnet/graspnet-baseline/utils'
    if not repo.exists():pytest.skip('official collision detector not installed')
    sys.path.insert(0,str(repo))
    pytest.importorskip('graspnetAPI')


def test_new_finger_collision_is_rechecked_and_opening_is_checked():
    collision_setup()
    old,target=sample()
    cfg=refit_policy();aperture=policy()['aperture']
    new,_=refit_envelope(old,target,cfg,aperture)
    clear=recheck(new[None],target,target,aperture,cfg)
    assert clear['offline_usable'][0]
    x,z=np.meshgrid(np.linspace(-.035,.019,30),np.linspace(-.009,.009,15))
    for y in [.030,.042]:
        obstacle=np.c_[x.ravel(),np.full(x.size,y),z.ravel()+.5]
        checked=recheck(new[None],np.r_[target,obstacle],target,aperture,cfg)
        assert not checked['offline_usable'][0]
        assert not checked['sampled_opening_sweep_clear'][0]
        if y==.042: assert not checked['observed_cloud_collision'][0]


def test_refitted_candidate_cannot_retain_network_score_or_robot_target():
    old,target=sample()
    new,e=refit_envelope(old,target,refit_policy(),policy()['aperture'])
    checks={'offline_usable':np.array([True])}
    exported=export_refits(new[None],checks,[e],[42])
    c=exported['candidates'][0]
    assert c['model_score'] is None and c['refit']['original_model_score']==.9
    assert c['original_candidate_id']==42
    assert c['left_grasp_tcp_pose'] is None and c['hand_commands'] is None
    assert not c['execution_allowed'] and not c['rh56h1_adapted']
