import copy
import numpy as np
import pytest
from graspnet_offline.data import export_candidates
from graspnet_offline.shortlist import accepted, consensus, policy


def bundle(x=0., width=.05, rotation=None):
    r=np.eye(3) if rotation is None else rotation
    rows=np.array([[.8,width,.02,.02,*r.ravel(),x,0,.5,-1.]])
    checks={'offline_usable':np.array([True]),'target_associated':np.array([True]),
            'observed_cloud_collision':np.array([False]),'empty_closing_volume':np.array([False])}
    return export_candidates(rows,'graspnet',checks)


def test_aperture_does_not_clamp_or_turn_into_hand_command():
    cfg=policy()
    for width, reason in [(.080,'outside_inherited_width_range'),(.069,'insufficient_fixed_preopen_clearance')]:
        kept, rejected=accepted(bundle(width=width),0,cfg)
        assert not kept and rejected[reason]==1
    kept,_=accepted(bundle(width=.06),0,cfg)
    assert kept[0]['candidate']['width_m']==.06
    assert cfg['T_grasp_left_tcp'] is None and cfg['execution_allowed'] is False


def test_failed_collision_cannot_be_resurrected():
    cfg=policy()
    b=bundle()
    b['candidates'][0]['checks']['observed_cloud_collision']=True
    assert not accepted(b,0,cfg)[0]


def test_duplicate_candidates_are_not_independent_votes():
    cfg=policy()
    b=bundle()
    b['candidates'].append(copy.deepcopy(b['candidates'][0]))
    with pytest.raises(ValueError,match='duplicate'):
        accepted(b,0,cfg)
    with pytest.raises(ValueError,match='independent'):
        consensus({0:accepted(bundle(),0,cfg)[0]},cfg)
    assert not consensus({s:accepted(bundle(),s,cfg)[0] if s<2 else [] for s in range(3)},cfg)


def test_full_hand_orientation_does_not_merge_jaw_flips():
    cfg=policy()
    by_seed={s:accepted(bundle(rotation=np.diag([1,-1,-1]) if s==2 else None),s,cfg)[0] for s in range(3)}
    assert not consensus(by_seed,cfg)


def test_pairwise_gate_rejects_chained_drift():
    cfg=policy()
    by_seed={s:accepted(bundle(x=x),s,cfg)[0] for s,x in enumerate([0,.009,.018])}
    assert not consensus(by_seed,cfg)


def test_consensus_preserves_original_checked_pose_and_reproducibility():
    cfg=policy()
    by_seed={s:accepted(bundle(x=x),s,cfg)[0] for s,x in enumerate([0,.002,.004])}
    result=consensus(by_seed,cfg)
    assert len(result)==1
    assert result[0]['representative']['seed']==1
    assert len({m['seed'] for m in result[0]['members']})==3
    assert result[0]['spread'][0]==pytest.approx(.004)
    reverse=consensus(dict(reversed(list(by_seed.items()))),cfg)
    np.testing.assert_array_equal(result[0]['representative']['row'],reverse[0]['representative']['row'])


def test_depth_changes_are_not_identical_grasps():
    cfg=policy()
    by_seed={s:accepted(bundle(),s,cfg)[0] for s in range(3)}
    by_seed[2][0]['row'][3]=.04
    assert not consensus(by_seed,cfg)


def test_unknown_frame_convention_is_rejected():
    cfg=policy()
    b=bundle()
    b['gripper_axes']='+z approach'
    with pytest.raises(ValueError,match='contract'):
        accepted(b,0,cfg)
