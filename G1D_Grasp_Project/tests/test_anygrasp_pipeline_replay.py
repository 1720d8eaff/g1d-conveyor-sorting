"""Targeted offline replay boundaries; no robot, camera, GPU or model required."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.replay_anygrasp_pipeline import ROOT, assess_stability, guard, load_module, read_cases
from tools.replay_anygrasp_snapshot import build_request


def test_ros_guard_requires_all_three_isolation_controls():
    env=dict(ROS_DOMAIN_ID='91',ROS_LOCALHOST_ONLY='1',RMW_IMPLEMENTATION='rmw_fastrtps_cpp')
    guard(env)
    for key in env:
        wrong=env.copy();wrong.pop(key)
        with pytest.raises(RuntimeError):guard(wrong)
    with pytest.raises(RuntimeError):guard(dict(env,ROS_DOMAIN_ID='0'))


def test_repeated_snapshot_cannot_become_a_second_observation(tmp_path):
    manifest=tmp_path/'cases.json'
    manifest.write_text(json.dumps({'cases':[{'id':'one','snapshot':str(tmp_path)},
                                             {'id':'two','snapshot':str(tmp_path/'.')}]}))
    with pytest.raises(ValueError,match='repeated snapshot'):read_cases(manifest)


def test_less_than_ten_distinct_frames_cannot_pass_original_stability_gate():
    legacy=SimpleNamespace(TARGET_SAMPLE_COUNT=10)
    records=[dict(snapshot=f'/saved/{i}',captured_unix_s=float(i)) for i in range(6)]
    result=assess_stability(records,[None]*6,legacy)
    assert result['passed'] is False
    assert result['status']=='insufficient_unique_observations'
    assert result['live_tracking_verified'] is False
    with pytest.raises(ValueError,match='repeated snapshot'):
        assess_stability([records[0]]*10,[None]*10,legacy)


def test_saved_aligned_roi_matches_original_projection_with_identity_extrinsics():
    vision=load_module('vision_roi_test',ROOT/'onboard/vision/detect_and_locate_d435_pipeline_v4_noalign.py')
    vision.CAM_W=vision.CAM_H=40
    v,u=np.mgrid[0:40:2,0:40:2]
    state=vision.S
    state.ud_grid=u.astype(np.float32);state.vd_grid=v.astype(np.float32)
    state.fx_d=state.fy_d=state.fx_c=state.fy_c=600.
    state.cx_d=state.cy_d=state.cx_c=state.cy_c=20.
    state.R_dc=np.eye(3);state.t_dc=np.zeros(3)
    depth=np.full((40,40),500,np.uint16)
    bgr=np.zeros((40,40,3),np.uint8);bgr[:,:,2]=255
    yy,xx=np.indices(depth.shape)
    xyz=np.stack(((xx-20)*.5/600,(yy-20)*.5/600,np.full(depth.shape,.5)),axis=-1)
    actual_points,actual_colors,_=vision.build_color_frame_cloud(depth,bgr,[0,0,40,40])
    saved_points,saved_colors=build_request({'xyz':xyz,'bgr':bgr},[0,0,40,40])
    np.testing.assert_allclose(actual_points,saved_points,atol=1e-7)
    np.testing.assert_array_equal(actual_colors,saved_colors)


def test_original_detector_selection_keeps_highest_confidence_and_empty_detection():
    vision=load_module('vision_detector_test',ROOT/'onboard/vision/detect_and_locate_d435_pipeline_v4_noalign.py')
    boxes=[SimpleNamespace(conf=np.array([score]),cls=np.array([cls]),xyxy=np.array([bbox]))
           for score,cls,bbox in [(.7,0,[1,2,10,20]),(.9,1,[3,4,30,40])]]
    assert vision.select_detection(SimpleNamespace(boxes=boxes),{0:'yellow',1:'green'})==((3,4,30,40),'green',.9)
    assert vision.select_detection(SimpleNamespace(boxes=[]),{})==(None,None,0.)


def test_tf_evidence_excludes_robot_and_stale_selector_transforms():
    from tools.replay_anygrasp_pipeline import matching_selector_transforms
    stamp=SimpleNamespace(sec=10,nanosec=5)
    def tf(child, sec):
        return SimpleNamespace(child_frame_id=child,
            header=SimpleNamespace(frame_id='torso_link',stamp=SimpleNamespace(sec=sec,nanosec=5)))
    valid=tf('left_grasp_target',10)
    unrelated=tf('left_wrist_yaw_link',10)
    stale=tf('left_grasp_target',9)
    assert matching_selector_transforms([SimpleNamespace(transforms=[valid,unrelated,stale])],stamp)==[valid]


def test_one_positive_case_cannot_hide_mixed_batch_failure():
    from tools.replay_anygrasp_pipeline import summarize_batch
    positive=dict(id='ok',service_response_received=True,response_validated=True,grasp_returned=True,
        selector={key:True for key in ('all_pose_topics_received','candidate_a_matches',
            'pregrasp_matches','tf_received','tf_stamp_matches_pose')})
    assert summarize_batch([positive])['batch_passed'] is True
    failed=dict(id='timeout',service_response_received=False,response_validated=False,
                grasp_returned=False,error='Again: Resource temporarily unavailable')
    result=summarize_batch([positive,failed])
    assert result['integration_positive'] is True and result['batch_passed'] is False
    assert result['failed_cases']==['timeout']
    assert summarize_batch([positive],{},checks_requested=True)['batch_passed'] is False
    no_grasp=dict(id='empty',service_response_received=True,response_validated=True,
                  grasp_returned=False,no_pose_published=True)
    assert summarize_batch([no_grasp])['status']=='no_positive_evidence'


def test_legacy_import_cannot_leave_live_ros_environment(monkeypatch):
    from tools.replay_anygrasp_pipeline import preserve_ros_environment
    monkeypatch.setenv('ROS_DOMAIN_ID','91')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY','1')
    monkeypatch.setenv('RMW_IMPLEMENTATION','rmw_fastrtps_cpp')
    monkeypatch.delenv('CYCLONEDDS_URI',raising=False)
    import os
    with preserve_ros_environment():
        os.environ['ROS_DOMAIN_ID']='0'
        os.environ['ROS_LOCALHOST_ONLY']='0'
        os.environ['RMW_IMPLEMENTATION']='rmw_cyclonedds_cpp'
        os.environ['CYCLONEDDS_URI']='live.xml'
    guard()
    assert 'CYCLONEDDS_URI' not in os.environ
