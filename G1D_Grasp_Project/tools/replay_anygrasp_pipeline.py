#!/usr/bin/env python3
"""Saved RGB-D -> original ROI/AnyGrasp -> loopback UDP -> isolated ROS selector.

Requires the AnyGrasp environment plus ROS Humble setup. The original YOLO
checkpoint must be supplied explicitly; recorded boxes are an opt-in diagnostic.
This runner never creates a camera, robot client, planner or command publisher.
"""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspnet_offline.data import load_snapshot
from tools.replay_anygrasp_snapshot import build_request, require_local_endpoint, validate_response


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def guard(env=None):
    env = os.environ if env is None else env
    if (env.get('ROS_DOMAIN_ID') != '91' or env.get('ROS_LOCALHOST_ONLY') != '1'
            or env.get('RMW_IMPLEMENTATION') != 'rmw_fastrtps_cpp'):
        raise RuntimeError('replay requires ROS_DOMAIN_ID=91, ROS_LOCALHOST_ONLY=1 and rmw_fastrtps_cpp')


ROS_ENVIRONMENT_KEYS = ('ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'RMW_IMPLEMENTATION', 'CYCLONEDDS_URI')


@contextmanager
def preserve_ros_environment():
    before = {key: os.environ.get(key) for key in ROS_ENVIRONMENT_KEYS}
    try:
        yield before
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def summarize_batch(cases, failure_checks=None, *, checks_requested=False):
    """A partial successful candidate cannot hide another failed integration leg."""
    delivery_keys = ('all_pose_topics_received', 'candidate_a_matches',
                     'pregrasp_matches', 'tf_received', 'tf_stamp_matches_pose')
    positives = 0
    failed_cases = []
    for case in cases:
        positive = bool(case.get('grasp_returned'))
        valid = (not case.get('error') and
                 (case.get('status') == 'no_yolo_detection' or
                  (case.get('service_response_received') is True and
                   case.get('response_validated') is True)))
        if positive:
            delivered = all(case.get('selector', {}).get(key) is True for key in delivery_keys)
            valid = valid and delivered
            positives += int(valid)
        elif case.get('status') != 'no_yolo_detection':
            valid = valid and case.get('no_pose_published') is True
        if not valid:
            failed_cases.append(case.get('id', 'unknown'))
    checks_passed = None
    if checks_requested:
        checks = failure_checks or {}
        empty, timeout = checks.get('empty_cloud', {}), checks.get('service_timeout', {})
        checks_passed = bool(empty.get('service_response_received') is True and
            empty.get('response_validated') is True and empty.get('grasp_returned') is False and
            empty.get('no_pose_published') is True and timeout.get('service_response_received') is False and
            timeout.get('response_validated') is False and timeout.get('grasp_returned') is False and
            str(timeout.get('error', '')).startswith('Again:') and timeout.get('no_pose_published') is True and
            checks.get('malformed_udp_rejected') is True and checks.get('malformed_udp_no_pose') is True)
    passed = bool(cases and not failed_cases and positives and (not checks_requested or checks_passed))
    return dict(cases=len(cases), responses=sum(case.get('service_response_received') is True for case in cases),
                model_grasps=sum(case.get('grasp_returned') is True for case in cases),
                verified_selector_outputs=positives, failed_cases=failed_cases,
                failure_checks_requested=checks_requested, failure_checks_passed=checks_passed,
                integration_positive=bool(positives), batch_passed=passed,
                status='passed' if passed else ('no_positive_evidence' if not positives else 'failed'),
                full_live_pipeline_verified=False)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def read_cases(path):
    cases = json.loads(path.read_text())['cases']
    if not cases:
        raise ValueError('at least one saved frame is required')
    ids, sources = set(), set()
    for case in cases:
        name = case['id']
        if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..') or name in ids:
            raise ValueError('case ids must be unique simple directory names')
        source = str(Path(case['snapshot']).resolve())
        if source in sources:
            raise ValueError('repeated snapshot is not a new observation')
        ids.add(name); sources.add(source)
    return cases


def request_service(endpoint, points, colors, timeout_sec):
    """A new REQ socket per request recovers cleanly after a timeout."""
    import zmq
    context = zmq.Context()
    sock = context.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, max(1, int(timeout_sec*1000)))
    sock.setsockopt(zmq.SNDTIMEO, max(1, int(timeout_sec*1000)))
    started = time.monotonic()
    result = dict(service_response_received=False, response_validated=False, grasp_returned=False)
    try:
        sock.connect(require_local_endpoint(endpoint))
        sock.send_pyobj({'points': points, 'colors': colors})
        response = sock.recv_pyobj()
        result['service_response_received'] = True
        validate_response(response)
        result.update(response=response, response_validated=True, grasp_returned=response['success'])
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        sock.close(); context.term()
        result['elapsed_sec'] = time.monotonic()-started
    return result


def pose_values(message):
    p, q = message.pose.position, message.pose.orientation
    return dict(frame_id=message.header.frame_id, position_m=[p.x,p.y,p.z],
                quaternion_xyzw=[q.x,q.y,q.z,q.w],
                stamp_sec=message.header.stamp.sec, stamp_nanosec=message.header.stamp.nanosec)


SELECTOR_TF_CHILDREN = frozenset(('anygrasp_target_raw', 'left_grasp_target_A',
    'left_grasp_target_B', 'left_grasp_target', 'left_grasp_thumb_direction',
    'left_grasp_thumb_roll_m10', 'left_grasp_thumb_roll_p10', 'left_pregrasp_target'))


def matching_selector_transforms(messages, stamp):
    """Exclude the robot-state publisher and earlier UDP samples on shared TF."""
    return [item for message in messages for item in message.transforms
            if item.child_frame_id in SELECTOR_TF_CHILDREN and
            item.header.frame_id == 'torso_link' and
            item.header.stamp.sec == stamp.sec and item.header.stamp.nanosec == stamp.nanosec]


def assess_stability(records, poses, legacy):
    """Use the historical mean/distance and unchanged gates, once per source."""
    times = [item.get('captured_unix_s') for item in records]
    finite_times = all(isinstance(t, (int,float)) and math.isfinite(t) for t in times)
    gaps = np.diff(times).tolist() if finite_times and len(times)>1 else []
    result = dict(source='execute_left_taught_then_anygrasp.py historical candidate-A gates',
                  unique_observation_count=len(records), required_count=legacy.TARGET_SAMPLE_COUNT,
                  source_capture_gaps_sec=gaps, live_tracking_verified=False,
                  passed=False, status='insufficient_unique_observations')
    if len(records) != len(poses):
        raise ValueError('one received candidate A is required per source observation')
    if len({record['snapshot'] for record in records}) != len(records):
        raise ValueError('repeated snapshot cannot establish stability')
    if len(records) < legacy.TARGET_SAMPLE_COUNT:
        return result
    # Saved samples may be sparse or from different scenes. Even passing these
    # numerical gates only describes the recorded sequence, never live tracking.
    samples = poses[-legacy.TARGET_SAMPLE_COUNT:]
    mean = legacy.average_pose_samples(samples)
    position = max(legacy.pose_distance(mean, item)[0] for item in samples)
    orientation = max(legacy.pose_distance(mean, item)[1] for item in samples)
    half = legacy.TARGET_SAMPLE_COUNT//2
    dp, dr = legacy.pose_distance(legacy.average_pose_samples(samples[:half]),
                                 legacy.average_pose_samples(samples[half:]))
    strict = position <= legacy.TARGET_POSITION_SPREAD_M and orientation <= legacy.TARGET_ORIENTATION_SPREAD_RAD
    filtered = (position <= legacy.TARGET_FILTERED_POSITION_SPREAD_M and
                orientation <= legacy.TARGET_FILTERED_ORIENTATION_SPREAD_RAD and
                dp <= legacy.TARGET_CENTER_DRIFT_M and dr <= legacy.TARGET_CENTER_DRIFT_RAD)
    capture_span = times[-1]-times[-legacy.TARGET_SAMPLE_COUNT] if finite_times else None
    valid_sequence = bool(gaps and all(gap>0 for gap in gaps) and
                          capture_span <= legacy.TARGET_ACQUIRE_TIMEOUT_SEC)
    result.update(position_spread_m=position, orientation_spread_rad=orientation,
                  center_position_drift_m=dp, center_orientation_drift_rad=dr,
                  capture_span_sec=capture_span, numerical_gates_passed=bool(strict or filtered),
                  passed=bool((strict or filtered) and valid_sequence),
                  status=('recorded_window_strict' if strict else 'recorded_window_filtered')
                         if (strict or filtered) and valid_sequence else 'recorded_window_rejected')
    return result


class RosReplay:
    def __init__(self, selector_module, port, timeout):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from tf2_msgs.msg import TFMessage
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        self.rclpy, self.timeout = rclpy, timeout
        self.selector = selector_module.AutoSelector(offline=True, udp_port=port)
        self.observer = Node('anygrasp_replay_observer', namespace='/offline_graspnet', use_global_arguments=False)
        self.messages = {key: [] for key in ('target_pose_raw', 'left_target_candidate_a',
            'left_target_candidate_b', 'left_grasp_target', 'left_pregrasp_target')}
        self.tfs = []
        for key in self.messages:
            self.observer.create_subscription(PoseStamped, '/offline_graspnet/anygrasp/'+key,
                lambda msg, key=key: self.messages[key].append(msg), 10)
        self.observer.create_subscription(TFMessage, '/offline_graspnet/tf', self.tfs.append, 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.selector); self.executor.add_node(self.observer)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.address = self.selector.sock.getsockname()
        self.wait(lambda: all(self.selector.count_subscribers('/offline_graspnet/anygrasp/'+key)>0
                             for key in self.messages), timeout)

    def wait(self, predicate, seconds):
        deadline = time.monotonic()+seconds
        while time.monotonic()<deadline:
            self.executor.spin_once(timeout_sec=.02)
            if predicate(): return True
        return bool(predicate())

    def counts(self):
        return {key:len(messages) for key,messages in self.messages.items()}

    def publish(self, payload, expected, selector_module):
        before = self.counts()
        tf_before = len(self.tfs)
        self.udp.sendto(json.dumps(payload, allow_nan=False).encode(), self.address)
        def all_outputs_received():
            if not all(len(self.messages[key]) > before[key] for key in before):
                return False
            stamp = self.messages['left_grasp_target'][-1].header.stamp
            matching = matching_selector_transforms(self.tfs[tf_before:], stamp)
            return {item.child_frame_id for item in matching} == SELECTOR_TF_CHILDREN

        received = self.wait(all_outputs_received, self.timeout)
        result = dict(udp_sent=True, all_pose_topics_received=received,
                      topic_prefix='/offline_graspnet/anygrasp', tf_topic='/offline_graspnet/tf')
        if not received:
            result['received_counts'] = self.counts()
            return result, None
        values = {key:pose_values(messages[-1]) for key,messages in self.messages.items()}
        final = self.messages['left_grasp_target'][-1]
        q = final.pose.orientation
        actual = np.eye(4)
        actual[:3,:3] = selector_module.quat_xyzw_to_R(q.x,q.y,q.z,q.w)
        actual[:3,3] = [final.pose.position.x,final.pose.position.y,final.pose.position.z]
        want = expected @ selector_module.MAP_A
        pre = want.copy(); pre[:3,3] += -.05*want[:3,0]/np.linalg.norm(want[:3,0])+[0,0,.05]
        actual_pre = values['left_pregrasp_target']['position_m']
        transforms = matching_selector_transforms(self.tfs[tf_before:], final.header.stamp)
        result.update(poses=values, candidate_a_matches=bool(np.allclose(actual,want,atol=1e-6)),
                      pregrasp_matches=bool(np.allclose(actual_pre,pre[:3,3],atol=1e-6)),
                      tf_children=sorted({item.child_frame_id for item in transforms}),
                      tf_received={item.child_frame_id for item in transforms} == SELECTOR_TF_CHILDREN,
                      tf_stamp_matches_pose=True)
        return result, self.messages['left_target_candidate_a'][-1]

    def prove_silence(self, seconds=.2):
        before=self.counts(); self.wait(lambda:False,seconds)
        return self.counts()==before

    def close(self):
        self.udp.close(); self.executor.shutdown()
        self.observer.destroy_node(); self.selector.destroy_node()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--model',type=Path,help='original checkpoint copied from the robot; never downloaded automatically')
    group.add_argument('--allow-recorded-roi',action='store_true',help='explicit diagnostic bypass; never reported as YOLO')
    parser.add_argument('--endpoint',default='tcp://127.0.0.1:15555')
    parser.add_argument('--udp-port',type=int,default=15511)
    parser.add_argument('--timeout-sec',type=float,default=90.)
    parser.add_argument('--ros-timeout-sec',type=float,default=5.)
    parser.add_argument('--check-failures',action='store_true')
    args=parser.parse_args(argv)
    guard(); require_local_endpoint(args.endpoint)
    if any(not math.isfinite(value) or value<=0 for value in (args.timeout_sec,args.ros_timeout_sec)):
        parser.error('timeouts must be finite and positive')
    if not 0 <= args.udp_port <= 65535: parser.error('invalid UDP port')
    cases=read_cases(args.cases)
    if args.model and not args.model.is_file():
        parser.error('original YOLO checkpoint does not exist; no model is downloaded')
    vision=load_module('legacy_vision_replay',ROOT/'onboard/vision/detect_and_locate_d435_pipeline_v4_noalign.py')
    camera_config=json.loads((ROOT/'config/cube_grasp.json').read_text())
    camera_difference=float(np.max(np.abs(np.asarray(camera_config['T_torso_color_optical'])-vision.T_TORSO_CAMERA)))
    model=None
    if args.model:
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        from ultralytics import YOLO
        model=YOLO(str(args.model.resolve()))
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(mode='saved_rgbd_legacy_pipeline_replay', execution_allowed=False,
                roi_source='original_yolo' if model else 'recorded_roi_not_yolo',
                yolo_model=str(args.model.resolve()) if args.model else None,
                yolo_verified=False, yolo_weight_status='provided' if model else 'on_robot_only_awaiting_retrieval',
                camera_transform_source='original board T_TORSO_CAMERA',
                T_torso_color_optical=vision.T_TORSO_CAMERA.tolist(),
                camera_config_max_abs_difference=camera_difference,
                native_depth_filtering_verified=False, live_tracking_verified=False,
                calibration_verified=False, physical_grasp_verified=False,
                endpoint=args.endpoint, ros_domain_id=91, ros_localhost_only=True,
                rmw='rmw_fastrtps_cpp', cases=[],
                source_sequence='distinct archived captures, not continuous real-time frames',
                roi_policy='existing aligned snapshot build_request: stride 2, trim 10%, 0.2..1.2 m, front+0.12 m, max 3000',
                service_state='one original server, sequential cases; inherited smoothing retained',
                limitations=['original best.pt remains on robot; recorded ROI is not YOLO validation' if not model else
                             'YOLO executes only on saved images',
                             'aligned saved depth cannot test native-depth filtering or factory projection',
                             'camera extrinsics and RH56H1 grasp remain unverified on current hardware'])
    import rclpy
    selector=load_module('legacy_selector_replay',ROOT/'laptop/anygrasp/anygrasp_left_auto_selector.py')
    rclpy.init(args=[])
    ros=None
    records, poses=[], []
    try:
        ros=RosReplay(selector,args.udp_port,args.ros_timeout_sec)
        for case in cases:
            out=args.output/case['id']; out.mkdir()
            entry=dict(id=case['id'],snapshot=str(Path(case['snapshot']).resolve()),
                       mode='service_replay',execution_allowed=False,frame='color_optical_frame',units='metres',
                       roi_source=report['roi_source'],grasp_returned=False,udp_sent=False)
            try:
                data=load_snapshot(case['snapshot'],verify_artifacts=False)
                entry['captured_unix_s']=data['metadata'].get('captured_unix_s')
                if model:
                    result,elapsed=vision.cuda_timed_yolo(model,data['bgr'])
                    bbox,label,confidence=vision.select_detection(result,model.names)
                    entry.update(yolo_ms=elapsed,yolo_label=label,yolo_confidence=confidence)
                    if bbox is None:
                        entry['status']='no_yolo_detection'; report['cases'].append(entry)
                        write_json(out/'report.json',entry); continue
                else:
                    bbox=case['bbox']; entry['recorded_roi_provenance']=case.get('roi_source')
                entry['bbox']=list(bbox)
                points,colors=build_request(data,bbox)
                entry['point_count']=len(points)
                np.savez_compressed(out/'request.npz',points=points,colors=colors)
                entry.update(request_service(args.endpoint,points,colors,args.timeout_sec))
                if entry['grasp_returned']:
                    raw=vision.T_TORSO_CAMERA @ np.asarray(entry['response']['pose'],float)
                    entry['pose_torso']=raw.tolist()
                    payload=dict(pose_matrix=raw.tolist(),frame_id='torso_link',execution_allowed=False,
                                 source_snapshot=entry['snapshot'],source_capture_time=entry['captured_unix_s'])
                    write_json(out/'udp_payload.json',payload)
                    delivery,pose=ros.publish(payload,raw,selector)
                    entry['selector']=delivery;entry['udp_sent']=True
                    if pose is not None: records.append(entry);poses.append(pose)
                else:
                    entry['no_pose_published']=ros.prove_silence()
            except Exception as exc:
                entry['error']=f'{type(exc).__name__}: {exc}'
            report['cases'].append(entry);write_json(out/'report.json',entry)
            print(json.dumps(dict(case=case['id'],grasp_returned=entry['grasp_returned'],
                                  udp_sent=entry['udp_sent'],error=entry.get('error')),ensure_ascii=False),flush=True)
        report['yolo_verified']=bool(model and all('yolo_ms' in item for item in report['cases']))
        try:
            sys.path.insert(0,str(ROOT/'laptop/pipeline'))
            with preserve_ros_environment() as environment_before:
                legacy=load_module('legacy_stability_replay',ROOT/'laptop/pipeline/execute_left_taught_then_anygrasp.py')
                report['legacy_import_environment_changes'] = {
                    key: dict(before=environment_before[key], during=os.environ.get(key))
                    for key in ROS_ENVIRONMENT_KEYS if os.environ.get(key) != environment_before[key]}
                report['stability']=assess_stability(records,poses,legacy)
            guard()
            report['legacy_stability_environment_restored'] = True
        except Exception as exc:
            report['stability']=dict(passed=False,live_tracking_verified=False,error=f'{type(exc).__name__}: {exc}')
        if args.check_failures:
            empty=request_service(args.endpoint,np.empty((0,3),np.float32),np.empty((0,3),np.float32),args.timeout_sec)
            empty['no_pose_published']=ros.prove_silence()
            # Reserve a local port without listening: timeout is real, and no
            # unrelated server can take the port during this negative check.
            with socket.socket() as reservation:
                reservation.bind(('127.0.0.1',0))
                endpoint='tcp://127.0.0.1:'+str(reservation.getsockname()[1])
                timeout=request_service(endpoint,np.empty((0,3),np.float32),np.empty((0,3),np.float32),.2)
            timeout['no_pose_published']=ros.prove_silence()
            before=ros.selector.rejected_packets
            ros.udp.sendto(json.dumps({'pose_matrix':np.zeros((4,4)).tolist()}).encode(),ros.address)
            malformed_rejected=ros.wait(lambda:ros.selector.rejected_packets>before,1.)
            malformed_silent=ros.prove_silence()
            report['failure_checks']=dict(empty_cloud=empty,service_timeout=timeout,
                malformed_udp_rejected=malformed_rejected,malformed_udp_no_pose=malformed_silent)
        report['selector_packets']=dict(accepted=ros.selector.accepted_packets,rejected=ros.selector.rejected_packets)
        report['summary']=summarize_batch(report['cases'], report.get('failure_checks'),
                                          checks_requested=args.check_failures)
    except Exception as exc:
        report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if ros is not None: ros.close()
        rclpy.shutdown()
        write_json(args.output/'report.json',report)
    print(json.dumps({'report':str(args.output/'report.json'),'summary':report.get('summary'),'error':report.get('error')},ensure_ascii=False))
    return 2 if report.get('error') or not report.get('summary',{}).get('batch_passed') else 0


if __name__=='__main__':
    raise SystemExit(main())
