#!/usr/bin/env python3
"""Replay an aligned saved RGB-D crop to a loopback AnyGrasp server; no ROS."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspnet_offline.data import load_snapshot


def build_request(data, bbox):
    """Reuse old ROI sampling policy on saved, already aligned depth."""
    xyz, bgr = data['xyz'], data['bgr']
    h, w = xyz.shape[:2]
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h) or min(x2-x1,y2-y1) <= 4:
        raise ValueError('bbox must be inside the image and wider/taller than 4 pixels')
    v,u = np.mgrid[0:h:2,0:w:2]
    sampled = xyz[::2,::2]
    z = sampled[...,2]
    good = ((u >= x1+.1*(x2-x1)) & (u <= x2-.1*(x2-x1)) &
            (v >= y1+.1*(y2-y1)) & (v <= y2-.1*(y2-y1)) &
            (z > .2) & (z < 1.2) & np.isfinite(sampled).all(axis=2))
    points = sampled[good]
    colors = bgr[::2,::2][good, ::-1].astype(np.float32)/255.
    if len(points) < 50:
        raise ValueError('target crop has fewer than 50 valid depth points')
    near = points[:,2] <= np.percentile(points[:,2],5)+.12
    points,colors = points[near],colors[near]
    if len(points) < 50:
        raise ValueError('target crop has fewer than 50 near-surface points')
    step = max(1,math.ceil(len(points)/3000))
    return (np.ascontiguousarray(points[::step], dtype=np.float32),
            np.ascontiguousarray(colors[::step], dtype=np.float32))


def require_local_endpoint(value):
    address = urlsplit(value)
    if address.scheme != 'tcp' or address.hostname not in ('127.0.0.1','localhost') or not address.port:
        raise ValueError('offline replay endpoint must be tcp://127.0.0.1:PORT or localhost')
    return value


def validate_response(response):
    if not isinstance(response,dict) or type(response.get('success')) is not bool:
        raise ValueError('server must return a dictionary with boolean success')
    if not response['success']:
        if not isinstance(response.get('msg',response.get('error')),str):
            raise ValueError('failed response must contain msg or error')
        return
    pose = np.asarray(response.get('pose'),dtype=float)
    if pose.shape != (4,4) or not np.isfinite(pose).all():
        raise ValueError('server pose must be finite 4x4')
    if not np.allclose(pose[3],[0,0,0,1],atol=1e-6):
        raise ValueError('invalid homogeneous pose row')
    r = pose[:3,:3]
    if not np.allclose(r.T@r,np.eye(3),atol=1e-4) or not np.isclose(np.linalg.det(r),1,atol=1e-4):
        raise ValueError('server rotation must be orthonormal and right-handed')
    if not np.isfinite([float(response['score']),float(response['tilt_deg'])]).all():
        raise ValueError('nonfinite server score or tilt')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--bbox',type=int,nargs=4,required=True,metavar=('X1','Y1','X2','Y2'))
    parser.add_argument('--output',type=Path,required=True,help='new output directory')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--endpoint',default='tcp://127.0.0.1:15555')
    parser.add_argument('--timeout-sec',type=float,default=90.)
    args=parser.parse_args(argv)
    require_local_endpoint(args.endpoint)
    if not math.isfinite(args.timeout_sec) or args.timeout_sec <= 0:
        parser.error('--timeout-sec must be positive and finite')
    data=load_snapshot(args.snapshot,verify_artifacts=False)
    points,colors=build_request(data,args.bbox)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'request.npz',points=points,colors=colors)
    report={'mode':'prepare_only' if args.prepare_only else 'service_replay',
            'snapshot':str(args.snapshot.resolve()),'bbox':args.bbox,'point_count':len(points),
            'frame':'color_optical_frame','units':'metres','depth_alignment':'color',
            'roi_source':'manual_bbox_not_yolo','depth_range_m':[float(points[:,2].min()),float(points[:,2].max())],
            'execution_allowed':False,'service_response_received':False,'response_validated':False,'grasp_returned':False,
            'limitation':'Saved aligned RGB-D; does not validate live YOLO, native-depth filtering, calibration or physical grasp.'}
    code=0
    if not args.prepare_only:
        import zmq
        context=zmq.Context()
        socket=context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER,0)
        socket.setsockopt(zmq.RCVTIMEO,int(args.timeout_sec*1000))
        socket.setsockopt(zmq.SNDTIMEO,int(args.timeout_sec*1000))
        started=time.monotonic()
        try:
            socket.connect(args.endpoint)
            socket.send_pyobj({'points':points,'colors':colors})
            response=socket.recv_pyobj()
            report['service_response_received']=True
            validate_response(response)
            report.update(response_validated=True,response=response,grasp_returned=response['success'])
            if not response['success']:code=2
        except Exception as exc:
            report['error']=f'{type(exc).__name__}: {exc}'
            code=2
        finally:
            report['elapsed_sec']=time.monotonic()-started
            socket.close();context.term()
    output=args.output/'report.json'
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'report':str(output),'point_count':len(points),'mode':report['mode'],
                      'service_response_received':report['service_response_received'],'grasp_returned':report['grasp_returned']},ensure_ascii=False))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
