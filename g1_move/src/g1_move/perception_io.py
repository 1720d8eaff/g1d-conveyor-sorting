"""Recorded RGB-D/point-cloud contracts. No cameras or robot transports are opened."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .core import load_json, number


def validate_transform(value):
    matrix=np.asarray(value,dtype=float)
    if matrix.shape!=(4,4) or not np.isfinite(matrix).all():
        raise ValueError('transform must be a finite 4x4 matrix')
    rotation=matrix[:3,:3]
    if not np.allclose(matrix[3],[0,0,0,1],atol=1e-8) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(rotation),1.,atol=1e-5):
        raise ValueError('transform must be rigid and right handed')
    return matrix


def transform_points(points,transform):
    matrix=validate_transform(transform)
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('points must be finite Nx3 metres')
    return points@matrix[:3,:3].T+matrix[:3,3]


def _cloud(points,colors):
    points=np.asarray(points,dtype=np.float32);colors=np.asarray(colors,dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('cloud requires nonempty finite Nx3 points')
    if colors.shape!=points.shape or not np.isfinite(colors).all() or np.any((colors<0)|(colors>1)):
        raise ValueError('colors must be Nx3 RGB in [0,1]')
    return points,colors


def save_cloud(path,points,colors,*,metadata=None):
    points,colors=_cloud(points,colors)
    info=dict(metadata or {})
    info.update(frame='color_optical_frame',units='metres',execution_allowed=False)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as stream:
        np.savez_compressed(stream,points=points,colors=colors,metadata=json.dumps(info,allow_nan=False))
    return str(path.resolve())


def load_observation(path,*,roi=None,min_depth_m=.2,max_depth_m=1.2):
    """Read the established D435 capture layout, or an explicit camera-frame NPZ.

    Pixel ROI is [left, top, right, bottom], exclusive at right/bottom. It is a
    geometry selector, with no color/class/cube assumptions. Zero depth is absent.
    """
    path=Path(path).expanduser().resolve()
    low=number(min_depth_m,'min depth');high=number(max_depth_m,'max depth')
    if not 0<low<high:raise ValueError('invalid depth range')
    if path.is_file():
        if path.suffix!='.npz':raise ValueError('point cloud input must be NPZ')
        if roi is not None:raise ValueError('pixel ROI is available only for RGB-D directories')
        with np.load(path,allow_pickle=False) as data:
            if 'metadata' not in data:raise ValueError('NPZ requires declared frame and units')
            info=json.loads(str(data['metadata'].item()),parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite metadata')))
            if info.get('frame')!='color_optical_frame' or info.get('units')!='metres':
                raise ValueError('NPZ frame must be color_optical_frame with units=metres')
            points,colors=_cloud(data['points'],data['colors'])
        if np.any(points[:,2]<=0):raise ValueError('camera cloud must be in front of the camera')
        return {'points_camera':points,'colors':colors,'metadata':info,'source':str(path),'execution_allowed':False}
    from PIL import Image
    info=load_json(path/'metadata.json')
    with Image.open(path/'color.png') as image:rgb=np.asarray(image.convert('RGB'))
    with Image.open(path/'depth_raw.png') as image:depth=np.asarray(image)
    return observation_from_rgbd(rgb,depth,info,roi=roi,min_depth_m=low,max_depth_m=high,
                                 source=str(path),provenance='recorded_rgbd')


def observation_from_rgbd(rgb,depth,info,*,roi=None,min_depth_m=.2,max_depth_m=1.2,
                          source='memory:rgbd',provenance='live_rgbd'):
    """Validate an aligned in-memory frame with the same contract as snapshots."""
    rgb=np.asarray(rgb);depth=np.asarray(depth)
    low=number(min_depth_m,'min depth');high=number(max_depth_m,'max depth')
    if not 0<low<high:raise ValueError('invalid depth range')
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('RGB must be uint8 HxWx3')
    if depth.ndim!=2 or not np.issubdtype(depth.dtype,np.integer):raise ValueError('depth must be raw integer pixels')
    if list(rgb.shape)!=info.get('color_shape') or list(depth.shape)!=info.get('depth_shape') or rgb.shape[:2]!=depth.shape:
        raise ValueError('RGB/depth dimensions differ from metadata or are not aligned')
    intrinsics=info['color_intrinsics']
    fx,fy,cx,cy=[number(intrinsics[k],k) for k in ('fx','fy','ppx','ppy')]
    scale=number(info['depth_scale_m_per_unit'],'depth scale')
    if min(fx,fy,scale)<=0 or scale>.01:raise ValueError('invalid intrinsics or depth scale')
    if any(abs(number(x,'distortion'))>1e-10 for x in intrinsics.get('coeffs',[])):
        raise ValueError('nonzero distortion requires explicit rectification')
    v,u=np.indices(depth.shape);z=depth.astype(np.float32)*scale
    valid=(z>=low)&(z<=high)
    if roi is not None:
        if len(roi)!=4 or any(type(x) is not int for x in roi):raise ValueError('ROI requires four pixel integers')
        left,top,right,bottom=roi
        if not 0<=left<right<=depth.shape[1] or not 0<=top<bottom<=depth.shape[0]:raise ValueError('ROI outside image')
        valid&=(u>=left)&(u<right)&(v>=top)&(v<bottom)
    xyz=np.stack(((u-cx)*z/fx,(v-cy)*z/fy,z),axis=-1)
    points,colors=_cloud(xyz[valid],rgb[valid]/255.)
    info={**info,'frame':'color_optical_frame','units':'metres','provenance':provenance,'pixel_roi':roi}
    return {'points_camera':points,'colors':colors,'metadata':info,'source':source,'execution_allowed':False}


def read_calibration(path):
    """Read existing adapter calibration without promoting inherited evidence."""
    original=load_json(path)
    if 'camera' in original:
        camera=original['camera'];tcp=original.get('tcp',{})
        if camera.get('parent_frame')!='torso_link' or camera.get('child_frame')!='color_optical_frame':
            raise ValueError('unsupported camera calibration frames')
        if (tcp.get('parent_frame') not in (None,'parallel_jaw_grasp','graspnet_parallel_jaw')
                or tcp.get('child_frame') not in (None,'left_grasp_tcp')
                or tcp.get('hand') not in (None,'left_RH56H1')):
            raise ValueError('unsupported TCP source frame or hand binding')
        if tcp.get('T_parent_child') is not None and any(tcp.get(k) is None for k in ('parent_frame','child_frame','hand')):
            raise ValueError('nonempty TCP requires explicit source, child and hand binding')
        result={'T_torso_camera':camera['T_parent_child'],'camera_status':camera.get('status','unverified'),
                'camera_serial':camera.get('serial'),'T_grasp_tcp':tcp.get('T_parent_child'),
                'tcp_status':tcp.get('status','missing'),'tcp_source_frame':'graspnet_parallel_jaw',
                'allow_inferred_preview':False,'hand':'left_RH56H1','tcp_target_frame':'left_grasp_tcp'}
    else:result=dict(original)
    if result.get('hand','left_RH56H1')!='left_RH56H1' or result.get('tcp_target_frame','left_grasp_tcp')!='left_grasp_tcp':
        raise ValueError('unsupported TCP target or hand binding')
    validate_transform(result['T_torso_camera'])
    if result.get('T_grasp_tcp') is not None:validate_transform(result['T_grasp_tcp'])
    result['calibration_source']=str(Path(path).resolve())
    return result
