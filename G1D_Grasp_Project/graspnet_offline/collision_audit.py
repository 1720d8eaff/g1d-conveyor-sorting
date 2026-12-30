"""Read-only collision attribution on the exact GraspNet voxel cloud."""
import argparse
import datetime as dt
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .data import load_snapshot, sha256
from .shortlist import ROOT, read, save

PARTS=('negative_y_finger','positive_y_finger','palm','approach_sweep')
SOURCES=('observed_target','observed_near_table_plane','observed_other','inferred_cube')
COLOURS=('#ef4b4b','#3194f6','#efaa28','#a85de8')


def masks_and_volumes(points,row,voxel=.005):
    local=(points-row[13:16])@row[4:13].reshape(3,3)
    x,y,z=local.T;w,h,d=row[1:4]
    height=np.abs(z)<h/2
    finger=(x>d-.06)&(x<d)
    lateral=(y>-(w/2+.01))&(y<w/2+.01)
    masks=np.array([height&finger&(y>-(w/2+.01))&(y<-w/2),
        height&finger&(y>w/2)&(y<w/2+.01),
        height&lateral&(x<=d-.06)&(x>d-.07),
        height&lateral&(x<=d-.07)&(x>d-.12)])
    volumes=np.array([h*.06*.01,h*.06*.01,h*(w+.02)*.01,h*(w+.02)*.05])/voxel**3
    return masks,volumes


def exact_voxel_sources(points,labels,detector_points,voxel=.005):
    import open3d as o3d
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    sampled,_,trace=cloud.voxel_down_sample_and_trace(voxel,cloud.get_min_bound()-voxel/2,
                                                     cloud.get_max_bound()+voxel/2,False)
    sampled=np.asarray(sampled.points)
    if len(sampled)!=len(detector_points):raise ValueError('voxel trace differs from official detector')
    distance,indices=cKDTree(sampled).query(detector_points)
    if len(np.unique(indices))!=len(indices) or np.max(distance)>1e-9:
        raise ValueError('voxel centroids differ; cannot claim exact attribution')
    counts=np.zeros((len(detector_points),len(SOURCES)),int)
    for i,j in enumerate(indices):counts[i]=np.bincount(labels[np.asarray(trace[j],int)],minlength=len(SOURCES))
    return counts


def attribution(mask,counts):
    selected=counts[mask]
    present=selected>0
    return dict(voxels=int(mask.sum()),
        pure_source_voxels={s:int(np.sum(present[:,i] & (present.sum(axis=1)==1))) for i,s in enumerate(SOURCES)},
        mixed_source_voxels=int(np.sum(present.sum(axis=1)>1)),
        source_present_voxels={s:int(present[:,i].sum()) for i,s in enumerate(SOURCES)},
        raw_source_point_counts={s:int(selected[:,i].sum()) for i,s in enumerate(SOURCES)})


def row_of(c):
    return np.r_[0.,c['width_m'],c['height_m'],c['depth_m'],np.asarray(c['rotation_matrix']).ravel(),c['position_m'],-1.]


def audit_state(row,detector,counts,raw,labels,shape):
    from graspnetAPI import GraspGroup
    masks,volumes=masks_and_volumes(detector.scene_points,row)
    union=masks.any(axis=0)
    ratio=float(union.sum()/(volumes.sum()+1e-6))
    official=detector.detect(GraspGroup(row[None]),approach_dist=.05,collision_thresh=.01,return_ious=True)
    if bool(official[0][0])!=(ratio>.01) or not np.allclose([ratio,*list(masks.sum(axis=1)/(volumes+1e-6))],[a[0] for a in official[1]],atol=1e-10):
        raise ValueError('audit formulas differ from official collision check')
    raw_masks,_=masks_and_volumes(raw,row)
    raw_union=raw_masks.any(axis=0);observed=raw_union & (labels!=3)
    center=np.array(shape['center_camera_m']);rotation=np.array(shape['rotation_camera']);edge=shape['edge_m']
    local=(raw[observed]-center)@rotation
    q=np.abs(local)-edge/2
    outside=np.linalg.norm(np.maximum(q,0),axis=1)
    height=local[:,2]+edge/2
    details=dict(width_m=float(row[1]),collision=ratio>.01,global_occupancy_ratio=ratio,
        threshold=.01,global_attribution=attribution(union,counts),
        parts={p:dict(attribution(m,counts),part_occupancy_ratio=float(m.sum()/(v+1e-6)),
                      contribution_to_global_ratio=float(m.sum()/(volumes.sum()+1e-6))) for p,m,v in zip(PARTS,masks,volumes)},
        raw_observed_collision_points=int(observed.sum()),
        raw_observed_distance_outside_fitted_cube_m=(np.quantile(outside,[0,.5,.95,1]).tolist() if len(outside) else None),
        raw_observed_height_over_work_plane_m=(np.quantile(height,[0,.5,.95,1]).tolist() if len(height) else None),
        raw_observed_collision_points_outside_target_mask=int((raw_union & np.isin(labels,[1,2])).sum()))
    return details,masks


def box_edges(bounds,rotation,translation):
    import itertools
    vertices=np.array(list(itertools.product(*bounds)))@rotation.T+translation
    result=[]
    for i,j in itertools.combinations(range(8),2):
        if bin(i^j).count('1')==1:result.extend([vertices[i],vertices[j],[np.nan]*3])
    return np.array(result)


def visual(out,data,row,points,masks,details,name):
    import plotly.graph_objects as go
    figure=go.Figure();idx=np.linspace(0,len(data['points'])-1,min(16000,len(data['points'])),dtype=int)
    pc=data['points'][idx]
    figure.add_trace(go.Scatter3d(x=pc[:,0],y=pc[:,1],z=pc[:,2],mode='markers',marker=dict(size=1,color='#bbb'),name='observed full scene'))
    overlay=data['bgr'].copy();intr=data['intrinsics']
    for part,colour,mask in zip(PARTS,COLOURS,masks):
        p=points[mask]
        figure.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',marker=dict(size=5,color=colour),name=f'{part}: {len(p)} collision voxels'))
        if len(p):
            uv=np.c_[p[:,0]/p[:,2]*intr['fx']+intr['ppx'],p[:,1]/p[:,2]*intr['fy']+intr['ppy']]
            rgb=tuple(int(colour[i:i+2],16) for i in (1,3,5))
            for u,v in np.rint(uv).astype(int):cv2.circle(overlay,(u,v),2,rgb[::-1],-1)
    w,h,d=row[1:4]
    bounds=[[(d-.06,d),(-w/2-.01,-w/2),(-h/2,h/2)],[(d-.06,d),(w/2,w/2+.01),(-h/2,h/2)],
            [(d-.07,d-.06),(-w/2-.01,w/2+.01),(-h/2,h/2)],[(d-.12,d-.07),(-w/2-.01,w/2+.01),(-h/2,h/2)]]
    for part,colour,bound in zip(PARTS,COLOURS,bounds):
        p=box_edges(bound,row[4:13].reshape(3,3),row[13:16])
        figure.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',line=dict(color=colour,width=3),name=part+' volume'))
    cv2.rectangle(overlay,(0,0),(overlay.shape[1],48),(25,25,25),-1)
    cv2.putText(overlay,f'{name}: width={w*1000:.1f}mm ratio={details["global_occupancy_ratio"]:.4f}',(8,19),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    cv2.putText(overlay,'red/blue: fingers; orange: palm; purple: approach',(8,39),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
    cv2.imwrite(str(out/f'{name}.png'),overlay)
    figure.update_layout(title=name+' (parallel-jaw diagnostic only)',scene=dict(aspectmode='data',xaxis_title='camera x / m',yaxis_title='camera y / m',zaxis_title='camera z / m'))
    figure.write_html(str(out/f'{name}.html'),include_plotlyjs=True)
    np.savez_compressed(out/f'{name}_voxels.npz',points=points[masks.any(axis=0)],part_masks=masks[:,masks.any(axis=0)])


def run_case(folder,out):
    from collision_detector import ModelFreeCollisionDetector
    data_result=read(folder/'result.json')
    if data_result['status']!='shape_hypothesis_fitted':raise ValueError('requires fitted shape')
    data=load_snapshot(data_result['snapshot'])
    if data['hashes']!=data_result['inputs']['snapshot']:raise ValueError('snapshot changed')
    inferred=np.load(folder/'inferred_cube_surface_camera_m.npy',allow_pickle=False)
    target=cv2.imread(str(folder/'depth_target_mask.png'),cv2.IMREAD_GRAYSCALE)
    if target is None or target.shape!=data['xyz'].shape[:2]:raise ValueError('invalid target mask')
    shape=data_result['shape'];r=np.array(shape['rotation_camera']);center=np.array(shape['center_camera_m'])
    height=((data['points']-center)@r)[:,2]+shape['edge_m']/2
    pix=data['pixels'];inside=target[pix[:,1],pix[:,0]]>0
    labels=np.full(len(data['points']),2,int);labels[np.abs(height)<=.006]=1;labels[inside]=0
    points=np.r_[data['points'],inferred];labels=np.r_[labels,np.full(len(inferred),3,int)]
    detector=ModelFreeCollisionDetector(points,.005)
    counts=exact_voxel_sources(points,labels,detector.scene_points)
    records=[]
    for c in data_result['candidates']:
        row=row_of(c);widths=np.linspace(row[1],.070,max(1,int(np.ceil((.070-row[1])/.002)))+1)
        states=[];masks=[]
        for width in widths:
            current=row.copy();current[1]=width
            detail,m=audit_state(current,detector,counts,points,labels,shape)
            states.append(detail);masks.append(m)
        if states[0]['collision'] != c['checks']['observed_cloud_collision'] or (not any(s['collision'] for s in states)) != c['checks']['sampled_opening_sweep_clear']:
            raise ValueError('replayed collision does not match saved candidate')
        worst=int(np.argmax([s['global_occupancy_ratio'] for s in states]))
        record=dict(candidate_id=c['candidate_id'],states=states,worst_state_index=worst)
        records.append(record)
        for index,suffix in [(0,'final'),(worst,'worst')]:
            current=row.copy();current[1]=widths[index]
            visual(out,data,current,detector.scene_points,masks[index],states[index],f'candidate_{c["candidate_id"]}_{suffix}')
    return dict(snapshot=data_result['snapshot'],candidates=records,exact_voxel_attribution_verified=True,
        source_files_sha256={str(p):sha256(p) for p in [folder/'result.json',folder/'inferred_cube_surface_camera_m.npy',folder/'depth_target_mask.png']},
        voxel_labels='observed target = depth-grown mask; near table = within 6 mm of fitted work plane; other = remaining observed; inferred = synthetic cube',
        caution='Labels are segmentation/geometry estimates, not ground truth. Source-present counts overlap for mixed voxels; pure + mixed counts partition the total.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--case',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    from tools.graspnet_environment_manifest import fingerprint
    environment=read(args.runtime/'environment.lock.json')
    for name,e in environment['sources'].items():
        if fingerprint(args.runtime/name)!=e['tracked_files_sha256']:raise ValueError('upstream source changed')
    sys.path.insert(0,str(args.runtime/'graspnet-baseline/utils'))
    out=args.output or ROOT/'runs'/('graspnet-collision-audit-'+dt.datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema='g1d_offline_collision_audit_v1',execution_allowed=False,rh56h1_adapted=False,
        algorithm_sha256=sha256(Path(__file__)),environment_lock=environment,cases=[])
    for folder in args.case:
        child=out/folder.name;child.mkdir()
        result=run_case(folder,child);result['output']=str(child);report['cases'].append(result)
        save(child/'audit.json',result)
        for c in result['candidates']:
            s=c['states'][0];print(json.dumps(dict(case=folder.name,candidate=c['candidate_id'],ratio=s['global_occupancy_ratio'],attribution=s['global_attribution']),ensure_ascii=False),flush=True)
    save(out/'report.json',report)
    body=['<h1>夹爪代理碰撞归因</h1><p>复现原 5 mm 体素、0.01 阈值、50 mm 接近检查。对每个原体素追溯真实点/推测点来源，不删除碰撞点，不修改候选。</p>',
          '<p>红/蓝为两侧手指，橙为掌部，紫为接近扫掠。部件占用率仅供诊断，原判定仍使用全局占用率。标签来自分割和几何估计，不能直接认定为噪声。</p><a href="report.json">完整数据</a>']
    for case in report['cases']:
        name=Path(case['output']).name
        body.append('<h2>'+html.escape(Path(case['snapshot']).name)+'</h2>')
        for c in case['candidates']:
            s=c['states'][0];worst=c['states'][c['worst_state_index']];cid=c['candidate_id']
            body.append(f'<h3>候选 {cid}</h3><p>最终开口全局占用率 {s["global_occupancy_ratio"]:.4f}；最差采样开口 {worst["width_m"]*1000:.1f} mm，占用率 {worst["global_occupancy_ratio"]:.4f}。</p>')
            body.append('<p>碰撞体素来源：'+html.escape(json.dumps(s['global_attribution'],ensure_ascii=False))+'</p>')
            body.append(f'<a href="{name}/candidate_{cid}_final.html">最终状态 3D</a> · <a href="{name}/candidate_{cid}_worst.html">最差状态 3D</a><br><img width="640" src="{name}/candidate_{cid}_final.png">')
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>碰撞归因</title><style>body{font:16px system-ui;max-width:1050px;margin:40px auto;line-height:1.7;background:#f6f8fb;color:#263448}img{max-width:100%}</style>'+''.join(body))
    print('REPORT='+str(out/'report.html'),flush=True)
    return 0
