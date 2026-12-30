"""Known-size cube surface hypotheses. Hidden faces are inferred, never observed."""
import argparse
import datetime as dt
import html
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

from .data import load_snapshot, sha256, export_candidates
from .shortlist import ROOT, BLOCKERS, read, save, policy
from .refit import recheck, refit_policy


def zrotation(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])


def yaw_difference(a,b):
    return (a-b+np.pi/4)%(np.pi/2)-np.pi/4


def plane_frame(plane, transform):
    """Camera<-table frame; inherited extrinsics only transfer the observed plane."""
    a,b,c=np.asarray(plane,float)
    n=np.array([-a,-b,1.]);n/=np.linalg.norm(n)
    u=np.array([1.,0,0]);u-=n*np.dot(u,n);u/=np.linalg.norm(u)
    r=np.column_stack((u,np.cross(n,u),n))
    t=np.asarray(transform,float)
    if t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-5) or np.linalg.det(t[:3,:3])<.99:
        raise ValueError('invalid inherited camera transform')
    rotation=t[:3,:3].T@r
    origin=t[:3,:3].T@(np.array([0,0,c])-t[:3,3])
    return rotation,origin


def grow_target(data, seed_mask, rotation, origin, edge, cfg):
    xyz=data['xyz'];table=(xyz-origin)@rotation
    valid=(xyz[:,:,2]>=.2)&(xyz[:,:,2]<=1.2)
    seed=seed_mask & valid
    if seed.sum()<100:raise ValueError('too few original target seed points')
    centre=np.median(table[seed,:2],axis=0)
    allowed=(valid & (table[:,:,2]>cfg['minimum_height_m']) &
             (table[:,:,2]<edge+cfg['height_excess_m']) &
             (np.linalg.norm(table[:,:,:2]-centre,axis=2)<cfg['depth_growth_radius_m']))
    # Grow connected foreground depth independent of hue; do not fill missing depth.
    n,labels,_,_=cv2.connectedComponentsWithStats(allowed.astype(np.uint8),8)
    if n<2:raise ValueError('no connected depth foreground')
    overlap=np.bincount(labels[seed],minlength=n);overlap[0]=0
    chosen=int(np.argmax(overlap))
    if overlap[chosen]<.85*seed.sum():raise ValueError('ambiguous/disconnected target depth')
    mask=labels==chosen
    if mask.sum()<100:raise ValueError('depth target too sparse')
    return mask,table[mask],dict(seed_points=int(seed.sum()),grown_points=int(mask.sum()),
        non_colour_points_added=int((mask & ~seed_mask).sum()),
        missing_depth_filled=False,colour_independent=True)


def signed_box_distance(points, xy_yaw, edge):
    local=(points-np.r_[xy_yaw[:2],edge/2])@zrotation(xy_yaw[2])
    q=np.abs(local)-edge/2
    return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(np.max(q,axis=1),0)


def fit_once(points, edge):
    centre=(np.quantile(points[:,:2],.02,axis=0)+np.quantile(points[:,:2],.98,axis=0))/2
    solutions=[]
    for yaw in np.linspace(-np.pi/4,np.pi/4,12,endpoint=False):
        fit=least_squares(lambda p:signed_box_distance(points,p,edge),np.r_[centre,yaw],
            bounds=(np.r_[centre-edge/2,-np.pi],np.r_[centre+edge/2,np.pi]),
            loss='soft_l1',f_scale=.002,max_nfev=100)
        if not fit.success:continue
        score=float(np.mean(np.minimum(signed_box_distance(points,fit.x,edge)**2,.01**2)))
        p=fit.x.copy();p[2]=yaw_difference(p[2],0)
        solutions.append((score,p))
    if not solutions:raise ValueError('cube optimizer failed')
    solutions.sort(key=lambda item:item[0])
    return solutions


def fit_cube(points,edge,cfg):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or len(points)<100:
        raise ValueError('invalid/sparse cube cloud')
    fits=[];repeatability=[]
    for seed in range(cfg['fit_bootstrap_repeats']):
        rng=np.random.default_rng(seed)
        sample=points[rng.choice(len(points),min(900,len(points)),replace=False)]
        solutions=fit_once(sample,edge)
        best_score,best=solutions[0]
        # Similar-loss alternative minima must agree modulo cube's 90-degree shape symmetry.
        plausible=[p for score,p in solutions if score<=best_score+1e-6]
        if any(np.linalg.norm(p[:2]-best[:2])>cfg['fit_center_spread_m'] or
               abs(yaw_difference(p[2],best[2]))>cfg['fit_yaw_spread_rad'] for p in plausible):
            raise ValueError('ambiguous cube fit: multiple comparable minima')
        fits.append(best)
        repeatability.append(dict(seed=seed,loss_m2=best_score,xy_yaw=best.tolist()))
    spread=max(np.linalg.norm(a[:2]-b[:2]) for a,b in itertools.combinations(fits,2))
    yawspread=max(abs(yaw_difference(a[2],b[2])) for a,b in itertools.combinations(fits,2))
    if spread>cfg['fit_center_spread_m'] or yawspread>cfg['fit_yaw_spread_rad']:
        raise ValueError('cube fit unstable across point subsets')
    # Use one fitted solution with best full-cloud loss, never average orientations.
    best=min(fits,key=lambda p:np.mean(np.minimum(signed_box_distance(points,p,edge)**2,.01**2)))
    r=zrotation(best[2]);center=np.r_[best[:2],edge/2]
    local=(points-center)@r
    residual=np.abs(signed_box_distance(points,best,edge))
    inlier=residual<=cfg['surface_inlier_distance_m']
    if inlier.mean()<cfg['minimum_inlier_fraction']:
        raise ValueError('known cube size/shape disagrees with observed depth')
    face_distance=np.abs(np.abs(local)-edge/2)
    nearest=np.argmin(face_distance,axis=1)
    faceids=nearest*2+(local[np.arange(len(local)),nearest]>0)
    counts=[int(np.sum(inlier & (faceids==i))) for i in range(6)]
    top=local[inlier & (faceids==5)]
    if len(top)<cfg['minimum_top_points'] or sum(counts[:4])<cfg['minimum_side_points']:
        raise ValueError('insufficient observed top or side support')
    cells=np.clip(np.floor((top[:,:2]/edge+.5)*6).astype(int),0,5)
    coverage=len(np.unique(cells,axis=0))/36
    if coverage<cfg['minimum_top_coverage']:
        raise ValueError('observed top coverage insufficient for completion')
    quality=dict(inlier_fraction=float(inlier.mean()),surface_rms_m=float(np.sqrt(np.mean(residual[inlier]**2))),
                 top_coverage=coverage,face_point_counts=counts,face_names=['-x','+x','-y','+y','bottom','top'],
                 subset_position_spread_m=float(spread),subset_yaw_spread_rad=float(yawspread),subsets=repeatability)
    return center,r,quality


def surface_samples(center,rotation,edge,spacing):
    grid=np.linspace(-edge/2,edge/2,int(np.ceil(edge/spacing))+1)
    a,b=np.meshgrid(grid,grid);faces=[]
    for axis in range(3):
        for sign in (-1,1):
            p=np.zeros((a.size,3));p[:,axis]=sign*edge/2
            other=[i for i in range(3) if i!=axis];p[:,other[0]]=a.ravel();p[:,other[1]]=b.ravel()
            faces.append(p@rotation.T+center)
    return np.unique(np.concatenate(faces),axis=0)


def side_candidates(center,rotation,edge,clearance,face_counts):
    rows=[];contacts=[]
    for branch in range(4):
        r=rotation@zrotation(branch*np.pi/2)
        approach,closing=r[:,0],r[:,1]
        p=center-approach*.01
        rows.append(np.r_[0.,edge+2*clearance,.02,.02,r.ravel(),p,-1])
        normals=[-closing,closing]
        face_indices=[]
        for normal in normals:
            axis=rotation.T@normal;k=int(np.argmax(np.abs(axis)))
            face_indices.append(2*k+int(axis[k]>0))
        contacts.append(dict(branch=branch,centres_camera_m=[(center+n*edge/2).tolist() for n in normals],
            outward_normals_camera=[n.tolist() for n in normals],
            face_observed_point_counts=[face_counts[i] for i in face_indices],
            source='analytic face centres/normals from known-size fitted cube',
            contacts_observed=False,opposing_normals_measured=False,force_closure_verified=False,
            rh56h1_adapted=False,execution_allowed=False))
    return np.asarray(rows),contacts


def process_case(case,out,cfg,screening):
    from .evaluate import existing_geometry,visualize
    result=dict(snapshot=case['snapshot'],candidates=[],status='rejected')
    if not case.get('repeats'):return dict(result,reason=case.get('error','no original target'))
    data=load_snapshot(case['snapshot'])
    if data['hashes']!=case['input_sha256']:raise ValueError('snapshot changed since inference')
    old_path=Path(case['output'])/'existing_geometry.json';old=read(old_path)
    config,current=existing_geometry(data)
    if current['settings_sha256']!=old['settings_sha256']:raise ValueError('geometry config changed since inference')
    if old['scene'] is None:return dict(result,reason='no accepted observed tabletop; do not infer cube support plane')
    seed_path=Path(case['output'])/'target_mask.png';seed=cv2.imread(str(seed_path),cv2.IMREAD_GRAYSCALE)
    if seed is None or seed.shape!=data['xyz'].shape[:2]:raise ValueError('invalid original target mask')
    edge=cfg['edge_m'][case['color']]
    frame,origin=plane_frame(old['scene']['work_table']['plane_abc'],config['T_torso_color_optical'])
    mask,points,growth=grow_target(data,seed>0,frame,origin,edge,cfg)
    cv2.imwrite(str(out/'depth_target_mask.png'),mask.astype(np.uint8)*255)
    result.update(segmentation=growth,edge_m=edge,edge_provenance=cfg['edge_provenance'][case['color']],
        inputs=dict(target_mask_sha256=sha256(seed_path),geometry_sha256=sha256(old_path),snapshot=data['hashes']))
    try:center,rotation,quality=fit_cube(points,edge,cfg)
    except ValueError as exc:return dict(result,reason=str(exc))
    camera_center=frame@center+origin;camera_rotation=frame@rotation
    result['shape']=dict(center_camera_m=camera_center.tolist(),rotation_camera=camera_rotation.tolist(),edge_m=edge,
        quality=quality,hidden_faces='inferred from cube and tabletop priors, not observed',
        camera_to_torso_status=old['camera_to_torso_status'],execution_allowed=False)
    filled=surface_samples(camera_center,camera_rotation,edge,cfg['synthetic_surface_spacing_m'])
    np.save(out/'inferred_cube_surface_camera_m.npy',filled)
    rows,contacts=side_candidates(camera_center,camera_rotation,edge,cfg['per_side_jaw_clearance_m'],quality['face_point_counts'])
    if rows[0,1]>screening['aperture']['effective_max_m']:return dict(result,reason='cube plus clearance exceeds inherited preopen')
    # Keep real collision cloud intact and ADD hypothesized hidden cube surfaces.
    checked=recheck(rows,np.r_[data['points'],filled],data['xyz'][mask],screening['aperture'],refit_policy())
    bundle=export_candidates(rows,'known_cube_contact_hypothesis',checked)
    for c,contact in zip(bundle['candidates'],contacts):
        c.update(contact_hypothesis=contact,left_grasp_tcp_pose=None,hand_commands=None)
    save(out/'contact_candidates.json',bundle)
    result['candidates']=bundle['candidates'];result['status']='shape_hypothesis_fitted'
    result['proxy_clear_count']=int(checked['offline_usable'].sum())
    visualize(out,data,rows,checked,mask,label='CUBE SHAPE HYPOTHESIS; NOT TCP',score_label='unscored')
    shape_visual(out,data,camera_center,camera_rotation,edge,mask,quality,contacts,checked)
    return result


def shape_visual(out,data,center,rotation,edge,mask,quality,contacts,checked):
    import plotly.graph_objects as go
    figure=go.Figure()
    for pts,color,name in [(data['xyz'][mask],'#3685d4','observed target depth')]:
        idx=np.linspace(0,len(pts)-1,min(len(pts),6000),dtype=int);p=pts[idx]
        figure.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',marker=dict(size=2,color=color),name=name))
    vertices=np.array(list(itertools.product([-edge/2,edge/2],repeat=3)))@rotation.T+center
    overlay=data['bgr'].copy();intr=data['intrinsics']
    for i,j in itertools.combinations(range(8),2):
        if bin(i^j).count('1')!=1:continue
        p=vertices[[i,j]]
        figure.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',line=dict(color='#ee9b23',dash='dash'),showlegend=False))
        if np.all(p[:,2]>0):
            uv=np.c_[p[:,0]/p[:,2]*intr['fx']+intr['ppx'],p[:,1]/p[:,2]*intr['fy']+intr['ppy']]
            cv2.polylines(overlay,[np.rint(uv).astype(np.int32)],False,(0,170,255),2,cv2.LINE_AA)
    for i,c in enumerate(contacts):
        p=np.array(c['centres_camera_m']);color='#2f9a5e' if checked['offline_usable'][i] else '#bc3333'
        figure.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers+lines',marker=dict(size=5,color=color),
            line=dict(color=color),name=f'contact hypothesis {i}; proxy clear={bool(checked["offline_usable"][i])}'))
    cv2.rectangle(overlay,(0,0),(overlay.shape[1],32),(25,25,25),-1)
    cv2.putText(overlay,'ORANGE: FITTED CUBE PRIOR, HIDDEN FACES INFERRED',(7,22),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
    cv2.imwrite(str(out/'shape_overlay.png'),overlay)
    figure.update_layout(title='Observed points (blue) + inferred cube edges (orange); contact hypotheses only',
        scene=dict(aspectmode='data',xaxis_title='camera x / m',yaxis_title='camera y / m',zaxis_title='camera z / m'))
    figure.write_html(str(out/'shape.html'),include_plotlyjs=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--report',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    from tools.graspnet_environment_manifest import fingerprint
    environment=read(args.runtime/'environment.lock.json')
    for name,e in environment['sources'].items():
        if fingerprint(args.runtime/name)!=e['tracked_files_sha256']:raise ValueError('upstream source changed')
    sys.path.insert(0,str(args.runtime/'graspnet-baseline/utils'))
    cfg=read(ROOT/'config/graspnet_cube_completion.json');screening=policy()
    if cfg['execution_allowed'] is not False or cfg['schema']!='g1d_offline_known_cube_v1':raise ValueError('invalid completion policy')
    out=args.output or ROOT/'runs'/('graspnet-completion-'+dt.datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema='g1d_offline_cube_completion_v1',execution_allowed=False,rh56h1_adapted=False,policy=cfg,
        blocking_for_robot=BLOCKERS,source_reports=[],cases=[],fingerprints={str(p):sha256(p) for p in
        [Path(__file__),ROOT/'config/graspnet_cube_completion.json',ROOT/'config/cube_grasp.json',ROOT/'config/cube_scene_calibration.json',
         ROOT/'graspnet_offline/refit.py',ROOT/'config/graspnet_geometry_refit.json',ROOT/'config/graspnet_rh56h1_screening.json']},environment_lock=environment)
    for source_path in args.report:
        source=read(source_path)
        if source.get('schema')!='g1d_graspnet_offline_report_v1' or source.get('execution_allowed') is not False or source.get('status') not in ('completed','completed_with_failures'):
            raise ValueError('expected completed offline report')
        report['source_reports'].append(dict(path=str(source_path.resolve()),sha256=sha256(source_path)))
        for case in source['cases']:
            folder=out/f'{len(report["cases"]):02d}_{Path(case["snapshot"]).name}';folder.mkdir()
            try:result=process_case(case,folder,cfg,screening)
            except Exception as exc:result=dict(snapshot=case['snapshot'],status='failed',reason=str(exc),candidates=[])
            result['output']=str(folder);save(folder/'result.json',result);report['cases'].append(result)
            save(out/'report.json',report)
            print(json.dumps(dict(snapshot=Path(case['snapshot']).name,status=result['status'],reason=result.get('reason'),clear=result.get('proxy_clear_count')),ensure_ascii=False),flush=True)
    body=['<h1>已知尺寸方块：形状与接触面假设</h1><p>边长 49.5 mm，假设孤立方块平放桌面；台面来自本张快照。颜色种子只用于选目标，连通深度用于补充贴纸等表面。</p>',
          '<p>橙色方框含推测的隐藏面。接触位置/法向来自立方体模型，不是实测对向接触；未标定 TCP，无机器人执行目标。</p><a href="report.json">完整结果和来源</a>']
    for c in report['cases']:
        name=Path(c['output']).name
        body.append(f'<h2>{html.escape(Path(c["snapshot"]).name)}</h2><p>{html.escape(c["status"])}；{html.escape(c.get("reason",""))}</p>')
        if 'segmentation' in c:body.append('<p>深度区域：'+html.escape(json.dumps(c['segmentation']))+'</p>')
        if 'shape' in c:
            body.append(f'<p>4 个接触假设中通过观测点云＋推测表面的夹爪代理检查：{c.get("proxy_clear_count",0)}。仍未验证完整手部或运动学。</p>')
            body.append(f'<a href="{name}/shape.html">交互形状和接触假设</a><br><img width="640" src="{name}/shape_overlay.png">')
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>离线方块形状补全</title><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;line-height:1.7;background:#f6f8fb;color:#263448}img{max-width:100%}</style>'+''.join(body))
    print('REPORT='+str(out/'report.html'),flush=True)
    return int(any(c['status']=='failed' for c in report['cases']))
