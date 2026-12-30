#!/usr/bin/env python3
"""Render recorded scene and native approach axes; never renders a calibrated hand."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from g1_move.core import load_json
from g1_move.perception_io import load_observation,transform_points


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();run=args.run.resolve()
    report=load_json(run/'open3d_recorded/scene_report.json')
    cloud=load_observation(run/'open3d_recorded/scene_camera.npz')
    matrix=np.asarray(report['calibration']['T_torso_camera'])
    points=transform_points(cloud['points_camera'],matrix)
    fig=plt.figure(figsize=(13,5),layout='constrained')
    for index,backend in enumerate(('graspnet','graspgenx'),1):
        ax=fig.add_subplot(1,2,index,projection='3d')
        step=max(1,len(points)//6000)
        ax.scatter(*points[::step].T,c=cloud['colors'][::step],s=.4,alpha=.45,rasterized=True)
        obj=load_observation(run/'open3d_recorded/object_001.npz')
        object_points=transform_points(obj['points_camera'],matrix)
        ax.scatter(*object_points.T,c='tab:orange',s=4)
        candidates=load_json(run/(backend+'_open3d.json'))['candidates']
        for candidate in candidates[:8]:
            pose=matrix@np.asarray(candidate['T_camera_grasp'])
            direction=pose[:3,0 if backend=='graspnet' else 2]
            start=pose[:3,3]-.06*direction
            ax.quiver(*start,*direction,length=.06,normalize=True,color='tab:red',alpha=.7,linewidth=.8)
        center=np.array([.43,.12,-.12]);span=np.array([.19,.34,.19])
        ax.set(xlim=(center[0]-span[0]/2,center[0]+span[0]/2),
               ylim=(center[1]-span[1]/2,center[1]+span[1]/2),
               zlim=(center[2]-span[2]/2,center[2]+span[2]/2),
               xlabel='torso X (m)',ylabel='torso Y (m)',zlabel='torso Z (m)',
               title=backend+' | native approach axes (top 8)')
        ax.set_box_aspect(span);ax.view_init(elev=27,azim=-60)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.set_major_locator(MaxNLocator(4))
    fig.suptitle('Recorded RGB-D: Open3D object + model candidates\nNative origins differ; arrows are not fingertips. RH56H1 TCP/contact are uncalibrated.',fontsize=12)
    output=run/'grasp_review.png';fig.savefig(output,dpi=170);print(output)


if __name__=='__main__':main()
