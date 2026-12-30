#!/usr/bin/env python3
"""Reproducible recorded-data acceptance; never connects to robot or camera."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from g1_move.core import load_json,save_json,project_root,utc_now
from g1_move.model import load_model,link_transforms


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--roi',type=int,nargs=4,required=True)
    parser.add_argument('--check-planner',action='store_true',help='also run an explicitly synthetic TCP plumbing fixture')
    args=parser.parse_args();root=project_root();run=args.output.resolve();run.mkdir(parents=True,exist_ok=False)
    stages=[]
    def command(name,arguments,expected=0):
        log=run/(name+'.cli.txt')
        with log.open('x') as stream:
            result=subprocess.run([str(root/'g1-move'),'grasp',*map(str,arguments)],cwd=root,
                                  stdout=stream,stderr=subprocess.STDOUT,timeout=300)
        stages.append({'stage':name,'exit_code':result.returncode,'expected_exit_code':expected,'passed':result.returncode==expected,'log':str(log)})
        print(name, 'passed' if stages[-1]['passed'] else 'FAILED',flush=True)
        save_json(run/'acceptance.json',{'created_at':utc_now(),'stages':stages,'completed':False,'all_checks_passed':False,'execution_allowed':False})
        if result.returncode!=expected:raise RuntimeError(f'{name}: see {log}')
    command('prepare',['prepare','--input',args.capture,'--output',run/'open3d_recorded','--roi',*args.roi,'--calibration',root/'config/grasp_calibration.json'])
    manifest=load_json(run/'open3d_recorded/manifest.json')
    if len(manifest['objects'])!=1:raise ValueError('this acceptance fixture expects exactly one selected object')
    cloud=Path(manifest['objects'][0]['cloud_file'])
    for backend in ('graspnet','graspgenx'):
        command(backend,['infer','--backend',backend,'--input',cloud,'--output',run/(backend+'_open3d.json'),'--num-grasps',16,'--seed',0])
        calibration=root/'config'/('grasp_calibration.json' if backend=='graspnet' else 'graspgenx_calibration.json')
        command(backend+'_adapt',['adapt','--input',run/(backend+'_open3d.json'),'--calibration',calibration,'--output',run/(backend+'_adapted.json')])
        command(backend+'_missing_tcp',['preview','--input',run/(backend+'_adapted.json'),'--scene',run/'open3d_recorded/scene.json','--output',run/(backend+'_preview_blocked.json')],expected=2)
        blocked=load_json(run/(backend+'_preview_blocked.json'))
        if blocked.get('status')!='blocked' or 'tcp_missing' not in blocked['blockers']:raise RuntimeError('expected missing TCP was not preserved')
    command('compare',['compare','--input',run/'graspnet_open3d.json','--other',run/'graspgenx_open3d.json','--output',run/'backend_comparison.json'])
    if args.check_planner:
        # Construct a near-FK pose in the recorded scene. It is not a model output
        # or a claim that the observed object is reachable/physically graspable.
        state=load_json(root/'config/offline_state.json');model=load_model(root)
        target=link_transforms(model,state['joint_positions'])[model['tool_link']].copy()
        target[0,3]+=.01;target[:3,3]+=.06*target[:3,0]
        calibration=load_json(root/'config/grasp_calibration.json')
        calibration.update(T_grasp_tcp=np.eye(4).tolist(),tcp_status='inferred',allow_inferred_preview=True,
                           provenance='artificial_identity_tcp_for_software_test_only')
        observation=load_json(run/'graspnet_open3d.json')['input_observation']
        synthetic={'schema_version':1,'backend':'graspnet','frame':'color_optical_frame','grasp_frame':'graspnet_parallel_jaw',
                   'convention':{'approach_axis':'+X','closing_axis':'+Y'},'input_observation':observation,
                   'candidates':[{'id':0,'score':1.,'T_camera_grasp':(np.linalg.inv(calibration['T_torso_camera'])@target).tolist(),'width_m':.05,'depth_m':.02}],
                   'execution_allowed':False,'provenance':'synthetic_plumbing_fixture_not_model_inference'}
        save_json(run/'synthetic_candidate.json',synthetic);save_json(run/'synthetic_calibration.json',calibration)
        command('synthetic_adapt',['adapt','--input',run/'synthetic_candidate.json','--calibration',run/'synthetic_calibration.json','--output',run/'synthetic_adapted.json'])
        command('synthetic_plan',['preview','--input',run/'synthetic_adapted.json','--scene',run/'open3d_recorded/scene.json','--output',run/'synthetic_plumbing_preview.json'])
    save_json(run/'acceptance.json',{'created_at':utc_now(),'stages':stages,'completed':True,
                                   'all_checks_passed':all(s['passed'] for s in stages),'execution_allowed':False})
    print(run/'acceptance.json')


if __name__=='__main__':main()
