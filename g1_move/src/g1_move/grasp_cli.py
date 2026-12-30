"""Offline grasp command dispatcher; invoked before constructing robot services."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from .core import load_json,save_json,project_root


def add_arguments(parser):
    parser.add_argument('action',choices=['doctor','inspect','prepare','infer','adapt','preview','compare','compare-scenes',
        'task-build','task-replay','monitor-replay','fit-tcp','fit-hand','check-hand','evaluate'])
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--scene-config',type=Path)
    parser.add_argument('--scene',type=Path)
    parser.add_argument('--state',type=Path)
    parser.add_argument('--other',type=Path)
    parser.add_argument('--roi',type=int,nargs=4)
    parser.add_argument('--backend',choices=['graspnet','graspgenx'],default='graspnet')
    parser.add_argument('--backend-config',type=Path)
    parser.add_argument('--profile',default='legacy_two_finger')
    parser.add_argument('--candidate',type=int,default=0)
    parser.add_argument('--num-grasps',type=int,default=16)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--skip-inference',action='store_true',help='evaluate prepared data without running models')


def dispatch(args):
    from . import grasp_pipeline as pipeline
    root=args.root.resolve()
    if args.action in {'prepare','compare-scenes'} and Path(sys.prefix).resolve()!=(root/'.venv-perception').resolve():
        python=root/'.venv-perception/bin/python'
        if not python.is_file():raise ValueError('missing isolated Open3D environment')
        env=os.environ.copy();env.pop('PYTHONHOME',None);env['PYTHONPATH']=str(root/'src')
        env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONNOUSERSITE='1')
        command=[str(python),'-m','g1_move.grasp_cli','--root',str(root),args.action]
        for key,value in vars(args).items():
            if key in {'root','command','action'} or value is None or value is False:continue
            command.append('--'+key.replace('_','-'))
            if value is not True:command.extend(map(str,value if isinstance(value,list) else [value]))
        return subprocess.call(command,env=env)
    def required(name):
        value=getattr(args,name)
        if value is None:raise ValueError('--'+name.replace('_','-')+' is required')
        return value
    output=None
    if args.output and args.action not in {'prepare','evaluate'}:output=pipeline.reserve_output(args.output)
    if args.action=='doctor':result=pipeline.doctor(root)
    elif args.action=='inspect':
        from .perception_io import load_observation
        observation=load_observation(required('input'),roi=args.roi)
        points=observation.pop('points_camera');observation.pop('colors')
        result={**observation,'point_count':len(points),'bounds_camera_m':{'min':points.min(0).tolist(),'max':points.max(0).tolist()}}
    elif args.action=='prepare':
        result=pipeline.prepare(required('input'),required('output'),required('calibration'),roi=args.roi,
            config=load_json(args.scene_config or root/'config/perception_scene.json'))
    elif args.action=='infer':
        result=pipeline.infer(root,required('input'),required('output'),args.backend,
             args.backend_config or root/'config/grasp_backends.local.json',num_grasps=args.num_grasps,seed=args.seed)
        output=None
    elif args.action=='adapt':result=pipeline.adapt(required('input'),required('calibration'),root/'config/grasp_hand_profiles.json',profile=args.profile)
    elif args.action=='preview':
        result=pipeline.preview(root,load_json(required('input')),load_json(required('scene')),
             load_json(args.state or root/'config/offline_state.json'),candidate_id=args.candidate)
    elif args.action=='compare':result=pipeline.compare_backends(load_json(required('input')),load_json(required('other')))
    elif args.action=='compare-scenes':
        from .perception_scene import compare_scenes
        result=compare_scenes(load_json(required('input')),load_json(required('other')))
    elif args.action in {'task-build','task-replay'}:
        from .grasp_task import compile_task,run_task_replay
        result=(compile_task if args.action=='task-build' else run_task_replay)(load_json(required('input')))
    elif args.action=='monitor-replay':
        from .grasp_monitor import run_monitor_replay
        result=run_monitor_replay(load_json(required('input')))
    elif args.action in {'fit-tcp','fit-hand'}:
        from .grasp_calibration import fit_tcp_calibration,fit_hand_profile
        result=(fit_tcp_calibration if args.action=='fit-tcp' else fit_hand_profile)(load_json(required('input')))
    elif args.action=='check-hand':
        from .grasp_geometry import check_hand_geometry
        result=check_hand_geometry(load_json(required('input')))
    elif args.action=='evaluate':
        from .grasp_evaluation import evaluate_objects
        result=evaluate_objects(root,required('input'),required('output'),runtime_config=args.backend_config,
            num_grasps=args.num_grasps,seed=args.seed,run_models=not args.skip_inference)
    if output:save_json(output,result)
    # Full candidate sets remain in the output file; keep terminal summaries readable.
    printed=result
    if 'candidates' in result:
        printed={key:result[key] for key in ('backend','profile_id','hand','grasp_frame','calibration_status','timing','resources','execution_allowed','worker_log') if key in result}
        printed.update(candidate_count=len(result['candidates']),output=str(args.output) if args.output else None)
        if args.action=='adapt':
            printed.update(pose_preview_count=sum(c['pose_preview_available'] for c in result['candidates']),
                           hand_preview_count=sum(c['hand_preview_available'] for c in result['candidates']))
    print(json.dumps(printed,ensure_ascii=False,indent=2,allow_nan=False))
    return 2 if result.get('status') in {'blocked','planning_failed','failed_simulated','failure_latched'} or result.get('ready_for_replay') is False else 0


def main(argv=None):
    parser=argparse.ArgumentParser(prog='g1-move grasp')
    parser.add_argument('--root',type=Path,default=project_root());add_arguments(parser)
    try:return dispatch(parser.parse_args(argv))
    except (ValueError,KeyError,RuntimeError,OSError,subprocess.TimeoutExpired) as exc:
        print(json.dumps({'error':str(exc),'execution_allowed':False},ensure_ascii=False),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
