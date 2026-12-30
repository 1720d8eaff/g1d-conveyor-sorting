"""File-only grasp orchestration. No live capture, execution or control transports."""
from __future__ import annotations
import os
import subprocess
from pathlib import Path
from uuid import uuid4
import numpy as np
from .core import load_json, save_json, utc_now, validate_scene
from .perception_io import load_observation, read_calibration, save_cloud, transform_points, validate_transform


def reserve_output(path):
    path=Path(path).expanduser().resolve()
    if path.exists():raise FileExistsError(f'output already exists: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def prepare(source, output, calibration_path, *, config=None, roi=None):
    observation=load_observation(source,roi=roi)
    calibration=read_calibration(calibration_path)
    recorded_serial=observation['metadata'].get('camera_serial')
    expected_serial=calibration.get('camera_serial')
    if expected_serial and recorded_serial and expected_serial!=recorded_serial:
        raise ValueError('camera serial differs from calibration')
    from .perception_scene import build_scene
    points=transform_points(observation['points_camera'],calibration['T_torso_camera'])
    report=build_scene(points,config=config)
    observation_id=str(uuid4())
    observation['metadata']['scene_observation_id']=observation_id
    observation['metadata']['T_torso_camera_used']=calibration['T_torso_camera']
    report['scene']['observation_id']=observation_id
    report['scene']['T_torso_camera_used']=calibration['T_torso_camera']
    blockers=list(report['blockers'])+['offline_recording','synchronized_robot_state_missing','hand_collision_geometry_unverified']
    if calibration.get('camera_status')!='verified':blockers.append('camera_calibration_unverified')
    if not recorded_serial or not expected_serial:blockers.append('camera_serial_unverified')
    report.update(calibration=calibration,observation=observation['metadata'],source=observation['source'],
                  blockers=list(dict.fromkeys(blockers)),created_at=utc_now())
    output=reserve_output(output);output.mkdir(exist_ok=False)
    save_cloud(output/'scene_camera.npz',observation['points_camera'],observation['colors'],
               metadata={**observation['metadata'],'source':observation['source'],'selection':'scene'})
    from scipy.spatial import cKDTree
    index=cKDTree(points)
    inverse=np.linalg.inv(np.asarray(calibration['T_torso_camera']))
    objects=[]
    for obj in report['objects']:
        cluster=np.asarray(obj.pop('points_torso'))
        _,nearest=index.query(cluster)
        cloud=save_cloud(output/(obj['id']+'.npz'),transform_points(cluster,inverse),observation['colors'][nearest],
                         metadata={**observation['metadata'],'source':observation['source'],
                                   'selection':'open3d_above_support_dbscan','object_id':obj['id'],
                                   'segmentation_complete':False})
        obj.update(cloud_file=cloud,inference_available=len(cluster)>=100)
        if len(cluster)<100:obj['inference_blocker']='fewer_than_100_points'
        objects.append({k:obj[k] for k in ('id','point_count','cloud_file','inference_available')})
    save_json(output/'scene_report.json',report)
    save_json(output/'scene.json',validate_scene(report['scene']))
    manifest={'schema_version':1,'created_at':utc_now(),'source':observation['source'],
              'scene_report':str(output/'scene_report.json'),'scene_file':str(output/'scene.json'),
              'scene_cloud':str(output/'scene_camera.npz'),'objects':objects,'blockers':report['blockers'],
              'execution_allowed':False,'provenance':'offline_geometry'}
    save_json(output/'manifest.json',manifest)
    return manifest


def infer(root, source, output, backend, runtime_config, *, num_grasps=16, seed=0):
    if not Path(source).is_file() or Path(source).suffix!='.npz':
        raise ValueError('infer requires a prepared object NPZ; run grasp prepare first')
    observation=load_observation(source)
    if len(observation['points_camera'])<100:raise ValueError('model requires at least 100 object points')
    if backend not in {'graspnet','graspgenx'}:raise ValueError('unsupported backend')
    if type(num_grasps) is not int or not 1<=num_grasps<=256:raise ValueError('num_grasps must be 1..256')
    if type(seed) is not int or seed<0:raise ValueError('seed must be nonnegative')
    config=load_json(runtime_config);settings=config['backends'][backend]
    output=reserve_output(output)
    log=reserve_output(output.with_suffix('.log'))
    reserve_output(output.with_suffix('.raw.npz'))
    env=os.environ.copy();env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
    env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONNOUSERSITE='1')
    command=[settings['python'],str(Path(root)/'tools/run_grasp_backend.py'),'--backend',backend,
             '--input',str(Path(source).resolve()),'--output',str(output),
             '--runtime-config',str(Path(runtime_config).resolve()),'--num-grasps',str(num_grasps),'--seed',str(seed)]
    with log.open('x') as stream:
        completed=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
    if completed.returncode:raise RuntimeError(f'{backend} inference failed; inspect {log}')
    result=load_json(output)
    if result.get('execution_allowed') is not False:raise ValueError('worker returned non-offline artifact')
    result.update(input_file=str(Path(source).resolve()),input_observation=observation['metadata'],
                  worker_log=str(log),execution_allowed=False)
    save_json(output,result)
    return result


def validate_candidate_observation(candidates, calibration):
    """Merge recorded provenance and bind it to the supplied camera calibration."""
    observation=dict(candidates.get('input_metadata') or {})
    for key,value in (candidates.get('input_observation') or {}).items():
        if key in observation and observation[key]!=value:raise ValueError('conflicting input observation metadata')
        observation[key]=value
    recorded_serial=observation.get('camera_serial')
    expected_serial=calibration.get('camera_serial')
    if recorded_serial and expected_serial and recorded_serial!=expected_serial:
        raise ValueError('candidate camera serial differs from calibration')
    if observation.get('T_torso_camera_used') is not None and not np.allclose(
            validate_transform(observation['T_torso_camera_used']),calibration['T_torso_camera'],rtol=0,atol=1e-9):
        raise ValueError('camera transform changed; rebuild scene with grasp prepare')
    return observation


def adapt(source, calibration_path, profiles_path, *, profile='legacy_two_finger'):
    from .grasp_hand import adapt_candidates,load_profiles
    candidates=load_json(source);calibration=read_calibration(calibration_path)
    observation=validate_candidate_observation(candidates,calibration)
    recorded_serial=observation.get('camera_serial')
    expected_serial=calibration.get('camera_serial')
    result=adapt_candidates(candidates,calibration,load_profiles(profiles_path),profile)
    if not recorded_serial or not expected_serial:
        for candidate in result['candidates']:candidate['blockers'].append('camera_serial_unverified')
    result.update(input_observation=observation,candidate_source=str(Path(source).resolve()),calibration_source=str(Path(calibration_path).resolve()))
    return result


def preview(root, adapted, scene, state, *, candidate_id=0, group='left_arm', service_factory=None):
    if adapted.get('execution_allowed') is not False:raise ValueError('adaptation must be offline')
    candidates=[c for c in adapted.get('candidates',[]) if c['id']==candidate_id]
    if len(candidates)!=1:raise ValueError('candidate id missing or ambiguous')
    candidate=candidates[0]
    result={'schema_version':1,'stage':'pregrasp','candidate_id':candidate_id,'execution_allowed':False,
            'hardware_grasp_verified':False,'blockers':list(candidate.get('blockers',[])),
            'contact_stage_planned':False,'status':'blocked'}
    if not candidate.get('pose_preview_available') or not candidate.get('pregrasp_goal'):
        result['blockers'].append('calibrated_or_explicitly_inferred_tcp_required');return result
    if state.get('provenance')!='offline':raise ValueError('preview requires an offline state file')
    scene=validate_scene(scene)
    observation=adapted.get('input_observation',{})
    if (not observation.get('scene_observation_id') or scene.get('observation_id')!=observation['scene_observation_id']
            or not observation.get('object_id') or observation['object_id'] not in {box['name'] for box in scene['boxes']}):
        result['blockers'].append('scene_or_target_not_bound_to_observation');return result
    if (observation.get('T_torso_camera_used') is None or scene.get('T_torso_camera_used') is None
            or not np.allclose(validate_transform(observation['T_torso_camera_used']),
                               validate_transform(scene['T_torso_camera_used']),rtol=0,atol=1e-9)):
        result['blockers'].append('scene_camera_transform_not_bound_to_observation');return result
    if group!='left_arm':raise ValueError('current hand profile and TCP are for left_arm only')
    if service_factory is None:
        from .service import ProjectService
        service_factory=ProjectService
    service=service_factory(Path(root))
    try:
        artifact=service.plan(candidate['pregrasp_goal'],state=state,scene=scene,
                              context={'group':group,'payload_id':'empty','station_id':'default'})
    finally:service.close()
    result.update(status='planned' if artifact['checks']['passed'] else 'planning_failed',
                  plan_id=artifact['plan_id'],artifact=str(Path(root)/'runs'/artifact['plan_id']/'plan.json'),
                  checks=artifact['checks'],timing=artifact['timing'])
    result['blockers'].append('contact_policy_and_full_hand_collision_unverified')
    return result


def compare_backends(first,second):
    if not first.get('input_file') or first.get('input_file')!=second.get('input_file'):
        raise ValueError('backend comparison requires the same input file')
    if {first.get('backend'),second.get('backend')}!={'graspnet','graspgenx'}:
        raise ValueError('comparison requires GraspNet and GraspGenX')
    backends={}
    for result in (first,second):
        candidates=result.get('candidates',[])
        widths=[c['width_m'] for c in candidates if c.get('width_m') is not None]
        backends[result['backend']]={'candidate_count':len(candidates),'width_known_count':len(widths),
            'legacy_width_range_count':sum(.025<=w<=.078 for w in widths),
            'timing':result.get('timing'),'resources':result.get('resources'),
            'grasp_frame':result.get('grasp_frame'),'convention':result.get('convention')}
    return {'schema_version':1,'input_file':first['input_file'],'backends':backends,
            'scores_comparable':False,'hardware_success_rate':None,'execution_allowed':False,
            'conclusion':'same_input_model_inference_only; no contact, reachability or physical success comparison'}


def doctor(root):
    root=Path(root);config=load_json(root/'config/grasp_backends.local.json')
    paths={'open3d_python':root/'.venv-perception/bin/python'}
    for backend,settings in config['backends'].items():
        for key in ('python','repo','checkpoint','checkpoint_dir','gripper_assets_root'):
            if key in settings:paths[backend+'_'+key]=Path(settings[key])
    return {'schema_version':1,'execution_allowed':False,'paths':{key:{'path':str(value),'exists':value.exists()} for key,value in paths.items()},
            'offline_installation_present':all(path.exists() for path in paths.values()),
            'checks_scope':'local_files_only; see recorded inference reports for model-load evidence',
            'hardware_ready':False}
