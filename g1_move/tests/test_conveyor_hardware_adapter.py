import json
from pathlib import Path
from threading import Event

import pytest

from g1_move.conveyor_hardware_adapter import RealHardwareAdapter, Cancelled


@pytest.fixture(autouse=True)
def camera_service_is_always_fake(monkeypatch):
    # Preparation now enables observation after the motion; unit tests must
    # never contact an already running camera service on the developer host.
    monkeypatch.setattr(RealHardwareAdapter, '_camera', lambda *args, **kwargs:
        dict(state='running', conveyor_observation_enabled=True, csrf_token='fake'))


class FakeInference:
    def warmup(self, **kwargs): return {'ready': True}
    def close(self): pass


def test_prepare_releases_previous_hold_before_new_measured_plan(tmp_path):
    calls = []
    class Board:
        def request(self, path, data=None):
            calls.append(path)
            if path == '/conveyor/stop': return {'accepted': True}
            return {'backend_state': 'ARMED' if len(calls) == 1 else 'DISARMED',
                    'control_released': len(calls) > 1}
    class Preparation:
        def prepare(self, cancel, progress, *, preaction_mode='with_waist'):
            calls.append('new_plan_and_execute')
            return {'full_preaction_completed': True, 'run_dir': 'new'}
    adapter = RealHardwareAdapter(tmp_path, Board(), preaction=Preparation(), inference=FakeInference())
    assert adapter.prepare(Event(), lambda **kw: None)['full_preaction_completed']
    assert calls == ['/state/live', '/conveyor/stop', '/state/live', 'new_plan_and_execute']


def test_cancel_never_submits_a_new_step(tmp_path):
    class Board:
        def request(self, *args): pytest.fail('no control requests after cancel')
    cancel = Event(); cancel.set()
    adapter = RealHardwareAdapter(tmp_path, Board())
    with pytest.raises(Cancelled): adapter.prepare(cancel, lambda **kw: None)


def test_grasp_needs_completed_full_real_preaction(tmp_path):
    class Board:
        def request(self, *args): pytest.fail('no motion for waist-only verification')
    adapter = RealHardwareAdapter(tmp_path, Board())
    adapter.prepared = {'completed': True, 'full_preaction_completed': False}
    with pytest.raises(RuntimeError, match='完整预动作'):
        adapter.grasp(Event(), lambda **kw: None)


def test_stopped_camera_does_not_open_an_independent_capture(tmp_path):
    adapter = RealHardwareAdapter(tmp_path, None)
    calls = []
    def camera(path, *args):
        calls.append(path)
        return {'state': 'stopped', 'csrf_token': 'unused'}
    adapter._camera = camera
    assert adapter._capture(Event()) is None
    assert calls == ['/api/live/status']


@pytest.mark.parametrize('status', ['ready', 'waiting', 'blocked'])
def test_observation_fast_path_keeps_system_python_and_status_contract(tmp_path, status):
    adapter = RealHardwareAdapter(tmp_path, None, inference=FakeInference())
    adapter._captured_at = 123.
    adapter._capture = lambda cancel, output_root: output_root
    cancel = Event()
    def process(command, run, name, event, **kwargs):
        assert command[:4] == ['/usr/bin/python3', '-m', 'g1_move.conveyor_real_anygrasp', 'prepare']
        assert command[4:] == ['--snapshot', str(tmp_path/'capture'),
                               '--output-dir', str(tmp_path), '--live-fast', '--color', 'auto']
        assert run == tmp_path and name == 'observe' and event is cancel
        assert kwargs == dict(timeout=20, nonzero_statuses=('waiting', 'blocked'))
        return dict(status=status, reason='same-frame result')
    adapter._process = process
    assert adapter._observe(tmp_path, cancel) == dict(
        status=status, reason='same-frame result', _observed_at_unix_s=123.)


def test_stop_ack_does_not_mean_controller_released(tmp_path):
    class Board:
        def request(self, path, data=None):
            if path == '/conveyor/stop': return {'accepted': True}
            return {'backend_state': 'ERROR', 'control_released': False,
                    'stop_status': {'error': 'release failed'}}
    adapter = RealHardwareAdapter(tmp_path, Board())
    with pytest.raises(RuntimeError, match='release failed'): adapter.stop()


def test_stop_reaches_controller_before_model_cleanup_and_reads_completion(tmp_path):
    calls=[]
    class Board:
        def request(self, path, data=None):
            calls.append(path)
            if path=='/conveyor/stop':
                return dict(accepted=True,completed=False,backend_state='DISABLING')
            return dict(control_released=True,backend_state='DISARMED',
                        stop_status=dict(completed=True,success=True))
    class Inference(FakeInference):
        def close(self): calls.append('close_model')
    adapter=RealHardwareAdapter(tmp_path,Board(),inference=Inference())
    result=adapter.stop()
    assert calls==['/conveyor/stop','close_model','/state/live']
    assert result['completed'] is True and result['backend_state']=='DISARMED'


def test_next_preparation_replaces_closed_worker_and_loads_before_grasp(tmp_path,monkeypatch):
    clients=[]
    warmed=Event()
    class Inference:
        def __init__(self,*args): self.closed=False; clients.append(self)
        def close(self): self.closed=True
        def warmup(self,**kwargs):
            assert not self.closed
            warmed.set()
            return dict(ready=True)
    monkeypatch.setattr('g1_move.conveyor_hardware_adapter.AnyGraspWorkerClient',Inference)
    class Board:
        def request(self,*args):return dict(backend_state='DISARMED',control_released=True)
    class Preparation:
        def prepare(self,*args,**kwargs):
            assert warmed.wait(1), 'model was not warmed during first step'
            return dict(full_preaction_completed=True)
    adapter=RealHardwareAdapter(tmp_path,Board(),preaction=Preparation())
    adapter.prepare(Event(),lambda **kw:None)
    adapter._warmup_thread.join(1)
    assert len(clients)==2 and clients[0].closed and not clients[1].closed
    assert adapter.inference_status()['state']=='ready'


@pytest.mark.parametrize('mode', ['with_waist', 'without_waist'])
def test_preparation_mode_reaches_worker_and_preserves_returned_hold(tmp_path, mode):
    calls=[]
    class Board:
        def request(self,*args): return dict(backend_state='DISARMED',control_released=True)
    class Preparation:
        def prepare(self,cancel,progress,*,preaction_mode):
            calls.append(preaction_mode)
            return dict(full_preaction_completed=True,preaction_mode=preaction_mode,
                        nominal_joint_positions={'torso_Joint':.23,'Yaw_Joint':-.02})
    adapter=RealHardwareAdapter(tmp_path,Board(),preaction=Preparation(),inference=FakeInference())
    result=adapter.prepare(Event(),lambda **kw:None,preaction_mode=mode)
    assert calls==[mode] and adapter.prepared==result
    assert result['nominal_joint_positions']=={'torso_Joint':.23,'Yaw_Joint':-.02}


def test_preparation_cannot_adopt_a_different_version_result(tmp_path):
    class Board:
        def request(self,*args): return dict(backend_state='DISARMED',control_released=True)
    class Preparation:
        def prepare(self,*args,**kwargs):
            return dict(full_preaction_completed=True,preaction_mode='with_waist')
    adapter=RealHardwareAdapter(tmp_path,Board(),preaction=Preparation(),inference=FakeInference())
    with pytest.raises(RuntimeError,match='版本'):
        adapter.prepare(Event(),lambda **kw:None,preaction_mode='without_waist')
    assert adapter.prepared is None


def test_each_frame_goes_to_warm_model_with_its_own_input_and_output(tmp_path):
    calls=[]
    class Inference(FakeInference):
        def infer(self,source,output,**kwargs):
            calls.append((source,output))
            return dict(output=str(output),backend='anygrasp',candidates=2,execution_allowed=False)
    adapter=RealHardwareAdapter(tmp_path,None,inference=Inference())
    for index in (1,2):
        run=tmp_path/str(index);run.mkdir()
        adapter._infer(dict(input_npz_path=str(run/'input.npz')),run,Event())
    assert calls==[(str(tmp_path/str(i)/'input.npz'),tmp_path/str(i)/'network.json') for i in (1,2)]
    assert (tmp_path/'1/anygrasp.log').exists() and (tmp_path/'2/anygrasp.log').exists()


def ik_wait_result():
    return dict(status='needs_new_observation',reason_code='ik_no_solution',
        planner_reason='FINAL_GRASP_IK_NO_SOLUTION',execution_allowed=False,
        completed=False,hardware_commands_sent=0,hand_commands_sent=0,
        motion_goals_submitted=0,events=[],physical_grasp_verified=False)


def grasp_adapter_fixture(tmp_path,observations,plans):
    adapter=RealHardwareAdapter(tmp_path,None,inference=FakeInference(), execution_mode='legacy_planned')
    adapter.prepared=dict(run_dir=str(tmp_path/'prepared'))
    calls=[]
    def check(cancel):adapter.check_cancel(cancel)
    adapter._check_hold=check
    adapter._license_signature=lambda: 'unchanged-license'
    iterator=iter(observations)
    def observe(run,cancel,object_color='auto'):
        adapter.check_cancel(cancel)
        seq,x,session=next(iterator)
        value=dict(status='ready',source_mode='real_rgbd_anygrasp_legacy_taught_mapping',
            source_session=session,seq=seq,sample_id=f'{session}:{seq}',camera_serial='same-camera',color='yellow',
            observed_object_position_definition='visible_color_cluster_centroid_not_true_cube_center_or_tcp',
            observed_object_center_camera_m=[x,.2,.7],object_width_m=.0495,
            T_torso_camera=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
        path=run/'request.json';path.write_text(json.dumps(value))
        calls.append(('observe',seq))
        return dict(value,request_path=str(path))
    adapter._observe=observe
    def infer(observed,run,cancel):
        calls.append(('infer',observed['seq']))
        return dict(status='ready')
    adapter._infer=infer
    planning=iter(plans)
    def process(command,run,name,cancel,**kwargs):
        adapter.check_cancel(cancel)
        if name=='select':return dict(status='ready')
        calls.append((name,None))
        if name=='planning_grasp':
            value=next(planning)
            if isinstance(value,Exception):raise value
            return value
        assert name=='executing_grasp'
        value=dict(status='completed',completed=True,physical_grasp_verified=False)
        (run/'real_grasp_result.json').write_text(json.dumps(value))
        return value
    adapter._process=process
    adapter._select=lambda *args: dict(status='ready')
    adapter.stop=lambda:calls.append(('stop',None)) or dict(control_released=True)
    return adapter,calls


class NoSleepCancel(Event):
    def wait(self,timeout=None):return self.is_set()


def test_ik_miss_waits_for_new_frame_and_more_than_1cm_actual_move(tmp_path):
    # New sequence, sub-threshold movement, another session and an old frame
    # cannot repeatedly send the same rejected target through planning.
    observations=[(1,.4,'camera'),(2,.4,'camera'),(3,.409,'camera'),
                  (10,.43,'different-session'),(1,.43,'camera'),(4,.421,'camera')]
    adapter,calls=grasp_adapter_fixture(tmp_path,observations,[ik_wait_result(),dict(status='planned')])
    progress=[]
    assert adapter.grasp(NoSleepCancel(),lambda **value:progress.append(value))['completed'] is True
    assert [seq for name,seq in calls if name=='infer']==[1,4]
    assert sum(name=='planning_grasp' for name,_ in calls)==2
    assert sum(name=='executing_grasp' for name,_ in calls)==1
    assert all(name!='stop' for name,_ in calls)
    assert any('检测到位置变化会自动重新规划' in value['message'] for value in progress)


def test_workflow_ik_miss_stays_busy_waiting_without_stop_or_execution(tmp_path):
    import time
    from g1_move.conveyor_hardware_workflow import HardwareWorkflow
    adapter,calls=grasp_adapter_fixture(tmp_path,[(1,.4,'camera')],[ik_wait_result()])
    workflow=HardwareWorkflow(adapter);workflow._stage='prepared';workflow.COUNTDOWN_S=0
    assert workflow.start_grasp()['accepted'] is True
    deadline=time.monotonic()+2
    while (not any(name=='planning_grasp' for name,_ in calls)
           or workflow.snapshot()['stage']!='waiting') and time.monotonic()<deadline:
        time.sleep(.002)
    snapshot=workflow.snapshot()
    assert snapshot['stage']=='waiting' and snapshot['busy'] is True and snapshot['error'] is None
    assert all(name not in ('stop','executing_grasp') for name,_ in calls)
    workflow.stop()  # Explicit user STOP remains available while waiting.
    deadline=time.monotonic()+2
    while workflow.snapshot()['busy'] and time.monotonic()<deadline:time.sleep(.002)
    assert not workflow.snapshot()['busy']
    assert sum(name=='stop' for name,_ in calls)==1


@pytest.mark.parametrize('plan',[
    RuntimeError('CAD or control feedback mismatch'),
    dict(ik_wait_result(),hardware_commands_sent=1),
    dict(ik_wait_result(),events=[dict(stage='unexpected_motion')]),
    dict(ik_wait_result(),hardware_commands_sent=False),
    dict(ik_wait_result(),planner_reason='TOP_DOWN_PATH_FAILED'),
    dict(ik_wait_result(),execution_allowed=True),
])
def test_other_planning_faults_still_stop_workflow_without_execution(tmp_path,plan):
    import time
    from g1_move.conveyor_hardware_workflow import HardwareWorkflow
    adapter,calls=grasp_adapter_fixture(tmp_path,[(1,.4,'camera')],[plan])
    workflow=HardwareWorkflow(adapter);workflow._stage='prepared';workflow.COUNTDOWN_S=0
    workflow.start_grasp()
    deadline=time.monotonic()+2
    while workflow.snapshot()['busy'] and time.monotonic()<deadline:time.sleep(.002)
    assert workflow.snapshot()['stage']=='error' and workflow.snapshot()['error']
    assert sum(name=='stop' for name,_ in calls)==1
    assert all(name!='executing_grasp' for name,_ in calls)


def test_execution_fault_still_stops_workflow_after_planning(tmp_path):
    import time
    from g1_move.conveyor_hardware_workflow import HardwareWorkflow
    adapter,calls=grasp_adapter_fixture(tmp_path,[(1,.4,'camera')],[dict(status='planned')])
    original=adapter._process
    def process(command,run,name,*args,**kwargs):
        if name=='executing_grasp':
            calls.append((name,None))
            raise RuntimeError('FINAL_GRASP_IK_NO_SOLUTION')
        return original(command,run,name,*args,**kwargs)
    adapter._process=process
    workflow=HardwareWorkflow(adapter);workflow._stage='prepared';workflow.COUNTDOWN_S=0
    workflow.start_grasp()
    deadline=time.monotonic()+2
    while workflow.snapshot()['busy'] and time.monotonic()<deadline:time.sleep(.002)
    assert workflow.snapshot()['stage']=='error'
    assert workflow.snapshot()['error']=='FINAL_GRASP_IK_NO_SOLUTION'
    assert sum(name=='executing_grasp' for name,_ in calls)==1
    assert sum(name=='stop' for name,_ in calls)==1


def test_default_entry_selects_predictive_topdown_and_retains_coordinated_control(tmp_path):
    adapter = RealHardwareAdapter(tmp_path, None, inference=FakeInference())
    assert adapter.execution_mode == 'predictive_topdown'
    assert adapter.grasp_control_mode == 'coordinated'
    contract = adapter.execution_contract()
    assert contract['grasp_control_modes'] == ['coordinated', 'fixed']
    assert contract['policy']['source'] == 'predictive_topdown_executor'
    assert contract['moving_entry_strategy'] == 'waist_follow_recorded_entry'
    assert contract['waist_follow_speed_source'] == 'target_velocity_and_bearing'
    assert contract['intermediate_approval_required'] is False
    legacy = RealHardwareAdapter(tmp_path, None, inference=FakeInference(), execution_mode='legacy_planned')
    assert legacy.grasp_control_mode == 'fixed'
    assert legacy.execution_contract()['grasp_control_modes'] == ['fixed']
    assert legacy.execution_contract()['moving_entry_strategy'] is None


def test_predictive_confirmation_uses_three_same_object_frames_and_manual_speed(tmp_path, monkeypatch):
    from g1_move.joints import WAIST_JOINTS
    (tmp_path/'config').mkdir()
    (tmp_path/'config/hardware.json').write_text('{}')
    calls = []
    class Board:
        def request(self, path):
            calls.append(path)
            return dict(board_clock_id='boot', positions={}, waist_feedback_history_available=True,
                waist_feedback_history=[dict(received_monotonic_s=t, positions=dict.fromkeys(WAIST_JOINTS, 0.))
                                        for t in (1., 1.2, 1.4)])
    monkeypatch.setattr('g1_move.conveyor_height_teaching.read_only_link_pose',
        lambda *_: dict(rotation=[[1,0,0],[0,1,0],[0,0,1]], position_m=[0.,0.,0.]))
    adapter = RealHardwareAdapter(tmp_path, Board(), inference=FakeInference())
    run = tmp_path/'observation'
    run.mkdir()
    samples = []
    for seq, timestamp, x in [(10, 1., .1), (11, 1.2, .108), (12, 1.4, .116)]:
        folder = tmp_path/f'frame_{seq}'
        folder.mkdir()
        (folder/'metadata.json').write_text(json.dumps(dict(board_received_monotonic_s=timestamp)))
        request = folder/'request.json'
        request.write_text(json.dumps(dict(source_session='same', camera_serial='camera', seq=seq,
            snapshot_path=str(folder), observed_object_center_camera_m=[x, 0., .2],
            T_torso_camera=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])))
        samples.append(dict(status='ready', request_path=str(request)))
    remaining = iter(samples[1:])
    adapter._observe = lambda *_: next(remaining)
    stages = []
    latest = adapter._confirm_predictive_target(samples[0], run, Event(),
        lambda **row: stages.append(row['stage']), {'mode':'manual','manual_speed_cm_s':4.})
    assert latest == samples[2]
    artifact = json.loads((run/'predictive_track.json').read_text())
    assert artifact['confirmation']['ready'] is True
    assert artifact['confirmation']['observation_span_s'] == pytest.approx(.4)
    assert [row['seq'] for row in artifact['samples']] == [10,11,12]
    assert stages == ['confirming_target', 'confirming_target']
    assert calls == ['/state/live']*3
    assert artifact['confirmation_frame_id'] == 'AGV_link'
    assert all(row['camera_pose_evidence']['board_clock_id'] == 'boot' for row in artifact['samples'])


@pytest.mark.parametrize('manual_direction', [None, 'robot_right'])
def test_fixed_height_confirmation_uses_base_xy_with_pitched_torso(tmp_path, manual_direction):
    import numpy as np
    from g1_move.joints import UPPER_JOINTS, WAIST_JOINTS
    root = tmp_path/'g1_move'
    (root/'config').mkdir(parents=True)
    (root/'config/hardware.json').write_text(json.dumps(dict(
        lift_reference_m=.15, lift_reference_source=dict(boot_id='boot'))))
    (root/'config/conveyor_taught_height.json').write_text(json.dumps(dict(
        schema_version=1, enabled=True, frame_id='AGV_link', tcp_link='left_grasp_tcp',
        height_m=.8196, rotation=np.eye(3).tolist(), provenance=dict(source='test'))))
    urdf = tmp_path/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    urdf.parent.mkdir(parents=True)
    urdf.write_text('<robot name="fixture"><joint name="torso" type="fixed">'
        '<parent link="AGV_link"/><child link="torso_link"/>'
        '<origin xyz="0 0 0.5" rpy="0 0.5235987755982988 0"/></joint></robot>')
    class Board:
        def request(self, path, payload=None):
            assert path == '/state/live' and payload is None
            return dict(board_clock_id='boot', positions=dict.fromkeys(UPPER_JOINTS, 0.),
                waist_feedback_history_available=True,
                waist_feedback_history=[dict(received_monotonic_s=t, positions=dict.fromkeys(WAIST_JOINTS, 0.))
                                        for t in (1., 1.2, 1.4)])
    adapter = RealHardwareAdapter(root, Board(), inference=FakeInference())
    # Without a fixed belt direction, preserve horizontal-only confirmation
    # despite a large depth jump. A fixed-direction moving cube now requires
    # height continuity, so keep that case within its 12 mm limit.
    rotation = np.array([[np.sqrt(3)/2, 0., .5], [0., 1., 0.], [-.5, 0., np.sqrt(3)/2]])
    samples = []
    middle_z = 1. if manual_direction is None else .811
    for seq, t, y, z in [(1, 1., .100, .8), (2, 1.2, .108, middle_z), (3, 1.4, .116, .8)]:
        folder = root/f'frame_{seq}'
        folder.mkdir()
        (folder/'metadata.json').write_text(json.dumps(dict(board_received_monotonic_s=t)))
        center_torso = rotation.T @ np.array([.4, y, z-.5])
        request = folder/'request.json'
        request.write_text(json.dumps(dict(source_session='same', camera_serial='camera', seq=seq,
            snapshot_path=str(folder), observed_object_center_camera_m=center_torso.tolist(),
            T_torso_camera=np.eye(4).tolist())))
        samples.append(dict(status='ready', request_path=str(request)))
    remaining = iter(samples[1:])
    adapter._observe = lambda *_: next(remaining, dict(status='waiting'))
    run = root/'observation'
    run.mkdir()
    latest = adapter._confirm_predictive_target(samples[0], run, Event(), lambda **_: None,
        dict(mode='manual', manual_speed_cm_s=4., manual_direction=manual_direction))
    assert latest == samples[2]
    artifact = json.loads((run/'predictive_track.json').read_text())
    assert artifact['confirmation_frame_id'] == 'AGV_link'
    assert artifact['confirmation']['horizontal_only'] is True
    assert artifact['confirmation']['visual_speed_cm_s'] == pytest.approx(4.)
    np.testing.assert_allclose(artifact['confirmation']['direction'],
        [0., -1. if manual_direction else 1., 0.], atol=1e-12)
    assert artifact['manual_direction'] == manual_direction
    assert artifact['samples'][1]['center_agv_m'][2] == pytest.approx(middle_z)


@pytest.mark.parametrize('state,enabled,starts', [('running',True,0),('running',False,1),('stopped',False,1)])
@pytest.mark.parametrize('auto_observe', [False, True])
def test_preaction_enables_belt_on_the_existing_service(tmp_path,state,enabled,starts,auto_observe):
    calls=[]
    class Board:
        def request(self,*args): return dict(backend_state='DISARMED',control_released=True)
    class Preparation:
        def prepare(self,*args,**kwargs):
            calls.append('preaction_completed')
            return dict(full_preaction_completed=True)
    adapter=RealHardwareAdapter(tmp_path,Board(),preaction=Preparation(),inference=FakeInference())
    def camera(path,payload=None,token=None):
        calls.append((path,payload))
        if payload is None:return dict(state=state,conveyor_observation_enabled=enabled,csrf_token='local-token')
        assert token=='local-token' and path=='/api/live/start' and payload=={'conveyor_observation':True}
        return dict(state='running',conveyor_observation_enabled=True)
    adapter._camera=camera
    adapter.bind_target_observation(lambda: calls.append('start_target_observer'))
    result=adapter.prepare(Event(),lambda **kw:None,auto_observe=auto_observe)
    if auto_observe:
        assert calls[0]==('/api/live/status', None)
        assert calls[-2:]==['start_target_observer','preaction_completed']
    else:
        assert calls[0]=='preaction_completed'
        assert 'start_target_observer' not in calls
    assert sum(isinstance(call,tuple) and call[0]=='/api/live/start' for call in calls)==starts
    assert result['full_preaction_completed']
    assert result['camera_observation']['conveyor_observation_enabled']


def test_camera_unavailable_does_not_discard_a_completed_preaction(tmp_path):
    class Board:
        def request(self,path,*args):
            assert path=='/state/live'
            return dict(backend_state='DISARMED',control_released=True)
    class Preparation:
        def prepare(self,*args,**kwargs):return dict(full_preaction_completed=True)
    adapter=RealHardwareAdapter(tmp_path,Board(),preaction=Preparation(),inference=FakeInference())
    adapter._camera=lambda *args,**kwargs: (_ for _ in ()).throw(OSError('camera service offline'))
    result=adapter.prepare(Event(),lambda **kw:None)
    assert result['full_preaction_completed']
    assert result['camera_observation']['status']=='unavailable'
    assert 'camera service offline' in result['camera_observation']['message']


def test_only_a_recorded_real_cloud_is_eligible_for_discarded_gpu_warmup(tmp_path):
    base=tmp_path/'runs/hardware_baseline_20261026/web_grasp_fake'
    real=base/'observation_0001';real.mkdir(parents=True)
    cloud=real/'input.npz';cloud.write_bytes(b'actual format checked by worker, not selector')
    metadata=dict(provenance='recorded_real_single_stream_rgbd',source_session='real',seq=1)
    (real/'request.json').write_text(json.dumps(dict(status='ready',input_npz_path=str(cloud),input_metadata=metadata)))
    synthetic=base/'observation_0002';synthetic.mkdir()
    (synthetic/'request.json').write_text(json.dumps(dict(status='ready',input_npz_path=str(cloud),
        input_metadata={**metadata,'provenance':'synthetic'})))
    adapter=RealHardwareAdapter(tmp_path,None,inference=FakeInference())
    assert adapter._warmup_reference()==cloud


def test_gpu_priming_is_finished_during_preaction_warmup_and_does_not_supply_target(tmp_path):
    calls=[]
    class Inference(FakeInference):
        def warmup(self,**kwargs):calls.append('weights');return dict(ready=True)
        def prime(self,source,**kwargs):
            calls.append(('prime',source));return dict(purpose='discarded_gpu_kernel_warmup',grasp_candidates_reused=False)
    adapter=RealHardwareAdapter(tmp_path,None,inference=Inference())
    reference=tmp_path/'recorded.npz'
    adapter._warmup_reference=lambda:reference
    adapter._start_inference_warmup(Event());adapter._warmup_thread.join(2)
    assert calls==['weights',('prime',reference)]
    assert adapter.inference_status()['state']=='ready'
    assert adapter.prepared is None


@pytest.mark.parametrize('mode,strategy',[('predictive_topdown','taught_reference_se3'),('continuous_tracking','taught_reference_se3'),('legacy_planned','legacy_fixed')])
def test_direct_selection_keeps_current_files_and_explicit_mapping(tmp_path,mode,strategy):
    adapter=RealHardwareAdapter(tmp_path,None,inference=FakeInference(),execution_mode=mode)
    calls=[]
    def select(request,network,**kwargs):
        calls.append((request,network,kwargs));return dict(status='ready',execution_allowed=False)
    adapter._select_target_fn=select
    output=tmp_path/'current-target.json'
    result=adapter._select('this-request.json','this-network.json',output,Event())
    expected={'output_path':output,'pose_mapping':strategy}
    if mode == 'predictive_topdown': expected['tilt_range_deg'] = (0., 25.)
    assert calls==[('this-request.json','this-network.json',expected)]
    assert result['status']=='ready' and (tmp_path/'select.log').exists()


def test_legacy_contract_does_not_advertise_continuous_speed_override(tmp_path):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/hardware.json').write_text(json.dumps(dict(
        conveyor_tracking_speed_profile='simulation_aligned',arm_speed_rad_s=.7,waist_speed_rad_s=.7)))
    adapter=RealHardwareAdapter(tmp_path,None,inference=FakeInference(),execution_mode='legacy_planned')
    contract=adapter.execution_contract()
    assert contract['arm_speed_rad_s']==.15 and contract['waist_speed_rad_s']==.075
    assert contract['tracking_speed_profile']=='legacy' and contract['stream_arm_speed_rad_s'] is None


def test_continuous_recovered_result_returns_without_automatic_retry(tmp_path):
    adapter, calls = grasp_adapter_fixture(tmp_path, [(1,.4,'camera')], [])
    adapter.execution_mode = 'continuous_tracking'
    result = dict(status='planning_failure_recovered', completed=False, control_released=False,
        physical_grasp_verified=False, planning_failure_reason='bounded search exhausted',
        recovery=dict(returned_to_preaction=True, measured_arrival=True, nominal_arrival=True))
    def process(command, run, name, cancel, **kwargs):
        assert name == 'continuous_grasp'
        calls.append((name,None))
        return result
    adapter._process = process
    assert adapter.grasp(NoSleepCancel(), lambda **kw: None) == result
    assert sum(name == 'continuous_grasp' for name,_ in calls) == 1
    assert not any(name == 'stop' for name,_ in calls)


def test_predictive_wait_at_taught_height_rechecks_bound_hold_without_retry(tmp_path):
    from g1_move.conveyor_planning_recovery import STREAM_JOINTS
    adapter, calls = grasp_adapter_fixture(tmp_path, [(1,.4,'camera')], [])
    adapter.execution_mode = 'predictive_topdown'
    adapter._confirm_predictive_target = lambda first, *args: first
    nominal = dict.fromkeys(STREAM_JOINTS, 0.)
    held = dict.fromkeys(STREAM_JOINTS, .2)
    adapter.prepared.update(nominal_joint_positions=nominal, control_cycle_stop_id='stop-id')
    run = Path(adapter.prepared['run_dir']); run.mkdir()
    (run/'last_height_teach_hold.json').write_text(json.dumps(dict(source='height_teaching',
        control_cycle_stop_id='stop-id', preaction_anchor=nominal,
        stream_session_id='height-session', held_joint_positions=held)))
    live = dict(stop_status={'request_id':'stop-id'}, stream=dict(session_id='height-session',
        finished=True, completed=True, active=False, joint_names=STREAM_JOINTS,
        positions=list(held.values())))
    adapter._check_hold = lambda cancel: live
    result = dict(status='planning_waiting_taught_height', completed=False,
        control_released=False, physical_grasp_verified=False, motion_goals_submitted=0,
        holding_taught_height=True, planning_failure_reason='no XY path',
        recovery=dict(returned_to_preaction=False, measured_arrival=False,
                      nominal_arrival=True, motion_started=False, held_origin_verified=True))
    def process(command, run, name, cancel, **kwargs):
        calls.append((name, None))
        return result
    adapter._process = process
    assert adapter.grasp(NoSleepCancel(), lambda **kw: None) == result
    assert sum(name == 'predictive_grasp' for name, _ in calls) == 1
    assert not any(name == 'stop' for name, _ in calls)


def test_predictive_second_step_uses_one_network_inference_and_new_executor(tmp_path):
    adapter, calls = grasp_adapter_fixture(tmp_path, [(1,.4,'camera')], [])
    adapter.execution_mode = 'predictive_topdown'
    adapter._confirm_predictive_target = lambda first, run, cancel, progress, settings: (
        (run/'predictive_track.json').write_text('{}') and first)
    expected = dict(status='completed', completed=True, physical_grasp_verified=False)
    def process(command, run, name, cancel, **kwargs):
        assert name == 'predictive_grasp'
        assert 'run_conveyor_predictive_grasp.py' in ' '.join(map(str, command))
        assert '--track' in command and '--execute' in command
        calls.append((name, None))
        return expected
    adapter._process = process
    assert adapter.grasp(NoSleepCancel(), lambda **row: None,
                         target_motion={'mode':'manual','manual_speed_cm_s':0.}) == expected
    assert [seq for name,seq in calls if name == 'infer'] == [1]
    assert sum(name == 'predictive_grasp' for name,_ in calls) == 1


def test_shared_confirmation_failure_falls_back_once_in_fresh_observation_directories(tmp_path):
    adapter,calls=grasp_adapter_fixture(tmp_path,[(1,.4,'camera'),(2,.4,'camera')],[])
    adapter.execution_mode='predictive_topdown'
    adapter.bind_target_observation(lambda:None)
    shared,confirmed,progress=[],[],[]
    def light(run,*args):
        shared.append(run)
        folder=run/'confirmation_03';folder.mkdir()
        (folder/'request.json').write_text('{"status":"waiting"}')
        return None
    adapter._confirm_live_target=light
    def confirm(first,run,*args):
        confirmed.append(run)
        if len(confirmed)==1:
            return None  # One failed raw confirmation must not re-enable light mode.
        (run/'predictive_track.json').write_text('{"confirmed_by_original_path":true}')
        return first
    adapter._confirm_predictive_target=confirm
    expected=dict(status='completed',completed=True,physical_grasp_verified=False)
    def process(command,run,name,cancel,**kwargs):
        assert name=='predictive_grasp'
        track=Path(command[command.index('--track')+1])
        assert track.is_file() and track.parent.name=='observation_0003'
        calls.append((name,None))
        return expected
    adapter._process=process
    assert adapter.grasp(NoSleepCancel(),lambda **row:progress.append(row),
        target_motion=dict(mode='manual',manual_speed_cm_s=0.))==expected
    assert [p.name for p in shared]==['observation_0001']
    assert [p.name for p in confirmed]==['observation_0002','observation_0003']
    assert (shared[0]/'confirmation_03/request.json').is_file()
    assert [seq for name,seq in calls if name=='infer']==[2]
    assert sum(name=='predictive_grasp' for name,_ in calls)==1
    assert any('切回原 RGB-D 三帧采样' in row['message'] for row in progress)


class TimedNoSleepCancel(NoSleepCancel):
    def __init__(self):
        super().__init__()
        self.waits = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return self.is_set()


def predictive_retry_fixture(tmp_path, observations):
    adapter, calls = grasp_adapter_fixture(tmp_path, observations, [])
    adapter.execution_mode = 'predictive_topdown'
    def confirm(first, run, cancel, progress, settings):
        (run/'predictive_track.json').write_text('{}')
        return first
    adapter._confirm_predictive_target = confirm
    return adapter, calls


def test_predictive_candidate_failure_retries_with_new_frame_before_motion(tmp_path):
    adapter, calls = predictive_retry_fixture(tmp_path, [(1,.4,'camera'), (2,.42,'camera')])
    selections = iter([
        dict(status='blocked', failure_stage='candidate_selection', reason='本帧抓姿角度不合适'),
        dict(status='ready'),
    ])
    adapter._select = lambda *args: next(selections)
    adapter._process = lambda command, run, name, cancel, **kwargs: (
        calls.append((name, None)) or dict(status='completed', completed=True,
                                           physical_grasp_verified=False))
    progress = []
    cancel = TimedNoSleepCancel()
    result = adapter.grasp(cancel, lambda **row: progress.append(row),
                           target_motion=dict(mode='manual', manual_speed_cm_s=0.))
    assert result['completed'] is True
    assert [seq for name, seq in calls if name == 'infer'] == [1, 2]
    assert sum(name == 'predictive_grasp' for name, _ in calls) == 1
    assert cancel.waits == [.5]
    assert any(row.get('telemetry', {}).get('planning_retry_count') == 1 for row in progress)


def test_predictive_candidate_failure_stops_after_ten_extra_retries(tmp_path):
    adapter, calls = predictive_retry_fixture(tmp_path, [(seq,.4,'camera') for seq in range(1, 12)])
    adapter._select = lambda *args: dict(status='blocked', failure_stage='candidate_selection',
                                          reason='所有候选倾角不合适')
    cancel = TimedNoSleepCancel()
    result = adapter.grasp(cancel, lambda **_: None,
                           target_motion=dict(mode='manual', manual_speed_cm_s=0.))
    assert result['status'] == 'planning_failure_recovered'
    assert result['planning_retry_count'] == 10
    assert [seq for name, seq in calls if name == 'infer'] == list(range(1, 12))
    assert all(name != 'predictive_grasp' for name, _ in calls)
    assert cancel.waits == [.5]*10


def test_predictive_confirmed_planning_failure_retries_then_completes(tmp_path):
    adapter, calls = predictive_retry_fixture(tmp_path, [(1,.4,'camera'), (2,.42,'camera')])
    first = dict(adapter._predictive_wait('第一轮路径无解'))
    first['recovery']['motion_started'] = True
    completed = dict(status='completed', completed=True, physical_grasp_verified=False)
    outcomes = iter([first, completed])
    def process(command, run, name, cancel, **kwargs):
        calls.append((name, None))
        return next(outcomes)
    adapter._process = process
    cancel = TimedNoSleepCancel()
    assert adapter.grasp(cancel, lambda **_: None,
                         target_motion=dict(mode='manual', manual_speed_cm_s=0.)) == completed
    assert [seq for name, seq in calls if name == 'infer'] == [1, 2]
    assert sum(name == 'predictive_grasp' for name, _ in calls) == 2
    assert cancel.waits == [.5]


def test_predictive_retry_cancellation_and_unverified_recovery_never_resubmit(tmp_path):
    adapter, calls = predictive_retry_fixture(tmp_path, [(1,.4,'camera')])
    adapter._select = lambda *args: dict(status='blocked', failure_stage='candidate_selection',
                                          reason='本帧无抓姿')
    class CancelDuringWait(TimedNoSleepCancel):
        def wait(self, timeout=None):
            self.waits.append(timeout)
            self.set()
            return True
    cancel = CancelDuringWait()
    with pytest.raises(Cancelled):
        adapter.grasp(cancel, lambda **_: None,
                      target_motion=dict(mode='manual', manual_speed_cm_s=0.))
    assert cancel.waits == [.5]
    assert [seq for name, seq in calls if name == 'infer'] == [1]
    assert all(name != 'predictive_grasp' for name, _ in calls)

    adapter2, calls2 = predictive_retry_fixture(tmp_path/'unverified', [(1,.4,'camera')])
    unverified = adapter2._predictive_wait('未确认返回')
    unverified['recovery']['measured_arrival'] = False
    adapter2._process = lambda *args, **kwargs: calls2.append(('predictive_grasp', None)) or unverified
    with pytest.raises(RuntimeError, match='未确认返回原预动作'):
        adapter2.grasp(TimedNoSleepCancel(), lambda **_: None,
                       target_motion=dict(mode='manual', manual_speed_cm_s=0.))
    assert sum(name == 'predictive_grasp' for name, _ in calls2) == 1


def test_predictive_target_validation_error_is_not_retried(tmp_path):
    adapter, calls = predictive_retry_fixture(tmp_path, [(1,.4,'camera')])
    adapter._select = lambda *args: dict(status='blocked', reason='标定文件已变化')
    cancel = TimedNoSleepCancel()
    with pytest.raises(RuntimeError, match='目标校验失败'):
        adapter.grasp(cancel, lambda **_: None,
                      target_motion=dict(mode='manual', manual_speed_cm_s=0.))
    assert cancel.waits == []
    assert [seq for name, seq in calls if name == 'infer'] == [1]


def test_cancelled_shared_confirmation_never_starts_raw_fallback(tmp_path):
    adapter,calls=grasp_adapter_fixture(tmp_path,[],[])
    adapter.execution_mode='predictive_topdown'
    adapter.bind_target_observation(lambda:None)
    cancel=NoSleepCancel()
    def light(*args):
        cancel.set()
        return None
    adapter._confirm_live_target=light
    with pytest.raises(Cancelled):
        adapter.grasp(cancel,lambda **_:None,target_motion=dict(mode='manual',manual_speed_cm_s=0.))
    assert calls==[]


@pytest.mark.parametrize('failure_stage',['raw_observation','raw_confirmation'])
def test_raw_fallback_still_requires_valid_new_observations_before_inference(tmp_path,failure_stage):
    adapter,calls=grasp_adapter_fixture(tmp_path,[(1,.4,'camera')],[])
    adapter.execution_mode='predictive_topdown'
    adapter.bind_target_observation(lambda:None)
    adapter._confirm_live_target=lambda *args:None
    cancel=NoSleepCancel()
    if failure_stage=='raw_observation':
        def observe(*args):
            cancel.set()
            return dict(status='waiting',reason='new frame has no target')
        adapter._observe=observe
    else:
        def confirm(*args):
            cancel.set()
            return None
        adapter._confirm_predictive_target=confirm
    with pytest.raises(Cancelled):
        adapter.grasp(cancel,lambda **_:None,target_motion=dict(mode='manual',manual_speed_cm_s=0.))
    assert all(name=='observe' for name,_ in calls)


def test_predictive_ambiguity_and_outer_planning_share_ten_retries(tmp_path):
    adapter, calls = predictive_retry_fixture(tmp_path, [(1,.4,'camera'), (2,.42,'camera')])
    adapter._select = lambda *args: dict(status='ready')
    budgets = []
    def process(command, run, name, cancel, **kwargs):
        budgets.append(int(command[command.index('--planning-retries-used')+1]))
        result = adapter._predictive_wait('本轮路径仍不可用')
        result['planning_retry_count'] = 9 if len(budgets) == 1 else 10
        return result
    adapter._process = process
    cancel = TimedNoSleepCancel()
    result = adapter.grasp(cancel, lambda **_: None,
                           target_motion=dict(mode='manual', manual_speed_cm_s=0.))
    assert budgets == [0, 10]
    assert cancel.waits == [.5]
    assert result['planning_retry_count'] == 10
    assert result['status'] == 'planning_failure_recovered'


@pytest.mark.parametrize('reported', [-1, 11, True, None, '2'])
def test_predictive_invalid_child_retry_count_never_resubmits(tmp_path, reported):
    adapter, calls = predictive_retry_fixture(tmp_path, [(1,.4,'camera')])
    adapter._select = lambda *args: dict(status='ready')
    invocations = []
    def process(*args, **kwargs):
        invocations.append(1)
        return dict(adapter._predictive_wait('blocked'), planning_retry_count=reported)
    adapter._process = process
    with pytest.raises(RuntimeError, match='共享重试计数'):
        adapter.grasp(TimedNoSleepCancel(), lambda **_: None,
                      target_motion=dict(mode='manual', manual_speed_cm_s=0.))
    assert invocations == [1]


def sorting_return_hold_fixture(tmp_path):
    from g1_move.conveyor_planning_recovery import STREAM_JOINTS

    anchor = dict.fromkeys(STREAM_JOINTS, 0.)
    anchor['torso_Joint'] = .3  # The actual waist yaw is part of the taught pose.
    run = tmp_path/'prepared'
    run.mkdir()
    returned = dict(returned_to_preaction=True, measured_arrival=True,
        nominal_arrival=True, control_cycle_stop_id='original-stop',
        preaction_anchor=anchor, held_joint_positions=dict(anchor),
        stream_session_id='return-stream',
        arrival_reference='this_run_measured_first_step',
        measured_error_rad=0., measured_reference_error_rad=0., first_step_error_rad=0.)
    saved = run/'last_planning_recovery.json'
    saved.write_text(json.dumps(returned))
    result = dict(status='completed', completed=True, control_released=False,
        physical_grasp_verified=False,
        sorting=dict(status='release_command_acknowledged',
            release_controller_ack=True, release_seq=7,
            return_to_preaction=returned))
    live = dict(backend_state='ARMED', feedback_fresh=True,
        control_released=False, command_writer_error=None, active_goal_id=None,
        stop_status=dict(request_id='original-stop'), board_clock_id='boot-1',
        lowstate_age=.001, positions=dict(anchor),
        stream=dict(session_id='return-stream', active=False, finished=True,
            completed=True, joint_names=STREAM_JOINTS,
            positions=[anchor[name] for name in STREAM_JOINTS]))
    calls = []

    class Board:
        def request(self, path):
            assert path == '/state/live'  # Verification must not issue motion.
            calls.append(path)
            return live

    adapter = RealHardwareAdapter(tmp_path, Board(), inference=FakeInference(),
        execution_mode='predictive_topdown')
    adapter.prepared = dict(run_dir=str(run), completed=True, full_preaction_completed=True,
        control_cycle_stop_id='original-stop', nominal_joint_positions=anchor,
        final_joint_positions=dict(anchor),
        lift_reference_source=dict(boot_id='boot-1'))
    return adapter, result, live, saved, calls


def test_sorting_return_adapter_verifies_saved_turned_waist_and_live_hold(tmp_path):
    adapter, result, _, _, calls = sorting_return_hold_fixture(tmp_path)
    checked = adapter._verify_sorting_return_hold(Event(), result)
    assert checked['prepared_for_next_grasp'] is True
    proof = checked['sorting']['preaction_hold_verified']
    assert proof['stream_session_id'] == 'return-stream'
    assert proof['board_boot_id'] == 'boot-1'
    assert proof['measured_error_rad'] == 0.
    assert adapter.prepared['nominal_joint_positions']['torso_Joint'] == .3
    assert calls == ['/state/live']


@pytest.mark.parametrize('first_step,returned_position', [(.0803, .1047), (.08, .14)])
def test_sorting_return_adapter_accepts_same_run_repeat_at_recorded_nominal_offset(tmp_path, first_step, returned_position):
    adapter, result, live, saved, calls = sorting_return_hold_fixture(tmp_path)
    joint = 'left_shoulder_pitch_joint'
    adapter.prepared['final_joint_positions'][joint] = first_step
    live['positions'][joint] = returned_position
    returned = result['sorting']['return_to_preaction']
    returned.update(measured_error_rad=returned_position, measured_reference_error_rad=returned_position-first_step,
                    first_step_error_rad=first_step)
    saved.write_text(json.dumps(returned))
    checked = adapter._verify_sorting_return_hold(Event(), result)
    proof = checked['sorting']['preaction_hold_verified']
    assert checked['prepared_for_next_grasp'] is True
    assert proof['measured_error_rad'] == pytest.approx(returned_position)
    assert proof['measured_reference_error_rad'] == pytest.approx(returned_position-first_step)
    assert adapter.prepared['nominal_joint_positions'][joint] == 0.
    assert calls == ['/state/live']


@pytest.mark.parametrize('repeat_error,accepted', [(.0328008533, True), (.08, True), (.100001, False)])
def test_sorting_return_adapter_uses_same_bound_as_return_loop(tmp_path, repeat_error, accepted):
    adapter, result, live, saved, calls = sorting_return_hold_fixture(tmp_path)
    joint = 'left_shoulder_yaw_joint'
    live['positions'][joint] = repeat_error
    returned = result['sorting']['return_to_preaction']
    returned.update(measured_error_rad=repeat_error, measured_reference_error_rad=repeat_error)
    saved.write_text(json.dumps(returned))
    if accepted:
        checked = adapter._verify_sorting_return_hold(Event(), result)
        assert checked['prepared_for_next_grasp'] is True
        assert checked['sorting']['preaction_hold_verified']['measured_reference_error_rad'] == pytest.approx(repeat_error)
    else:
        with pytest.raises(RuntimeError, match='实测姿态已偏离'):
            adapter._verify_sorting_return_hold(Event(), result)
    assert adapter.prepared['nominal_joint_positions'][joint] == 0.
    assert calls == ['/state/live']


@pytest.mark.parametrize('fault', [
    'sidecar_mismatch', 'wrong_stream', 'old_frame', 'other_boot',
    'measured_drift', 'released', 'stream_active', 'missing_arrival_reference',
    'repeat_error', 'nominal_envelope_error', 'bad_first_step_reference',
    'missing_first_step_reference', 'nan_first_step_reference', 'nan_measured',
])
def test_sorting_return_adapter_never_grants_next_grasp_on_unverified_hold(tmp_path, fault):
    adapter, result, live, saved, calls = sorting_return_hold_fixture(tmp_path)
    if fault == 'sidecar_mismatch':
        alternate = dict(result['sorting']['return_to_preaction'])
        alternate['stream_session_id'] = 'other-stream'
        saved.write_text(json.dumps(alternate))
    elif fault == 'wrong_stream':
        live['stream']['session_id'] = 'other-stream'
    elif fault == 'old_frame':
        live['lowstate_age'] = 1.
    elif fault == 'other_boot':
        live['board_clock_id'] = 'boot-2'
    elif fault == 'measured_drift':
        live['positions']['torso_Joint'] += .1001
    elif fault == 'released':
        live['control_released'] = True
    elif fault == 'stream_active':
        live['stream']['active'] = True
    elif fault == 'missing_arrival_reference':
        del result['sorting']['return_to_preaction']['arrival_reference']
        saved.write_text(json.dumps(result['sorting']['return_to_preaction']))
    elif fault == 'repeat_error':
        adapter.prepared['final_joint_positions']['left_shoulder_pitch_joint'] = .01
        live['positions']['left_shoulder_pitch_joint'] = .1101
    elif fault == 'nominal_envelope_error':
        adapter.prepared['final_joint_positions']['left_shoulder_pitch_joint'] = .095
        live['positions']['left_shoulder_pitch_joint'] = .151
    elif fault == 'bad_first_step_reference':
        adapter.prepared['final_joint_positions']['left_shoulder_pitch_joint'] = .1001
        live['positions']['left_shoulder_pitch_joint'] = .102
    elif fault == 'missing_first_step_reference':
        del adapter.prepared['final_joint_positions']
    elif fault == 'nan_first_step_reference':
        adapter.prepared['final_joint_positions']['left_shoulder_pitch_joint'] = float('nan')
    else:
        live['positions']['left_shoulder_pitch_joint'] = float('nan')
    with pytest.raises(RuntimeError):
        adapter._verify_sorting_return_hold(Event(), result)
    assert result.get('prepared_for_next_grasp') is None
    assert 'preaction_hold_verified' not in result['sorting']
    assert calls in ([], ['/state/live'])
