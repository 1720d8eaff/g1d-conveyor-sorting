"""Bounded candidate re-observation integrates without hardware transports."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event

import pytest

from g1_move.conveyor_hardware_adapter import Cancelled, RealHardwareAdapter


class FakeInference:
    def warmup(self, **kwargs): return {'ready': True}
    def close(self): pass


class NoSleepCancel(Event):
    def __init__(self):
        super().__init__()
        self.waits=[]
    def wait(self, timeout=None):
        self.waits.append(timeout)
        return self.is_set()


def make_adapter(tmp_path, monkeypatch, qualities, *, mode='predictive_topdown',
                 profile=True, enabled=True, results=None):
    """Fake only IO boundaries; execute the real grasp/retry/assessment code."""
    root=tmp_path
    (root/'config').mkdir(parents=True)
    (root/'config/hardware.json').write_text(json.dumps(dict(
        conveyor_candidate_consistency_reobserve=enabled)))
    if profile:
        (root/'config/conveyor_taught_height.json').write_text(json.dumps(dict(
            schema_version=1,enabled=True,frame_id='AGV_link',tcp_link='left_grasp_tcp',
            height_m=.815,rotation=[[1,0,0],[0,1,0],[0,0,1]],provenance={'source':'offline_fixture'})))
    class ForbiddenBoard:
        def request(self,*args,**kwargs):
            pytest.fail('test must never reach a device transport')
    adapter=RealHardwareAdapter(root,ForbiddenBoard(),inference=FakeInference(),execution_mode=mode)
    adapter.prepared=dict(run_dir=str(root/'prepared'),full_preaction_completed=True)
    (root/'prepared').mkdir()
    calls=[]
    snapshots={}
    choices=iter(qualities)
    executions=iter(results or [])
    def hold(cancel):
        adapter.check_cancel(cancel)
        calls.append(('hold',None))
        return {}
    adapter._check_hold=hold
    adapter._license_signature=lambda:'unchanged'
    adapter._confirm_predictive_target=lambda first,*args,**kwargs:first
    adapter._camera=lambda *args,**kwargs:pytest.fail('no camera transport in offline integration')
    def observe(folder,cancel,object_color='auto'):
        adapter.check_cancel(cancel)
        quality=next(choices)
        seq=len(snapshots)+1
        identity=dict(request_id=f'request-{seq}',source_session='session',seq=seq,
                      sample_id=f'session:{seq}',camera_serial='camera')
        request=dict(**identity,status='ready',object_width_m=.0495,input_metadata=deepcopy(identity))
        path=folder/'request.json'
        path.write_text(json.dumps(request))
        target=dict(**identity,status='ready',object_width_m=.0495,
            planning_candidates=[dict(id=5,rank=.8)],
            region_observation=dict(accepted=True,
                scope='same_frame_color_cluster_associated_green_support',
                cube_geometry_shadow=dict(status='unavailable',diagnostic_only=True,
                    frame_id='color_optical_frame',reason='cube_shadow_fit_unavailable',
                    diagnostic_error='ValueError: top face is incomplete',
                    source_session='session',seq=seq,camera_serial='camera')))
        network=dict(backend='anygrasp',frame='color_optical_frame',input_metadata=deepcopy(identity),
                     candidates=[dict(id=5,score=.006 if quality=='bad' else .1)])
        if quality=='unavailable':network['input_metadata']['sample_id']='invalid'
        if quality=='selection_failure':
            target=dict(status='blocked',failure_stage='candidate_selection',reason='no usable pose')
        snapshots[folder]=dict(target=target,network=network,request=request)
        calls.append(('observe',seq))
        return dict(request,request_path=str(path))
    adapter._observe=observe
    def infer(observed,folder,cancel):
        adapter.check_cancel(cancel)
        (folder/'network.json').write_text(json.dumps(snapshots[folder]['network']))
        calls.append(('infer',observed['seq']))
        return dict(status='ready')
    adapter._infer=infer
    def select(request_path,network_path,target_path,cancel):
        adapter.check_cancel(cancel)
        value=deepcopy(snapshots[target_path.parent]['target'])
        target_path.write_text(json.dumps(value))
        calls.append(('select',value.get('seq')))
        return value
    adapter._select=select
    def process(command,folder,name,cancel,**kwargs):
        adapter.check_cancel(cancel)
        calls.append((name,list(command)))
        if name=='planning_grasp':return dict(status='planned')
        result=next(executions,dict(status='completed',completed=True,physical_grasp_verified=False))
        if name=='executing_grasp':
            (folder/'real_grasp_result.json').write_text(json.dumps(result))
        return result
    adapter._process=process
    return adapter,calls,snapshots


def motion_calls(calls):
    return [(name,command) for name,command in calls
            if name in ('predictive_grasp','continuous_grasp','planning_grasp','executing_grasp')]


def test_anomalous_frame_then_good_frame_executes_once_with_retry_budget(tmp_path,monkeypatch):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad','good'])
    cancel=NoSleepCancel()
    result=adapter.grasp(cancel,lambda **row:None)
    assert result['completed'] is True
    assert [value for name,value in calls if name=='observe']==[1,2]
    invoked=motion_calls(calls)
    assert len(invoked)==1 and invoked[0][0]=='predictive_grasp'
    command=invoked[0][1]
    assert command[command.index('--planning-retries-used')+1]=='1'
    assert command.count('--execute')==1
    first,second=sorted(snapshots)
    assert not (first/'motion').exists() and (second/'motion').is_dir()
    assert json.loads((first/'candidate_consistency.json').read_text())['status']=='reobserve'
    assert json.loads((second/'candidate_consistency.json').read_text())['status']=='pass'
    assert cancel.waits==[.5]


def test_persistent_quality_anomaly_has_only_two_extra_observations_and_no_motion(tmp_path,monkeypatch):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad']*4)
    cancel=NoSleepCancel()
    result=adapter.grasp(cancel,lambda **row:None)
    assert result['status']=='planning_failure_recovered'
    assert result['recovery']['motion_started'] is False
    assert result['candidate_consistency_retry_count']==2
    assert result['planning_retry_count']==2
    assert len(snapshots)==3 and cancel.waits==[.5,.5]
    assert not motion_calls(calls)
    assert all(not (folder/'motion').exists() for folder in snapshots)


def test_quality_rechecks_share_existing_ten_retry_budget(tmp_path,monkeypatch):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['selection_failure']*9+['bad']*3)
    cancel=NoSleepCancel()
    result=adapter.grasp(cancel,lambda **row:None)
    assert result['planning_retry_count']==10
    assert result['candidate_consistency_retry_count']==1
    assert len(snapshots)==11
    assert cancel.waits==[.5]*10
    assert not motion_calls(calls)
    assert all(not (folder/'motion').exists() for folder in snapshots)


def test_executor_budget_is_not_reset_after_quality_recheck(tmp_path,monkeypatch):
    recovered=dict(status='planning_failure_recovered',completed=False,control_released=False,
        physical_grasp_verified=False,planning_retry_count=10,planning_failure_reason='budget exhausted',
        recovery=dict(returned_to_preaction=True,measured_arrival=True,nominal_arrival=True))
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad','good','good'],results=[recovered])
    result=adapter.grasp(NoSleepCancel(),lambda **row:None)
    assert result['planning_retry_count']==10 and len(snapshots)==2
    assert len(motion_calls(calls))==1


@pytest.mark.parametrize('failure',[
    'observation_none','observation_waiting','confirmation_none','selection_failure',
    'unavailable','missing_assessment'])
def test_pending_anomaly_cannot_wait_forever_or_execute_on_insufficient_recheck(tmp_path,monkeypatch,failure):
    choices=['bad']+[failure]*2+['good']
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,choices)
    observe=adapter._observe
    if failure in ('observation_none','observation_waiting'):
        def observe_failure(folder,cancel,object_color='auto'):
            observed=observe(folder,cancel,object_color)
            if observed['seq']==1:return observed
            return None if failure=='observation_none' else dict(status='waiting',reason='no target')
        adapter._observe=observe_failure
    if failure=='confirmation_none':
        adapter._confirm_predictive_target=lambda first,*args:first if first['seq']==1 else None
    if failure=='missing_assessment':
        assess=adapter._candidate_consistency
        adapter._candidate_consistency=lambda target,*args:assess(target,*args) if target['seq']==1 else None
    cancel=NoSleepCancel()
    result=adapter.grasp(cancel,lambda **row:None)
    assert result['status']=='planning_failure_recovered'
    assert result['recovery']['motion_started'] is False
    assert result['candidate_consistency_retry_count']==2
    assert result['planning_retry_count']==2
    assert result['candidate_consistency']['status']=='reobserve'
    assert result['candidate_consistency']['evidence']['source_identity']['seq']==1
    assert len(snapshots)==3
    assert cancel.waits==[.5,.5]
    assert not motion_calls(calls)
    assert all(not (folder/'motion').exists() for folder in snapshots)


def test_retry_stays_green_if_yellow_enters_after_confirmation(tmp_path, monkeypatch):
    adapter, calls, _ = make_adapter(tmp_path, monkeypatch, ['selection_failure', 'good'])
    raw_observe = adapter._observe
    requested_colors = []
    def observe(folder, cancel, object_color='auto'):
        result = raw_observe(folder, cancel, object_color)
        requested_colors.append(object_color)
        # Only green was initially present. At retry, auto would now choose yellow.
        preferred_color = 'green' if len(requested_colors) == 1 else 'yellow'
        color = preferred_color if object_color == 'auto' else object_color
        path = Path(result['request_path'])
        path.write_text(json.dumps({**json.loads(path.read_text()), 'object_color': color}))
        return result
    adapter._observe = observe
    progress = []
    assert adapter.grasp(NoSleepCancel(), lambda **event: progress.append(event))['completed']
    assert [e['telemetry']['object_color'] for e in progress if e['stage'] == 'inferring'] == ['green', 'green']
    assert requested_colors == ['auto', 'green'] and len(motion_calls(calls)) == 1


def test_pending_live_confirmation_fallback_also_spends_same_two_attempts(tmp_path,monkeypatch):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad','good','selection_failure','good'])
    adapter._target_packet_reader=lambda:pytest.fail('fake live confirmation must own access')
    observe=adapter._observe
    live_calls=[]
    def live_confirmation(folder,cancel,*args):
        observed=observe(folder,cancel)
        live_calls.append(observed['seq'])
        return observed if observed['seq']==1 else None
    adapter._confirm_live_target=live_confirmation
    cancel=NoSleepCancel()
    result=adapter.grasp(cancel,lambda **row:None)
    assert live_calls==[1,2]
    assert len(snapshots)==3
    assert result['candidate_consistency_retry_count']==2 and result['planning_retry_count']==2
    assert cancel.waits==[.5,.5]
    assert not motion_calls(calls)
    assert all(not (folder/'motion').exists() for folder in snapshots)


def test_pending_anomaly_returns_on_license_unavailable_instead_of_polling_forever(tmp_path,monkeypatch):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad','good','good'])
    infer=adapter._infer
    def unavailable_after_bad(observed,folder,cancel):
        result=infer(observed,folder,cancel)
        return result if observed['seq']==1 else dict(status='inference_unavailable',reason='license unavailable')
    adapter._infer=unavailable_after_bad
    cancel=NoSleepCancel()
    result=adapter.grasp(cancel,lambda **row:None)
    assert result['status']=='planning_failure_recovered'
    assert result['planning_failure_reason']=='license unavailable'
    assert result['candidate_consistency_retry_count']==1 and result['planning_retry_count']==1
    assert len(snapshots)==2 and cancel.waits==[.5]
    assert [value for name,value in calls if name=='select']==[1]
    assert not motion_calls(calls)
    assert all(not (folder/'motion').exists() for folder in snapshots)


def test_pass_clears_pending_only_then_normal_unknown_keeps_original_flow(tmp_path,monkeypatch):
    recovered=dict(status='planning_failure_recovered',completed=False,control_released=False,
        physical_grasp_verified=False,planning_retry_count=1,planning_failure_reason='later IK failure',
        recovery=dict(returned_to_preaction=True,measured_arrival=True,nominal_arrival=True))
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad','good','unavailable'],results=[recovered])
    cancel=NoSleepCancel()
    assert adapter.grasp(cancel,lambda **row:None)['completed'] is True
    invoked=motion_calls(calls)
    assert len(invoked)==2 and len(snapshots)==3
    assert [command[command.index('--planning-retries-used')+1] for _,command in invoked]==['1','2']
    first,second,third=sorted(snapshots)
    assert not (first/'motion').exists()
    assert (second/'motion').exists() and (third/'motion').exists()
    assert json.loads((third/'candidate_consistency.json').read_text())['status']=='unavailable'
    assert cancel.waits==[.5,.5]


def test_cancel_during_quality_wait_never_starts_next_observation(tmp_path,monkeypatch):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad','good'])
    class CancelOnWait(NoSleepCancel):
        def wait(self,timeout=None):
            self.set()
            return True
    with pytest.raises(Cancelled):adapter.grasp(CancelOnWait(),lambda **row:None)
    assert len(snapshots)==1 and not motion_calls(calls)
    assert all(not (folder/'motion').exists() for folder in snapshots)


def test_changed_stop_state_during_quality_wait_never_starts_next_observation(tmp_path,monkeypatch):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad','good'])
    stopped=False
    hold=adapter._check_hold
    def checked_hold(cancel):
        if stopped:raise RuntimeError('STOP state changed')
        return hold(cancel)
    adapter._check_hold=checked_hold
    def progress(**row):
        nonlocal stopped
        if row.get('telemetry',{}).get('candidate_consistency_retry_count')==1:stopped=True
    with pytest.raises(RuntimeError,match='STOP'):adapter.grasp(NoSleepCancel(),progress)
    assert len(snapshots)==1 and not motion_calls(calls)
    assert all(not (folder/'motion').exists() for folder in snapshots)


@pytest.mark.parametrize('quality,expected',[('good','pass'),('unavailable','unavailable')])
def test_pass_and_unavailable_keep_original_executor_command(tmp_path,monkeypatch,quality,expected):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,[quality])
    assert adapter.grasp(NoSleepCancel(),lambda **row:None)['completed'] is True
    invoked=motion_calls(calls)
    assert len(invoked)==1 and invoked[0][0]=='predictive_grasp'
    folder,=snapshots
    command=invoked[0][1]
    # The default route and retry count stay unchanged; its localization mode
    # is now explicitly bound for the child process.
    assert command[2:]==['--target',str(folder/'real_target.json'),
        '--prepared-run',adapter.prepared['run_dir'],'--run',str(folder/'motion'),
        '--control-mode','coordinated','--target-motion',str(folder/'motion/target_motion.json'),
        '--track',str(folder/'predictive_track.json'),'--localization-mode','network_candidate',
        '--planning-retries-used','0','--execute']
    assert json.loads((folder/'candidate_consistency.json').read_text())['status']==expected


@pytest.mark.parametrize('options,expected_names',[
    ({'profile':False},['predictive_grasp']),
    ({'enabled':False},['predictive_grasp']),
    ({'mode':'continuous_tracking'},['continuous_grasp']),
    ({'mode':'legacy_planned'},['planning_grasp','executing_grasp']),
])
def test_unconfigured_disabled_and_old_routes_do_not_apply_new_rule(tmp_path,monkeypatch,options,expected_names):
    adapter,calls,snapshots=make_adapter(tmp_path,monkeypatch,['bad'],**options)
    assert adapter.grasp(NoSleepCancel(),lambda **row:None)['completed'] is True
    assert [name for name,_ in motion_calls(calls)]==expected_names
    assert len(snapshots)==1
    assert all(not (folder/'candidate_consistency.json').exists() for folder in snapshots)


def test_adapter_reads_real_saved_third_trial_records_without_writing_originals(tmp_path,monkeypatch):
    source=Path(__file__).resolve().parents[1]/'runs/hardware_baseline_20261026'/\
        'web_grasp_20261113_104234_604cca86/observation_0001'
    if not (source/'real_target.json').is_file():pytest.skip('local field evidence not present')
    target=json.loads((source/'real_target.json').read_text())
    request=json.loads(Path(target['request_path']).read_text())
    network_bytes=(source/'network.json').read_bytes()
    adapter,_,_=make_adapter(tmp_path,monkeypatch,[])
    output=tmp_path/'saved-copy';output.mkdir()
    (output/'network.json').write_bytes(network_bytes)
    assessment=adapter._candidate_consistency(target,request,output)
    assert assessment['status']=='reobserve'
    assert assessment['evidence']['candidate_scores']==[{'id':5,'raw_score':.0064900764264166355}]
    assert json.loads((output/'candidate_consistency.json').read_text())==assessment
    assert not (output/'motion').exists()
    assert (source/'network.json').read_bytes()==network_bytes
