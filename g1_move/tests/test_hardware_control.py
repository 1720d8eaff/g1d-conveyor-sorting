import pytest
from g1_move.hardware_control import HardwareRuntime, BoardHTTPClient, MEASURED_AXES

class Scene:
    def __init__(self,root):
        self.axes=[];self.initial={'lift':.15};self.metadata={}
    def close(self):pass

class Client:
    def __init__(self):self.calls=[];self.fail=False
    def request(self,path,payload=None):
        self.calls.append((path,payload))
        if self.fail:raise RuntimeError('link lost')
        return dict(mode='hardware',hardware_enabled=True,status='locked',reason='尚未接管',epoch=3,owner=None,lease=None,
                    positions=dict.fromkeys(MEASURED_AXES,.04)|{'lift':.15},axes=[],backend_state='DISARMED',holding=False,
                    control_released=True,measured_stopped=True,feedback_fresh=True,hardware_ready=False,lowstate_age=.002,sample_monotonic=100.)

class Clock:
    def __init__(self):self.now=100.
    def __call__(self):return self.now


def test_start_reads_real_state_without_arming_or_sending_pose(tmp_path):
    c=Client();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False)
    assert c.calls==[('/state/live',None)]
    assert r.snapshot()['positions']['torso_Joint']==.04
    assert r.snapshot()['mode']=='hardware'
    r.close();assert c.calls==[('/state/live',None)]


@pytest.mark.parametrize('reference_source,expected',[('default',.15),('explicit',0.),('config',0.)])
def test_lift_reference_changes_only_local_display_not_measured_feedback_or_commands(tmp_path,monkeypatch,reference_source,expected):
    import json
    import time
    class RetainedResponseClient(Client):
        def request(self,path,payload=None):
            self.response=super().request(path,payload)
            self.response.update(lift_reference_m=.15,lift_measured=False)
            return self.response
    c=RetainedResponseClient()
    kwargs={'client':c}
    if reference_source=='explicit':
        kwargs['lift_reference_m']=0.
    elif reference_source=='config':
        (tmp_path/'config').mkdir()
        (tmp_path/'config/hardware.json').write_text(json.dumps({
            'forwarded_url':'http://127.0.0.1:8877','token_file':'token','lift_reference_m':0.}))
        monkeypatch.setattr('g1_move.hardware_control.BoardHTTPClient',lambda *_:c)
        kwargs={}
    r=HardwareRuntime(tmp_path,scene_factory=Scene,start_threads=False,**kwargs)
    try:
        s=r.poll_once()
        assert s['positions']['lift']==expected and s['lift_reference_m']==expected
        assert s['lift_measured'] is False and r.metadata['lift_measured'] is False
        assert r.metadata['lift_reference_m']==expected
        assert '非实测' in s['lift_reference_note']
        if reference_source!='default':assert '操作者设定' in s['lift_reference_note']
        assert {name:s['positions'][name] for name in MEASURED_AXES}==dict.fromkeys(MEASURED_AXES,.04)
        assert c.response['positions']['lift']==.15 and c.response['lift_reference_m']==.15
        r.frame_at=time.monotonic()
        payload={'action':'jog','joint':'left_elbow_joint','direction':1,'epoch':3}
        r.command(payload)
        assert c.calls==[('/state/live',None),('/state/live',None),('/command',payload)]
        assert 'lift' not in payload and 'lift_reference_m' not in payload
    finally:
        r.close()


@pytest.mark.parametrize('reference',[-.01,.501,float('nan'),float('inf'),True,'0.0'])
def test_invalid_lift_reference_rejected_before_any_board_request(tmp_path,reference):
    c=Client()
    with pytest.raises(ValueError,match='lift_reference_m'):
        HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False,lift_reference_m=reference)
    assert c.calls==[]


def test_cached_state_age_cannot_look_fresh_forever(tmp_path):
    c=Client();clock=Clock();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False,clock=clock)
    clock.now+=.3
    assert r.snapshot()['feedback_fresh'] is False
    with pytest.raises(ValueError):r.command({'action':'enable','client_id':'x','epoch':3})
    assert not any(path=='/command' and p.get('action')=='enable' for path,p in c.calls if p)
    r.close()

def test_disconnect_preserves_last_measured_pose_and_marks_stale(tmp_path):
    c=Client();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False)
    c.fail=True;r.poll_once()
    s=r.snapshot();assert not s['feedback_fresh'] and not s['connected']
    assert s['positions']['torso_Joint']==.04
    r.close()

def test_stop_and_release_are_distinct_explicit_operations(tmp_path):
    c=Client();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False)
    r.command({'action':'stop'});r.disarm({'epoch':3})
    assert c.calls[-2:]==[('/command',{'action':'stop'}),('/disarm',{'epoch':3})]
    assert not any(path=='/arm' for path,p in c.calls)
    r.close()

def test_hardware_transport_requires_loopback(tmp_path):
    token=tmp_path/'token';token.write_text('secret')
    with pytest.raises(ValueError):BoardHTTPClient('http://192.168.123.164:8877',token)


def test_missing_real_joint_never_falls_back_to_model_pose(tmp_path):
    class Incomplete(Client):
        def request(self,path,payload=None):
            s=super().request(path,payload);del s['positions']['left_elbow_joint'];return s
    with pytest.raises(ValueError):HardwareRuntime(tmp_path,client=Incomplete(),scene_factory=Scene,start_threads=False)


@pytest.mark.parametrize('age',[None,True,-1,float('nan'),float('inf'),'0.01'])
def test_invalid_feedback_age_locks_display_and_polling_can_recover(tmp_path,age):
    class BadAge(Client):
        bad=False
        def request(self,path,payload=None):
            s=super().request(path,payload)
            if self.bad:s['lowstate_age']=age
            return s
    c=BadAge();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False)
    c.bad=True
    assert not r.poll_once()['feedback_fresh']
    c.bad=False
    assert r.poll_once()['feedback_fresh']
    r.close()


def test_confirmed_release_clears_ownership_before_console_close(tmp_path):
    c=Client();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False)
    r.owns_session=True
    r.poll_once()
    assert not r.owns_session
    r.close()
    assert all(path=='/state/live' for path,payload in c.calls)


@pytest.mark.parametrize('field,value',[('epoch',None),('epoch',True),('epoch',-1),('sample_monotonic',None),('sample_monotonic',float('nan'))])
def test_malformed_response_cannot_pollute_last_good_cache(tmp_path,field,value):
    c=Client();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False)
    bad=c.request('/state/live');bad[field]=value
    with pytest.raises(ValueError):r._receive(bad)
    assert r.snapshot()['epoch']==3
    assert r.snapshot()['sample_monotonic']==100.
    r.close()

class PrecisionClient(Client):
    def __init__(self):
        super().__init__();self.block=None;self.entered=None;self.tick=100.
        self.state=super().request('/state/live')
        self.calls=[]
        self.state.update(backend_state='ARMED',status='locked',holding=True,control_released=False,
            hardware_ready=True,precision_profile=dict(profile_id='reviewed-a',description='仅左肩A',
                delta_tau_nm=.5,ff_rate_nm_s=.2,q_reference_delta_rad=-.0125,entry_kind='reviewed',allow_restore=False),
            precision_experiment=dict(active=False,requires_recovery=False,phase='idle',entry={'qualified':True}))
    def request(self,path,payload=None):
        import copy
        self.calls.append((path,payload))
        if self.fail:raise RuntimeError('link lost')
        self.tick+=.001;self.state['sample_monotonic']=self.tick
        if path=='/precision/begin':
            self.state['precision_experiment'].update(
                active=True,phase='partial_transfer',run_id='isolated-a')
            result=dict(accepted=True,run_id='isolated-a',epoch=self.state['epoch'])
            if self.entered:self.entered.set()
            if self.block:self.block.wait(2)
            return result
        if path=='/command' and payload.get('action')=='stop':
            self.state['epoch']+=1
            self.state['backend_state']='RECOVERY_REQUIRED'
            self.state['precision_experiment'].update(active=False,requires_recovery=True,phase='invalidated')
        return copy.deepcopy(self.state)


def precision_runtime(tmp_path):
    import time
    c=PrecisionClient();r=HardwareRuntime(tmp_path,client=c,scene_factory=Scene,start_threads=False)
    r.frame_at=time.monotonic();r.jpeg=b'image'
    return c,r


def precision_payload():return dict(epoch=3,reviewed_profile_id='reviewed-a',physical_ready=True)


def test_precision_begin_only_explicit_reviewed_payload_and_session_ownership(tmp_path):
    c,r=precision_runtime(tmp_path)
    assert c.calls==[('/state/live',None)]
    result=r.precision_begin(precision_payload())
    assert result['precision_experiment']['active']
    assert r.owns_session and not r._precision_begin_pending
    assert c.calls[-2:]==[('/precision/begin',precision_payload()),('/state/live',None)]
    assert not any(path in ('/arm','/disarm') for path,p in c.calls)
    r.close()


@pytest.mark.parametrize('change',[
    {'physical_ready':False},{'epoch':True},{'epoch':4},{'reviewed_profile_id':'wrong'},
    {'q':.1},{'tau':.5},{'delta_tau_nm':.5},
])
def test_precision_begin_rejects_unreviewed_or_uploaded_parameters(tmp_path,change):
    c,r=precision_runtime(tmp_path);payload=precision_payload();payload.update(change)
    with pytest.raises(ValueError):r.precision_begin(payload)
    assert not any(path=='/precision/begin' for path,p in c.calls)
    r.close()


@pytest.mark.parametrize('case',['no_profile','other_profile','restore','consumed','not_armed','entry','jog','operation','recovery','stale','frame'])
def test_precision_begin_requires_all_preconditions(tmp_path,case):
    c,r=precision_runtime(tmp_path)
    if case=='no_profile':r.cached['precision_profile']=None
    elif case=='other_profile':r.cached['precision_profile']['delta_tau_nm']=.6
    elif case=='restore':r.cached['precision_profile']['allow_restore']=True
    elif case=='consumed':r.cached['precision_profile']['consumed']=True
    elif case=='not_armed':r.cached['backend_state']='DISARMED'
    elif case=='entry':r.cached['precision_experiment']['entry']['qualified']=False
    elif case=='jog':r.cached['owner']='another';r.cached['status']='ready'
    elif case=='operation':r.cached['operation']='arm'
    elif case=='recovery':r.cached['precision_experiment']['requires_recovery']=True
    elif case=='stale':r.cached['feedback_fresh']=False
    elif case=='frame':r.frame_at=None
    with pytest.raises(ValueError):r.precision_begin(precision_payload())
    assert not any(path=='/precision/begin' for path,p in c.calls)
    r.close()


@pytest.mark.parametrize('phase',['active','requires_recovery'])
@pytest.mark.parametrize('action',['enable','jog','home'])
def test_precision_blocks_jog_and_reset_but_keeps_stop(tmp_path,phase,action):
    c,r=precision_runtime(tmp_path);r.cached['precision_experiment'][phase]=True
    with pytest.raises(ValueError):r.command({'action':action})
    assert not any(path=='/command' for path,p in c.calls)
    r.command({'action':'stop'})
    assert c.calls[-1]==('/command',{'action':'stop'})
    r.close()


def test_precision_pending_is_owned_and_late_reply_after_stop_cannot_resume(tmp_path):
    import threading
    c,r=precision_runtime(tmp_path);c.block=threading.Event();c.entered=threading.Event();errors=[]
    def begin():
        try:r.precision_begin(precision_payload())
        except ValueError as exc:errors.append(str(exc))
    thread=threading.Thread(target=begin);thread.start();assert c.entered.wait(1)
    assert r.owns_session and r._precision_begin_pending
    r.command({'action':'stop'});c.block.set();thread.join(2)
    assert not thread.is_alive() and errors and '过期' in errors[0]
    assert r.snapshot()['precision_experiment']['active'] is False
    assert sum(path=='/command' and p.get('action')=='stop' for path,p in c.calls if p)>=2
    assert sum(path=='/precision/begin' for path,p in c.calls)==1
    r.close()


def test_precision_owned_session_frame_failure_requests_stop(tmp_path):
    c,r=precision_runtime(tmp_path);r.precision_begin(precision_payload());r.render_error='frame failed'
    r.poll_once()
    assert ('/command',{'action':'stop'}) in c.calls
    assert not any(path=='/disarm' for path,p in c.calls)
    r.close()
