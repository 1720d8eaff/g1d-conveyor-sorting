import copy
import importlib.util
import io
import json
import time
from pathlib import Path

import pytest

from g1_move.joints import UPPER_JOINTS
from g1_move.shadow_gravity import ReadOnlyBoardClient, ShadowGravitySession, _NoRedirect


class Clock:
    def __init__(self): self.t = 10.
    def __call__(self): return self.t
    def advance(self, seconds): self.t += seconds


class Client:
    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.raw_hook = lambda value: value
        self.control_hook = lambda value: value
        self.control = dict(state='DISARMED', epoch=1, control_released=True,
            holding=False, lowcmd_active=False, active_goal_id=None,
            mode_machine=5, mode_pr=0, lowstate_age=.001)

    def get(self, route):
        self.calls.append(route)
        self.clock.advance(.001)
        if route == '/execution/control':
            return self.control_hook(copy.deepcopy(self.control))
        assert route == '/execution/state'
        return self.raw_hook(dict(schema_version=1, provenance='live', source_verified=True,
            source='board raw LowState', age_source='local_receive', age_sec=.001,
            sample_id=repr(self.clock()-.001),
            joint_positions=dict.fromkeys(UPPER_JOINTS,0.),
            joint_velocities=dict.fromkeys(UPPER_JOINTS,.01),
            measured_joints=list(UPPER_JOINTS), measured_velocity_joints=list(UPPER_JOINTS)))


class Gravity:
    def __init__(self, clock): self.clock, self.delay = clock, .0001
    def gravity_only(self, positions):
        self.clock.advance(self.delay)
        return [positions[n]+i/10 for i,n in enumerate(UPPER_JOINTS)]


def setup():
    clock = Clock()
    client, gravity = Client(clock), Gravity(clock)
    session = ShadowGravitySession(client,gravity,clock=clock,
        model_revision='candidate',payload_revision='unverified_empty')
    return clock, client, gravity, session


def test_raw_identity_full_pose_and_no_commands():
    clock,client,_,session = setup()
    output = session.observe()
    assert client.calls == ['/execution/control','/execution/state','/execution/control']
    assert output['sample_monotonic'] == float(output['raw_sample_id'])
    assert output['reported_feedback_age_s'] == .001
    assert output['sample_monotonic'] < output['computed_monotonic']
    assert output['gravity_nm'] == dict(zip(UPPER_JOINTS,[i/10 for i in range(16)]))
    assert output['timing_ms']['age_at_compute'] == pytest.approx(2.1)
    assert output['control_metadata_atomic_with_feedback'] is False
    for key in ('execution_allowed','entry_history_verified','physical_stop_verified','torque_compensation_enabled'):
        assert output[key] is False
    assert output['robot_control_requests_sent'] == 0
    output['context']['epoch']=999
    output['positions'][UPPER_JOINTS[0]]=999
    clock.advance(.05)
    second=session.observe()
    assert second['context']['epoch']==1
    assert second['positions'][UPPER_JOINTS[0]]==0


@pytest.mark.parametrize('key,value', [
    ('epoch', True), ('epoch', -1), ('state','ARMED'), ('state','ENABLING'),
    ('holding',True), ('control_released',False), ('lowcmd_active',True),
    ('active_goal_id','an-active-goal'), ('mode_machine',4), ('mode_pr',1),
    ('lowstate_age',.11), ('lowstate_age',float('nan'))])
def test_control_transition_or_invalid_feedback_latches(key,value):
    _,client,_,session=setup()
    client.control[key]=value
    with pytest.raises(ValueError):session.observe()
    count=len(client.calls)
    client.control[key]=0
    with pytest.raises(RuntimeError,match='no automatic retry'):session.observe()
    assert len(client.calls)==count


def test_epoch_change_during_bracket_rejects_without_computation():
    _,client,gravity,session=setup()
    def control(value):
        value['epoch']=len(client.calls)
        return value
    client.control_hook=control
    gravity.gravity_only=lambda _:pytest.fail('gravity must not run across handover')
    with pytest.raises(ValueError,match='control changed'):session.observe()


def test_epoch_change_between_observations_latches():
    clock,client,_,session=setup()
    session.observe();clock.advance(.05);client.control['epoch']=2
    with pytest.raises(ValueError,match='epoch changed'):session.observe()


@pytest.mark.parametrize('key,value',[
    ('sample_id','nan'), ('sample_id','20'), ('sample_id',10.), ('sample_id','9'),
    ('age_sec',-.01), ('age_sec',.11), ('age_sec',False),
    ('source_verified',False), ('provenance','offline'), ('age_source','http'),
    ('schema_version',True),
    ('measured_joints',UPPER_JOINTS[:-1]), ('measured_velocity_joints',list(reversed(UPPER_JOINTS)))])
def test_sample_contract_rejects_wrong_clock_missing_measurement_and_old_source(key,value):
    _,client,_,session=setup()
    client.raw_hook=lambda raw:dict(raw,**{key:value})
    with pytest.raises(ValueError):session.observe()


@pytest.mark.parametrize('key', ['joint_positions','joint_velocities'])
@pytest.mark.parametrize('value', [True,float('nan'),float('inf'),None])
def test_invalid_measured_vectors(key,value):
    _,client,_,session=setup()
    def corrupt(raw):
        raw[key][UPPER_JOINTS[5]]=value
        return raw
    client.raw_hook=corrupt
    with pytest.raises(ValueError):session.observe()


def test_recomputing_duplicate_receipt_does_not_refresh_sample_age():
    clock,client,_,session=setup()
    first=session.observe()
    stamp=first['sample_monotonic']
    clock.advance(.05)
    client.raw_hook=lambda raw:dict(raw,sample_id=str(stamp),age_sec=clock()-stamp)
    with pytest.raises(ValueError,match='duplicate'):session.observe()


def test_result_expiring_during_gravity_not_published():
    _,_,gravity,session=setup()
    gravity.delay=.15
    with pytest.raises(ValueError,match='outlived'):session.observe()
    assert session.last_sample is None


def test_missing_metadata_forwarded_to_observer_and_result_age_checked():
    clock,_,_,session=setup()
    class Observer:
        def update(self,state,now):
            assert state['motor_flags'] is None and state['commanded_positions'] is None
            assert state['context']['contact_status']=='unknown'
            assert state['tick'] is None
            clock.advance(.2)
            return {'execution_allowed':False}
    session.observer=Observer()
    with pytest.raises(ValueError,match='diagnostics outlived'):session.observe()
    assert session.last_sample is None


def test_client_can_only_get_whitelisted_loopback_paths(tmp_path):
    path=tmp_path/'token';path.write_text('secret-token-value')
    client=ReadOnlyBoardClient(path)
    requests=[]
    class Opener:
        def open(self,request,timeout):
            requests.append(request)
            return io.BytesIO(b'{"ok":true}')
    client._opener=Opener()
    assert client.get('/execution/state')=={'ok':True}
    assert requests[0].get_method()=='GET'
    assert requests[0].data is None
    assert requests[0].full_url=='http://127.0.0.1:8877/execution/state'
    for route in ('/arm','/disarm','/command','https://external.test','/state?command=stop'):
        with pytest.raises(ValueError):client.get(route)
    assert len(requests)==1
    with pytest.raises(ValueError):_NoRedirect().redirect_request(None,None,None,None,None,None)


def test_summary_percentiles_empty_and_interpolated():
    path=Path(__file__).resolve().parents[1]/'tools/run_gravity_shadow.py'
    spec=importlib.util.spec_from_file_location('shadow_runner_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.distribution([]) is None
    result=module.distribution([4,1,3,2])
    assert result==dict(count=4,p50=2.5,p95=pytest.approx(3.85),p99=pytest.approx(3.97),max=4)


def test_missing_active_goal_field_is_not_explicit_no_goal():
    _,client,_,session=setup()
    del client.control['active_goal_id']
    with pytest.raises(ValueError):session.observe()


def test_runner_requires_explicit_payload_and_absolute_deadline_interrupts_blocking_client():
    path=Path(__file__).resolve().parents[1]/'tools/run_gravity_shadow.py'
    spec=importlib.util.spec_from_file_location('shadow_runner_deadline_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with pytest.raises(ValueError):module.validate_model({'model_verified':False})
    module.validate_model({'model_verified':False,'payload':None})
    _,client,_,session=setup()
    def blocked(route):time.sleep(10)
    client.get=blocked
    started=time.monotonic()
    with pytest.raises(module.ObservationDeadline):
        with module.time_budget(.03):session.observe()
    assert time.monotonic()-started < 2
    assert session.failure=='ObservationDeadline'
