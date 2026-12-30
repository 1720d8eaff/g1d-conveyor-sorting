import pytest

def test_shared_groups_match_board_motor_order():
    from g1_move.joints import UPPER_JOINTS, MOTOR_INDICES, GROUPS
    from g1_move.teleop_board import AXES
    assert UPPER_JOINTS == [a['name'] for a in AXES]
    assert MOTOR_INDICES == {a['name']: a['motor'] for a in AXES}
    assert set(GROUPS) == {'left_arm','right_arm','waist','upper_body'}

from test_teleop_board import board
from uuid import uuid4
import copy

def setup_execution(b):
    from g1_move.joints import UPPER_JOINTS, WAIST_JOINTS
    from g1_move.execution import trajectory_signature
    b.arm({'epoch': b.snapshot()['epoch'], 'physical_ready': True})
    b._mode_thread.join(1)
    b._high_level_released = True
    b._cache._receive_time = 100.
    state = b.execution_state()
    names = list(WAIST_JOINTS)
    model = dict(model_id='test-waist', base_link='root', joint_names=names,
                 joint_limits={n:[-.04,1.] for n in names}, velocity_limits={n:.075 for n in names},
                 measured_required_joints=UPPER_JOINTS,
                 fixed_joint_defaults={n:state['joint_positions'][n] for n in UPPER_JOINTS if n not in names},
                 model_verified=True, tcp_verified=True, station_verified=True)
    b._trajectory.models = {'waist': model}
    scene = dict(frame='root', onsite_verified=True)
    traj = dict(joint_names=names, points=[dict(positions=[0.,0.], time_from_start=0.),dict(positions=[.02,.02],time_from_start=1.)])
    artifact = dict(schema_version=1,plan_id=str(uuid4()),provenance='live',source_state=state,
                    model_id='test-waist',model_snapshot=model,scene=scene,fixed_joints=model['fixed_joint_defaults'],
                    trajectory=traj,checks=dict(passed=True,trajectory_sha256=trajectory_signature(traj)))
    return dict(epoch=b.snapshot()['epoch'],goal_id=str(uuid4()),artifact=artifact,current_scene=scene,reviewed=True)

def test_waist_trajectory_uses_existing_writer_and_cancel_holds(board):
    b,c = board; p=setup_execution(b); writer=b._writer
    assert b.trajectory_submit(p)['state']=='accepted'
    with pytest.raises(ValueError): b.command(dict(action='enable',client_id='other',epoch=p['epoch']))
    c.advance(.1); b.monitor_once()
    assert writer.targets[12] == pytest.approx(.002)
    status=b.trajectory_cancel({'goal_id':p['goal_id']})
    assert status['state']=='canceled' and status['holding'] and not status['control_released']
    c.advance(.1); b.monitor_once()
    assert b._writer is writer and writer.targets[12]==pytest.approx(.002)

@pytest.mark.parametrize('bad',['offline','review','not_arm','stale','start_changed','unverified','order','speed','fixed_changed'])
def test_board_refuses_before_any_update(board,bad):
    b,c=board;p=setup_execution(b)
    if bad=='offline': p['artifact']['provenance']='offline'
    if bad=='review': p['reviewed']=False
    if bad=='not_arm': b._state='DISARMED'
    if bad=='stale': b.age=.5
    if bad=='start_changed': b.q[12]=.03
    if bad=='fixed_changed': b.q[22]=.03
    if bad=='unverified': b._trajectory.models['waist']['model_verified']=False
    if bad=='order': p['artifact']['trajectory']['joint_names'].reverse()
    if bad=='speed': p['artifact']['trajectory']['points'][-1]['time_from_start']=.01
    with pytest.raises(ValueError): b.trajectory_submit(p)
    assert b._writer.writes==[]

def test_board_finishes_command_but_does_not_claim_arrival(board):
    b,c=board;p=setup_execution(b); b.trajectory_submit(p)
    for _ in range(11): c.advance(.1); b.monitor_once()
    s=b.trajectory_status({'goal_id':p['goal_id']})
    assert s['state']=='succeeded' and s['arrival_verified'] is False
    assert b._writer.targets[12]==pytest.approx(.02)


def test_generic_atomic_updates_validate_every_motor_before_mutation():
    from test_command_writer import make_writer
    writer,_,_=make_writer()
    old=writer._send_snapshot
    updates={15:dict(q=.1,tau=0.,expected_kp=old.motor_cmd[15].kp,expected_kd=old.motor_cmd[15].kd),
             16:dict(q=.2,tau=0.,expected_kp=-1,expected_kd=1.)}
    with pytest.raises(ValueError): writer.update_joint_commands(updates)
    assert writer._send_snapshot is old
    updates[16]['expected_kp']=old.motor_cmd[16].kp
    writer.update_joint_commands(updates)
    assert writer._send_snapshot.motor_cmd[15].q==.1
    assert writer._send_snapshot.motor_cmd[16].q==.2
    assert old.motor_cmd[15].q==0.


def test_http_transport_roundtrip_enforces_review_and_keeps_support(board):
    import threading
    from g1_move.teleop_board import make_server
    from g1_move.board_transport import BoardHTTPTransport
    b,c=board;p=setup_execution(b)
    server=make_server(b,'test-token-long-enough',port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    from urllib.request import Request,urlopen
    import json
    class Client:
        def request(self,path,payload=None):
            req=Request('http://127.0.0.1:'+str(server.server_port)+path,
                        data=None if payload is None else json.dumps(payload).encode(),
                        headers={'Authorization':'Bearer test-token-long-enough','Content-Type':'application/json'})
            with urlopen(req,timeout=1) as response: return json.load(response)
    try:
        adapter=BoardHTTPTransport(client=Client(),model=b._trajectory.models['waist'])
        assert adapter.get_state()['measured_joints']==list(b.execution_state()['measured_joints'])
        adapter.prepare_execution(p['artifact'],p['current_scene'],True)
        adapter.get_control()
        adapter.send_trajectory(p['goal_id'],p['artifact']['trajectory'])
        assert adapter.wait_status(p['goal_id'],0)['state']=='accepted'
        assert adapter.cancel(p['goal_id'])['holding'] is True
        assert b._trajectory.active is None
    finally:
        server.shutdown();server.server_close();thread.join()


def test_stale_feedback_during_trajectory_aborts_and_retains_writer(board):
    b,c=board;p=setup_execution(b);b.trajectory_submit(p);writer=b._writer
    b.age=.3;c.advance(.01);b.monitor_once()
    s=b.trajectory_status({'goal_id':p['goal_id']})
    assert s['state']=='aborted' and s['holding'] and not s['control_released']
    assert b._writer is writer and writer.writes==[]


def test_jog_lease_blocks_trajectory_submission(board):
    b,c=board;p=setup_execution(b)
    b.command(dict(action='enable',client_id='other',epoch=p['epoch']))
    p['epoch']=b.snapshot()['epoch']
    with pytest.raises(ValueError,match='owns'): b.trajectory_submit(p)
    assert b._writer.writes==[]


def test_public_execute_traverses_validation_board_and_measured_arrival(board):
    from g1_move.board_transport import BoardHTTPTransport
    b,c=board;p=setup_execution(b)
    class LocalClient:
        def request(self,path,payload=None):
            routes={'/execution/state':b.execution_state,'/execution/control':b.execution_control,
                    '/execution/policy':b.execution_policy,'/trajectory/submit':b.trajectory_submit,
                    '/trajectory/status':b.trajectory_status,'/trajectory/cancel':b.trajectory_cancel}
            return routes[path]() if payload is None else routes[path](payload)
    adapter=BoardHTTPTransport(client=LocalClient(),model=b._trajectory.models['waist'])
    adapter.now=c
    def simulated_tick(dt):
        c.advance(dt)
        b._cache._receive_time=c()
        b.monitor_once()
        for i,q in b._writer.targets.items(): b.q[i]=q
    adapter.sleep=simulated_tick
    result=adapter.execute(p['artifact'],p['current_scene'],reviewed=True)
    assert result['board_success'] and result['arrival_verified']
    assert result['arrival']['fresh_samples']>=5
    assert result['state']=='succeeded'
    assert result['arrival']['model_estimated_tcp'] is None


def test_zero_time_measured_start_different_from_held_target_requires_commissioning(board):
    from g1_move.execution import trajectory_signature
    b,c=board;p=setup_execution(b)
    b.q[12]=.001
    p['artifact']['source_state']=b.execution_state()
    p['artifact']['trajectory']['points'][0]['positions'][0]=.001
    p['artifact']['checks']['trajectory_sha256']=trajectory_signature(p['artifact']['trajectory'])
    with pytest.raises(ValueError,match='commissioning'):
        b.trajectory_submit(p)
    assert b._writer.writes==[]

@pytest.mark.parametrize('payload_id',['empty','loaded'])
def test_trusted_registry_selects_exact_model_for_same_group(board,payload_id):
    b,c=board;p=setup_execution(b)
    empty=copy.deepcopy(b._trajectory.models['waist']);empty.update(model_signature='empty-signature',payload=None)
    loaded=copy.deepcopy(empty);loaded.update(model_signature='loaded-signature',payload={'id':'cube'})
    b._trajectory.models={'waist':{'empty-signature':empty,'loaded-signature':loaded}}
    p['artifact']['model_snapshot']=copy.deepcopy(empty if payload_id=='empty' else loaded)
    assert b.trajectory_submit(p)['state']=='accepted'


def test_trusted_registry_rejects_unknown_payload_even_with_claimed_signature(board):
    b,c=board;p=setup_execution(b)
    model=copy.deepcopy(b._trajectory.models['waist']);model.update(model_signature='known',payload=None)
    b._trajectory.models={'waist':{'known':model}}
    p['artifact']['model_snapshot']=dict(model,payload={'id':'unregistered'})
    with pytest.raises(ValueError,match='trusted'): b.trajectory_submit(p)
    assert b._writer.writes==[]
