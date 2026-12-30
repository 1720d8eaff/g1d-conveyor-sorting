"""Height teaching tests use only local fixtures and fake board/model/stream."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS, UPPER_JOINTS


NAMES = LEFT_JOINTS+WAIST_JOINTS


def module():
    return importlib.import_module('g1_move.conveyor_height_teaching')


class Rig:
    def __init__(self, tmp_path):
        self.root, self.now = tmp_path, 10.
        self.events, self.feedback_stamp = [], 1.
        self.positions = dict.fromkeys(UPPER_JOINTS, 0.)
        self.positions[LEFT_JOINTS[0]] = .8
        self.config = dict(lift_reference_m=.15, lift_reference_source=dict(
            boot_id='boot', current_boot_verified=True, zero_confirmed_this_boot=True,
            kind='column_motion_result_snapshot'))
        (tmp_path/'config').mkdir()
        (tmp_path/'config/hardware.json').write_text(json.dumps(self.config))
        self.run = tmp_path/'prepared'
        self.run.mkdir()
        self.record = dict(completed=True, full_preaction_completed=True,
            holding_observation_pose=True, control_released=False, controller_state='ARMED',
            control_cycle_stop_id='stop0', nominal_joint_positions={n:self.positions[n] for n in NAMES})
        (self.run/'real_first_step.json').write_text(json.dumps(self.record))
        (self.run/'moveit_preaction_plan.json').write_text(json.dumps(dict(measured_state={})))
        self.prepared = dict(self.record, run_dir=str(self.run), stop_id='stop0')
        self.arm = None
        self.speed = 0.
        self.stale = self.frozen_stamp = self.global_stop = False
        self.reach = True
        self.blocked = self.cancel_during_propose = False
        self.finish_complete, self.finish_never = True, False
        self.cancel_during_finish = self.stop_after_start = False
        self.model_cfg = None
        self.close_error = False
        self.start_gate = None
        self.on_stop = None

    def live(self):
        if not self.frozen_stamp:
            self.feedback_stamp += .11
        stream = None if self.arm is None else dict(session_id=self.arm.session_id,
            stream_token='token', joint_names=NAMES, positions=[self.arm.positions[n] for n in NAMES],
            finished=self.arm.finished, completed=self.arm.finished and self.finish_complete,
            active=not self.arm.finished, phase='finished' if self.arm.finished else 'tracking')
        return dict(mode='hardware', hardware_enabled=True, mode_machine=5, mode_pr=0,
            backend_state='DISARMED' if self.global_stop else 'ARMED',
            board_clock_id='boot', backend_instance='instance', feedback_fresh=not self.stale,
            lowstate_age=.001, feedback_received_monotonic_s=self.feedback_stamp,
            holding=not self.global_stop, control_released=self.global_stop,
            command_writer_error=None, active_goal_id='stream' if self.arm and self.arm.active and not self.arm.finished else None,
            continuous_control_available=True, stop_status=dict(request_id='changed' if self.global_stop else 'stop0'),
            positions=deepcopy(self.positions), velocities=dict.fromkeys(UPPER_JOINTS,self.speed), stream=stream)

    def request(self, endpoint, payload=None):
        assert endpoint == '/state/live' and payload is None
        self.events.append('read')
        return self.live()

    def pose(self, root, live, config):
        return dict(frame_id='AGV_link', tcp_link='left_grasp_tcp',
            position_m=[.4, .1, live['positions'][LEFT_JOINTS[0]]],
            rotation=np.eye(3).tolist(), measured_positions=deepcopy(live['positions']))

    def model_factory(self, root, plan, config):
        self.model_cfg = config
        rig = self
        class Model:
            speed_profile = 'legacy'
            def close(self):
                rig.events.append('model_close')
                if rig.close_error:
                    raise RuntimeError('fixture close failure')
            def propose(self, positions, target, rotation, velocity, dt, command, *, captured):
                rig.events.append('propose')
                assert captured is True and .0 < dt <= .2
                np.testing.assert_array_equal(target[:2], [.4, .1])
                np.testing.assert_array_equal(rotation, np.eye(3))
                np.testing.assert_array_equal(velocity, np.zeros(3))
                if rig.cancel_during_propose:
                    rig.teaching.stop()
                if rig.blocked:
                    return dict(blocked=True, report=dict(reason='fixture_blocked'))
                values = dict(command)
                if rig.reach:
                    values[LEFT_JOINTS[0]] = float(target[2])
                return dict(blocked=False, positions=values)
        return Model()

    def arm_factory(self, board, **kwargs):
        rig = self
        class Arm:
            session_id = 'stream'
            finish_timeout_s = .5
            active = finishing = finished = False
            def __init__(self):
                self.positions = {n:rig.positions[n] for n in NAMES}
            def start(self):
                rig.events.append('start')
                self.active = True
                if rig.start_gate:
                    rig.start_gate.wait(2.)
                if rig.stop_after_start:
                    rig.global_stop = True
                return dict(self.positions)
            def update(self, values):
                rig.events.append('update')
                assert not rig.global_stop
                self.positions = dict(values)
                rig.positions.update(values)
            def sync_writer_snapshot(self, stream):
                assert not self.finishing
                rig.events.append('sync')
                self.positions = dict(zip(stream['joint_names'], stream['positions']))
            def finish(self):
                rig.events.append('finish')
                self.finishing, self.finished = True, not rig.finish_never
                if rig.cancel_during_finish:
                    rig.teaching.stop()
            def confirm_finished(self, stream):
                rig.events.append('confirm_finished')
                self.active = self.finishing = False
                return stream['completed']
            def stop(self):
                if rig.on_stop:
                    rig.on_stop()
                rig.events.append('stop')
                self.active = False
        self.arm = Arm()
        return self.arm

    def wait(self, cancel, seconds):
        self.now += seconds
        return cancel.is_set()

    def create(self):
        self.teaching = module().HeightTeaching(self.root, self, lambda:self.prepared,
            model_factory=self.model_factory, arm_factory=self.arm_factory,
            pose_reader=self.pose, clock=lambda:self.now, wait=self.wait)
        return self.teaching

    def finish(self):
        deadline = time.monotonic()+2.
        while self.teaching.is_busy() and time.monotonic()<deadline:
            time.sleep(.001)
        assert not self.teaching.is_busy()
        return self.teaching.snapshot()


def test_snapshot_and_busy_queries_do_not_issue_motion(tmp_path):
    rig = Rig(tmp_path)
    teaching = rig.create()
    assert not teaching.is_busy() and not rig.events
    state = teaching.snapshot()
    assert state['can_adjust'] and state['can_record']
    assert state['current_height_m'] == .8 and state['recorded_height_m'] is None
    assert not state['enabled'] and set(rig.events)=={'read'}


@pytest.mark.parametrize('action,expected', [('up',.805), ('down',.795)])
def test_five_mm_jog_finishes_and_records_actual_writer_without_changing_anchor(tmp_path,action,expected):
    rig = Rig(tmp_path)
    teaching = rig.create()
    assert teaching.start(action)['accepted']
    state = rig.finish()
    assert state['stage']=='held' and state['current_height_m']==pytest.approx(expected)
    assert rig.model_cfg['conveyor_grasp_control_mode']=='fixed'
    assert rig.model_cfg['arm_speed_rad_s']==.1
    assert rig.events.index('start') < rig.events.index('update') < rig.events.index('propose')
    assert rig.events.index('finish') < rig.events.index('confirm_finished')
    assert 'stop' not in rig.events
    saved=json.loads((rig.run/'last_height_teach_hold.json').read_text())
    assert saved['source']=='height_teaching' and saved['target_reached'] is True
    assert saved['preaction_anchor']==rig.record['nominal_joint_positions']
    assert saved['held_joint_positions']==rig.arm.positions
    assert saved['after_pose']['position_m'][2]==pytest.approx(expected)
    assert saved['after_pose']['measured_positions']==rig.positions
    assert json.loads((rig.run/'real_first_step.json').read_text())==rig.record
    assert not (tmp_path/'config/conveyor_taught_height.json').exists()


def test_timeout_finishes_partial_hold_without_claiming_arrival(tmp_path):
    rig=Rig(tmp_path)
    rig.reach=False
    teaching=rig.create()
    teaching.start('down')
    state=rig.finish()
    assert state['stage']=='partial'
    saved=json.loads((rig.run/'last_height_teach_hold.json').read_text())
    assert saved['target_reached'] is False
    assert saved['after_pose']['position_m'][2]==.8
    assert 'finish' in rig.events and 'stop' not in rig.events
    assert 8. <= rig.now-10. < 9.


def test_explicit_record_saves_pose_with_provenance_without_arm_or_hand_commands(tmp_path):
    rig=Rig(tmp_path)
    teaching=rig.create()
    teaching.start('record')
    state=rig.finish()
    assert state['stage']=='recorded' and state['enabled']
    saved=json.loads((tmp_path/'config/conveyor_taught_height.json').read_text())
    assert saved['height_m']==.8 and saved['rotation']==np.eye(3).tolist()
    assert saved['provenance']['source']=='operator_taught_height'
    assert saved['provenance']['boot_id']=='boot'
    assert saved['provenance']['lift_reference_m']==.15
    assert saved['provenance']['measured_joint_positions']==rig.positions
    assert len(list((tmp_path/'runs/height_teaching').glob('*/record.json')))==1
    assert set(rig.events)=={'read'}


@pytest.mark.parametrize('fault', ['stale','frozen_stamp','moving','stopped','missing_velocity'])
def test_record_rejects_stale_repeated_moving_or_stopped_feedback(tmp_path,fault):
    rig=Rig(tmp_path)
    if fault=='moving': rig.speed=.2
    elif fault=='stopped': rig.global_stop=True
    elif fault=='missing_velocity':
        original=rig.live
        def live():
            row=original(); row['velocities'].pop(LEFT_JOINTS[0]); return row
        rig.live=live
    else: setattr(rig,fault,True)
    teaching=rig.create()
    teaching.start('record')
    assert rig.finish()['stage']=='error'
    assert not (tmp_path/'config/conveyor_taught_height.json').exists()
    assert rig.arm is None


def test_cancel_during_model_query_prevents_late_update_and_stops_owned_stream(tmp_path):
    rig=Rig(tmp_path)
    rig.cancel_during_propose=True
    teaching=rig.create()
    teaching.start('up')
    assert rig.finish()['stage']=='cancelled'
    assert rig.events.count('update')==1
    assert 'stop' in rig.events and 'finish' not in rig.events
    assert not (rig.run/'last_height_teach_hold.json').exists()


def test_blocked_model_stops_owned_stream_and_retains_original_record(tmp_path):
    rig=Rig(tmp_path); rig.blocked=True
    teaching=rig.create(); teaching.start('up')
    assert rig.finish()['stage']=='error'
    assert 'stop' in rig.events and 'finish' not in rig.events


@pytest.mark.parametrize('failure', [None,'blocked','cancel_during_propose'])
def test_model_resources_are_closed_after_success_failure_or_cancel(tmp_path,failure):
    rig=Rig(tmp_path)
    if failure: setattr(rig,failure,True)
    teaching=rig.create(); teaching.start('up'); rig.finish()
    assert rig.events.count('model_close')==1


def test_final_stop_check_does_not_replace_proposals_writer_origin(tmp_path):
    rig=Rig(tmp_path); teaching=rig.create(); teaching.start('up')
    assert rig.finish()['stage']=='held'
    proposed=rig.events.index('propose')
    committed=rig.events.index('update',proposed)
    assert 'read' in rig.events[proposed:committed]
    assert 'sync' not in rig.events[proposed:committed]


@pytest.mark.parametrize('blocked', [False,True])
def test_model_cleanup_error_does_not_override_primary_result(tmp_path,blocked):
    rig=Rig(tmp_path); rig.close_error=True; rig.blocked=blocked
    teaching=rig.create(); teaching.start('up')
    result=rig.finish()
    assert result['stage']==('error' if blocked else 'held')
    if blocked: assert 'fixture_blocked' in result['error']
    assert rig.events.count('model_close')==1


def test_busy_rejects_second_action_and_stop_only_sets_cancel(tmp_path):
    rig=Rig(tmp_path); rig.start_gate=threading.Event()
    teaching=rig.create(); teaching.start('up')
    deadline=time.monotonic()+1.
    while 'start' not in rig.events and time.monotonic()<deadline: time.sleep(.001)
    assert teaching.is_busy()
    before_sync = rig.events.count('sync')
    state = teaching.snapshot()
    assert state['available'] and state['current_height_m']==.8
    assert rig.events.count('sync')==before_sync
    assert teaching.start('record')['accepted'] is False
    before=list(rig.events)
    teaching.stop()
    assert rig.events==before
    rig.start_gate.set()
    assert rig.finish()['stage']=='cancelled'


@pytest.mark.parametrize('fault', ['finish_never','finish_incomplete','cancel_during_finish'])
def test_finish_requires_matching_successful_completion_before_saving(tmp_path,fault):
    rig=Rig(tmp_path)
    if fault=='finish_incomplete': rig.finish_complete=False
    else: setattr(rig,fault,True)
    teaching=rig.create(); teaching.start('up')
    state=rig.finish()
    assert state['stage'] in ('error','cancelled')
    assert 'stop' in rig.events
    assert not (rig.run/'last_height_teach_hold.json').exists()


def test_external_stop_during_start_is_checked_before_initial_packet(tmp_path):
    rig=Rig(tmp_path); rig.stop_after_start=True
    teaching=rig.create(); teaching.start('up')
    assert rig.finish()['stage']=='error'
    assert 'update' not in rig.events and 'stop' in rig.events


def test_disable_preserves_record_but_turns_it_off_without_reading_or_moving_board(tmp_path):
    rig=Rig(tmp_path); teaching=rig.create()
    path=tmp_path/'config/conveyor_taught_height.json'
    path.write_text(json.dumps(dict(schema_version=1,enabled=True,height_m=.83)))
    teaching.start('disable'); rig.finish()
    assert json.loads(path.read_text())['enabled'] is False
    assert json.loads(path.read_text())['height_m']==.83
    assert rig.arm is None


def test_pure_fk_uses_boot_bound_lift_reference_not_raw_feedback_zero(tmp_path):
    rig=Rig(tmp_path)
    urdf=tmp_path.parent/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    urdf.parent.mkdir(parents=True,exist_ok=True)
    urdf.write_text('''<robot name="fixture">
      <joint name="LZ_mt_Joint" type="prismatic"><parent link="AGV_link"/><child link="column1"/><axis xyz="0 0 1"/><limit lower="0" upper=".25"/></joint>
      <joint name="LZ_it_Joint" type="prismatic"><parent link="column1"/><child link="column2"/><axis xyz="0 0 1"/><limit lower="0" upper=".25"/></joint>
      <joint name="tcp" type="fixed"><parent link="column2"/><child link="left_grasp_tcp"/><origin xyz=".2 .1 .5"/></joint>
      </robot>''')
    live=rig.live(); live['positions'].update(LZ_mt_Joint=0.,LZ_it_Joint=0.)
    before=deepcopy(live)
    pose=module().read_only_tcp_pose(tmp_path,live,rig.config)
    np.testing.assert_allclose(pose['position_m'],[.2,.1,.65])
    assert live==before
    live['board_clock_id']='other-boot'
    with pytest.raises(ValueError,match='启动|boot'):
        module().read_only_tcp_pose(tmp_path,live,rig.config)


def test_link_fk_uses_measured_waist_tilt_and_preserves_tcp_contract(tmp_path):
    rig=Rig(tmp_path)
    urdf=tmp_path.parent/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    urdf.parent.mkdir(parents=True,exist_ok=True)
    urdf.write_text('''<robot name="fixture">
      <joint name="LZ_mt_Joint" type="prismatic"><parent link="AGV_link"/><child link="column1"/><axis xyz="0 0 1"/><limit lower="0" upper=".25"/></joint>
      <joint name="LZ_it_Joint" type="prismatic"><parent link="column1"/><child link="column2"/><axis xyz="0 0 1"/><limit lower="0" upper=".25"/></joint>
      <joint name="Yaw_Joint" type="revolute"><parent link="column2"/><child link="waist"/><origin xyz="0 0 .5"/><axis xyz="0 1 0"/><limit lower="-1" upper="1"/></joint>
      <joint name="torso_Joint" type="revolute"><parent link="waist"/><child link="torso_link"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>
      <joint name="tcp" type="fixed"><parent link="torso_link"/><child link="left_grasp_tcp"/><origin xyz=".2 0 0"/></joint>
      </robot>''')
    live=rig.live()
    live['positions'].update(Yaw_Joint=np.pi/6., torso_Joint=np.pi/2.,
                             LZ_mt_Joint=0., LZ_it_Joint=0.)
    before=deepcopy(live)
    torso=module().read_only_link_pose(tmp_path,live,rig.config,'torso_link')
    expected_rotation=np.array([[0., -np.sqrt(3.)/2., .5], [1., 0., 0.],
                                [0., .5, np.sqrt(3.)/2.]])
    assert torso['frame_id']=='AGV_link' and torso['link']=='torso_link'
    np.testing.assert_allclose(torso['position_m'],[0.,0.,.65])
    np.testing.assert_allclose(torso['rotation'],expected_rotation,atol=1e-15)
    # A torso-frame depth change has horizontal base-frame motion when tilted.
    np.testing.assert_allclose(np.asarray(torso['rotation'])@[0.,0.,.1],
                               [.05,0.,np.sqrt(3.)*.05],atol=1e-15)
    tcp=module().read_only_tcp_pose(tmp_path,live,rig.config)
    assert set(tcp)=={'frame_id','tcp_link','position_m','rotation',
                     'measured_positions','lift_reference_m','urdf_path'}
    assert tcp['tcp_link']=='left_grasp_tcp'
    np.testing.assert_allclose(tcp['position_m'],[0.,.2,.65],atol=1e-15)
    np.testing.assert_allclose(tcp['rotation'],expected_rotation,atol=1e-15)
    assert tcp['measured_positions']=={name:before['positions'][name] for name in UPPER_JOINTS}
    assert tcp['lift_reference_m']==.15 and tcp['urdf_path']==str(urdf)
    assert live==before
    live['board_clock_id']='another-boot'
    with pytest.raises(ValueError,match='启动|boot'):
        module().read_only_link_pose(tmp_path,live,rig.config,'torso_link')


def test_snapshot_keeps_original_error_and_shows_fresh_tcp_in_recovery(tmp_path):
    rig=Rig(tmp_path); rig.blocked=True
    teaching=rig.create(); teaching.start('up'); rig.finish()
    original=rig.live
    def recovering():
        row=original(); row['backend_state']='RECOVERY_REQUIRED'; return row
    rig.live=recovering
    state=teaching.snapshot()
    assert 'fixture_blocked' in state['error']
    assert 'backend_state' in state['readiness_error']
    assert state['available'] and state['current_height_m']==.8
    assert not state['can_adjust'] and not state['can_record']
    teaching.start('up'); rig.finish()
    assert rig.events.count('start')==1


@pytest.mark.parametrize('field,value,label', [
    ('backend_state','RECOVERY_REQUIRED','backend_state'),
    ('active_goal_id','other-stream','active_goal_id'),
    ('mode_machine',4,'mode_machine'), ('feedback_fresh',False,'feedback_fresh'),
    ('stop_status',{'request_id':'other'},'stop_id'),
])
def test_readiness_names_the_rejected_field(tmp_path,field,value,label):
    rig=Rig(tmp_path); original=rig.live
    def changed():
        row=original(); row[field]=value; return row
    rig.live=changed
    teaching=rig.create(); teaching.start('record')
    assert label in rig.finish()['error']
    assert rig.arm is None


def test_failure_evidence_is_saved_before_stop_and_cleanup_cannot_replace_it(tmp_path):
    rig=Rig(tmp_path); rig.blocked=True
    captured=[]
    def on_stop():
        paths=list((tmp_path/'runs/height_teaching').glob('*/result.json'))
        assert len(paths)==1
        captured.append(paths[0].read_text())
        rig.global_stop=True
    rig.on_stop=on_stop
    teaching=rig.create(); teaching.start('up'); state=rig.finish()
    assert len(captured)==1
    evidence=json.loads(captured[0])
    assert evidence['status']=='error' and 'fixture_blocked' in evidence['error']
    assert evidence['phase']=='propose' and evidence['step']==1
    assert evidence['before_pose']['position_m'][2]==.8
    assert evidence['target_pose']['position_m'][2]==pytest.approx(.805)
    assert evidence['last_live']['backend_state']=='ARMED'
    path=list((tmp_path/'runs/height_teaching').glob('*/result.json'))[0]
    assert path.read_text()==captured[0]
    cleanup=json.loads((path.parent/'cleanup.json').read_text())
    assert cleanup['live']['backend_state']=='DISARMED'
    assert 'stream_token' not in captured[0] and 'stream_token' not in json.dumps(cleanup)
    assert 'fixture_blocked' in state['error']


def test_each_action_keeps_an_independent_result(tmp_path):
    rig=Rig(tmp_path); teaching=rig.create()
    teaching.start('up'); rig.finish()
    teaching.start('down'); rig.finish()
    teaching.start('disable'); rig.finish()
    rows=[json.loads(path.read_text()) for path in (tmp_path/'runs/height_teaching').glob('*/result.json')]
    assert len(rows)==3 and {row['action'] for row in rows}=={'up','down','disable'}
    assert all(row['status'] in ('held','disabled') for row in rows)


def test_fresh_height_remains_visible_without_prepared_and_commands_stay_disabled(tmp_path):
    rig=Rig(tmp_path); teaching=rig.create()
    teaching.prepared_provider=lambda:None
    state=teaching.snapshot()
    assert state['available'] and state['current_height_m']==.8
    assert not state['can_adjust'] and not state['can_record']
    assert state['readiness_error']


@pytest.mark.parametrize('field', ['hardware_enabled','feedback_fresh','holding'])
def test_diagnostics_do_not_relax_exact_boolean_execution_gates(tmp_path,field):
    rig=Rig(tmp_path); original=rig.live
    def invalid():
        row=original(); row[field]=1; return row
    rig.live=invalid
    teaching=rig.create(); teaching.start('record')
    result=rig.finish()
    assert result['stage']=='error' and field in result['error']


def test_nonfinite_bad_feedback_is_preserved_as_diagnostic_text(tmp_path):
    rig=Rig(tmp_path); rig.positions[LEFT_JOINTS[0]]=float('nan')
    teaching=rig.create(); teaching.start('record'); rig.finish()
    paths=list((tmp_path/'runs/height_teaching').glob('*/result.json'))
    assert len(paths)==1
    record=json.loads(paths[0].read_text())
    assert record['last_live']['positions'][LEFT_JOINTS[0]]=='nan'
