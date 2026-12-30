"""Run the real coordinator against fake devices; no network or robot motion."""
import importlib.util
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS
from g1_move.conveyor_dynamic_vision import LatestVision as ProtocolVision, error_packet as protocol_error_packet
from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy as RealDynamicGraspPolicy


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('global_runtime_under_test',
        Path(__file__).resolve().parents[1]/'tools/run_conveyor_dynamic_grasp.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    sim_stub = ModuleType('g1_move.conveyor_sim')
    sim_stub._quat_rotation = lambda _q: np.eye(3)
    sim_stub._rotation_error = lambda *_args: np.zeros(3)
    monkeypatch.setitem(sys.modules, sim_stub.__name__, sim_stub)
    planner_spec = importlib.util.spec_from_file_location('g1_move._runtime_test_planner',
        Path(__file__).resolve().parents[1]/'src/g1_move/conveyor_grasp_planner.py')
    planner_module = importlib.util.module_from_spec(planner_spec)
    planner_spec.loader.exec_module(planner_module)
    JointPathFollower = planner_module.JointPathFollower
    point = np.array([.4, .1, .2])
    zero = {name: 0. for name in LEFT_JOINTS+RIGHT_JOINTS+WAIST_JOINTS}
    ctx = SimpleNamespace(events=[], reads=0, frame=0, planned=False, mode='normal',
                          command=zero.copy(), active=False, finished=False, policy=None, history_available=True,
                          velocity=np.zeros(3), local_rotations=[], max_reads=20)

    class Board:
        def __init__(self, _url, _token, timeout):
            self.timeout = timeout
        def request(self, path, payload=None):
            if path == '/conveyor/stop':
                ctx.events.append(('stop', ctx.reads))
                ctx.active = False
                return {'accepted': True}
            assert path == '/state/live' and payload is None
            ctx.reads += 1
            if ctx.reads > ctx.max_reads:
                raise AssertionError('Coordinator did not finish its bounded fake trial')
            ctx.events.append(('state', ctx.reads))
            return dict(positions=ctx.command.copy(), backend_state='ARMED',
                        feedback_fresh=not (ctx.mode == 'stale_state' and ctx.planned),
                        control_released=False, command_writer_error=None,
                        active_goal_id='stream' if ctx.active and not ctx.finished else None,
                        stop_status={'request_id': 'cycle'}, sample_monotonic=ctx.reads*.1,
                        board_clock_id='boot', continuous_control_available=True,
                        waist_feedback_history_available=ctx.history_available,
                        waist_feedback_history=[dict(received_monotonic_s=stamp,
                            positions={n: float(ctx.command[n]) for n in WAIST_JOINTS})
                            for stamp in ([.1] if ctx.mode == 'pose_pending' and ctx.reads == 2
                                          else [(ctx.reads-1)*.1, ctx.reads*.1])],
                        stream=dict(session_id='stream', stream_token='token', finished=ctx.finished, completed=True,
                                    joint_names=LEFT_JOINTS+WAIST_JOINTS,
                                    positions=[ctx.command[n] for n in LEFT_JOINTS+WAIST_JOINTS]))

    class Vision:
        def __init__(self, *, object_color='yellow'):
            self.object_color = object_color
        def start(self):
            ctx.events.append(('vision_start', ctx.reads))
        def read_latest(self):
            seq = 2 if ctx.mode in ('same_frame', 'pose_pending') and ctx.reads == 3 else ctx.reads
            ctx.frame = seq
            ctx.events.append(('vision', seq))
            moved = ((ctx.planned and ctx.mode in ('moved', 'filtered_move'))
                     or (ctx.active and ctx.mode == 'move_during_follow'))
            center = point+([.02, 0., 0.] if moved else [0., 0., 0.])
            return dict(metadata=dict(seq=seq, board_received_monotonic_s=seq*.1),
                        measurement=dict(center=center, object_color='yellow'))
        def set_lifting(self, enabled):
            ctx.events.append(('lifting_vision', enabled))
        def close(self):
            ctx.events.append(('vision_close', ctx.reads))

    class Tracker:
        def __init__(self, *_args, **_kwargs):
            self.offset = np.zeros(3)
            self.center = point.copy()
            self.last_observation = self.last_motion_observation = None
            self.history = SimpleNamespace(last_observed_timestamp_s=None)
        def observe(self, measurement, metadata, **_kwargs):
            ctx.events.append(('accepted_frame', metadata['seq'], ctx.reads))
            center = measurement['center']
            self.last_observation = dict(position_m=center.tolist(),
                timestamp_s=metadata['board_received_monotonic_s'], sample_id=str(metadata['seq']),
                seq=metadata['seq'])
            if ctx.mode not in ('filtered_move', 'move_during_follow'):
                self.center = center.copy()
            self.last_motion_observation = self.last_observation
        def predict(self, _stamp, **_kwargs):
            if self.last_observation is None:
                return dict(ready=False, reason='no_observation')
            return dict(ready=True, tcp_m=self.center+self.offset, velocity_m_s=ctx.velocity, age_s=0.)

    class Hand:
        def __init__(self, **_kwargs):
            pass
        def start(self):
            ctx.events.append(('hand_start', ctx.reads))
        def read_latest(self):
            ctx.events.append(('hand', ctx.reads))
            return dict(ready=True, command_acks={1: {'status': 'controller_ack'},
                                                99: {'status': 'published'}})
        def preopen(self, _width):
            ctx.events.append(('preopen', ctx.reads))
            return 1
        def close(self):
            ctx.events.append(('hand_close', ctx.reads))
            return 2
        def stop(self):
            ctx.events.append(('hand_stop', ctx.reads))
            return 99
        def close_transport(self):
            ctx.events.append(('hand_transport_close', ctx.reads))

    class Arm:
        def __init__(self, _board, *, speed_profile):
            assert speed_profile == 'simulation_aligned'
            self.active = False
            self.finishing = False
            self.finish_timeout_s = 3.5
            self.session_id = 'stream'
            self.positions = zero.copy()
        def start(self):
            ctx.events.append(('arm_start', ctx.reads, ctx.frame))
            ctx.active = self.active = True
        def update(self, positions):
            ctx.events.append(('arm_update', ctx.reads))
            self.positions = ctx.command = positions.copy()
        def sync_writer_snapshot(self, stream):
            ctx.events.append(('writer_sync', ctx.reads))
            self.positions.update(zip(stream['joint_names'], stream['positions']))
        def finish(self):
            ctx.events.append(('arm_finish', ctx.reads))
            self.finishing = True
            ctx.finished = True
        def confirm_finished(self, _state):
            ctx.active = self.active = False
            return True

    class Model:
        def __init__(self, _root, _prepared, config):
            self.joint_names = LEFT_JOINTS+(['torso_Joint'] if config['conveyor_grasp_control_mode'] == 'coordinated' else [])
            self.arm_speed, self.waist_speed = .15, .075
            self.speed_profile = 'simulation_aligned'
            self._torso_chain = []
            self._tcp_chain = []
            ctx.joint_names = self.joint_names
        def _fk(self, *_args):
            return np.eye(4)
        def _resolve(self, positions):
            return positions.copy()
        def observe(self, _positions):
            return dict(T_base_torso=np.eye(4), position_m=point+[0., 0., .04], rotation=np.eye(3))
        def propose_joint_step(self, _positions, waypoint, _dt, command):
            ctx.events.append(('joint_step', ctx.reads))
            return dict(blocked=False, positions={**command, **dict(zip(self.joint_names, waypoint))})
        def propose(self, _positions, _point, _rotation, _velocity, _dt, command, **_kwargs):
            ctx.events.append(('local_servo', ctx.policy.stage))
            ctx.local_rotations.append(np.asarray(_rotation).copy())
            return dict(blocked=False, positions=command.copy(), report={'reason': 'accepted'})
        def set_hand_closure(self, _fraction):
            pass
        def close(self):
            ctx.events.append(('model_close', ctx.reads))

    class Planner:
        def __init__(self, _model):
            pass
        def plan(self, *_args):
            ctx.events.append(('plan', ctx.reads, ctx.frame))
            ctx.planned = True
            if ctx.mode == 'planning_reject':
                return dict(status='search_exhausted', elapsed_s=.5, attempts=[], reason='bounded search')
            if ctx.mode == 'cancel':
                raise KeyboardInterrupt('cancel while planning')
            return dict(status='planned', elapsed_s=.5, attempts=[], candidate_id='test_candidate',
                        target_position_m=point.tolist(), target_rotation=np.eye(3).tolist(),
                        joint_names=ctx.joint_names,
                        approach_joint_path=[[0.]*len(ctx.joint_names), [.02]*len(ctx.joint_names)])

    class Policy:
        def __init__(self):
            self.stage, self.index = 'approaching', 0
            self.config = SimpleNamespace(period_s=.05)
            ctx.policy = self
        def pause_approach(self, *_args):
            assert self.stage == 'approaching'
            ctx.events.append(('policy_pause', ctx.reads))
        def step(self, *_args, **_kwargs):
            self.stage = ['descending', 'closing', 'lifting', 'holding', 'completed'][self.index]
            self.index += 1
            ctx.events.append(('policy', self.stage))
            return dict(position_m=point, velocity_m_s=np.zeros(3), close_now=self.stage == 'closing',
                        physical_grasp_verified=False)

    class Closure:
        def __init__(self, *_args):
            pass
        def update(self, _state):
            return {'ready': True}

    replacements = {
        'hardware_control': dict(BoardHTTPClient=Board),
        'conveyor_dynamic_grasp': dict(DynamicGraspPolicy=Policy, MovingGraspTarget=Tracker, ClosureProgress=Closure),
        'conveyor_dynamic_model': dict(DynamicRobotModel=Model),
        'conveyor_dynamic_vision': dict(LatestVision=Vision),
        'conveyor_real_hand': dict(RealHandStream=Hand, DEFAULT_SOCKET='unused', DEFAULT_HOST='unused'),
        'conveyor_stream_client': dict(ContinuousArmSession=Arm),
        'conveyor_grasp_planner': dict(GraspStagePlanner=Planner, JointPathFollower=JointPathFollower,
            mapped_candidates=lambda *_args: [dict(id=0, position_m=point.copy(), rotation=np.eye(3))]),
        'conveyor_sim': dict(_quat_rotation=lambda _q: np.eye(3), _rotation_error=lambda *_args: np.zeros(3)),
    }
    for name, attributes in replacements.items():
        module = ModuleType('g1_move.'+name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    target = dict(request_path='request.json', tcp_target_torso=dict(position_m=point.tolist(),
        quaternion_xyzw=[0., 0., 0., 1.]), source_session='camera', object_width_m=.04)
    records = {'target.json': target,
               'request.json': dict(T_torso_camera=np.eye(4).tolist(), camera_serial='serial',
                                    observed_object_center_camera_m=point.tolist(),
                                    object_color='yellow', color='yellow'),
               'hardware.json': dict(forwarded_url='unused', token_file='unused',
                                     lift_reference_source={'boot_id': 'boot'}),
               'conveyor_legacy_hand.json': {'commands': {
                   'PREOPEN': {'six_channel_values': [1]*6}, 'CLOSE': {'six_channel_values': [0]*6}}}}
    monkeypatch.setattr(runner, 'load', lambda path: records[Path(path).name])
    original = SimpleNamespace(target_binding=lambda value: value,
        load_prepared=lambda _path: (dict(control_cycle_stop_id='cycle', nominal_joint_positions=zero.copy()), {}, None))
    fake_spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _module: None))
    monkeypatch.setattr(runner, 'importlib', SimpleNamespace(util=SimpleNamespace(
        spec_from_file_location=lambda *_args: fake_spec, module_from_spec=lambda _spec: original)))
    monkeypatch.setattr(runner, 'time', SimpleNamespace(monotonic=time.monotonic, time=time.time,
                                                      sleep=lambda _duration: None))
    args = SimpleNamespace(target=Path('target.json'), prepared_run=Path('prepared'), run=tmp_path)
    return runner, args, ctx


def test_reloads_all_feedback_after_planning_then_resumes_local_grasp_policy(runtime):
    runner, args, ctx = runtime
    result = runner.run(args)
    start = next(event for event in ctx.events if event[0] == 'arm_start')
    assert start == ('arm_start', 3, 3)
    plan_index = next(i for i, event in enumerate(ctx.events) if event[0] == 'plan')
    start_index = ctx.events.index(start)
    assert {event[0] for event in ctx.events[plan_index+1:start_index]} >= {'state', 'vision', 'hand'}
    assert [event[1] for event in ctx.events if event[0] == 'policy'] == [
        'descending', 'closing', 'lifting', 'holding', 'completed']
    first_update = next(i for i, event in enumerate(ctx.events) if event[0] == 'arm_update')
    first_policy = next(i for i, event in enumerate(ctx.events) if event[0] == 'policy')
    assert first_update < first_policy
    assert sum(event[0] == 'hand_close' for event in ctx.events) == 1
    assert ('lifting_vision', True) in ctx.events
    assert result['completed'] and not result['physical_grasp_verified']
    assert result['waist_mode'] == 'coordinated'
    assert result['controlled_joint_names'] == LEFT_JOINTS+['torso_Joint']
    assert ctx.command['torso_Joint'] == pytest.approx(.02)


@pytest.mark.parametrize('small_shift', [False, True])
def test_manual_zero_continues_checked_approach_through_partial_observation(runtime, monkeypatch, small_shift):
    runner, args, ctx = runtime
    args.target_motion = Path('static_motion.json')
    original_load = runner.load
    monkeypatch.setattr(runner, 'load', lambda path: dict(mode='manual', manual_speed_cm_s=0.)
        if Path(path).name == 'static_motion.json' else original_load(path))
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    original_read, original_observe, original_predict = vision.read_latest, tracker.observe, tracker.predict
    def read(self):
        packet = original_read(self)
        if ctx.active:
            if small_shift:
                packet['measurement']['center'][0] += .013
            else:
                packet['measurement'].update(status='not_ready', reason='partial_occlusion')
        return packet
    def observe(self, measurement, *a, **kw):
        if measurement.get('status') == 'not_ready':
            return False
        return original_observe(self, measurement, *a, **kw)
    def predict(self, stamp, **kw):
        if ctx.active:
            assert kw.get('allow_occlusion') is True
        result = original_predict(self, stamp, **kw)
        if self.last_observation and stamp-self.last_observation['timestamp_s'] > .5 and not kw.get('allow_occlusion'):
            return dict(ready=False, reason='fresh_target_required_before_final_approach')
        return result
    monkeypatch.setattr(vision, 'read_latest', read)
    monkeypatch.setattr(tracker, 'observe', observe)
    monkeypatch.setattr(tracker, 'predict', predict)
    assert runner.run(args)['completed']
    assert sum(event[0] == 'hand_close' for event in ctx.events) == 1
    assert not any(event[0] == 'stop' for event in ctx.events)


def test_static_final_grasp_keeps_planned_center_when_hand_fragments_observation(runtime, monkeypatch):
    runner, args, ctx = runtime
    args.target_motion = Path('static_motion.json')
    original_load = runner.load
    monkeypatch.setattr(runner, 'load', lambda path: dict(mode='manual', manual_speed_cm_s=0.)
        if Path(path).name == 'static_motion.json' else original_load(path))
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    policy = sys.modules['g1_move.conveyor_dynamic_grasp'].DynamicGraspPolicy
    original_read, original_step = vision.read_latest, policy.step
    targets = []
    def read(self):
        packet = original_read(self)
        if ctx.policy.stage in ('descending', 'closing'):
            packet['measurement']['center'] += [.04, -.03, .01]
        return packet
    def step(self, now, tcp, rotation, target, **kwargs):
        targets.append(np.asarray(target['tcp_m']).copy())
        return original_step(self, now, tcp, rotation, target, **kwargs)
    monkeypatch.setattr(vision, 'read_latest', read)
    monkeypatch.setattr(policy, 'step', step)
    assert runner.run(args)['completed']
    assert all(np.allclose(point, [.4, .1, .2]) for point in targets)


def test_static_final_reference_cannot_be_refreshed_by_new_fragment(runtime):
    runner, _, _ = runtime
    reference = dict(tcp_m=[.4, .1, .2], center_m=[.4, .1, .22], confirmed_at_s=1., source_seq=3)
    fragment = dict(ready=True, age_s=.01, tcp_m=np.array([.45, .1, .2]))
    held = runner.stationary_final_estimate(fragment, reference, 20.9, 20.)
    assert held['ready'] and held['age_s'] == pytest.approx(19.9)
    np.testing.assert_allclose(held['tcp_m'], reference['tcp_m'])
    assert not runner.stationary_final_estimate(fragment, reference, 21.1, 20.)['ready']
    assert reference['confirmed_at_s'] == 1.


def test_moving_candidate_direction_reaches_servo_after_fresh_feedback(runtime, monkeypatch):
    runner, args, ctx = runtime
    ctx.velocity = np.array([0., -.02, 0.])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    planner = sys.modules['g1_move.conveyor_grasp_planner']
    monkeypatch.setattr(planner, 'mapped_candidates', lambda *_: [
        dict(id=17, position_m=np.array([.4, .1, .2]), rotation=rotation)])
    result = runner.run(args)
    assert not any(event[0] == 'plan' for event in ctx.events)
    assert next(event for event in ctx.events if event[0] == 'arm_start') == ('arm_start', 3, 3)
    assert result['selected_candidate_id'] == 17
    assert result['completed'] and not result['physical_grasp_verified']
    assert all(np.allclose(value, rotation) for value in ctx.local_rotations)


def test_moving_preview_tries_alternative_pose_without_detaching_its_position(runtime):
    runner, _args, _ctx = runtime
    calls = []
    rotation = np.diag([-1., -1., 1.])
    def propose(_q, point, direction, _v, _dt, _command):
        calls.append((point.copy(), direction.copy()))
        return dict(blocked=len(calls) == 1, report={'reason': 'preview'})
    candidates = [dict(id=1, position_m=np.array([.4, .1, .2]), rotation=np.eye(3)),
                  dict(id=2, position_m=np.array([.42, .12, .21]), rotation=rotation)]
    selected, attempts = runner.preview_moving_candidates(SimpleNamespace(propose=propose),
        {}, {}, candidates, np.array([0., -.01, 0.]), np.array([0., -.02, 0.]))
    assert selected['id'] == 2 and len(attempts) == 2
    assert np.allclose(selected['position_m'], [.42, .11, .21])
    assert np.allclose(calls[-1][0], [.42, .11, .25])
    assert np.allclose(calls[-1][1], rotation)


def test_explicit_fixed_mode_preserves_waist_and_uses_same_camera_pipeline(runtime):
    runner, args, ctx = runtime
    args.control_mode = 'fixed'
    result = runner.run(args)
    assert result['completed'] and result['waist_mode'] == 'fixed'
    assert ctx.command['torso_Joint'] == 0.
    assert result['controlled_joint_names'] == LEFT_JOINTS


def test_old_backend_does_not_silently_turn_coordinated_request_into_fixed(runtime):
    runner, args, ctx = runtime
    ctx.history_available = False
    with pytest.raises(RuntimeError, match='同帧腰部反馈接口'):
        runner.run(args)
    assert not any(event[0] in ('arm_start', 'arm_update', 'hand_start') for event in ctx.events)


def test_unpaired_camera_frame_can_be_matched_on_next_state_snapshot(runtime):
    runner, args, ctx = runtime
    ctx.mode = 'pose_pending'
    result = runner.run(args)
    assert result['completed']
    assert ('accepted_frame', 2, 3) in ctx.events
    assert ('accepted_frame', 2, 2) not in ctx.events
    assert next(event for event in ctx.events if event[0] == 'arm_start') == ('arm_start', 4, 4)


def test_held_waist_can_settle_original_command_without_sliding_reference(runtime):
    runner, _args, _ctx = runtime
    frozen = {n: 0. for n in LEFT_JOINTS+RIGHT_JOINTS+WAIST_JOINTS}
    frozen['torso_Joint'] = .97
    nominal = {**frozen, 'torso_Joint': 1.002}
    record = dict(control_cycle_stop_id='cycle', nominal_joint_positions=nominal)
    live = dict(backend_state='ARMED', feedback_fresh=True, positions=nominal,
                stop_status={'request_id': 'cycle'})
    runner.check_live(live, record, frozen, control_mode='fixed')
    live['positions'] = {**nominal, 'torso_Joint': 1.02}
    with pytest.raises(RuntimeError, match='torso_Joint 偏差 0.0180 rad'):
        runner.check_live(live, record, frozen, control_mode='fixed')
    runner.check_live(live, record, frozen, control_mode='coordinated')


def test_one_small_right_arm_feedback_spike_requires_fresh_confirmation(runtime):
    runner, _args, _ctx = runtime
    frozen = {n: 0. for n in LEFT_JOINTS+RIGHT_JOINTS+WAIST_JOINTS}
    record = dict(control_cycle_stop_id='cycle')
    def live(stamp, roll):
        return dict(backend_state='ARMED', feedback_fresh=True,
                    positions={**frozen, 'right_shoulder_roll_joint': roll},
                    stop_status={'request_id': 'cycle'}, sample_monotonic=stamp)
    class Reader:
        def __init__(self, samples):
            self.samples, self.count = iter(samples), 0
        def read(self, phase, *, motion_active):
            assert phase == 'approaching' and motion_active
            self.count += 1
            return next(self.samples)
    reader = Reader([live(1.01, 0.)])
    assert runner.check_live(live(1., .0081), record, frozen)['right_shoulder_roll_joint'] == .0081
    confirmed, positions, diagnostic = runner.check_live_with_right_recheck(
        live(1., .0124), reader, 'approaching', record, frozen,
        sleep=lambda _seconds: None)
    assert confirmed['sample_monotonic'] == 1.01
    assert positions['right_shoulder_roll_joint'] == 0.
    assert diagnostic['joint'] == 'right_shoulder_roll_joint'
    assert reader.count == 1
    persistent = Reader([live(1.01, .0124), live(1.02, .0124)])
    with pytest.raises(runner.HeldJointDrift, match='right_shoulder_roll_joint'):
        runner.check_live_with_right_recheck(live(1., .0124), persistent,
            'approaching', record, frozen, sleep=lambda _seconds: None)
    assert persistent.count == 2
    too_large = Reader([])
    with pytest.raises(runner.HeldJointDrift):
        runner.check_live_with_right_recheck(live(1., .017), too_large,
            'approaching', record, frozen, sleep=lambda _seconds: None)
    assert too_large.count == 0


def test_recorded_passive_right_pitch_drift_does_not_abort_left_grasp(runtime):
    runner, _args, _ctx = runtime
    frozen = {n: 0. for n in LEFT_JOINTS+RIGHT_JOINTS+WAIST_JOINTS}
    record = dict(control_cycle_stop_id='cycle')
    def live(pitch):
        return dict(backend_state='ARMED', feedback_fresh=True,
                    positions={**frozen, 'right_shoulder_pitch_joint': pitch},
                    stop_status={'request_id': 'cycle'})
    assert runner.check_live(live(-.008329041), record, frozen)['right_shoulder_pitch_joint'] == -.008329041
    with pytest.raises(runner.HeldJointDrift, match='right_shoulder_pitch_joint'):
        runner.check_live(live(-.0201), record, frozen)
    with pytest.raises(runner.HeldJointDrift, match='right_shoulder_roll_joint'):
        changed = live(-.008329041)
        changed['positions']['right_shoulder_roll_joint'] = .0121
        runner.check_live(changed, record, frozen)


def test_same_camera_frame_after_planning_cannot_start_arm(runtime):
    runner, args, ctx = runtime
    ctx.mode = 'same_frame'
    runner.run(args)
    assert next(event for event in ctx.events if event[0] == 'arm_start') == ('arm_start', 4, 4)
    assert sum(event[0] == 'plan' for event in ctx.events) == 1


@pytest.mark.parametrize('mode', ['moved', 'filtered_move'])
def test_centimeter_target_displacement_blocks_start_even_if_fit_rejects_it(runtime, mode):
    runner, args, ctx = runtime
    ctx.mode = mode
    with pytest.raises(RuntimeError, match='1 厘米'):
        runner.run(args)
    assert not any(event[0] == 'arm_start' for event in ctx.events)
    assert sum(event[0] == 'stop' for event in ctx.events) == 1


def test_stale_postplanning_robot_feedback_blocks_start(runtime):
    runner, args, ctx = runtime
    ctx.mode = 'stale_state'
    with pytest.raises(RuntimeError, match='反馈失效'):
        runner.run(args)
    assert not any(event[0] == 'arm_start' for event in ctx.events)
    assert sum(event[0] == 'stop' for event in ctx.events) == 1


def test_one_raw_centroid_jump_holds_then_resumes_same_path(runtime, monkeypatch):
    import json
    runner, args, ctx = runtime
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    observe = tracker.observe
    def jumping_centroid(self, *a, **kw):
        result = observe(self, *a, **kw)
        if ctx.active and ctx.reads == 4:
            self.last_observation['position_m'][0] += .02
        return result
    monkeypatch.setattr(tracker, 'observe', jumping_centroid)
    assert runner.run(args)['completed']
    assert sum(event[0] == 'arm_start' for event in ctx.events) == 1
    assert sum(event[0] == 'plan' for event in ctx.events) == 1
    assert ('joint_step', 4) not in ctx.events
    assert not any(event[0] == 'stop' for event in ctx.events)
    rows = [json.loads(line) for line in (args.run/'dynamic_events.jsonl').read_text().splitlines()]
    hold = next(row for row in rows if row['event'] == 'global_approach_wait')
    assert hold['reason'] == 'target_shift_from_planned_anchor'
    assert hold['target_check']['raw_displacement_m'] == pytest.approx(.02)
    assert hold['target_check']['frame_id'] == 'AGV_link'


def test_raw_target_recovers_before_prediction_then_resumes_same_path(runtime, monkeypatch):
    import json
    runner, args, ctx = runtime
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    observe, predict = tracker.observe, tracker.predict
    def jumping_centroid(self, *a, **kw):
        result = observe(self, *a, **kw)
        if ctx.active and ctx.reads == 4:
            self.last_observation['position_m'][0] += .02
        return result
    def lagging_prediction(self, *a, **kw):
        result = predict(self, *a, **kw)
        if ctx.active and ctx.reads == 5:
            result['tcp_m'] = result['tcp_m']+np.array([.02, 0., 0.])
        return result
    monkeypatch.setattr(tracker, 'observe', jumping_centroid)
    monkeypatch.setattr(tracker, 'predict', lagging_prediction)
    assert runner.run(args)['completed']
    assert sum(event[0] == 'arm_start' for event in ctx.events) == 1
    assert sum(event[0] == 'plan' for event in ctx.events) == 1
    assert ('joint_step', 4) not in ctx.events
    assert ('joint_step', 5) not in ctx.events
    assert ('arm_update', 5) in ctx.events
    assert not any(event[0] == 'stop' for event in ctx.events)
    rows = [json.loads(line) for line in (args.run/'dynamic_events.jsonl').read_text().splitlines()]
    holds = [row for row in rows if row['event'] == 'global_approach_wait']
    assert [row['reason'] for row in holds] == [
        'target_shift_from_planned_anchor', 'predicted_target_shift_from_planned_anchor']
    assert holds[1]['target_check']['raw_displacement_m'] == pytest.approx(0.)
    assert holds[1]['target_check']['predicted_displacement_m'] == pytest.approx(.02)
    assert holds[0]['path_index'] == holds[1]['path_index']


def test_execution_trace_keeps_measured_and_writer_joint_snapshots(runtime):
    import json
    runner, args, ctx = runtime
    assert runner.run(args)['completed']
    rows = [json.loads(line) for line in (args.run/'dynamic_trace.jsonl').read_text().splitlines()]
    global_row = next(row['telemetry'] for row in rows if row.get('planner') == 'global_path_then_visual_servo')
    local_row = next(row for row in rows if row.get('stage') == 'descending')
    for telemetry in (global_row, local_row):
        assert set(telemetry['measured_joint_positions']) == set(LEFT_JOINTS+RIGHT_JOINTS+WAIST_JOINTS)
        assert set(telemetry['writer_command_positions']) == set(LEFT_JOINTS+RIGHT_JOINTS+WAIST_JOINTS)
    assert global_row['measured_joint_positions']['torso_Joint'] == pytest.approx(0.)
    assert global_row['writer_command_positions']['torso_Joint'] == pytest.approx(.02)
    assert local_row['measured_joint_positions']['torso_Joint'] == pytest.approx(.02)
    for telemetry in (global_row, local_row):
        alignment = telemetry['alignment']
        assert alignment['frame_id'] == 'AGV_link'
        assert alignment['source_seq'] is not None
        assert alignment['observed_object_center_m'] == pytest.approx([.4, .1, .2])
        assert alignment['measured_tcp_m'] == pytest.approx([.4, .1, .24])
        assert alignment['command_tracking_distance_m'] >= 0.
    events = [json.loads(line) for line in (args.run/'dynamic_events.jsonl').read_text().splitlines()]
    reference = next(event['alignment'] for event in events
        if event['event'] == 'grasp_alignment_reference')
    assert reference['planned_grasp_tcp_m'] == pytest.approx([.4, .1, .2])


def test_cancel_during_planning_stops_once_without_retry(runtime):
    runner, args, ctx = runtime
    ctx.mode = 'cancel'
    with pytest.raises(KeyboardInterrupt, match='cancel while planning'):
        runner.run(args)
    assert not any(event[0] == 'arm_start' for event in ctx.events)
    assert sum(event[0] == 'stop' for event in ctx.events) == 1
    assert sum(event[0] == 'plan' for event in ctx.events) == 1
    assert sum(event[0] == 'hand_stop' for event in ctx.events) == 1
    assert {event[0] for event in ctx.events} >= {'model_close', 'vision_close', 'hand_transport_close'}


def test_whole_stage_planning_rejection_keeps_original_arm_and_hand_hold(runtime):
    runner, args, ctx = runtime
    ctx.mode = 'planning_reject'
    result = runner.run(args)
    assert result['status'] == 'planning_failure_recovered'
    assert result['completed'] is False and result['control_released'] is False
    assert result['recovery']['motion_started'] is False
    assert not any(event[0] in ('arm_start', 'arm_update', 'arm_finish', 'stop', 'hand_stop', 'hand_close')
                   for event in ctx.events)
    assert sum(event[0] == 'plan' for event in ctx.events) == 1
    assert {event[0] for event in ctx.events} >= {'model_close', 'vision_close', 'hand_transport_close'}


def test_local_preclose_rejection_returns_same_stream_and_records_retry_origin(runtime, monkeypatch):
    from g1_move import conveyor_planning_recovery as recovery
    runner, args, ctx = runtime
    args.prepared_run = args.run/'prepared'; args.prepared_run.mkdir()
    ctx.max_reads = 100
    model = sys.modules['g1_move.conveyor_dynamic_model'].DynamicRobotModel
    original_propose = model.propose
    def propose(self, *a, **kw):
        result = original_propose(self, *a, **kw)
        return dict(result, blocked=True, report=dict(reason='local_planning_reject'))
    monkeypatch.setattr(model, 'propose', propose)
    recover = recovery.recover_planning_failure
    now = [0.]
    def checked_fake_plan(model, measured, command, target, pulse):
        pulse()
        return dict(status='planned', joint_names=model.joint_names,
                    path=[[command[n] for n in model.joint_names], [target[n] for n in model.joint_names]])
    def recover_with_fake_geometry(*a, **kw):
        return recover(*a, **kw, planner=checked_fake_plan, clock=lambda: now[0],
                       sleep=lambda dt: now.__setitem__(0, now[0]+dt))
    monkeypatch.setattr(recovery, 'recover_planning_failure', recover_with_fake_geometry)
    result = runner.run(args)
    assert result['status'] == 'planning_failure_recovered'
    assert result['recovery']['motion_started'] is True
    assert (args.prepared_run/'last_planning_recovery.json').exists()
    assert all(abs(value) < 1e-6 for value in result['recovery']['held_joint_positions'].values())
    assert sum(event[0] == 'arm_start' for event in ctx.events) == 1
    assert sum(event[0] == 'arm_finish' for event in ctx.events) == 1
    assert not any(event[0] in ('stop', 'hand_stop', 'hand_close') for event in ctx.events)


def test_postclose_local_rejection_remains_stop_and_never_returns(runtime, monkeypatch):
    runner, args, ctx = runtime
    model = sys.modules['g1_move.conveyor_dynamic_model'].DynamicRobotModel
    original_propose = model.propose
    def propose(self, *a, **kw):
        result = original_propose(self, *a, **kw)
        return (dict(result, blocked=True, report=dict(reason='postclose_planning_reject'))
                if ctx.policy.stage == 'lifting' else result)
    monkeypatch.setattr(model, 'propose', propose)
    with pytest.raises(RuntimeError, match='postclose_planning_reject'):
        runner.run(args)
    assert sum(event[0] == 'hand_close' for event in ctx.events) == 1
    assert sum(event[0] == 'stop' for event in ctx.events) == 1
    assert sum(event[0] == 'hand_stop' for event in ctx.events) == 1
    assert not any(event[0] == 'arm_finish' for event in ctx.events)


def test_start_reuses_checked_first_step_without_second_model_calculation(runtime):
    runner, args, ctx = runtime
    runner.run(args)
    first_update = next(i for i, event in enumerate(ctx.events) if event[0] == 'arm_update')
    assert sum(event[0] == 'joint_step' for event in ctx.events[:first_update]) == 1


def test_slow_preview_rechecks_prediction_before_start(runtime, monkeypatch):
    runner, args, ctx = runtime
    clock = [100.]
    monkeypatch.setattr(runner.time, 'monotonic', lambda: clock[0])
    model = sys.modules['g1_move.conveyor_dynamic_model'].DynamicRobotModel
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    original_step, original_predict = model.propose_joint_step, tracker.predict
    checks = []
    def slow_preview(self, *a, **kw):
        clock[0] += .18
        return original_step(self, *a, **kw)
    def predict(self, stamp, **kw):
        checks.append((ctx.reads, stamp, kw.get('prediction_lead_s', 0.)))
        if ctx.reads == 3 and stamp > .4:
            return dict(ready=False, reason='prediction_uncertainty_exceeded')
        return original_predict(self, stamp, **kw)
    monkeypatch.setattr(model, 'propose_joint_step', slow_preview)
    monkeypatch.setattr(tracker, 'predict', predict)
    assert runner.run(args)['completed']
    assert next(event for event in ctx.events if event[0] == 'arm_start')[1] == 4
    assert any(read == 3 and stamp >= .48-1e-8 and lead >= .18-1e-8
               for read, stamp, lead in checks)


def test_transient_uncertain_fit_holds_without_advancing_path_or_restarting(runtime, monkeypatch):
    import json
    runner, args, ctx = runtime
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    original_predict = tracker.predict
    arm = sys.modules['g1_move.conveyor_stream_client'].ContinuousArmSession
    original_update = arm.update
    updates = []
    def predict(self, stamp, **kw):
        if ctx.active and ctx.reads == 4:
            return dict(ready=False, reason='prediction_uncertainty_exceeded',
                        estimate=dict(model_position_radius_99_m=.011, reliable_observations=8))
        return original_predict(self, stamp, **kw)
    def update(self, positions):
        updates.append((ctx.reads, self.positions.copy(), positions.copy()))
        return original_update(self, positions)
    monkeypatch.setattr(tracker, 'predict', predict)
    monkeypatch.setattr(arm, 'update', update)
    assert runner.run(args)['completed']
    held = [row for row in updates if row[0] == 4]
    assert len(held) == 1 and held[0][1] == held[0][2]
    assert ('joint_step', 4) not in ctx.events
    assert sum(event[0] == 'arm_start' for event in ctx.events) == 1
    assert sum(event[0] == 'plan' for event in ctx.events) == 1
    events = [json.loads(line) for line in (args.run/'dynamic_events.jsonl').read_text().splitlines()]
    pause = next(event for event in events if event['event'] == 'global_approach_wait')
    assert pause['prediction']['model_position_radius_99_m'] == .011
    assert pause['prediction']['reliable_observations'] == 8
    assert any(event['event'] == 'arm_first_update_ack' for event in events)


def test_one_expired_real_observation_holds_then_resumes(runtime, monkeypatch):
    runner, args, ctx = runtime
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    original_observe = tracker.observe
    def observe(self, *a, **kw):
        result = original_observe(self, *a, **kw)
        if ctx.active and ctx.reads == 4:
            self.last_observation['timestamp_s'] -= .6
        return result
    monkeypatch.setattr(tracker, 'observe', observe)
    assert runner.run(args)['completed']
    assert ('joint_step', 4) not in ctx.events
    assert ('arm_update', 4) in ctx.events
    assert sum(event[0] == 'arm_start' for event in ctx.events) == 1


@pytest.mark.parametrize('unavailable', ['stale', 'uncertain', 'displaced', 'predicted_displaced'])
def test_persistently_expired_observation_returns_once_without_close(runtime, monkeypatch, unavailable):
    import json
    from g1_move import conveyor_planning_recovery as recovery
    runner, args, ctx = runtime
    args.prepared_run = args.run/'prepared'; args.prepared_run.mkdir()
    ctx.max_reads = 100
    clock = [0.]
    monkeypatch.setattr(runner.time, 'monotonic', lambda: clock[0])
    board = sys.modules['g1_move.hardware_control'].BoardHTTPClient
    original_request = board.request
    def request(self, *a, **kw):
        clock[0] += .1
        return original_request(self, *a, **kw)
    monkeypatch.setattr(board, 'request', request)
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    original_observe, original_predict = tracker.observe, tracker.predict
    def observe(self, *a, **kw):
        result = original_observe(self, *a, **kw)
        if ctx.active and unavailable == 'stale':
            self.last_observation['timestamp_s'] -= .6
        if ctx.active and unavailable == 'displaced':
            self.last_observation['position_m'][0] += .02
        if ctx.active and unavailable == 'predicted_displaced' and ctx.reads == 4:
            self.last_observation['position_m'][0] += .02
        if unavailable == 'predicted_displaced':
            # A real camera sample precedes the state poll; keep it fresh
            # without zero-age floating-point cancellation in the fake clocks.
            self.last_observation['timestamp_s'] -= .01
        return result
    def predict(self, *a, **kw):
        if ctx.active and unavailable == 'uncertain':
            return dict(ready=False, reason='prediction_uncertainty_exceeded',
                        estimate=dict(model_position_radius_99_m=.011))
        result = original_predict(self, *a, **kw)
        if ctx.active and unavailable == 'predicted_displaced':
            result['tcp_m'] = result['tcp_m']+np.array([.02, 0., 0.])
        return result
    monkeypatch.setattr(tracker, 'observe', observe)
    monkeypatch.setattr(tracker, 'predict', predict)
    def checked_fake_plan(model, measured, command, target, pulse):
        pulse()
        return dict(status='planned', joint_names=model.joint_names,
                    path=[[command[n] for n in model.joint_names], [target[n] for n in model.joint_names]])
    recover = recovery.recover_planning_failure
    def recover_with_fake_geometry(*a, **kw):
        return recover(*a, **kw, planner=checked_fake_plan, clock=lambda: clock[0],
                       sleep=lambda dt: clock.__setitem__(0, clock[0]+dt))
    monkeypatch.setattr(recovery, 'recover_planning_failure', recover_with_fake_geometry)
    result = runner.run(args)
    assert result['status'] == 'planning_failure_recovered'
    assert result['recovery']['returned_to_preaction']
    assert sum(event[0] == 'arm_start' for event in ctx.events) == 1
    assert sum(event[0] == 'arm_finish' for event in ctx.events) == 1
    assert not any(event[0] in ('hand_close', 'stop') for event in ctx.events)
    events = [json.loads(line) for line in (args.run/'dynamic_events.jsonl').read_text().splitlines()]
    timeout = next(event for event in events if event['event'] == 'global_approach_wait_timeout')
    assert 2. < timeout['wait_elapsed_s'] <= 2.11
    if unavailable == 'predicted_displaced':
        assert timeout['target_check']['reason'] == 'predicted_target_shift_from_planned_anchor'
        assert timeout['target_check']['raw_displacement_m'] == pytest.approx(0.)
        assert timeout['target_check']['predicted_displacement_m'] == pytest.approx(.02)


def test_preview_uses_arriving_frame_with_realistic_capture_delay(runtime, monkeypatch):
    runner, args, ctx = runtime
    clock = [100.]
    monkeypatch.setattr(runner.time, 'monotonic', lambda: clock[0])
    model = sys.modules['g1_move.conveyor_dynamic_model'].DynamicRobotModel
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    board = sys.modules['g1_move.hardware_control'].BoardHTTPClient
    original_step, original_predict, original_request = model.propose_joint_step, tracker.predict, board.request
    seen = {}
    def request(self, path, payload=None):
        result = original_request(self, path, payload)
        if path == '/state/live':
            result['sample_monotonic'] += 10.
            stamp = result['sample_monotonic']
            result['waist_feedback_history'] = [dict(received_monotonic_s=float(t),
                positions={n: float(ctx.command[n]) for n in WAIST_JOINTS})
                for t in np.linspace(stamp-1., stamp, 21)]
        return result
    def frame(self):
        count = seen[ctx.reads] = seen.get(ctx.reads, 0)+1
        seq = ctx.reads*10+count
        stamp = 10.+ctx.reads*.1-.45+(.18 if count > 1 else 0.)
        ctx.frame = seq
        return dict(metadata=dict(seq=seq, board_received_monotonic_s=stamp),
                    measurement=dict(center=np.array([.4, .1, .2]), object_color='yellow'))
    def slow_step(self, *a, **kw):
        clock[0] += .18
        return original_step(self, *a, **kw)
    def predict(self, stamp, **kw):
        if self.last_observation and stamp-self.last_observation['timestamp_s'] > .5:
            return dict(ready=False, reason='fresh_target_required_before_final_approach')
        return original_predict(self, stamp, **kw)
    monkeypatch.setattr(board, 'request', request)
    monkeypatch.setattr(vision, 'read_latest', frame)
    monkeypatch.setattr(model, 'propose_joint_step', slow_step)
    monkeypatch.setattr(tracker, 'predict', predict)
    assert runner.run(args)['completed']
    assert next(event for event in ctx.events if event[0] == 'arm_start') == ('arm_start', 3, 32)


def test_prediction_anchor_is_rechecked_after_preview(runtime, monkeypatch):
    runner, args, ctx = runtime
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    original_predict = tracker.predict
    def predict(self, *a, **kw):
        result = original_predict(self, *a, **kw)
        if ('joint_step', ctx.reads) in ctx.events:
            result['tcp_m'] = result['tcp_m']+np.array([.02, 0., 0.])
        return result
    monkeypatch.setattr(tracker, 'predict', predict)
    with pytest.raises(RuntimeError, match='1 厘米'):
        runner.run(args)
    assert not any(event[0] == 'arm_start' for event in ctx.events)


@pytest.mark.parametrize('moving', [False, True])
def test_real_client_expired_frame_packet_holds_and_recovers(runtime, monkeypatch, moving):
    import json
    runner, args, ctx = runtime
    if moving:
        ctx.velocity = np.array([0., -.02, 0.])
        policy = sys.modules['g1_move.conveyor_dynamic_grasp'].DynamicGraspPolicy
        original_step = policy.step
        def step(self, *a, **kw):
            if ctx.reads == 3:
                return dict(position_m=np.array([.4, .1, .2]), velocity_m_s=ctx.velocity,
                            close_now=False, physical_grasp_verified=False)
            return original_step(self, *a, **kw)
        monkeypatch.setattr(policy, 'step', step)
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    original_read = vision.read_latest
    client = ProtocolVision(clock=lambda: 10.8, clock_id='host')
    client._latest = dict(metadata=dict(host_clock_id='host', host_received_monotonic_s=10.,
        board_received_monotonic_s=.3, seq=3, source_session='camera', camera_serial='serial'),
        measurement=dict(status='ready', target_camera_m=[.4, .1, .2]))
    stale = client.read_latest()
    assert stale['error'] == 'source_frame_stale'
    arm = sys.modules['g1_move.conveyor_stream_client'].ContinuousArmSession
    original_update = arm.update
    updates = []
    def read(self):
        if ctx.active and ctx.reads == 4:
            return stale
        return original_read(self)
    def update(self, positions):
        updates.append((ctx.reads, self.positions.copy(), positions.copy()))
        return original_update(self, positions)
    monkeypatch.setattr(vision, 'read_latest', read)
    monkeypatch.setattr(arm, 'update', update)
    board = sys.modules['g1_move.hardware_control'].BoardHTTPClient
    original_request = board.request
    fresh_writer = []
    def request(self, *a, **kw):
        result = original_request(self, *a, **kw)
        if ctx.active and ctx.reads == 4:
            # The rate limiter advanced after the preceding ACK. Physical
            # feedback deliberately stays unchanged in this observation.
            result['stream']['positions'][0] += .005
            fresh_writer.append(result['stream']['positions'][0])
        return result
    monkeypatch.setattr(board, 'request', request)
    assert runner.run(args)['completed']
    held = [row for row in updates if row[0] == 4]
    assert len(held) == 1 and held[0][1] == held[0][2]
    assert held[0][2][LEFT_JOINTS[0]] == pytest.approx(fresh_writer[0])
    assert ('joint_step', 4) not in ctx.events
    assert sum(event[0] == 'arm_start' for event in ctx.events) == 1
    assert not any(event[0] == 'stop' for event in ctx.events)
    records = [json.loads(row) for row in (args.run/'dynamic_events.jsonl').read_text().splitlines()]
    wait = next(row for row in records if row['event'] == ('local_approach_wait' if moving else 'global_approach_wait'))
    assert wait['reason'] == 'source_frame_stale'
    assert wait['prediction']['source_seq'] == 3


@pytest.mark.parametrize('error', ['source_host_clock_mismatch', 'source_receipt_time_in_future',
                                  'vision_worker_eof', 'invalid_rgbd_native_arrays'])
@pytest.mark.parametrize('active', [False, True])
def test_non_frame_errors_cannot_start_or_resume_old_target(runtime, monkeypatch, error, active):
    runner, args, ctx = runtime
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    original_read = vision.read_latest
    def read(self):
        if ctx.reads == (4 if active else 3):
            return protocol_error_packet(error, now=10.)
        return original_read(self)
    monkeypatch.setattr(vision, 'read_latest', read)
    with pytest.raises(RuntimeError, match=error):
        runner.run(args)
    assert sum(event[0] == 'arm_start' for event in ctx.events) == int(active)
    assert not any(event[0] == 'hand_close' for event in ctx.events)


def test_camera_restart_with_lower_seq_is_not_hidden_by_deduplication(runtime, monkeypatch):
    runner, args, ctx = runtime
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    original_read = vision.read_latest
    def read(self):
        packet = original_read(self)
        if ctx.active:
            packet['metadata'].update(source_session='new_camera_session', camera_serial='serial', seq=0)
        return packet
    monkeypatch.setattr(vision, 'read_latest', read)
    with pytest.raises(RuntimeError, match='相机.*会话'):
        runner.run(args)
    assert not any(event[0] == 'hand_close' for event in ctx.events)


def test_real_policy_resumes_after_six_held_ticks_without_stall(runtime, monkeypatch):
    runner, args, ctx = runtime
    ctx.velocity = np.array([0., -.03, 0.])
    class Resumed(Exception):
        pass
    class Policy(RealDynamicGraspPolicy):
        def __init__(self):
            super().__init__()
            ctx.policy = self
        def step(self, *a, **kw):
            result = super().step(*a, **kw)
            if ctx.reads == 10:
                assert self.stage == 'approaching'
                raise Resumed()
            return result
    monkeypatch.setattr(sys.modules['g1_move.conveyor_dynamic_grasp'], 'DynamicGraspPolicy', Policy)
    model = sys.modules['g1_move.conveyor_dynamic_model'].DynamicRobotModel
    original_observe = model.observe
    def observe(self, *a):
        result = original_observe(self, *a)
        result['position_m'][0] += .05  # Keep the real policy in approach.
        return result
    monkeypatch.setattr(model, 'observe', observe)
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    original_read = vision.read_latest
    def read(self):
        if 4 <= ctx.reads <= 9:
            return protocol_error_packet('source_frame_stale', now=10.)
        return original_read(self)
    monkeypatch.setattr(vision, 'read_latest', read)
    with pytest.raises(Resumed):
        runner.run(args)
    assert sum(event[0] == 'arm_update' and 4 <= event[1] <= 9 for event in ctx.events) == 6
    assert not any(event[0] == 'hand_close' for event in ctx.events)


def test_duplicate_waiting_detection_cannot_resume_cached_target(runtime, monkeypatch):
    import json
    runner, args, ctx = runtime
    vision = sys.modules['g1_move.conveyor_dynamic_vision'].LatestVision
    tracker = sys.modules['g1_move.conveyor_dynamic_grasp'].MovingGraspTarget
    original_read, original_observe = vision.read_latest, tracker.observe
    waiting = dict(metadata=dict(seq=4, board_received_monotonic_s=.4),
                   measurement=dict(status='waiting', reason='no_color_component'))
    def read(self):
        return waiting if ctx.reads in (4, 5) else original_read(self)
    def observe(self, measurement, *a, **kw):
        if measurement.get('status') == 'waiting':
            return False
        return original_observe(self, measurement, *a, **kw)
    monkeypatch.setattr(vision, 'read_latest', read)
    monkeypatch.setattr(tracker, 'observe', observe)
    assert runner.run(args)['completed']
    records = [json.loads(row) for row in (args.run/'dynamic_events.jsonl').read_text().splitlines()]
    held = [row for row in records if row['event'] == 'global_approach_wait']
    assert len(held) == 2 and all(row['reason'] == 'no_color_component' for row in held)
    assert not any(event[0] == 'joint_step' and event[1] in (4, 5) for event in ctx.events)
