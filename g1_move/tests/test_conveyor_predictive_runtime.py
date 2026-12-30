"""Run the real predictive execution loop without importing device entrypoints."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from g1_move.conveyor_predictive_grasp import GraspControlPeriod, predictive_grasp_config
from g1_move.conveyor_dynamic_model import STREAM_JOINTS
from g1_move.conveyor_real_hand import hand_feedback_fault_diagnostics


RUNNER = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'


def _execution_module(*, eager_action_regression=False):
    """Keep the production loop/report AST; only replace hardware initialization."""
    tree = ast.parse(RUNNER.read_text())
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    outer = next(n for n in run.body if isinstance(n, ast.Try) and any(
        isinstance(v, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'start'
                                        for t in v.targets) for v in n.body))
    first = next(i for i, n in enumerate(outer.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'start' for t in n.targets))
    last = next(i for i in range(first, len(outer.body)) if isinstance(outer.body[i], ast.While))
    wrapper = ast.parse('def exercise():\n'
        '    motion_started = completed = hand_close_sent = False\n'
        '    closure = None\n'
        '    sort_capture = None\n'
        '    close_motion_evidence = None\n'
        '    lift_diagnostic_logged = False\n'
        '    online_visual_packet_key = None\n'
        '    postlock_pending_frame = None\n'
        '    postlock_visual_frame_total = 0\n'
        '    positions = dict(initial_positions)\n'
        '    live = dict(sample_monotonic=time.monotonic())\n').body[0]
    wrapper.body += outer.body[first:last+1]
    if eager_action_regression:
        # In-memory negative control: remove the coarse-path guard around the
        # original production dictionary. This recreates the premature action
        # lookup without maintaining a second copy of reporting logic.
        class UnguardApproachMessage(ast.NodeTransformer):
            replaced = False

            def visit_If(self, node):
                node = self.generic_visit(node)
                if (len(node.body) == 1 and len(node.orelse) == 1
                        and isinstance(node.body[0], ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'approach_message'
                                for t in node.body[0].targets)
                        and isinstance(node.orelse[0], ast.Assign)):
                    self.replaced = True
                    return node.orelse
                return node
        mutation = UnguardApproachMessage()
        wrapper = mutation.visit(wrapper)
        assert mutation.replaced, 'Production coarse/feedback message guard was not found'
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name in ('locked_tcp_error', 'first_confirmed_finger_motion')]
    assert len(helpers) == 2
    return ast.fix_missing_locations(ast.Module(body=[*helpers, wrapper], type_ignores=[]))


def _exercise(*, eager_action_regression=False, taught_height=True,
              expiring_stream=False, online_correction=False,
              future_online_frame=False, precision_sampling=False,
              orientation_error_rad=0., static_alignment_only=False,
              malicious_static_close=False, stale_static_visual=False,
              abnormal_stream_finish=False, sort_after_lift=False,
              sorting_result=None, sorting_return_failure=False,
              hand_fault_frame=None, cube_phase=None, measured_tcp_z_m=.865, object_color='yellow',
              calls_out=None, events_out=None):
    clock = SimpleNamespace(now=100., frame=0)
    calls, reports, events = (calls_out if calls_out is not None else []), [], (
        events_out if events_out is not None else [])
    initial_positions = {'left_shoulder_pitch_joint': .2, 'waist_yaw_joint': .1}
    config = predictive_grasp_config(taught_height, moving_target=not static_alignment_only)
    # Each state read advances > 0.2 s so every non-handoff frame must report.
    def read_state(stage, *, active):
        assert active
        clock.frame += 1
        assert clock.frame <= 20, 'Execution failed to terminate'
        clock.now += .3
        calls.append(('read', clock.frame, stage))
        live = dict(sample_monotonic=clock.now, board_clock_id='offline-board')
        if expiring_stream:
            live['stream'] = dict(expires_at_monotonic=clock.now+.1)
        return live, dict(initial_positions)

    def proposal():
        positions = dict(initial_positions)
        if expiring_stream and clock.frame == 1:
            positions['left_shoulder_pitch_joint'] += .02
        return dict(blocked=False, positions=positions,
                    report=dict(feedback_correction_period_s=.05))

    class Arm:
        positions = dict(initial_positions)
        finish_timeout_s = .5
        session_id = 'offline-session'

        def start(self):
            calls.append(('start', clock.frame))
            return dict(self.positions)

        def update(self, positions):
            self.positions = dict(positions)
            calls.append(('update', clock.frame, dict(positions)))

        def finish(self):
            calls.append(('finish', clock.frame))

        def confirm_finished(self, state):
            assert state['session_id'] == self.session_id and state['finished'] is True
            calls.append(('confirm_finished', clock.frame))
            return not abnormal_stream_finish

    class Follower:
        finished = False
        anchor = np.array([.4, .1, .865])
        handoff_reason = 'feedback_approach_entry'

        def __init__(self, plan, **kwargs):
            assert kwargs['target_tolerance_m'] == .02

        def step(self, model, positions, command, dt, anchor, *, moving_handoff_target_m=None,
                 measured_handoff_pose=None):
            assert moving_handoff_target_m is not None
            assert measured_handoff_pose is not None
            calls.append(('coarse_step', clock.frame))
            if online_correction:
                assert moving_handoff_target_m[1] == pytest.approx(.1)
            if clock.frame == 1:
                return proposal()
            assert clock.frame == 2
            self.finished = True
            return None

    # The policy deliberately has no action until its first feedback step.
    phases = [
        ('approaching', 'raising', 0., False, False),
        ('approaching', 'aligning_xy', 0., False, False),
        ('approaching', 'following_target', 0., False, False),
        ('approaching', 'following_target', .5, False, False),
        ('approaching', 'following_target', 1., True, False),
        ('approaching', 'aligning_xy', 1., True, False),
        ('descending', None, 1., True, False),
        ('descending', None, 1., True, True),
        ('closing', None, 1., True, False),
        ('lifting', None, 1., True, False),
        ('holding', None, 1., True, False),
        ('completed', None, 1., True, False),
    ]

    class Policy:
        stage = 'approaching'
        height = .05

        def pause_approach(self, *args):
            calls.append(('pause', clock.frame))

        def begin_feedback_approach(self, *args):
            calls.append(('handoff', clock.frame))

        def step(self, stamp, measured, rotation_error, target, *, closure_ready):
            calls.append(('policy_step', clock.frame))
            if online_correction:
                assert target['tcp_m'][1] == pytest.approx(.1)
                assert target['position_source'] == 'locked_manual_trajectory'
            self.stage, phase, elapsed, complete, paused = phases[clock.frame-3]
            assert closure_ready == (self.stage in ('lifting', 'holding', 'completed'))
            return dict(position_m=np.array([.4, .1, .815]), velocity_m_s=np.array([0., .01, 0.]),
                close_now=self.stage == 'closing', overhead_alignment_phase=phase,
                moving_follow_active=phase == 'following_target', moving_follow_elapsed_s=elapsed,
                moving_follow_complete=complete, moving_follow_relative_speed_m_s=.001,
                moving_follow_speed_matched=True, vertical_descent_paused=paused,
                close_vertical_error_m=.001, alignment_dimensions='xy',
                alignment_position_error_m=.002, alignment_relative_speed_m_s=.001,
                descent_reference_lag_m=.003, position_error_m=.002, relative_speed_m_s=.001)

    class Model:
        def observe(self, positions):
            c, s = np.cos(orientation_error_rad), np.sin(orientation_error_rad)
            return dict(position_m=np.array([.4, .1, measured_tcp_z_m]),
                        rotation=np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]),
                        T_base_torso=np.eye(4))

        def propose(self, *args, captured, **kwargs):
            assert kwargs.get('face_target') is not True
            calls.append(('propose', clock.frame, captured))
            return proposal()

        def set_hand_closure(self, closure):
            assert closure == 1.
            calls.append(('closure_feedback', clock.frame))

    class Hand:
        closed = False
        close_ack_board_s = None

        def read_latest(self):
            angle = [100]*6
            if self.closed:
                angle[2:4] = [96, 96]
            if clock.frame == hand_fault_frame:
                return dict(ready=False, transport_ready=True, error=None,
                    feedback_errors=['force:stale'], frame_seq=7,
                    clock_sync_uncertainty_s=.01,
                    angle=dict(age_s=.1, received_board_monotonic_s=clock.now-.1),
                    force=dict(age_s=.57, received_board_monotonic_s=clock.now-.57),
                    publishers={'angle': [{'node_name': 'rh56h1_udp_driver', 'node_namespace': '/'}],
                                'force': [{'node_name': 'rh56h1_udp_driver', 'node_namespace': '/'}]})
            return dict(ready=True,
                angle=dict(finger_ids=[1, 2, 3, 4, 5, 6], values=angle,
                           received_board_monotonic_s=clock.now-.02),
                force=[0]*6,
                command_acks={42: dict(command='close', status='published',
                                       board_monotonic_s=self.close_ack_board_s)} if self.closed else {})

        def close(self):
            assert not static_alignment_only, 'Static alignment must never reach the hand close transport'
            self.closed = True
            self.close_ack_board_s = clock.now+.01
            calls.append(('close', clock.frame))
            return 42

    class Closure:
        def __init__(self, state, sequence, open_angles, close_angles):
            assert sequence == 42
            self.command_seq = sequence
            self.initial = np.asarray(state['angle']['values'], dtype=float)
            self.initial_stamp = state['angle']['received_board_monotonic_s']

        def update(self, state):
            return dict(ready=True, progress=[1., 1., 1.])

    arm, policy = Arm(), Policy()
    policy.config = config
    def finish_read(stage, *, motion_active):
        assert stage == 'finishing' and motion_active
        calls.append(('finish_read', clock.frame))
        stream = dict(session_id=arm.session_id, finished=True)
        if sort_after_lift:
            stream.update(joint_names=STREAM_JOINTS,
                          positions=[0. for _ in STREAM_JOINTS])
        return dict(stream=stream, sample_monotonic=clock.now)

    def progress(stage, message, **kwargs):
        reports.append(dict(frame=clock.frame, stage=stage, message=message, **deepcopy(kwargs)))

    def event(kind, **kwargs):
        events.append(dict(frame=clock.frame, kind=kind, **deepcopy(kwargs)))

    class OnlineCorrection:
        def estimate(self, stamp):
            raise AssertionError('Real-time loop must not fit camera observations')

    class Vision:
        def read_latest(self):
            calls.append(('vision_read', clock.frame))
            return dict(metadata=dict(source_session='session-a', camera_serial='camera-a',
                                      seq=1 if future_online_frame and clock.frame <= 3
                                          else clock.frame,
                                      board_received_monotonic_s=(clock.now+.05
                                          if future_online_frame and clock.frame == 1
                                          else clock.now-.05)),
                        measurement=dict(status='ready'))

    from g1_move.conveyor_static_alignment import StaticAlignmentHold
    alignment = StaticAlignmentHold(config) if static_alignment_only else None
    if alignment is not None:
        original_alignment_update=alignment.update
        def measured_alignment_update(interval,*args):
            calls.append(('static_policy_interval',interval))
            return original_alignment_update(interval,*args)
        alignment.update=measured_alignment_update
    if malicious_static_close:
        alignment.update = lambda *args: dict(stage='closing', close_now=True,
            position_m=np.array([.4,.1,.815]), velocity_m_s=np.zeros(3), hold_ready=False)
    def check_static_visual(*args):
        calls.append(('static_visual_check', clock.frame))
        if stale_static_visual:
            raise RuntimeError('静态对准视觉已过期')
        return dict(observation_age_s=.05)

    namespace = dict(np=np, time=SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda seconds: None),
        arm=arm, initial_positions=initial_positions, policy=policy, model=Model(), hand=Hand(),
        JointPathFollower=Follower, ClosureProgress=Closure, GraspControlPeriod=GraspControlPeriod,
        read_state=read_state, state_reader=SimpleNamespace(read=finish_read),
        _rotation_error=lambda target, actual: np.array([0., 0., orientation_error_rad]),
        plan=dict(target_rotation=np.eye(3).tolist(), candidate_id='offline-candidate', feedback_approach=True,
                  feedback_handoff_position_m=[.4, .1, .865], pregrasp_target_position_m=[.4, .1, .825]),
        locked=SimpleNamespace(estimate=lambda stamp: dict(tcp_m=np.array([.4, .1, .815]),
                                                           ready=True,
                                                           position_source='locked_manual_trajectory',
                                                           velocity_m_s=np.array([0., 0. if static_alignment_only else .01, 0.]),
                                                           center_m=np.array([.4, .1, .8]))),
        static_alignment_only=static_alignment_only, static_alignment=alignment,
        accept_latest_vision=lambda live:calls.append(('accept_static_vision', clock.frame)),
        static_alignment_visual_check=check_static_visual, track=object(),
        check_live=lambda *args,**kwargs:dict(initial_positions), record={}, frozen={}, mode='coordinated',
        save=lambda path,value:calls.append(('save_static_hold', str(path))),
        args=SimpleNamespace(run=Path('/offline/no-device')),
        online_visual=OnlineCorrection() if online_correction else None,
        precision_shadow=(SimpleNamespace(publish_live=lambda live: calls.append(
            ('precision_publish', clock.frame, live['sample_monotonic'])))
            if precision_sampling else None),
        vision=Vision(), postlock_visual_frames=[], cube_phase=cube_phase,
        request={'T_torso_camera':np.eye(4), 'object_color':object_color}, object_color=object_color,
        online_visual_packet_key=None,
        postlock_pending_frame=None,
        taught_height=taught_height, entry_mode=True, open_angles=[100]*6, close_angles=[200]*6,
        intercept=dict(arrival_s=101.), height_fields=dict(taught_height=taught_height),
        event=event, progress=progress,
        hand_feedback_fault_diagnostics=hand_feedback_fault_diagnostics,
        sort_after_lift=sort_after_lift, ROOT=RUNNER.parents[1], prepared={},
        cfg={}, board=object(), first_live=dict(board_clock_id='offline-board'),
        recovery_path=Path('/offline/recovery_hold.json'),
        height_hold_path=Path('/offline/height_hold.json'))
    def fake_persist_recovery_hold(path, recovery, *, height_hold_path):
        calls.append(('persist_return', clock.frame, path, height_hold_path,
                      deepcopy(recovery)))
        return dict(recovery, saved=True)
    namespace['persist_recovery_hold'] = fake_persist_recovery_hold
    exec(compile(_execution_module(eager_action_regression=eager_action_regression), str(RUNNER), 'exec'), namespace)
    if not sort_after_lift:
        return namespace['exercise'](), calls, reports, events
    def fake_sort_executor(**kwargs):
        calls.append(('sort_execute', clock.frame, kwargs['color'],
                      kwargs['close_cube_center_agv_m'], kwargs['last_command']))
        return sorting_result or dict(status='release_command_acknowledged',
                                      zone_id='yellow', object_landed_verified=False)
    def fake_sort_return(**kwargs):
        calls.append(('sort_return', clock.frame, deepcopy(kwargs['sorting'])))
        if sorting_return_failure:
            raise RuntimeError('offline return path failed')
        return dict(returned_to_preaction=True, motion_started=True,
                    stream_session_id='offline-return-session')
    with (patch('g1_move.conveyor_sorting_hardware.execute_sort_after_lift', fake_sort_executor),
          patch('g1_move.conveyor_sorting_return.hold_then_return_after_release', fake_sort_return)):
        return namespace['exercise'](), calls, reports, events


@pytest.mark.parametrize('height,should_apply', [(.895, True), (.85, False)])
@pytest.mark.parametrize('color', ['yellow', 'green'])
def test_cube_adjustment_reaches_cartesian_target_only_from_high_approach(height, should_apply, color):
    class Phase:
        applied_m = 0.
        decision = None

        def consider(self, packet, live, model, mount):
            self.applied_m = .008
            self.decision = dict(applied_m=self.applied_m, object_color=color)
            return self.decision

        def corrected_target(self, target):
            offset = np.array([0., self.applied_m, 0.])
            return dict(target, center_m=target['center_m']+offset, tcp_m=target['tcp_m']+offset)

    result, calls, reports, events = _exercise(cube_phase=Phase(), measured_tcp_z_m=height, object_color=color)
    decisions = [row for row in events if row['kind'] == 'cube_high_phase_selected']
    assert len(decisions) == int(should_apply)
    if decisions:
        assert decisions[0]['frame'] > next(row[1] for row in calls if row[0] == 'handoff')
        assert decisions[0]['frame'] < next(row['frame'] for row in reports if row['stage'] == 'descending')
    close = next(row for row in events if row['kind'] == 'close_sent')
    assert close['online_visual_applied_to_motion'] is should_apply
    assert close['planned_grasp_tcp_agv_m'][1] == pytest.approx(.108 if should_apply else .1)
    assert result['cube_high_phase']['object_color'] == color
    assert result['cube_high_phase']['advance_m'] == pytest.approx(.008 if should_apply else 0.)
    assert result['completed']


def test_static_alignment_production_loop_holds_without_close_or_lift():
    result,calls,reports,events = _exercise(static_alignment_only=True)
    assert result['status']=='static_alignment_held'
    assert result['alignment_only'] and result['completed']
    assert result['hand_close_sent'] is False and result['lift_command_m']==0.
    assert result['physical_grasp_verified'] is False
    assert result['alignment_target_tcp_agv_m']==pytest.approx([.4,.1,.865])
    assert not any(c[0] in ('policy_step','close','closure_feedback') for c in calls)
    assert not any(e['kind'] in ('close_sent','close_lift_started') for e in events)
    assert all(r['stage'] not in ('descending','closing','lifting') for r in reports)
    assert calls[-1][0]=='save_static_hold'
    assert [c[0] for c in calls].count('finish')==1
    assert [c[0] for c in calls].count('confirm_finished')==1
    assert all(c[1]==pytest.approx(.3) for c in calls if c[0]=='static_policy_interval')


def test_static_alignment_defense_rejects_a_close_action_before_transport():
    with pytest.raises(RuntimeError,match='静态核对拒绝'):
        _exercise(static_alignment_only=True,malicious_static_close=True)


def test_static_alignment_stale_vision_does_not_continue_approach():
    with pytest.raises(RuntimeError,match='视觉已过期'):
        _exercise(static_alignment_only=True,stale_static_visual=True)


def test_static_alignment_abnormal_finished_stream_is_not_successful_hold():
    with pytest.raises(RuntimeError,match='未确认正常完成保持'):
        _exercise(static_alignment_only=True,abnormal_stream_finish=True)


def test_precision_recording_keeps_identical_commands_close_timing_and_reports():
    baseline = _exercise()
    observed = _exercise(precision_sampling=True)
    assert observed[0] == baseline[0]
    assert [call for call in observed[1] if call[0] != 'precision_publish'] == baseline[1]
    assert observed[2:] == baseline[2:]
    assert len([call for call in observed[1] if call[0] == 'precision_publish']) == 14
    assert not any(call[0] == 'vision_read' for call in observed[1])


def test_active_hand_feedback_fault_records_cause_before_motion_continues():
    calls, events = [], []
    with pytest.raises(RuntimeError, match='抓取中灵巧手反馈失效：force:stale'):
        _exercise(hand_fault_frame=3, calls_out=calls, events_out=events)
    fault = next(item for item in events if item['kind'] == 'hand_feedback_lost')
    assert fault['stage'] == 'approaching'
    assert fault['reason'] == 'force:stale'
    assert fault['angle_age_s'] == pytest.approx(.1)
    assert fault['force_age_s'] == pytest.approx(.57)
    assert fault['transport_ready'] is True
    assert any(call[0] == 'save_static_hold' and call[1].endswith('hand_feedback_failure.json')
               for call in calls)
    assert not any(call[0] in ('policy_step', 'propose', 'close') and call[1] >= 3
                   for call in calls)


def test_optional_sort_hook_starts_only_after_confirmed_lift_and_freezes_close_pose():
    baseline = _exercise()
    result, calls, reports, events = _exercise(sort_after_lift=True)
    assert result['status'] == 'completed'
    assert result['sorting']['status'] == 'release_command_acknowledged'
    assert result['sorting']['object_landed_verified'] is False
    assert result['sorting']['return_to_preaction']['returned_to_preaction'] is True
    assert result['sorting']['return_to_preaction']['saved'] is True
    assert [call for call in calls if call[0] not in
            ('sort_execute', 'sort_return', 'persist_return')] == baseline[1]
    hook = next(call for call in calls if call[0] == 'sort_execute')
    assert calls.index(hook) > next(i for i, call in enumerate(calls)
                                   if call[0] == 'confirm_finished')
    assert hook[1] == 14 and hook[2] == 'yellow'
    assert hook[3] == pytest.approx([.4, .1, .8])
    assert set(hook[4]) == set(STREAM_JOINTS)
    assert [call for call in calls if call[0] == 'close'] == [('close', 11)]
    assert [event['frame'] for event in events if event['kind'] == 'close_sent'] == [11]
    assert reports[-1]['stage'] == 'sorting_plan'
    return_call = next(call for call in calls if call[0] == 'sort_return')
    persist_call = next(call for call in calls if call[0] == 'persist_return')
    assert calls.index(hook) < calls.index(return_call) < calls.index(persist_call)
    assert return_call[2]['status'] == 'release_command_acknowledged'
    assert persist_call[2] == Path('/offline/recovery_hold.json')
    assert persist_call[3] == Path('/offline/height_hold.json')


def test_optional_sort_blocked_result_does_not_relabel_grasp_as_full_sort_success():
    result, calls, _, _ = _exercise(sort_after_lift=True,
        sorting_result=dict(status='blocked_holding', zone_id='yellow',
                            release_command_sent=False))
    assert result['status'] == 'sorting_blocked_holding'
    assert result['completed'] is True
    assert result['sorting']['release_command_sent'] is False
    assert [call for call in calls if call[0] == 'close'] == [('close', 11)]
    assert not any(call[0] in ('sort_return', 'persist_return') for call in calls)


def test_sort_return_failure_propagates_without_claiming_completion_or_saving_hold():
    calls, events = [], []
    with pytest.raises(RuntimeError, match='offline return path failed'):
        _exercise(sort_after_lift=True, sorting_return_failure=True,
                  calls_out=calls, events_out=events)
    assert [call for call in calls if call[0] == 'close'] == [('close', 11)]
    assert any(call[0] == 'sort_return' for call in calls)
    assert not any(call[0] == 'persist_return' for call in calls)
    assert [event['kind'] for event in events if event['kind'] == 'sorting_return_failed'] == [
        'sorting_return_failed']


def test_predictive_production_loop_reports_all_stages_and_confirms_finish():
    result, calls, reports, events = _exercise()
    assert result['completed'] is True
    assert result['physical_grasp_verified'] is False
    assert result['holding_observation_pose'] is True
    assert [r['frame'] for r in reports] == [1, *range(3, 15)]
    coarse = reports[0]
    assert coarse['message'] == '沿完整路径从上方接近'
    assert coarse['telemetry']['recording']['target_position_m'] is None
    assert coarse['telemetry']['recording']['close_sent'] is False
    assert not any(c[0] in ('policy_step', 'close') and c[1] <= 2 for c in calls)
    assert [c for c in calls if c[0] == 'handoff'] == [('handoff', 2)]
    assert not any(c[0] == 'update' and c[1] == 2 for c in calls)
    assert [e['frame'] for e in events if e['kind'] == 'cartesian_feedback_started'] == [2]
    handoff = next(e for e in events if e['kind'] == 'cartesian_feedback_started')
    assert handoff['handoff_xy_error_m'] == 0.
    assert handoff['handoff_rotation_error_rad'] == 0.
    assert handoff['handoff_height_error_m'] == 0.
    assert reports[1]['message'] == '保持当前 X/Y，先恢复方块上方高度'
    assert reports[2]['message'] == '保持高位，主动追上移动方块'
    following = reports[3:6]
    assert [r['telemetry']['moving_follow_elapsed_s'] for r in following] == [0., .5, 1.]
    assert [r['telemetry']['moving_follow_complete'] for r in following] == [False, False, True]
    for report, elapsed in zip(following, [0., .5, 1.]):
        assert report['message'] == f'高位随动计时 {elapsed:.1f} / 1 秒，随后下降抓取'
        assert report['telemetry']['recording']['moving_follow_elapsed_s'] == elapsed
    assert reports[6]['message'] == '随动计时已完成，对齐方块 X/Y 后下降'
    assert reports[7]['message'] == '沿竖直方向下降，保持示教手姿'
    assert reports[8]['message'] == '保持高度，继续随带对齐 X/Y'
    assert [r['stage'] for r in reports[-4:]] == ['closing', 'lifting', 'holding', 'completed']
    assert [r['message'] for r in reports[-3:]] == ['抬升 5 cm', '抬升完成后保持', '动作完成']
    assert [c for c in calls if c[0] == 'close'] == [('close', 11)]
    assert [e['frame'] for e in events if e['kind'] == 'close_sent'] == [11]
    assert [c[0] for c in calls[-3:]] == ['finish', 'finish_read', 'confirm_finished']
    for report in reports[1:]:
        telemetry = report['telemetry']
        assert telemetry['recording']['target_position_m'] == [.4, .1, .815]
        assert telemetry['recording']['board_sample_interval_s'] == pytest.approx(.3)
        assert telemetry['recording']['control_period_s'] == .2
        assert telemetry['recording']['measured_positions_rad']['waist_yaw_joint'] == .1
        assert telemetry['recording']['close_sent'] == (report['frame'] >= 11)
        assert telemetry['physical_grasp_verified'] is False


def test_hand_pose_evidence_covers_coarse_and_descent_without_extra_board_reads():
    result, calls, reports, events = _exercise(orientation_error_rad=.06)
    assert result['completed'] is True
    samples = [e for e in events if e['kind'] == 'hand_pose_sample']
    assert [e['frame'] for e in samples] == [1, *range(3, 15)]
    assert samples[0]['approach_phase'] == 'joint_path'
    assert {e['stage'] for e in samples} >= {'approaching', 'descending', 'closing'}
    expected = np.array([[np.cos(.06), -np.sin(.06), 0.],
                         [np.sin(.06), np.cos(.06), 0.], [0., 0., 1.]])
    for sample in samples:
        np.testing.assert_allclose(sample['measured_rotation_agv'], expected)
        np.testing.assert_allclose(sample['target_rotation_agv'], np.eye(3))
        assert sample['rotation_error_rad'] == pytest.approx(.06)
        assert sample['board_sample_s'] == pytest.approx(100.+.3*sample['frame'])
        assert sample['hand_angle_feedback']['values'][2] == (96 if sample['frame'] > 11 else 100)
        assert sample['physical_finger_axis_verified'] is False
    assert [c[1] for c in calls if c[0] == 'read'] == list(range(1, 15))
    assert not any(c[0] == 'vision_read' for c in calls)
    assert [c for c in calls if c[0] == 'close'] == [('close', 11)]


def test_close_feedback_timing_and_locked_error_use_existing_board_samples():
    result, calls, _reports, events = _exercise()
    assert result['completed'] is True
    assert [c[1] for c in calls if c[0] == 'read'] == list(range(1, 15))
    close = next(e for e in events if e['kind'] == 'close_sent')
    motion = [e for e in events if e['kind'] == 'close_first_finger_motion']
    lift = [e for e in events if e['kind'] == 'close_lift_started']
    assert len(motion) == len(lift) == 1
    motion, lift = motion[0], lift[0]
    assert close['frame'] == 11
    assert motion['frame'] == lift['frame'] == 12
    assert motion['command_seq'] == 42
    assert motion['close_command_ack_board_s'] == pytest.approx(
        close['close_precommand_board_sample_s']+.01)
    assert motion['close_ack_to_finger_motion_s'] == pytest.approx(.27)
    assert motion['close_precommand_to_finger_motion_s'] == pytest.approx(.28)
    assert lift['close_ack_to_lift_s'] == pytest.approx(.29)
    assert lift['finger_motion_to_lift_s'] == pytest.approx(.02)
    assert lift['board_time_semantics'] == 'latest_board_state_sample_before_lift_command'
    assert close['locked_tcp_error']['along_belt_m'] == pytest.approx(0.)
    assert lift['locked_tcp_error']['cross_belt_m'] == pytest.approx(0.)
    assert lift['locked_tcp_error']['vertical_m'] == pytest.approx(.05)
    assert lift['physical_grasp_verified'] is False
    closing = [e for e in events if e['kind'] == 'tracking_sample' and e['stage'] == 'closing']
    assert closing
    assert closing[0]['measured_positions_rad']['left_shoulder_pitch_joint'] == .2
    assert closing[0]['commanded_positions_rad']['left_shoulder_pitch_joint'] == .2
    assert closing[0]['hand_angle_feedback']['finger_ids'] == [1, 2, 3, 4, 5, 6]


def test_close_diagnostic_requires_ack_fresh_two_finger_motion_and_direction():
    namespace = dict(np=np)
    exec(compile(_execution_module(), str(RUNNER), 'exec'), namespace)
    detect = namespace['first_confirmed_finger_motion']
    error = namespace['locked_tcp_error']
    closure = SimpleNamespace(command_seq=42, initial=np.full(6, 100.), initial_stamp=10.)
    hand = dict(angle=dict(finger_ids=[1, 2, 3, 4, 5, 6], values=[100, 100, 96, 96, 100, 100],
                           received_board_monotonic_s=10.2), command_acks={})
    assert detect(closure, hand) is None
    hand['command_acks'][42] = dict(command='close', status='published', board_monotonic_s=10.1)
    assert detect(closure, hand)['close_ack_to_finger_motion_s'] == pytest.approx(.1)
    hand['angle']['received_board_monotonic_s'] = 10.1
    assert detect(closure, hand) is None
    hand['angle']['received_board_monotonic_s'] = 10.2
    hand['angle']['values'][3] = 98
    assert detect(closure, hand) is None
    forward = error([.02, .01, .51], dict(tcp_m=[0., 0., .5], velocity_m_s=[.015, 0., 0.]))
    assert forward['along_belt_m'] == pytest.approx(.02)
    assert forward['cross_belt_m'] == pytest.approx(.01)
    reverse = error([0., -.02, .5], dict(tcp_m=[0., 0., .5], velocity_m_s=[0., -.015, 0.]))
    assert reverse['along_belt_m'] == pytest.approx(.02)
    assert error([0., 0., .5], dict(tcp_m=[0., 0., .5], velocity_m_s=[0., 0., 0.]))[
        'along_belt_m'] is None


def test_runtime_regression_control_exposes_eager_action_lookup_before_feedback():
    with pytest.raises(UnboundLocalError, match='action'):
        _exercise(eager_action_regression=True)


def test_expiring_stream_refreshes_last_target_before_heavy_proposal():
    result, calls, _reports, events = _exercise(expiring_stream=True)
    assert result['completed'] is True
    # The second frame is the coarse-to-feedback handoff: no new proposal is
    # sent, but the board must still receive the last accepted target.
    refresh = next(c for c in calls if c[0] == 'update' and c[1] == 2)
    assert refresh[2]['left_shoulder_pitch_joint'] == pytest.approx(.22)
    assert any(e['kind'] == 'stream_lease_refreshed' and e['frame'] == 2 for e in events)


def test_postlock_visible_centroid_is_diagnostic_and_stops_reading_after_close():
    result, calls, reports, events = _exercise(online_correction=True)
    assert result['completed'] is True
    assert [c[1] for c in calls if c[0] == 'coarse_step'] == [1, 2]
    assert not any(c[0] == 'online_estimate' for c in calls)
    # The coarse-to-feedback handoff sends no new writer target, so it also
    # skips optional camera diagnostics until the next control tick.
    assert [c[1] for c in calls if c[0] == 'vision_read'] == [1, *range(3, 11)]
    assert reports[0]['telemetry']['target_position_source'] == 'locked_manual_trajectory'
    assert reports[1]['telemetry']['target_position_source'] == 'locked_manual_trajectory'
    assert reports[1]['telemetry']['online_visual_applied_to_motion'] is False
    assert reports[1]['telemetry']['online_visual_packets_buffered'] == 2
    close = next(e for e in events if e['kind'] == 'close_sent')
    assert close['online_visual_applied_to_motion'] is False
    assert not any(e['kind'] == 'online_visual_frame' for e in events)


def test_future_camera_frame_retries_against_next_board_state_without_consuming_seq():
    result, calls, reports, events = _exercise(online_correction=True,
                                              future_online_frame=True)
    assert result['completed'] is True
    assert reports[0]['telemetry']['online_visual_packets_buffered'] == 0
    assert reports[1]['telemetry']['online_visual_packets_buffered'] == 1
    assert [c[1] for c in calls if c[0] == 'vision_read'][:2] == [1, 3]
    assert not any(e['kind'] == 'online_visual_frame' for e in events)
