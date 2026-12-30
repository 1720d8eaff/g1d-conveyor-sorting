"""Execute production prestart AST with fake transport, never robot IO."""
import ast
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import g1_move
from g1_move.conveyor_camera_pose import camera_pose_for_frame, FramePoseUnavailable
from g1_move.conveyor_cube_localization import (CUBE_MODE, NETWORK_MODE,
    LocalizationUnavailable, camera_center)
from g1_move.conveyor_dynamic_vision import MAX_AGE_S as VISION_MAX_AGE_S
from g1_move.conveyor_ambiguity_recovery import AmbiguityRecoveryAnchor, PrestartTargetAmbiguity, RetryBudget
from g1_move.conveyor_planning_recovery import PlanningRejection
from g1_move.conveyor_predictive_grasp import ThreeFrameTrack, LockedTrajectory, start_decision, predictive_grasp_config


RUNNER = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'


def production():
    tree = ast.parse(RUNNER.read_text())
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    outer = next(n for n in ast.walk(run) if isinstance(n, ast.Try) and any(
        isinstance(v, ast.For) and isinstance(v.target, ast.Name) and v.target.id == 'attempt'
        for v in n.body))
    return run, outer


def failure_details(plan):
    tree = ast.parse(RUNNER.read_text())
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name == 'planning_failure_details'), None)
    assert function is not None, 'Preserve the original path failure before retrying vision'
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 str(RUNNER), 'exec'), namespace)
    return namespace['planning_failure_details'](plan)


def cad_failure_plan():
    return dict(status='search_budget', reason='whole_stage_search_budget',
        elapsed_s=12., cad_queries=687, attempts=[dict(candidate_id=i,
            reason='plan_validation_future_descent_cad_or_joint_limit',
            plan_validation=dict(moving_path=dict(failure_kind='cad', stage='descent',
                failed_cad_report=dict(minimum_pair=['LZ_mt_Link', 'right_rh56h1_collision_link'],
                    minimum_distance_m=.0019, margin_m=.002)))) for i in (1, 3)])


def test_planning_failure_details_preserve_repeated_future_collision():
    details = failure_details(cad_failure_plan())
    assert details['elapsed_s'] == 12. and details['cad_queries'] == 687
    assert details['blocking_pair'] == ['LZ_mt_Link', 'right_rh56h1_collision_link']
    assert details['blocking_attempts'] == 2
    assert details['minimum_distance_m'] == .0019
    assert 'right_rh56h1_collision_link' in details['message']
    assert '1.90' in details['message'] and '2.00' in details['message']


def test_planning_budget_without_cad_failure_does_not_invent_a_collision():
    details = failure_details(dict(status='search_budget', reason='whole_stage_search_budget',
        elapsed_s=12., attempts=[dict(reason='ik_search_failed')]))
    assert details['blocking_pair'] is None and details['blocking_attempts'] == 0
    assert details['reason'] == 'whole_stage_search_budget'
    assert '碰撞' not in details['message']


def torso(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0.,.05],[s,c,0.,0.],[0.,0.,1.,.9],[0.,0.,0.,1.]])


def setup_vision(*, lateral_shift=.025, target_speed=.013, speed_correction=False,
                 localization_mode=CUBE_MODE):
    clock = SimpleNamespace(now=100., seq=3, yaw=0., packet=None, rechecks=0)
    track = ThreeFrameTrack('camera-session', 'D435', 1.4, horizontal_only=True,
                            manual_direction='robot_right', collect_speed_history=speed_correction)
    reference = np.array([.4,.5,.8])
    for seq, stamp in enumerate([99.5,99.75,100.], 1):
        track.observe(track.session, track.camera_serial, seq, stamp,
                      reference+np.array([0.,-target_speed*(stamp-100.),0.]))
    mount = np.eye(4)
    # The synthetic camera is above the cube and looks down: in the current
    # cube route the optical-frame depth must be positive for a ready target.
    mount[:3,:3] = np.diag([1.,-1.,-1.])
    mount[:3,3] = [.08,.02,.3]
    model = SimpleNamespace(_resolve=lambda positions: dict(positions), _torso_chain=None,
        _fk=lambda chain, values: torso(values['torso_Joint']))
    events, reads = [], []
    def sample(center=None, *, age=0., yaw=None):
        if yaw is not None: clock.yaw = yaw
        stamp = clock.now-age
        clock.seq += 1
        point = reference+np.array([0.,-target_speed*(stamp-100.),0.]) if center is None else np.asarray(center)
        camera = torso(clock.yaw)@mount
        optical = camera[:3,:3].T@(point-camera[:3,3])
        frame_identity = dict(source_session=track.session,
            camera_serial=track.camera_serial, seq=clock.seq)
        geometry = dict(**frame_identity, status='available', diagnostic_only=True,
            execution_allowed=False, frame_id='color_optical_frame',
            position_definition='cube_geometric_center_shadow_not_active_target',
            geometric_center_camera_m=optical.tolist(),
            full_footprint_within_observed_hull=True)
        clock.packet = dict(metadata=dict(**frame_identity,
            board_received_monotonic_s=stamp), measurement=dict(status='ready',
            object_color='yellow',
            sample_id=f'{track.session}:{clock.seq}', **frame_identity,
            target_camera_m=optical.tolist(), recognition_roi=None, width_m=.05,
            region_observation=dict(accepted=True, cube_geometry_shadow=geometry)))
        positions = dict(torso_Joint=clock.yaw, Yaw_Joint=0.)
        return dict(sample_monotonic=clock.now, positions=positions, board_clock_id='board-boot',
            waist_feedback_history_available=True, waist_feedback_history=[
                dict(received_monotonic_s=stamp, positions=positions)]), positions
    def read_state(stage, *, active=False):
        reads.append((stage,active))
        clock.now += .01
        if stage == 'rechecking_intercept': clock.rechecks += 1
        center = reference+np.array([lateral_shift if clock.rechecks else 0.,-target_speed*(clock.now-100.),0.])
        return sample(center)
    namespace = dict(np=np, track=track, initial_track=track, model=model,
        loc_mode=localization_mode, CUBE_MODE=CUBE_MODE, NETWORK_MODE=NETWORK_MODE,
        camera_center=camera_center, LocalizationUnavailable=LocalizationUnavailable,
        PlanningRejection=PlanningRejection,
        localization_evidence=dict(position_definition=(
            'cube_geometric_center' if localization_mode == CUBE_MODE
            else 'visible_point_cloud_centroid')),
        request={'T_torso_camera':mount, 'recognition_roi':None,
                 'object_width_m':.05, 'object_color':'yellow', 'color':'yellow'},
        first_live={'board_clock_id':'board-boot'}, cfg={'conveyor_predictive_visual_speed_correction':speed_correction},
        taught_height=True, args=SimpleNamespace(run=Path('/offline-not-written')),
        ThreeFrameTrack=ThreeFrameTrack, AmbiguityRecoveryAnchor=AmbiguityRecoveryAnchor,
        PrestartTargetAmbiguity=PrestartTargetAmbiguity, RetryBudget=RetryBudget,
        ambiguity_budget=RetryBudget(),
        VISION_MAX_AGE_S=VISION_MAX_AGE_S, ambiguity_enabled=True, recovering_ambiguity=False, recovery_anchor=None,
        arm=SimpleNamespace(active=False), hand_close_sent=False,
        motion=dict(manual_speed_cm_s=1.4,manual_direction='robot_right'),
        vision=SimpleNamespace(read_latest=lambda:clock.packet, request_ambiguity_evidence=lambda p:None),
        camera_pose_for_frame=camera_pose_for_frame, FramePoseUnavailable=FramePoseUnavailable,
        read_state=read_state, hand_preopen_ready=lambda:True, started=clock.now,
        hand_gate_status=dict(hand_feedback_ready=True, preopen_ack_status='controller_ack'),
        time=SimpleNamespace(monotonic=lambda:clock.now, sleep=lambda delay:setattr(clock,'now',clock.now+delay)),
        progress=lambda *args,**kwargs:None,
        event=lambda name,**fields:events.append(dict(event=name,**deepcopy(fields))))
    run, _ = production()
    helpers = [deepcopy(n) for n in run.body if isinstance(n, ast.FunctionDef)
               and n.name in ('accept_latest_vision','read_entry_state','confirmation_status',
                              'confirmed_state','rechecked_state','scheduled_intercept_state',
                              'select_prediction_speed','recover_ambiguous_target')]
    wrapper = ast.parse('def make_helpers():\n    track = initial_track\n    latest_vision_seq = track.last_seq\n    pending_speed_hint = None\n    recovery_anchor = None\n    recovering_ambiguity = ambiguity_recovered = False\n').body[0]
    wrapper.body += helpers
    wrapper.body += ast.parse('return locals()').body
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])),str(RUNNER),'exec'),namespace)
    helpers = namespace['make_helpers']()
    namespace.update(helpers)
    accept, entry_read = helpers['accept_latest_vision'], helpers['read_entry_state']
    return SimpleNamespace(clock=clock,track=track,reference=reference,namespace=namespace,
        sample=sample,accept=accept,entry_read=entry_read,events=events,reads=reads)


def test_vision_updates_during_waist_entry_use_frame_pose_once_and_keep_manual_velocity():
    h = setup_vision()
    for stamp, yaw in [(105.,.5),(110.,-.4)]:
        h.clock.now = stamp
        live, _ = h.sample([.42,.37,.8],yaw=yaw)
        h.accept(live)
        assert h.track.samples[-1][2] == pytest.approx([.42,.37,.8])
        assert h.track.velocity_m_s == pytest.approx([0.,-.014,0.])
    before = h.track.last_seq
    h.entry_read('waiting_entry',active=True)
    assert h.track.last_seq > before
    assert h.reads[-1] == ('waiting_entry',True)
    assert h.events[-1]['manual_speed_cm_s'] == 1.4
    assert h.events[-1]['manual_direction'] == 'robot_right'


def test_prestart_ignores_stale_frames_and_rejects_mixed_frame_identity():
    h = setup_vision()
    h.clock.now = 110.
    live, _ = h.sample(age=1.)
    h.accept(live)
    assert h.track.last_seq == 3
    live, _ = h.sample()
    h.clock.packet['measurement']['seq'] -= 1
    with pytest.raises(RuntimeError,match='帧标识'):
        h.accept(live)
    assert h.track.last_seq == 3
    live, _ = h.sample()
    h.clock.packet['metadata']['source_session'] = 'another-session'
    with pytest.raises(RuntimeError,match='采集会话'):
        h.accept(live)


def test_prestart_unavailable_frame_cannot_reuse_old_confirmed_target():
    h = setup_vision()
    h.clock.now = 101.
    live, _ = h.sample()
    h.clock.packet['measurement']['status'] = 'waiting'
    h.accept(live)
    assert not h.track.ready
    assert not start_decision(h.track,now_s=101.,arrival_s=102.,planned_center_m=h.reference)['ready']


def _unavailable_cube_geometry(h, *, wrong_geometry_seq=False):
    live, _ = h.sample()
    shadow = h.clock.packet['measurement']['region_observation']['cube_geometry_shadow']
    shadow.update(status='unavailable', geometric_center_camera_m=None,
                  full_footprint_within_observed_hull=False,
                  reason='cube_shadow_fit_unavailable',
                  diagnostic_error='ValueError: top is tilted: v1 expects a cube resting flat')
    if wrong_geometry_seq:
        shadow['seq'] -= 1
    return live, deepcopy(shadow)


def _selected_visual_gap_speed(h):
    # The prestart invalidation gate depends on a frozen visual selection,
    # not on the fit's particular source frames. Keep the fixture explicit.
    h.track.speed_source = 'visual_gap_recheck'
    h.track.effective_speed_cm_s = 1.2595
    h.track._speed_selection = dict(source='visual_gap_recheck',
        effective_speed_cm_s=1.2595, selection_generation=2)


def test_prestart_short_cube_geometry_gap_keeps_old_samples_but_requires_a_new_valid_frame():
    h = setup_vision(speed_correction=True)
    h.clock.now = 101.
    selected = h.track.freeze_prediction_speed(h.clock.now)
    assert selected['source'] == 'manual'  # Too few samples for visual speed.
    live, shadow = _unavailable_cube_geometry(h)

    h.accept(live)

    assert h.track.ready and not h.track.speed_selection_invalidated
    assert h.track.snapshot()['observation_count'] == 3
    assert h.events[-1]['event'] == 'planning_vision_unavailable'
    assert h.events[-1]['reason'] == 'geometry_unavailable'
    assert h.events[-1]['speed_selection_invalidated'] is False
    assert h.events[-1]['cube_geometry_shadow'] == shadow
    assert h.events[-1]['seq'] == shadow['seq']
    assert h.events[-1]['temporary_geometry_gap'] is True
    assert h.events[-1]['launch_requires_new_valid_cube_frame'] is True
    assert not any(e['event'] == 'prestart_geometry_plan_discarded' for e in h.events)
    # A retained prediction is only a memory of the old target, never launch
    # permission: the latest accepted valid sequence has not advanced.
    def missing_read(stage, *, active=False):
        h.clock.now += .01
        live, positions = h.sample()
        shadow = h.clock.packet['measurement']['region_observation']['cube_geometry_shadow']
        shadow.update(status='unavailable', geometric_center_camera_m=None)
        return live, positions
    h.namespace['read_state'] = missing_read
    h.clock.now = 101.1
    live, positions, status = h.namespace['rechecked_state'](minimum_seq=3, timeout_s=.08)
    assert live is positions is None and status['ready'] is False


def test_postplan_geometry_gaps_can_be_followed_by_fresh_same_cube_frame():
    h = setup_vision(speed_correction=True)
    _selected_visual_gap_speed(h)
    h.clock.now = 101.
    polls = 0
    def read(stage, *, active=False):
        nonlocal polls
        polls += 1
        h.clock.now += .01
        live, positions = h.sample()
        if polls <= 3:
            shadow = h.clock.packet['measurement']['region_observation']['cube_geometry_shadow']
            shadow.update(status='unavailable', geometric_center_camera_m=None)
        return live, positions
    h.namespace['read_state'] = read
    live, positions, status = h.namespace['rechecked_state'](minimum_seq=3)
    assert polls == 4 and live is not None and positions is not None
    assert status['latest_seq'] > 3 and status['observation_age_s'] <= VISION_MAX_AGE_S
    assert not h.track.speed_selection_invalidated
    assert len([e for e in h.events if e['event'] == 'planning_vision_unavailable']) == 3


def test_long_cube_geometry_gap_discards_selected_visual_plan_for_retry():
    h = setup_vision(speed_correction=True)
    _selected_visual_gap_speed(h)
    h.clock.now = 109.
    live, shadow = _unavailable_cube_geometry(h)

    with pytest.raises(PlanningRejection, match='已丢弃旧速度和路径') as caught:
        h.accept(live)

    assert caught.value.stage == 'waiting'
    assert not h.track.ready and h.track.speed_selection_invalidated
    assert h.track.snapshot()['observation_count'] == 0
    unavailable, discarded = h.events[-2:]
    assert unavailable['event'] == 'planning_vision_unavailable'
    assert unavailable['reason'] == 'geometry_unavailable'
    assert unavailable['speed_selection_invalidated'] is True
    assert unavailable['cube_geometry_shadow'] == shadow
    assert unavailable['seq'] == shadow['seq']
    assert discarded['event'] == 'prestart_geometry_plan_discarded'
    assert discarded['seq'] == shadow['seq']
    assert discarded['reason'] == 'geometry_unavailable'
    assert discarded['old_plan_discarded'] is True
    assert discarded['speed_selection_invalidated'] is True
    assert not any(e['event'] == 'planning_vision_update' for e in h.events)


@pytest.mark.parametrize('active,closed', [(True,False),(False,True)])
def test_active_or_closed_hand_cube_geometry_loss_remains_fatal(active, closed):
    h = setup_vision(speed_correction=True)
    _selected_visual_gap_speed(h)
    h.namespace['arm'].active = active
    h.namespace['hand_close_sent'] = closed
    h.clock.now = 101.
    live, _ = _unavailable_cube_geometry(h)

    with pytest.raises(RuntimeError, match='方块中心定位失效'):
        h.accept(live)

    assert h.track.speed_selection_invalidated
    assert not any(e['event'] == 'prestart_geometry_plan_discarded' for e in h.events)


def test_mismatched_geometry_frame_stays_fatal_and_is_not_logged_as_same_frame():
    h = setup_vision(speed_correction=True)
    _selected_visual_gap_speed(h)
    h.clock.now = 101.
    live, shadow = _unavailable_cube_geometry(h, wrong_geometry_seq=True)

    with pytest.raises(RuntimeError, match='方块中心定位失效'):
        h.accept(live)

    assert h.track.speed_selection_invalidated
    event = h.events[-1]
    assert event['event'] == 'planning_vision_unavailable'
    assert event['reason'] == 'geometry_frame_identity_mismatch'
    assert event['seq'] != shadow['seq']
    assert event['cube_geometry_shadow'] is None
    assert not any(e['event'] == 'prestart_geometry_plan_discarded' for e in h.events)


def test_postplan_refresh_recovers_a_late_frame_with_a_separate_short_window():
    h = setup_vision()
    h.clock.now = 120.  # The earlier 15-second confirmation budget has elapsed.
    calls = []
    def read(stage, *, active=False):
        calls.append(stage)
        h.clock.now += .02
        live, positions = h.sample(age=3. if len(calls) == 1 else .4)
        return live, positions
    h.namespace['read_state'] = read
    live, positions, status = h.namespace['rechecked_state'](minimum_seq=3)
    assert calls == ['rechecking_intercept', 'rechecking_intercept']
    assert live['sample_monotonic'] == h.clock.now
    assert status['observation_age_s'] == pytest.approx(.4)
    assert status['latest_seq'] > 3
    assert h.events[-1]['event'] == 'intercept_observation_refreshed'
    assert h.events[-1]['waited_s'] < 2.
    assert h.track.samples[-1][1] == pytest.approx(h.clock.now-.4)


def test_postplan_refresh_times_out_without_relaxing_stale_observation_age():
    h = setup_vision()
    h.clock.now = 103.
    h.namespace['vision'] = SimpleNamespace(read_latest=lambda:dict(
        error='source_frame_stale', metadata=dict(source_session=h.track.session,
            camera_serial=h.track.camera_serial, seq=91)))
    def read(stage, *, active=False):
        h.clock.now += .01
        return h.sample(age=1.)
    h.namespace['read_state'] = read
    began = h.clock.now
    live, positions, status = h.namespace['rechecked_state'](minimum_seq=3)
    assert live is positions is None
    assert status['reason'] == 'latest_location_stale'
    assert status['observation_age_s'] > .7
    assert h.track.last_seq == 3
    assert 2. <= h.clock.now-began < 2.06
    assert h.events[-1]['vision_worker_error'] == 'source_frame_stale'
    assert h.events[-1]['vision_worker_seq'] == 91


def test_postplan_refresh_invalidates_a_lost_target_instead_of_using_old_confirmation():
    h = setup_vision()
    def read(stage, *, active=False):
        h.clock.now += .01
        live, positions = h.sample()
        h.clock.packet['measurement'].update(status='waiting',reason='target_not_visible')
        return live, positions
    h.namespace['read_state'] = read
    live, positions, status = h.namespace['rechecked_state'](minimum_seq=3)
    assert live is positions is None
    assert not status['track_ready'] and not h.track.ready
    assert status['reason'] == 'target_not_visible'
    assert status['observation_count'] == 0


def test_postplan_refresh_propagates_stop_before_a_late_frame_can_start_motion():
    h = setup_vision()
    h.clock.now = 103.
    calls = []
    def read(stage, *, active=False):
        calls.append(stage)
        if len(calls) == 2:
            raise RuntimeError('STOP requested')
        return h.sample(age=1.)
    h.namespace['read_state'] = read
    with pytest.raises(RuntimeError,match='STOP requested'):
        h.namespace['rechecked_state'](minimum_seq=3)
    assert len(calls) == 2
    assert not any(e['event']=='intercept_observation_refreshed' for e in h.events)


def test_postplan_refresh_rejects_a_changed_camera_session():
    h = setup_vision()
    def read(stage, *, active=False):
        live, positions = h.sample()
        h.clock.packet['metadata']['source_session'] = 'new-session'
        return live, positions
    h.namespace['read_state'] = read
    with pytest.raises(RuntimeError,match='采集会话'):
        h.namespace['rechecked_state'](minimum_seq=3)


def test_shadow_geometry_is_logged_with_frame_pose_but_does_not_move_active_target():
    # Legacy centroid mode treats the same-frame cube fit as diagnostics only.
    # Cube mode deliberately uses this fit as its active localization target.
    h = setup_vision(localization_mode=NETWORK_MODE)
    h.clock.now = 101.
    live, _ = h.sample([.41,.48,.8], yaw=.6)
    shadow = dict(status='available', diagnostic_only=True, execution_allowed=False,
                  geometric_center_camera_m=[.1,.2,.3],
                  source_session=h.track.session, camera_serial=h.track.camera_serial,
                  seq=h.clock.seq)
    h.clock.packet['measurement']['region_observation'] = {'cube_geometry_shadow': shadow}
    h.accept(live)
    assert h.track.samples[-1][2] == pytest.approx([.41,.48,.8])
    event = h.events[-1]
    assert event['cube_geometry_shadow'] == shadow
    expected = torso(.6)@h.namespace['request']['T_torso_camera']
    np.testing.assert_allclose(event['T_agv_camera'], expected)
    assert event['source_board_s'] == h.clock.now


def test_confirmation_timeout_records_target_and_hand_conditions_separately():
    h = setup_vision()
    h.clock.now = 116.
    h.namespace['hand_preopen_ready'] = lambda:False
    h.namespace['hand_gate_status'].update(hand_feedback_ready=False,preopen_ack_status='pending')
    began = h.clock.now
    assert h.namespace['confirmed_state']() is None
    report = h.events[-1]
    assert report['event'] == 'target_confirmation_timeout'
    assert 15. <= h.clock.now-began < 15.06
    assert report['elapsed_s'] == pytest.approx(h.clock.now-began)
    assert report['track_ready'] and report['track_reason']=='confirmed'
    assert report['observation_age_s'] < .5
    assert not report['hand_preopen_ready'] and not report['hand_feedback_ready']
    assert report['preopen_ack_status'] == 'pending'


@pytest.mark.parametrize('previous_elapsed_s', [12.7, 20.])
def test_confirmation_recovers_delayed_fresh_frame_after_prior_planning(previous_elapsed_s):
    h = setup_vision()
    h.clock.now += previous_elapsed_s
    began = h.clock.now
    def read(stage, *, active=False):
        h.clock.now += .01
        return h.sample(age=1. if h.clock.now-began < 3.3 else 0.)
    h.namespace['read_state'] = read

    result = h.namespace['confirmed_state']()

    assert result is not None, 'Prior planning must not consume this confirmation window'
    live, _ = result
    assert 3.3 <= h.clock.now-began < 3.36
    assert h.track.ready and h.track.last_seq > 3
    assert 0. <= live['sample_monotonic']-h.track.samples[-1][1] <= .5
    assert not any(e['event'] == 'target_confirmation_timeout' for e in h.events)


def test_confirmation_accepts_same_target_at_six_tenths_second_with_hand_ready():
    h = setup_vision()
    h.clock.now = 120.
    polls = []
    def read(stage, *, active=False):
        polls.append(stage)
        h.clock.now += .01
        return h.sample(age=.6)
    h.namespace['read_state'] = read

    live, _ = h.namespace['confirmed_state']()

    assert polls == ['confirming_target']
    assert h.track.ready and h.track.last_seq == h.clock.seq
    assert live['sample_monotonic']-h.track.samples[-1][1] == pytest.approx(.6)
    assert h.events[-1]['event'] == 'target_confirmation_finished'
    assert h.events[-1]['hand_preopen_ready'] is True


def test_confirmation_waits_for_new_frame_after_age_exceeds_seven_tenths_second():
    h = setup_vision()
    h.clock.now = 120.
    polls = []
    def read(stage, *, active=False):
        polls.append(stage)
        h.clock.now += .01
        return h.sample(age=.71 if len(polls) == 1 else .6)
    h.namespace['read_state'] = read

    live, _ = h.namespace['confirmed_state']()

    assert polls == ['confirming_target', 'confirming_target']
    assert h.track.last_seq == h.clock.seq
    assert live['sample_monotonic']-h.track.samples[-1][1] == pytest.approx(.6)
    assert h.events[-1]['event'] == 'target_confirmation_finished'


@pytest.mark.parametrize('unavailable', ['stale', 'age_above_confirmation_limit', 'invalid_depth'])
def test_confirmation_has_bounded_new_window_without_accepting_invalid_observation(unavailable):
    h = setup_vision()
    h.clock.now = 120.
    began = h.clock.now
    def read(stage, *, active=False):
        h.clock.now += .01
        age = {'stale':1., 'age_above_confirmation_limit':.71, 'invalid_depth':0.}[unavailable]
        live, positions = h.sample(age=age)
        if unavailable == 'invalid_depth':
            h.clock.packet['measurement'].update(status='waiting', reason='invalid_depth')
        return live, positions
    h.namespace['read_state'] = read

    assert h.namespace['confirmed_state']() is None

    report = h.events[-1]
    assert report['event'] == 'target_confirmation_timeout'
    assert 15. <= h.clock.now-began < 15.06
    assert report['elapsed_s'] == pytest.approx(h.clock.now-began)
    if unavailable == 'invalid_depth':
        assert not h.track.ready and report['track_reason'] == 'invalid_depth'
    else:
        assert report['observation_age_s'] > .7


@pytest.mark.parametrize('failure', ['stop', 'camera_session'])
def test_confirmation_after_prior_planning_propagates_stop_or_session_change(failure):
    h = setup_vision()
    h.clock.now = 120.
    began = h.clock.now
    polls = []
    def read(stage, *, active=False):
        polls.append(stage)
        h.clock.now += .01
        if len(polls) == 1:
            return h.sample(age=1.)
        if failure == 'stop':
            raise RuntimeError('STOP requested')
        live, positions = h.sample()
        h.clock.packet['metadata']['source_session'] = 'another-session'
        return live, positions
    h.namespace['read_state'] = read

    with pytest.raises(RuntimeError, match='STOP requested' if failure == 'stop' else '采集会话'):
        h.namespace['confirmed_state']()

    assert len(polls) == 2 and h.clock.now-began < .1
    assert h.track.last_seq == 3
    assert not any(e['event'] == 'target_confirmation_timeout' for e in h.events)


def test_pure_entry_confirmation_can_return_fresh_vision_while_hand_initializes():
    h = setup_vision()
    h.namespace['hand_preopen_ready'] = lambda:False
    h.namespace['hand_gate_status'].update(hand_feedback_ready=False,preopen_ack_status='pending')
    live, _ = h.namespace['confirmed_state'](require_hand=False)
    assert h.track.ready and live['sample_monotonic']-h.track.samples[-1][1] <= .5
    # The normal grasp gate still waits for the hand and reports its timeout.
    h.clock.now = 116.
    assert h.namespace['confirmed_state']() is None


def test_parallel_entry_confirmation_does_not_accept_stale_vision():
    h = setup_vision()
    h.clock.now = 101.
    def read(stage, *, active=False):
        h.clock.now += .1
        return h.sample(age=1.)
    h.namespace.update(read_state=read, hand_preopen_ready=lambda:False)
    assert h.namespace['confirmed_state'](require_hand=False) is None
    assert h.events[-1]['event'] == 'target_confirmation_timeout'


def _planning_exercise(*, stale_recheck=False, timing_guess_status='unavailable', failed_plan=None,
                       timing_recovery=False, direct_ready=False, wait_failure=None,
                       retry_delay_s=3., entry_numeric_seed=False, early_entry_plan=False,
                       speed_correction=False, transit_height=.05, invalidate_after_plan=False,
                       observed_speed=None, first_plan_delay_s=2., validation_reserve_s=0.,
                       speed_drift_early_wait=False, speed_conflict=False,
                       speed_drift_boundary=None):
    prediction_speed = observed_speed if observed_speed is not None else (.017 if speed_correction else .014)
    h = (setup_vision(lateral_shift=0., target_speed=prediction_speed, speed_correction=speed_correction)
         if timing_recovery or direct_ready or speed_correction or speed_drift_early_wait else setup_vision())
    ns, clock, events = h.namespace, h.clock, h.events
    if speed_drift_early_wait:
        drift_checks = [0]
        def drift_once(now, horizon):
            drift_checks[0] += 1
            if drift_checks[0] == 1:
                return dict(replan_needed=True, reason='material_speed_drift',
                    selected_speed_cm_s=1.4, observed_speed_cm_s=1.3,
                    projected_close_drift_m=-.01)
            if speed_drift_boundary == 'persists' or (
                    speed_drift_boundary == 'clears' and drift_checks[0] == 2):
                return dict(replan_needed=True, reason='material_speed_drift',
                    launch_allowed=True, selected_speed_cm_s=1.4,
                    observed_speed_cm_s=1.3, projected_close_drift_m=-.0116,
                    gap_residual_m=.003)
            return dict(replan_needed=False, reason='within_speed_drift_budget',
                        launch_allowed=True)
        h.track.launch_speed_drift = drift_once
    if speed_conflict:
        h.track.launch_speed_drift = lambda now, horizon: dict(
            replan_needed=False, reason='visual_manual_speed_conflict_unverified',
            launch_allowed=False, observed_speed_cm_s=1., selected_speed_cm_s=1.4,
            closure_horizon_s=horizon)
    if invalidate_after_plan:
        original_read = ns['read_state']
        def lost_after_plan(stage, *, active=False):
            live, positions = original_read(stage, active=active)
            if stage == 'rechecking_intercept':
                clock.packet['measurement'].update(status='waiting', reason='target_not_visible')
            return live, positions
        ns['read_state'] = lost_after_plan
    if wait_failure:
        original_read = ns['read_state']
        delayed = [False]
        def fail_during_launch_wait(stage, *, active=False):
            waiting = any(e['event']=='intercept_launch_wait_started' for e in events)
            if waiting and wait_failure == 'stop':
                raise RuntimeError('STOP requested')
            live, positions = original_read(stage, active=active)
            if waiting and wait_failure == 'stale':
                # A previously accepted frame remains usable within 0.7 s.
                # Expire it as well as the newly received stale packets.
                if not delayed[0]:
                    clock.now += .8
                    live['sample_monotonic'] = clock.now
                    delayed[0] = True
                clock.packet['metadata']['board_received_monotonic_s'] -= 3.
            if waiting and wait_failure == 'lost':
                clock.packet['measurement'].update(status='waiting', reason='target_not_visible')
            if waiting and wait_failure == 'session':
                clock.packet['metadata']['source_session'] = 'changed-session'
            return live, positions
        ns['read_state'] = fail_during_launch_wait
    if stale_recheck:
        original_read = ns['read_state']
        def stale_read(stage, *, active=False):
            live, positions = original_read(stage, active=active)
            if stage == 'rechecking_intercept':
                clock.now += 1.
                live['sample_monotonic'] = clock.now
            return live, positions
        ns['read_state'] = stale_read
    suffix_calls, plans, saved = [], [], {}
    h.validation_velocities, h.start_velocities = [], []
    def checked_start(track, **kwargs):
        h.start_velocities.append((track.snapshot()['speed_selection']['selection_generation'],
                                   track.velocity_m_s.copy()))
        return start_decision(track, **kwargs)
    failed = [False]
    if failed_plan is not None:
        original_read = ns['read_state']
        def no_recovery_depth(stage, *, active=False):
            live, positions = original_read(stage, active=active)
            if failed[0]:
                clock.packet['measurement'].update(status='waiting', reason='target_depth_missing')
            return live, positions
        ns['read_state'] = no_recovery_depth
    class Arm: pass
    def entry_process(*args, **kwargs):
        options = kwargs['finder_options']
        assert options['prioritize_midpoints'] is True
        assert options['anticipate_intercept'] is True
        assert options['interior_anchor_search'] is True
        assert options['velocity_m_s'] == pytest.approx([0., -.014, 0.])
        assert options['planner_options']['travel_height_m'] == transit_height
        assert options['planner_options']['waist_branch_fallback'] is True
        return object()
    def wait_for_entry(**kwargs):
        assert kwargs.get('anticipate_intercept') is True, 'Moving grasp must reserve planning and approach time'
        search, owner = kwargs['search_factory']()
        assert search is owner
        clock.now += 10.
        clock.yaw = .8
        if speed_correction:
            end = clock.now
            for stamp in np.linspace(end-3., end, 16):
                clock.now = float(stamp)
                kwargs['read_state']('waiting_entry', active=False)
        live, positions = kwargs['read_state']('waiting_entry',active=False)
        entry=dict(entry_board_s=clock.now,tag='search-reference-only')
        if entry_numeric_seed:
            entry['plan']=dict(status='planned',candidate_id=0,grasp_joint_positions=[.1]*7)
        return dict(live=live,positions=positions,command_origin=positions,entry=entry)
    def handoff(plan, **kwargs):
        if speed_drift_early_wait:
            return dict(status='estimated', estimated_handoff_s=2. if not plans else .2)
        return dict(status='estimated',estimated_handoff_s=.3)
    def suffix(model, plan, velocity, **kwargs):
        clock.now += .1
        suffix_calls.append((plan['candidate_id'],kwargs['estimated_high_follow_s']))
        h.validation_velocities.append((h.track.snapshot()['speed_selection']['selection_generation'],
                                        np.asarray(velocity).copy()))
        assert kwargs['budget_s'] <= 6.
        assert velocity == pytest.approx([0.,-h.track.effective_speed_cm_s/100.,0.])
        return dict(status='search_failed' if plan['candidate_id']==0 else 'checked',
                    reason='future_lift_cad_or_joint_limit' if plan['candidate_id']==0 else 'ready')
    class Planner:
        def __init__(self, model, **kwargs):
            assert kwargs['travel_height_m'] == transit_height
            assert kwargs['waist_branch_fallback'] is True
        def plan(self, positions, command, candidates, *, plan_validator, preferred_plan=None, entry_plan=None):
            assert plan_validator is not None
            if entry_numeric_seed and not plans:
                assert entry_plan == dict(status='planned',candidate_id=0,grasp_joint_positions=[.1]*7)
            else:
                assert entry_plan is None
            if (timing_recovery or speed_drift_early_wait) and len(plans) == 1:
                assert preferred_plan == plans[0], 'Timing retry must use only its preceding checked plan as an IK guess'
            else:
                assert preferred_plan is None, 'Ordinary plans must retain their original search order'
            if failed_plan is not None:
                failed[0] = True
                clock.now += failed_plan['elapsed_s']
                return deepcopy(failed_plan)
            if timing_recovery or speed_drift_early_wait:
                clock.now += first_plan_delay_s if not plans else retry_delay_s
            for candidate in candidates:
                plan=dict(status='planned',candidate_id=candidate['id'],
                    target_position_m=np.asarray(candidate['position_m']).tolist())
                validation=plan_validator(plan,budget_s=10.)
                if validation['status']=='checked':
                    plan['plan_validation']=validation
                    plans.append(deepcopy(plan))
                    return plan
            raise AssertionError('Second candidate should pass')
    candidates=[dict(id=i,position_m=h.reference+np.array([.01*i,0.,0.015]),rotation=np.eye(3))
                for i in (0,1)]
    model=h.namespace['model']
    model.speed_profile='grasp_3x';model.speed_caps=np.ones(7);model.lower=-np.ones(7);model.upper=np.ones(7)
    ns.update(entry_mode=True,moving_intercept=True,static_alignment_only=False,
        mode='fixed',ROOT=RUNNER.parents[1],
        prepared={},cfg={'conveyor_intercept_validation_reserve_s':validation_reserve_s},
        policy=SimpleNamespace(config=predictive_grasp_config(True,moving_target=True,
            overhead_height_m=transit_height)),travel_height_m=transit_height,
        taught_height=True,taught_profile={'height_m':.815},reference_center=h.reference,candidates=candidates,
        command_origin={},model=model,board=None,ContinuousArmSession=lambda *a,**k:Arm(),
        EntryWindowProcess=entry_process,
        motion_speed_scale=3.,wait_for_entry=wait_for_entry,
        entry_intercept_timing_prior=lambda *a,**k:dict(
            planning_guess_s=(3.3 if early_entry_plan else 2.2 if speed_drift_early_wait else .2)
                             +k.get('full_validation_reserve_s',0.),
            approach_guess_s=2. if speed_drift_early_wait else .3,candidate_id=0),
        moving_handoff_estimate=handoff,check_moving_reachability=suffix,GraspStagePlanner=Planner,
        start_decision=checked_start,LockedTrajectory=LockedTrajectory,
        save=lambda path,value:saved.__setitem__(path.name,deepcopy(value)),
        wait_without_motion=lambda reason:dict(status='waiting',reason=reason),
        args=SimpleNamespace(run=Path('/offline-not-written')),
        hand_preopen_ready=lambda:not (wait_failure=='hand' and any(
            e['event']=='intercept_launch_wait_started' for e in events)))
    ns['planning_failure_details'] = failure_details
    run, outer=production()
    ns.update(ambiguity_recovered=False, ambiguity_timing_prior=None)
    loop=next(n for n in outer.body if isinstance(n,ast.For) and getattr(n.target,'id',None)=='attempt')
    wrapper=ast.parse('def exercise():\n'
        '    motion_started = watch_motion_started = False\n'
        '    arm = None\n'
        '    command_origin = {}\n'
        '    started = time.monotonic()\n'
        '    planning_guess_s = approach_guess_s = 0.\n'
        '    has_timing_prior = False\n'
        '    needs_geometry_seed = True\n'
        '    timing = moving_path = None\n').body[0]
    wrapper.body += ast.parse('last_planning_failure = None').body
    wrapper.body += ast.parse('pending_retry_schedule = None\npending_preferred_plan = None\npending_speed_hint = None\nspeed_drift_replans = 0\ntiming_recovery_used = False').body
    wrapper.body.append(deepcopy(loop))
    for name in ('selected','locked'):
        wrapper.body.append(deepcopy(next(n for n in ast.walk(run) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))))
    wrapper.body += ast.parse('online_visual = precision_shadow = cube_phase = None').body
    wrapper.body.append(deepcopy(next(n for n in ast.walk(run) if isinstance(n,ast.Expr)
        and isinstance(n.value,ast.Call) and getattr(n.value.func,'id',None)=='event'
        and n.value.args and isinstance(n.value.args[0],ast.Constant)
        and n.value.args[0].value=='trajectory_locked')))
    wrapper.body+=ast.parse('return plan, intercept, locked').body
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])),str(RUNNER),'exec'),ns)
    def current_start_guess(model, positions, command, candidates, velocity, **kwargs):
        assert positions['torso_Joint']==command['torso_Joint']==.8
        assert velocity==pytest.approx([0.,-prediction_speed,0.])
        assert candidates[0]['position_m'][2]==pytest.approx(.815)
        assert kwargs['candidate_id']==0 and kwargs['planner_options']['feedback_approach']
        assert (kwargs['seed_plan'] is not None) is entry_numeric_seed
        assert kwargs['planner_options']['travel_height_m'] == transit_height
        clock.now+=.02
        return dict(status=timing_guess_status,elapsed_s=.02,approach_guess_s=.3,
                    execution_allowed=False,collision_checked=False)
    guess_module = ModuleType('g1_move.conveyor_intercept_guess')
    guess_module.current_start_intercept_guess = current_start_guess
    with patch.dict('sys.modules', {guess_module.__name__: guess_module}), patch.object(
            g1_move, 'conveyor_intercept_guess', guess_module, create=True):
        result=ns['exercise']()
    return h,result,suffix_calls,plans,saved


def test_late_full_plan_recovers_in_one_checked_retry_and_waits_for_fresh_ready():
    h,(plan,intercept,locked),suffix_calls,plans,saved=_planning_exercise(timing_recovery=True)
    assert len(plans)==2, 'Late planning must not chase the target through another full replan'
    assert intercept['ready'] and intercept['error_m']<=.01
    assert intercept['latest_seq']==h.track.last_seq
    scheduled=[e for e in h.events if e['event']=='intercept_retry_scheduled']
    assert len(scheduled)==1 and scheduled[0]['planning_guess_s']>scheduled[0]['previous_planning_s']
    started=next(e for e in h.events if e['event']=='intercept_launch_wait_started')
    finished=next(e for e in h.events if e['event']=='intercept_launch_wait_finished')
    assert 0.<finished['waited_s']<=started['max_wait_s']+.05
    assert finished['ready'] and suffix_calls==[(0,1.),(1,1.),(0,1.),(1,1.)]
    assert locked.velocity_m_s==pytest.approx([0.,-.014,0.])
    assert saved['whole_stage_plan_2.json']['plan_validation']['status']=='checked'
    assert saved['planning_input_1.json']['preferred_seed_source'] is None
    assert saved['planning_input_2.json']['preferred_seed_source']=='whole_stage_plan_1.json'
    locked_event=next(e for e in h.events if e['event']=='trajectory_locked')
    assert 0. <= locked_event['observation_age_s'] <= .7
    assert locked_event['observation_age_s']==pytest.approx(intercept['observation_age_s'])


def test_already_ready_full_plan_keeps_direct_path_without_timing_recovery_or_wait():
    h,(_,intercept,_),_,plans,_=_planning_exercise(direct_ready=True)
    assert len(plans)==1 and intercept['ready']
    assert not any(e['event'] in ('intercept_retry_scheduled','intercept_launch_wait_started') for e in h.events)


def test_unverified_manual_visual_speed_conflict_cannot_start_checked_path():
    h, result, _, plans, saved = _planning_exercise(direct_ready=True, speed_conflict=True)
    assert len(plans) == 1
    assert result['status'] == 'waiting'
    assert '速度' in result['reason']
    assert not any(e['event'] == 'trajectory_locked' for e in h.events)
    drift = next(e for e in h.events if e['event'] == 'launch_speed_drift_rechecked')
    assert drift['launch_allowed'] is False
    assert drift['evaluated_closure_horizon_s'] >= 17.
    assert drift['nominal_closure_horizon_s'] < drift['evaluated_closure_horizon_s']


def test_speed_drift_replan_waits_for_early_target_on_same_checked_plan():
    # The first checked plan is ready, but a speed-gap check requires a full
    # second plan. Its shorter handoff time makes the target early at launch;
    # waiting for a fresh frame is enough, so a third plan is unnecessary.
    h,(_,intercept,locked),_,plans,saved = _planning_exercise(
        speed_drift_early_wait=True, retry_delay_s=2.)
    assert len(plans) == 2
    assert saved['whole_stage_plan_2.json']['plan_validation']['status'] == 'checked'
    assert len([e for e in h.events if e['event'] == 'launch_speed_drift_replan']) == 1
    assert any(e['event'] == 'intercept_launch_wait_started' for e in h.events)
    assert any(e['event'] == 'intercept_launch_wait_finished' and e['ready'] for e in h.events)
    assert not any(e['event'] == 'intercept_retry_scheduled' for e in h.events)
    assert intercept['ready'] and intercept['error_m'] <= .01
    assert intercept['observation_age_s'] <= .7
    assert locked.velocity_m_s == pytest.approx(saved['planning_input_2.json']['velocity_m_s'])
    drift_checks = [e for e in h.events if e['event'] == 'launch_speed_drift_rechecked']
    assert drift_checks[0]['evaluated_closure_horizon_s'] >= 17.
    assert drift_checks[1]['evaluated_closure_horizon_s'] == pytest.approx(
        drift_checks[1]['nominal_closure_horizon_s'])


def test_second_checked_plan_waits_when_speed_boundary_still_exceeded():
    h, result, _, plans, _ = _planning_exercise(
        speed_drift_early_wait=True, retry_delay_s=2., speed_drift_boundary='clears')
    assert len(plans) == 2
    assert result['status'] == 'waiting'
    assert '速度' in result['reason']
    assert len([e for e in h.events if e['event'] == 'launch_speed_drift_replan']) == 1
    drift_checks = [e for e in h.events if e['event'] == 'launch_speed_drift_rechecked']
    assert len(drift_checks) == 2
    assert drift_checks[-1]['replan_needed']
    assert not any(e['event'].startswith('launch_speed_boundary_recheck_') for e in h.events)
    assert not any(e['event'] == 'trajectory_locked' for e in h.events)


def test_second_checked_plan_still_rejects_persistent_speed_drift():
    h, result, _, plans, _ = _planning_exercise(
        speed_drift_early_wait=True, retry_delay_s=2., speed_drift_boundary='persists')
    assert len(plans) == 2
    assert result['status'] == 'waiting'
    assert '速度' in result['reason']
    assert len([e for e in h.events if e['event'] == 'launch_speed_drift_rechecked']) == 2
    assert not any(e['event'] == 'trajectory_locked' for e in h.events)


@pytest.mark.parametrize('failure', ['stop', 'stale'])
def test_speed_drift_early_wait_keeps_stop_and_freshness_gates(failure):
    if failure == 'stop':
        with pytest.raises(RuntimeError, match='STOP requested'):
            _planning_exercise(speed_drift_early_wait=True, retry_delay_s=2.,
                               wait_failure=failure)
        return
    h,result,_,plans,saved = _planning_exercise(
        speed_drift_early_wait=True, retry_delay_s=2., wait_failure=failure)
    assert result['status'] == 'waiting'
    assert len(plans) == 2
    assert not saved['intercept.json']['ready']
    assert not any(e['event'] == 'trajectory_locked' for e in h.events)


def test_future_check_time_reserve_avoids_throwaway_plan_without_widening_start_gate():
    h,(_,intercept,locked),suffix_calls,plans,saved = _planning_exercise(
        timing_recovery=True, validation_reserve_s=2.)
    assert len(plans) == 1 and intercept['ready'] and intercept['error_m'] <= .01
    assert len(suffix_calls) == 2
    assert saved['whole_stage_plan_1.json']['plan_validation']['status'] == 'checked'
    assert locked.velocity_m_s == pytest.approx([0.,-.014,0.])
    assert not any(e['event'] == 'intercept_retry_scheduled' for e in h.events)


def test_entry_plan_is_only_an_initial_numerical_guess_with_new_full_validation():
    h,(_,intercept,_),suffix_calls,plans,saved=_planning_exercise(direct_ready=True,entry_numeric_seed=True)
    assert len(plans)==1 and intercept['ready']
    assert suffix_calls==[(0,1.),(1,1.)]
    assert saved['planning_input_1.json']['preferred_seed_source']=='reachable_entry.json:entry.plan'
    assert saved['whole_stage_plan_1.json']['plan_validation']['status']=='checked'
    entry_input = saved['entry_search_input.json']
    assert entry_input['positions'] != entry_input['command_positions']
    assert entry_input['trajectory_center_m'] == pytest.approx(
        next(e for e in h.events if e['event']=='entry_search_reference')['center_agv_m'])
    assert entry_input['velocity_m_s'] == pytest.approx([0.,-.014,0.])
    assert entry_input['planner_options']['travel_height_m'] == .05
    assert entry_input['interior_anchor_search'] is True
    assert entry_input['execution_allowed'] is False


def test_visual_speed_freezes_before_timing_and_is_shared_by_plan_check_and_lock():
    h,(_,intercept,locked),suffix_calls,plans,saved = _planning_exercise(
        direct_ready=True,entry_numeric_seed=True,speed_correction=True,transit_height=.08)
    assert len(plans) == 1 and intercept['ready']
    selected = [e for e in h.events if e['event'] == 'prediction_speed_selected']
    assert len(selected) == 1
    assert h.track.manual_speed_cm_s == 1.4
    assert h.track.snapshot()['speed_source'] == 'stable_visual_once'
    assert saved['prediction_speed_selection.json']['effective_speed_cm_s'] == pytest.approx(1.7)
    assert saved['planning_input_1.json']['velocity_m_s'] == pytest.approx([0.,-.017,0.])
    assert saved['planning_input_1.json']['travel_height_m'] == .08
    assert locked.velocity_m_s == pytest.approx([0.,-.017,0.])
    assert intercept['effective_speed_cm_s'] == pytest.approx(1.7)
    assert suffix_calls == [(0,1.),(1,1.)]


def test_lost_target_after_visual_speed_selection_rejects_checked_plan():
    with pytest.raises(RuntimeError,match='速度校正.*定位已失效'):
        _planning_exercise(direct_ready=True,entry_numeric_seed=True,speed_correction=True,
                           transit_height=.08,invalidate_after_plan=True)


def test_full_replan_uses_fresh_same_target_gap_speed_through_validation_and_start():
    h,(_,intercept,locked),suffix_calls,plans,saved = _planning_exercise(
        timing_recovery=True,entry_numeric_seed=True,speed_correction=True,
        observed_speed=.0132,first_plan_delay_s=5.2)
    assert len(plans) >= 2 and intercept['ready']
    assert saved['planning_input_2.json']['velocity_m_s'] == pytest.approx([0.,-.0132,0.])
    assert saved['prediction_speed_selection_1.json']['effective_speed_cm_s'] == pytest.approx(1.32)
    second = saved['prediction_speed_selection_2.json']
    assert second['effective_speed_cm_s'] == pytest.approx(1.32)
    assert second['source'] == 'visual_gap_recheck'
    assert second['gap_recheck']['reason'] == 'within_speed_drift_budget'
    assert second['selection_trigger'] == 'full_replan'
    assert saved['planning_input_1.json']['velocity_m_s'] == pytest.approx([0.,-.0132,0.])
    assert saved['planning_input_2.json']['velocity_m_s'] == pytest.approx([0.,-.0132,0.])
    assert saved['whole_stage_plan_2.json']['plan_validation']['status'] == 'checked'
    assert len(suffix_calls) == 2*len(plans)
    assert locked.velocity_m_s == pytest.approx([0.,-.0132,0.])
    assert intercept['effective_speed_cm_s'] == pytest.approx(1.32)
    selections = [e for e in h.events if e['event'] == 'prediction_speed_selected']
    assert len(selections) == len(plans)
    assert [e['selection_generation'] for e in selections] == list(range(1, len(plans)+1))
    for generation, velocity in h.validation_velocities + h.start_velocities:
        expected = saved[f'planning_input_{generation}.json']['velocity_m_s']
        assert velocity == pytest.approx(expected)
    assert len(h.validation_velocities) == 2*len(plans)
    assert {generation for generation, _ in h.start_velocities} == set(range(1,len(plans)+1))


def test_full_replan_rejects_cross_axis_gap_as_speed_evidence():
    h = setup_vision(speed_correction=True, target_speed=.0132)
    for index in range(1, 17):
        h.clock.now = 100.+index*.2
        live, _ = h.sample()
        h.accept(live)
    first = h.track.freeze_prediction_speed(h.clock.now)
    assert first['source'] == 'stable_visual_once'

    # The new point stays within the 25 mm target-association corridor, but a
    # 2 cm sideways step makes long-gap speed correction unsuitable.
    h.clock.now = 108.6
    live, _ = h.sample(center=[.42, .5-.0132*8.6, .8])
    h.accept(live)
    gap = h.track.launch_speed_drift(h.clock.now, 1.)
    assert gap['reason'] == 'gap_motion_inconsistent'
    second = h.track.refresh_prediction_speed_for_replan(h.clock.now)
    assert second['source'] == 'manual'
    assert second['effective_speed_cm_s'] == pytest.approx(1.4)
    assert second['selection_generation'] == first['selection_generation']+1


def test_fast_entry_seed_plan_waits_for_its_checked_window_without_replanning():
    h,(_,intercept,_),_,plans,_=_planning_exercise(
        direct_ready=True,entry_numeric_seed=True,early_entry_plan=True)
    assert len(plans)==1 and intercept['ready']
    assert any(e['event']=='intercept_launch_wait_finished' and e['ready'] for e in h.events)
    assert not any(e['event']=='intercept_retry_scheduled' for e in h.events)


@pytest.mark.parametrize('failure',['stop','session'])
def test_scheduled_launch_wait_propagates_stop_and_changed_camera(failure):
    with pytest.raises(RuntimeError,match='STOP requested' if failure=='stop' else '采集会话'):
        _planning_exercise(timing_recovery=True,wait_failure=failure)


@pytest.mark.parametrize('failure',['stale','lost','hand'])
def test_scheduled_launch_wait_never_uses_missing_or_stale_target(failure):
    h,result,_,plans,saved=_planning_exercise(timing_recovery=True,wait_failure=failure)
    assert result['status']=='waiting'
    assert len(plans)==2
    assert not saved['intercept.json']['ready']
    assert not any(e['event']=='intercept_launch_wait_finished' and e['ready'] for e in h.events)


def test_retry_that_overruns_window_uses_actual_arrival_and_cannot_wait_or_force_ready():
    h,(_,intercept,_),_,plans,_=_planning_exercise(timing_recovery=True,retry_delay_s=6.)
    assert len(plans)==3, 'A late retry still needs a new fully checked plan'
    rechecks=[e for e in h.events if e['event']=='intercept_rechecked']
    assert not rechecks[1]['ready'] and rechecks[1]['reason']=='object_passed_planned_grasp'
    assert rechecks[1]['error_m']>.01
    assert len([e for e in h.events if e['event']=='intercept_retry_scheduled'])==1
    assert not any(e['event']=='intercept_launch_wait_started' for e in h.events)
    assert intercept['ready']


def test_production_planning_rebases_same_candidates_and_checks_fresh_target_before_lock():
    h,(plan,intercept,locked),suffix_calls,plans,saved=_planning_exercise()
    assert len(plans)==2, 'New X position observed after first plan must trigger replanning'
    assert suffix_calls==[(0,1.),(1,1.),(0,1.),(1,1.)]
    assert plan['candidate_id']==1
    assert plans[1]['target_position_m'][0]-plans[0]['target_position_m'][0]==pytest.approx(.025)
    assert plan['target_position_m'][0]==pytest.approx(.435)
    assert intercept['latest_seq']==h.track.last_seq
    assert intercept['observation_age_s']<=.5
    assert intercept['prediction_mode']=='latest_visual_until_arm_start'
    reference=next(e for e in h.events if e['event']=='entry_search_reference')
    entry=next(e for e in h.events if e['event']=='entry_reference_rechecked')
    assert reference['visual_updates_adopted'] and not reference['execution_trajectory_locked']
    assert entry['latest_seq']>reference['source_observation']['latest_seq']
    assert entry['correction_agv_m'][1]>.009, 'Entry search reference must not overwrite new vision'
    assert locked.velocity_m_s==pytest.approx([0.,-.014,0.])
    assert locked.tcp_offset_m==pytest.approx([.01,0.,.015])
    expected=locked.estimate(h.clock.now+1.)
    h.track.invalidate('hand_occluded_after_arm_start')
    assert locked.estimate(h.clock.now+1.)['tcp_m']==pytest.approx(expected['tcp_m'])
    assert saved['moving_path_2.json']['status']=='checked'


def test_production_entry_wait_does_not_allow_old_observation_to_start():
    h, result, suffix_calls, plans, saved = _planning_exercise(stale_recheck=True)
    assert result['status'] == 'waiting'
    assert result['reason'].endswith('latest_location_stale')
    assert len(plans) == 1
    assert not saved['intercept.json']['ready']
    assert saved['intercept.json']['observation_age_s'] > .7


@pytest.mark.parametrize('status',['estimated','unavailable'])
def test_current_start_timing_is_only_a_guess_and_cannot_skip_suffix_or_latest_frame(status):
    h,(_,intercept,_),suffix_calls,plans,saved=_planning_exercise(timing_guess_status=status)
    report=next(e for e in h.events if e['event']=='current_start_intercept_timing_guess')
    assert report['status']==status and report['execution_allowed'] is False
    assert len(plans)==2  # The 2.5 cm observed shift still forces a new full plan.
    assert suffix_calls==[(0,1.),(1,1.),(0,1.),(1,1.)]
    assert intercept['latest_seq']==h.track.last_seq and intercept['ready']
    assert saved['moving_path_2.json']['status']=='checked'


def test_planning_input_is_saved_before_failure_and_retry_keeps_both_causes():
    h, result, _, _, saved = _planning_exercise(failed_plan=cad_failure_plan())
    assert result['status'] == 'waiting'
    assert 'right_rh56h1_collision_link' in result['reason']
    assert 'target_depth_missing' in result['reason']
    assert saved['planning_input_1.json']['positions']['torso_Joint'] == .8
    assert saved['planning_input_1.json']['command_origin']['torso_Joint'] == .8
    assert len(saved['planning_input_1.json']['candidates']) == 2
    import json
    json.dumps(saved['planning_input_1.json'], allow_nan=False)
    report = next(e for e in h.events if e['event'] == 'planning_finished')
    assert report['status'] == 'search_budget' and report['elapsed_s'] == 12.
    assert report['blocking_attempts'] == 2
    timeout = next(e for e in h.events if e['event'] == 'target_confirmation_timeout')
    assert timeout['prior_planning_failure']['blocking_pair'] == report['blocking_pair']
    assert 15. <= timeout['elapsed_s'] < 15.06


def test_grasp_endpoint_cad_failure_is_reported_even_without_future_validator():
    plan=dict(status='search_exhausted',elapsed_s=2.4,attempts=[
        dict(reason='grasp_cad',failure=dict(kind='cad',report=dict(
            minimum_pair=['right_rh56h1_collision_link','LZ_it_Link'],
            minimum_distance_m=.00199,margin_m=.002))),
        dict(reason='ik_search_failed')])
    report=failure_details(plan)
    assert report['blocking_pair']==['right_rh56h1_collision_link','LZ_it_Link']
    assert report['blocking_attempts']==1
    assert '1.99 / 要求 2.00 mm' in report['message']


def test_successful_current_timing_guess_cannot_override_stale_latest_frame():
    h,result,_,plans,saved=_planning_exercise(stale_recheck=True,timing_guess_status='estimated')
    assert result['status']=='waiting' and result['reason'].endswith('latest_location_stale')
    assert len(plans)==1 and not saved['intercept.json']['ready']
