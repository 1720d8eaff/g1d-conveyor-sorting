"""Second-step speed profiles through the real limiter; no DDS or devices."""
from types import SimpleNamespace

import pytest

from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS, MOTOR_INDICES
from test_conveyor_stream_bridge import backend_module, bridge


def session_pair(fast_profile='grasp_2x'):
    module = backend_module(SimpleNamespace(board=100.))
    names = LEFT_JOINTS+WAIST_JOINTS
    initial = {MOTOR_INDICES[name]: 0. for name in names}
    initial[MOTOR_INDICES['torso_Joint']] = -2.
    targets = [initial[MOTOR_INDICES[name]] for name in names]
    targets[names.index(LEFT_JOINTS[0])] = 1.8
    targets[names.index('torso_Joint')] = 2.
    sessions = [module.StreamSetpointSession(profile, names, initial, 100., .5, 60., profile)
                for profile in ('simulation_aligned', fast_profile)]
    return sessions, targets


@pytest.mark.parametrize('profile,scale', [
    ('grasp_2x', 2.), ('grasp_3x', 3.), ('grasp_3_5x', 3.5), ('grasp_4x', 4.)])
def test_board_start_accepts_fast_profile_and_reports_its_actual_limits(bridge, profile, scale):
    response = bridge.observer.stream_request('start', dict(session_id='grasp-2x-test',
        joint_names=LEFT_JOINTS+WAIST_JOINTS, speed_profile=profile, max_duration_s=60.))
    assert response['accepted'], response['message']
    stream = response['stream']
    assert stream['speed_profile'] == profile
    assert stream['speed_limits'] == pytest.approx([.75*scale]*9)
    assert stream['acceleration_limits'] == pytest.approx([1.4*scale]*7+[.3*scale]*2)
    # This request still uses the same stop latch, rather than another writer.
    response = bridge.observer.stream_request('stop', dict(
        session_id=stream['session_id'], stream_token=stream['stream_token']))
    assert response['accepted']
    assert bridge.backend._cancel_event.is_set()


def test_grasp_2x_doubles_arm_and_waist_motion_without_changing_one_x():
    sessions, targets = session_pair()
    arm, waist = MOTOR_INDICES[LEFT_JOINTS[0]], MOTOR_INDICES['torso_Joint']
    peaks = [{arm: 0., waist: 0.} for _ in sessions]
    for tick in range(1, 1301):
        now = 100.+tick*.002
        for index, session in enumerate(sessions):
            if tick == 1 or tick % 25 == 0:
                session.accept(dict(seq=tick, positions=targets,
                    issued_at_monotonic=now, valid_for_s=.45), now)
            previous_velocity = dict(session.velocities)
            session.step(now)
            for joint in (arm, waist):
                peaks[index][joint] = max(peaks[index][joint], abs(session.velocities[joint]))
                acceleration = (1.4 if joint == arm else .3)*(index+1)
                assert abs(session.velocities[joint]-previous_velocity[joint]) <= acceleration*.002+1e-10
        if tick == 100:  # Before either profile reaches its speed ceiling.
            assert sessions[0].velocities[arm] == pytest.approx(.28)
            assert sessions[1].velocities[arm] == pytest.approx(.56)
            assert sessions[0].velocities[waist] == pytest.approx(.06)
            assert sessions[1].velocities[waist] == pytest.approx(.12)
    assert peaks[0] == pytest.approx({arm: .75, waist: .75})
    assert peaks[1] == pytest.approx({arm: 1.5, waist: 1.5})


@pytest.mark.parametrize('profile,scale', [('grasp_3x', 3.), ('grasp_3_5x', 3.5), ('grasp_4x', 4.)])
def test_fast_profile_integrates_scaled_acceleration_with_its_speed_ceiling(profile, scale):
    sessions, targets = session_pair(profile)
    session = sessions[1]
    arm, waist = MOTOR_INDICES[LEFT_JOINTS[0]], MOTOR_INDICES['torso_Joint']
    peaks = {arm: 0., waist: 0.}
    for tick in range(1, 1301):
        now = 100.+tick*.002
        if tick == 1 or tick % 25 == 0:
            session.accept(dict(seq=tick, positions=targets,
                issued_at_monotonic=now, valid_for_s=.45), now)
        previous_velocity = dict(session.velocities)
        session.step(now)
        for joint, acceleration in ((arm, 1.4*scale), (waist, .3*scale)):
            speed = abs(session.velocities[joint])
            peaks[joint] = max(peaks[joint], speed)
            assert speed <= .75*scale+1e-10
            assert abs(session.velocities[joint]-previous_velocity[joint]) <= acceleration*.002+1e-10
        if tick == 100:
            assert session.velocities[arm] == pytest.approx(.28*scale)
            assert session.velocities[waist] == pytest.approx(.06*scale)
    assert peaks[arm] == pytest.approx(.75*scale)
    # The finite waist travel starts braking before reaching the new ceiling.
    assert 1.5 < peaks[waist] <= .75*scale


@pytest.mark.parametrize('profile', ['grasp_2x', 'grasp_3x', 'grasp_3_5x', 'grasp_4x'])
def test_fast_profile_finishes_with_bounded_braking_and_original_session_deadline(profile):
    sessions, targets = session_pair(profile)
    session = sessions[1]
    for tick in range(1, 501):
        now = 100.+tick*.002
        if tick == 1 or tick % 25 == 0:
            session.accept(dict(seq=tick, positions=targets,
                issued_at_monotonic=now, valid_for_s=.45), now)
        session.step(now)
    assert max(abs(value) for value in session.velocities.values()) > .75
    session.request_finish()
    for tick in range(1, 1601):
        previous_velocity = dict(session.velocities)
        session.step(101.+tick*.002)
        for joint, acceleration in session.acceleration_limits.items():
            assert abs(session.velocities[joint]-previous_velocity[joint]) <= acceleration*.002+1e-10
        if session.finished:
            break
    assert session.finished and session.completed
    assert tick*.002 < 3.2
    assert all(value == pytest.approx(0.) for value in session.velocities.values())

    session = session_pair(profile)[0][1]
    stationary = [session.positions[index] for index in session.indices]
    for tick in range(600):
        now = 100.+tick*.1
        session.accept(dict(seq=tick, positions=stationary,
            issued_at_monotonic=now, valid_for_s=.45), now)
        session.step(now)
    with pytest.raises(ValueError, match='超时'):
        session.accept(dict(seq=600, positions=stationary,
            issued_at_monotonic=160., valid_for_s=.45), 160.)
    session.step(160.)
    session.step(160.11)
    assert session.finished and not session.completed
    assert session.reason == 'duration_timeout'


@pytest.mark.parametrize('profile,joint,velocity,allowed', [
    ('grasp_2x', LEFT_JOINTS[0], 1.6, True),
    ('grasp_2x', 'torso_Joint', -1.6, True),
    ('grasp_2x', 'Yaw_Joint', 1.6, True),
    ('simulation_aligned', LEFT_JOINTS[0], 1.6, False),
    ('legacy', LEFT_JOINTS[0], 1.6, False),
    ('grasp_2x', 'right_shoulder_pitch_joint', 1.6, False),
    ('grasp_2x', LEFT_JOINTS[0], 2.1, False),
    ('grasp_2x', 'torso_Joint', -2.1, False),
    ('grasp_3x', LEFT_JOINTS[0], 2.6, True),
    ('grasp_3x', 'torso_Joint', -2.6, True),
    ('grasp_3x', 'Yaw_Joint', 2.6, True),
    ('grasp_3x', 'right_shoulder_pitch_joint', 1.6, False),
    ('grasp_3x', LEFT_JOINTS[0], 3.1, False),
    ('grasp_3x', 'torso_Joint', -3.1, False),
    ('grasp_3_5x', LEFT_JOINTS[0], 3.1, True),
    ('grasp_3_5x', 'torso_Joint', -3.1, True),
    ('grasp_3_5x', 'Yaw_Joint', 3.1, True),
    ('grasp_3_5x', 'right_shoulder_pitch_joint', 1.6, False),
    ('grasp_3_5x', LEFT_JOINTS[0], 3.6, False),
    ('grasp_3_5x', 'torso_Joint', -3.6, False),
    ('grasp_3_5x', 'Yaw_Joint', 3.6, False),
    ('grasp_4x', LEFT_JOINTS[0], 3.6, True),
    ('grasp_4x', 'torso_Joint', -3.6, True),
    ('grasp_4x', 'Yaw_Joint', 3.6, True),
    ('grasp_4x', 'right_shoulder_pitch_joint', 1.6, False),
    ('grasp_4x', LEFT_JOINTS[0], 4.1, False),
    ('grasp_4x', 'torso_Joint', -4.1, False),
    ('grasp_4x', 'Yaw_Joint', 4.1, False),
])
def test_real_stream_loop_scopes_measured_speed_guard_to_profile(
        bridge, profile, joint, velocity, allowed):
    b = bridge
    response = b.observer.stream_request('start', dict(
        session_id='measured-speed-test', joint_names=LEFT_JOINTS+WAIST_JOINTS,
        speed_profile=profile, max_duration_s=60.))
    assert response['accepted'], response['message']
    session = b.backend._stream_session
    b.backend._cache._dq[MOTOR_INDICES[joint]] = velocity
    writes, statuses = [], []
    b.backend._publish_status = lambda *args: statuses.append(args)

    def write(values):
        writes.append(dict(values))
        b.targets.update(values)

    def step_clock(dt):
        b.clock.board += dt

    b.backend._writer.update_targets = write
    b.module.UnitreeTrajectoryBackend._execute_stream.__globals__['time'] = SimpleNamespace(
        monotonic=lambda: b.clock.board, sleep=step_clock)
    # Exercise the actual guard -> step -> writer chain, including finish/brake.
    session.request_finish()
    b.backend._execute_stream(session, b.backend._writer)
    assert session.completed is allowed, statuses
    if allowed:
        assert writes and b.backend._state == 'ARMED'
        assert statuses[-1][1] == 'succeeded'
    else:
        assert not writes and session.reason == 'execution_fault'
        assert b.backend._state == 'RECOVERY_REQUIRED'
        assert '运行速度过大' in statuses[-1][2]


@pytest.mark.parametrize('profile', ['grasp_2x', 'grasp_3x', 'grasp_3_5x', 'grasp_4x'])
def test_non_stream_check_keeps_original_guard_despite_selected_fast_profile(bridge, profile):
    b = bridge
    response = b.observer.stream_request('start', dict(
        session_id='old-check-test', joint_names=LEFT_JOINTS+WAIST_JOINTS,
        speed_profile=profile, max_duration_s=60.))
    assert response['accepted'], response['message']
    b.backend._cache._dq[MOTOR_INDICES[LEFT_JOINTS[0]]] = 1.6
    with pytest.raises(RuntimeError, match='运行速度过大'):
        b.backend._check_running_safety(b.backend._writer)
    assert b.module.MAX_RUNNING_ABS_DQ == 1.0
