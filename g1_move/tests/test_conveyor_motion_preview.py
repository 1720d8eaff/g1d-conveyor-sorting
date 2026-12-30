"""Read-only preview checks use recorded packets; no camera, HTTP or robot IO."""
from copy import deepcopy
import importlib.util
import math
import threading
import time

import numpy as np
import pytest


SETTINGS = dict(mode='manual', manual_speed_cm_s=4.)


def preview_module():
    assert importlib.util.find_spec('g1_move.conveyor_motion_preview') is not None, 'read-only preview component is missing'
    return importlib.import_module('g1_move.conveyor_motion_preview')


def until(predicate):
    deadline = time.monotonic()+2.
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.003)
    raise AssertionError('preview did not reach expected state')


def torso_pose(waist, lift):
    yaw = waist['torso_Joint']
    c, s = math.cos(yaw), math.sin(yaw)
    pose = np.eye(4)
    pose[:2, :2] = [[c, -s], [s, c]]
    pose[2, 3] = .8+lift
    return pose


class Vision:
    def __init__(self):
        self.packet = None
        self.started = threading.Event()
        self.closed = threading.Event()

    def start(self):
        self.started.set()
        return self

    def read_latest(self):
        return deepcopy(self.packet)

    def close(self):
        self.closed.set()


class Board:
    def __init__(self):
        self.state = {}
        self.calls = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def request(self, path):
        assert path == '/state/live'
        self.calls.append(path)
        self.entered.set()
        assert self.release.wait(2.)
        return deepcopy(self.state)


class Fixture:
    def __init__(self, root):
        self.now = 10.
        self.board = Board()
        self.visions = []
        self.reference = (.15, dict(kind='column_motion_result_snapshot', boot_id='board-boot',
            current_boot_verified=True, zero_confirmed_this_boot=True, continuous_feedback=False))
        self.calibration = dict(T_torso_camera=np.eye(4).tolist(), camera_serial='camera',
                                camera_status='inherited_unverified')
        def factory(**kwargs):
            assert kwargs['clock_id'] == 'host-boot'
            value = Vision()
            self.visions.append(value)
            return value
        self.preview = preview_module().MotionPreview(root, self.board, clock=lambda: self.now,
            clock_id='host-boot', vision_factory=factory, torso_fk=torso_pose,
            reference_reader=lambda: deepcopy(self.reference),
            calibration_reader=lambda: deepcopy(self.calibration), poll_interval_s=.002)
        self.settings = deepcopy(SETTINGS)

    def state(self):
        return self.preview.snapshot(self.settings, enabled=True)

    def start(self):
        self.state()
        until(lambda: self.visions and self.visions[-1].started.is_set())

    def feed(self, seq, *, session='session', serial='camera', boot='board-boot', status='ready',
             moving_camera=True, observed_identity=None, wait=True):
        self.now = 10.+seq*.1
        stamp = 1000.+seq*.1
        waist = dict(torso_Joint=seq*.0075 if moving_camera else 0., Yaw_Joint=.02)
        transform = torso_pose(waist, .15)
        world = np.array([.45+seq*.002, .15, 1.])
        point = transform[:3, :3].T@(world-transform[:3, 3])
        self.board.state = dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
            lowstate_age=.001, mode_machine=5, mode_pr=0, board_clock_id=boot,
            sample_monotonic=stamp+.1, positions=waist,
            waist_feedback_history_available=True,
            waist_feedback_history=[dict(received_monotonic_s=stamp, positions=waist)])
        packet = dict(metadata=dict(host_clock_id='host-boot', host_received_monotonic_s=self.now-.1,
            board_received_monotonic_s=stamp, camera_serial=serial, source_session=session, seq=seq),
            measurement=dict(status=status, target_camera_m=point.tolist(), source_session=session,
                camera_serial=serial, seq=seq, sample_id=f'{session}:{seq}'),
            observed_local_monotonic_s=self.now-.02, received_local_monotonic_s=self.now-.01,
            source_age_s=.1, ready=status == 'ready')
        if observed_identity:
            packet['measurement'].update(observed_identity)
        self.visions[-1].packet = packet
        if not wait:
            return None
        return until(lambda: (out if (out := self.state()).get('source_seq') == seq
                              and out.get('source_session') == session else None))

    def trained(self):
        self.start()
        for seq in range(9):
            out = self.feed(seq)
        return out

    def close(self):
        self.board.release.set()
        self.preview.close()
        until(lambda: all(v.closed.is_set() for v in self.visions))


@pytest.fixture
def fixture(tmp_path):
    value = Fixture(tmp_path)
    try:
        yield value
    finally:
        value.close()


def test_inactive_snapshot_never_starts_observer_or_reads_board(tmp_path):
    f = Fixture(tmp_path)
    try:
        out = f.preview.snapshot(SETTINGS)
        assert out['current'] is False
        assert out['reason'] == 'preview_disabled'
        assert f.visions == [] and f.board.calls == []
    finally:
        f.close()


def test_real_frame_pose_removes_camera_motion_and_keeps_visual_and_manual_speeds(fixture):
    out = fixture.trained()
    assert out['current'] is True
    assert out['visual_speed_cm_s'] == pytest.approx(2.)
    assert out['prediction_speed_cm_s'] == pytest.approx(4.)
    assert out['velocity_source'] == 'manual' and out['direction_status'] == 'observed'
    expected_direction = [math.cos(.06), -math.sin(.06), 0.]
    np.testing.assert_allclose(out['direction_vector'], expected_direction, atol=1e-9)
    assert out['receive_age_s'] == pytest.approx(.1)
    assert out['source_session'] == 'session' and out['sample_id'] == 'session:8'
    assert out['frame_id'] == 'torso_link' and out['execution_allowed'] is False
    assert all(p['status'] == 'ok' for p in out['display_predictions']['points'])
    assert len(fixture.board.calls) == 9
    fixture.state(); fixture.state()
    time.sleep(.02)
    assert len(fixture.board.calls) == 9, 'one board GET per new source frame'


def test_manual_base_direction_uses_same_frame_pose_before_visual_speed_is_ready(fixture):
    fixture.settings['manual_direction'] = 'robot_left'
    fixture.start()
    for seq in [0, 2, 4]:
        out = fixture.feed(seq)
    assert out['visual_speed_cm_s'] is None
    assert out['prediction_speed_cm_s'] == 4.
    assert out['direction_status'] == 'manual'
    yaw = 4*.0075
    assert out['direction_vector'] == pytest.approx([math.sin(yaw), math.cos(yaw), 0.])
    pose = torso_pose(dict(torso_Joint=yaw), .15)
    for point in out['display_predictions']['points']:
        # Last observed AGV center + receipt age + display horizon, no visual velocity authority.
        agv = np.array([.458, .15+.04*(.1+point['horizon_s']), 1.])
        assert point['position_m'] == pytest.approx(pose[:3, :3].T@(agv-pose[:3, 3]))
    failed = fixture.feed(5, status='waiting')
    assert failed['current'] is False
    restarted = fixture.feed(6)
    assert restarted['direction_vector'] is None
    assert all(p['position_m'] is None for p in restarted['display_predictions']['points'])


def test_manual_direction_cannot_bypass_missing_same_frame_waist_pose(fixture):
    fixture.settings['manual_direction'] = 'robot_left'
    fixture.start()
    fixture.board.release.clear()
    fixture.feed(0, wait=False)
    assert fixture.board.entered.wait(1.)
    fixture.board.state.pop('waist_feedback_history')
    fixture.board.state['waist_feedback_history_available'] = False
    fixture.board.release.set()
    out = until(lambda: (s if (s := fixture.state()).get('source_seq') == 0 else None))
    assert out['current'] is False
    assert out['direction_vector'] is None
    assert all(p['position_m'] is None for p in out['display_predictions']['points'])


def test_elapsed_local_age_expires_points_without_comparing_remote_clock(fixture):
    fixture.trained()
    fixture.now += 1.01
    out = fixture.state()
    assert out['current'] is False
    assert out['receive_age_s'] == pytest.approx(1.11)
    assert out['reason'] == 'stale_observation'
    assert all(p['status'] == 'unavailable' and p['position_m'] is None
               for p in out['display_predictions']['points'])


@pytest.mark.parametrize('field,value,reason', [
    ('serial', 'other-camera', 'camera_serial_mismatch'),
    ('boot', 'other-board-boot', 'column_reference_boot_mismatch'),
    ('status', 'waiting', 'target_not_ready'),
    ('observed_identity', dict(seq=99), 'measurement_frame_identity_mismatch'),
    ('observed_identity', dict(sample_id='another-session:9'), 'measurement_frame_identity_mismatch'),
])
def test_unusable_observation_never_reuses_old_prediction(fixture, field, value, reason):
    fixture.trained()
    out = fixture.feed(9, **{field: value})
    assert out['current'] is False and out['reason'] == reason
    assert all(p['status'] == 'unavailable' for p in out['display_predictions']['points'])


def test_session_change_and_manual_speed_change_start_fresh_histories(fixture):
    fixture.trained()
    out = fixture.feed(9, session='second-session')
    assert out['visual_speed_cm_s'] is None
    assert all(p['status'] == 'unavailable' for p in out['display_predictions']['points'])
    fixture.settings['manual_speed_cm_s'] = 7.
    out = fixture.state()
    assert out['current'] is False and out['visual_speed_cm_s'] is None
    until(lambda: len(fixture.visions) == 2 and fixture.visions[-1].started.is_set())
    out = fixture.feed(10, session='second-session')
    assert out['visual_speed_cm_s'] is None
    assert out['manual_speed_cm_s'] == 7.


def test_pause_resume_during_blocked_board_get_is_prompt_and_old_generation_cannot_publish(fixture):
    fixture.start()
    fixture.board.release.clear()
    fixture.feed(0, wait=False)
    assert fixture.board.entered.wait(1.)
    began = time.monotonic()
    off = fixture.preview.snapshot(fixture.settings, enabled=False)
    again = fixture.state()
    assert time.monotonic()-began < .1
    assert off['current'] is False and again['current'] is False
    assert off['source_seq'] is None and again['source_seq'] is None
    fixture.board.release.set()
    until(lambda: len(fixture.visions) == 2 and fixture.visions[-1].started.is_set())
    assert fixture.visions[0].closed.is_set()
    assert fixture.state()['source_seq'] is None
    out = fixture.feed(1)
    assert out['visual_speed_cm_s'] is None


def test_pure_torso_fk_uses_original_urdf_limits_and_split_column(tmp_path):
    urdf = tmp_path/'robot.urdf'
    urdf.write_text('''<robot name="test">
      <joint name="LZ_mt_Joint" type="prismatic"><parent link="AGV_link"/><child link="a"/>
        <axis xyz="0 0 1"/><limit lower="0" upper=".3"/></joint>
      <joint name="LZ_it_Joint" type="prismatic"><parent link="a"/><child link="b"/>
        <axis xyz="0 0 1"/><limit lower="0" upper=".3"/></joint>
      <joint name="Yaw_Joint" type="revolute"><parent link="b"/><child link="c"/>
        <axis xyz="0 1 0"/><limit lower="-1" upper="1"/></joint>
      <joint name="torso_Joint" type="revolute"><parent link="c"/><child link="torso_link"/>
        <origin xyz="0 0 .8"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>
      </robot>''')
    fk = preview_module().TorsoFK(tmp_path, urdf_path=urdf)
    result = fk(dict(torso_Joint=math.pi/2, Yaw_Joint=0.), .15)
    np.testing.assert_allclose(result[:3, 3], [0, 0, .95])
    np.testing.assert_allclose(result[:3, :3]@[1, 0, 0], [0, 1, 0], atol=1e-12)
    with pytest.raises(ValueError):
        fk(dict(torso_Joint=3., Yaw_Joint=0.), .15)


def test_new_boot_and_rebound_camera_serial_do_not_inherit_velocity(fixture):
    fixture.trained()
    fixture.reference[1]['boot_id'] = 'next-boot'
    out = fixture.feed(9, boot='next-boot')
    assert out['current'] is True and out['visual_speed_cm_s'] is None
    fixture.calibration['camera_serial'] = 'replacement-camera'
    out = fixture.feed(10, boot='next-boot', serial='replacement-camera')
    assert out['current'] is True and out['visual_speed_cm_s'] is None


def test_blocking_get_time_is_included_and_stale_lowstate_does_not_publish(fixture):
    fixture.trained()
    real_request = fixture.board.request
    def delayed(path):
        result = real_request(path)
        fixture.now += .08
        return result
    fixture.board.request = delayed
    out = fixture.feed(9)
    assert out['current'] is True and out['receive_age_s'] == pytest.approx(.18)
    def stale(path):
        result = real_request(path)
        fixture.now += .11
        return result
    fixture.board.request = stale
    out = fixture.feed(10)
    assert out['current'] is False and out['reason'] == 'fresh_board_feedback_required'


def test_missing_waist_history_and_mismatched_host_clock_never_guess_pose(fixture):
    fixture.trained()
    fixture.feed(9, wait=False)
    fixture.board.state['waist_feedback_history_available'] = False
    out = until(lambda: (out if (out := fixture.state()).get('source_seq') == 9 else None))
    assert out['current'] is False and out['reason'] == 'waist_feedback_history_unavailable'
    fixture.feed(10, wait=False)
    fixture.visions[-1].packet['metadata']['host_clock_id'] = 'old-host-boot'
    out = until(lambda: (out if (out := fixture.state()).get('source_seq') == 10 else None))
    assert out['current'] is False and out['reason'] == 'source_host_clock_mismatch'
    assert all(p['position_m'] is None for p in out['display_predictions']['points'])
