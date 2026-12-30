"""Replay independent same-frame cube observations without a board or camera."""
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_cube_phase import CubePhaseAlignment
from g1_move.conveyor_predictive_grasp import LockedTrajectory
from test_conveyor_precision_diagnostics import Model


def setup_motion(sign=-1, *, color='green'):
    track = SimpleNamespace(ready=True, velocity_m_s=np.array([0., sign*.015, 0.]),
                            samples=[(10, 100., np.array([.31, .24, .78]))])
    locked = LockedTrajectory(track, [.01, -.003, .021], fixed_tcp_z_m=.815)
    phase = CubePhaseAlignment(locked, session='s', camera_serial='cam', board_clock_id='boot',
                               object_color=color)
    return locked, phase


def frame(locked, seq, stamp, residual, *, color='green', cross_m=0., z_m=0., age_s=.06):
    yaw = .3
    pose = dict(torso_Joint=yaw, Yaw_Joint=0.)
    transform = Model()._fk(None, pose)
    direction = locked.velocity_m_s / np.linalg.norm(locked.velocity_m_s)
    observed = locked.estimate(stamp)['center_m'] + residual*direction
    observed += cross_m*np.array([-direction[1], direction[0], 0.]) + [0., 0., z_m]
    camera = (transform[:3, :3].T @ observed).tolist()
    identity = dict(source_session='s', camera_serial='cam', seq=seq)
    geometry = dict(identity, status='available', frame_id='color_optical_frame',
                    full_footprint_within_observed_hull=True, geometric_center_camera_m=camera,
                    position_definition='cube_geometric_center_shadow_not_active_target')
    # The visible centroid intentionally differs from the fitted cube center.
    packet = dict(ready=True, error=None,
                  metadata=dict(identity, board_received_monotonic_s=stamp, board_clock_id='boot'),
                  measurement=dict(identity, sample_id=f's:{seq}', status='ready', object_color=color,
                      supported_object_count=1, target_camera_m=[.13,.16,.81],
                      region_observation=dict(accepted=True, cube_geometry_shadow=geometry)))
    state = dict(feedback_fresh=True, board_clock_id='boot', sample_monotonic=stamp+age_s,
                 positions=dict(torso_Joint=yaw+.35, Yaw_Joint=0.), waist_feedback_history_available=True,
                 waist_feedback_history=[dict(received_monotonic_s=stamp, positions=pose)])
    return packet, state


def consume(phase, packet, live):
    return phase.consider(packet, live, Model(), np.eye(4))


def check_shift(locked, phase, along_m):
    target = locked.estimate(108.)
    expected = locked.estimate(108.)
    fitted = phase.corrected_target(target)
    delta = along_m * locked.velocity_m_s / np.linalg.norm(locked.velocity_m_s)
    for field in ('center_m', 'tcp_m'):
        np.testing.assert_allclose(fitted[field], expected[field]+delta, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(target[field], expected[field])
    np.testing.assert_array_equal(fitted['velocity_m_s'], expected['velocity_m_s'])
    assert fitted['position_source'] == (
        'locked_trajectory_with_cube_phase_advance' if along_m else target['position_source'])


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('color,lead,applied', [
    ('green', .006, .006), ('yellow', .0075, .0075),
    ('green', .014, .008), ('yellow', .014, .008),
])
def test_three_consistent_frames_apply_a_single_capped_along_belt_shift(sign, color, lead, applied):
    locked, phase = setup_motion(sign, color=color)
    for i in range(3):
        event = consume(phase, *frame(locked, 11+i, 102.+i*.18, lead, color=color))
        check_shift(locked, phase, applied if i==2 else 0.)
    assert event['applied_m'] == pytest.approx(applied)
    assert event['seqs'] == [11, 12, 13]
    assert event['direction_agv_xy'] == pytest.approx([0.,sign])
    assert event['object_color'] == color
    for i in range(3):
        assert consume(phase, *frame(locked, 20+i, 103.+i*.18, .015, color=color)) is None
    check_shift(locked, phase, applied)


def test_yellow_requires_clearer_lead_than_green():
    for color, applied in [('green', .0055), ('yellow', 0.)]:
        locked, phase = setup_motion(color=color)
        for i in range(3):
            consume(phase, *frame(locked, 11+i, 102.+i*.18, .0055, color=color))
        check_shift(locked, phase, applied)


def test_yellow_high_approach_accepts_the_recorded_three_frame_lead_before_descent():
    locked, phase = setup_motion(color='yellow')
    # 15:43:52 trial, three distinct high-approach samples. Times are relative
    # to the first recorded frame, with its board receipt age preserved.
    frames = [
        (171308, 0.,         .242956700, .006929110, -.005909633, .014756066),
        (171312, .132661023, .376820859, .007203249, -.005737383, .014721388),
        (171322, .466492905, .198176534, .006869033, -.006197639, .014927713),
    ]
    decisions = [consume(phase, *frame(locked, seq, 102.+dt, along, color='yellow',
                                       age_s=age, cross_m=cross, z_m=z))
                 for seq, dt, age, along, cross, z in frames]
    assert decisions[:2] == [None, None]
    assert decisions[2]['seqs'] == [171308, 171312, 171322]
    assert decisions[2]['source_span_s'] == pytest.approx(.466492905)
    assert decisions[2]['latest_frame_age_s'] == pytest.approx(.198176534)
    assert decisions[2]['applied_m'] == pytest.approx(.006929110)
    assert consume(phase, *frame(locked, 171325, 102.62, .012, color='yellow')) is None
    check_shift(locked, phase, .006929110)


@pytest.mark.parametrize('color', ['blue', 'auto', None, []])
def test_alignment_requires_an_explicit_supported_color(color):
    with pytest.raises(ValueError, match='locked yellow or green object'):
        setup_motion(color=color)


@pytest.mark.parametrize('times,errors', [
    ((102.,102.16,102.32),(-.012,-.012,-.012)),
    ((102.,102.16,102.32),(.002,.003,.001)),
    ((102.,102.16,102.32),(.022,.023,.022)),
    ((102.,102.16,102.32),(.005,.014,.006)),
    ((102.,102.04,102.08),(.012,.012,.012)),
    ((102.,102.5,103.),(.012,.012,.012)),
])
def test_reverse_jitter_or_an_unqualified_evidence_window_preserves_locked_target(times, errors):
    locked, phase = setup_motion()
    for i,(stamp,error) in enumerate(zip(times,errors)):
        consume(phase,*frame(locked,11+i,stamp,error))
    check_shift(locked, phase, 0.)


@pytest.mark.parametrize('problem', [
    'yellow', 'wrong_serial', 'wrong_boot', 'wrong_measurement_seq', 'wrong_geometry_seq',
    'ambiguous', 'stale', 'no_pose', 'unsupported_geometry', 'duplicate',
])
def test_invalid_middle_observation_cannot_count_as_third_vote(problem):
    locked, phase = setup_motion()
    first = frame(locked, 11, 102., .008)
    consume(phase,*first)
    packet,live = frame(locked,12,102.18,.008)
    measurement = packet['measurement']
    if problem=='yellow':
        measurement['object_color']='yellow'
    elif problem=='wrong_serial':
        packet['metadata']['camera_serial']='other'
    elif problem=='wrong_boot':
        live['board_clock_id']='other'
    elif problem=='wrong_measurement_seq':
        measurement['seq']=11
    elif problem=='wrong_geometry_seq':
        measurement['region_observation']['cube_geometry_shadow']['seq']=11
    elif problem=='ambiguous':
        measurement['supported_object_count']=2
    elif problem=='stale':
        live['sample_monotonic']+=.5
    elif problem=='no_pose':
        live['waist_feedback_history_available']=False
    elif problem=='unsupported_geometry':
        measurement['region_observation']['accepted']=False
    elif problem=='duplicate':
        packet,live=first
    consume(phase,packet,live)
    consume(phase,*frame(locked,13,102.36,.008))
    check_shift(locked, phase, 0.)


def test_selected_frame_or_older_sequence_cannot_supply_new_evidence():
    locked, _ = setup_motion()
    phase = CubePhaseAlignment(locked, session='s', camera_serial='cam', board_clock_id='boot',
                               object_color='green', locked_seq=12)
    for i,seq in enumerate([11,12,13,14]):
        consume(phase,*frame(locked,seq,102.+i*.17,.007))
    check_shift(locked,phase,0.)
    decision = consume(phase,*frame(locked,15,102.68,.007))
    assert decision['seqs'] == [13,14,15]


@pytest.mark.parametrize('color,other', [('green', 'yellow'), ('yellow', 'green')])
def test_intervening_different_color_requires_new_evidence(color, other):
    locked, phase = setup_motion(color=color)
    for i in range(4):
        packet,live = frame(locked,11+i,102.+i*.17,.008, color=other if i == 1 else color)
        consume(phase,packet,live)
    check_shift(locked,phase,0.)
    decision = consume(phase,*frame(locked,15,102.68,.008, color=color))
    assert decision['seqs'] == [13,14,15]
