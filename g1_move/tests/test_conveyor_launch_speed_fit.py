"""Planning-gap speed replay; all positions are already in fixed AGV_link."""

import pytest

from g1_move.conveyor_predictive_grasp import ThreeFrameTrack


# Minimal accepted planning_vision_update rows from the 2026-11-17 trials.
# These observations preserve the actual sample spacing and millimetre noise
# without depending on local, unshipped run logs at test time.
RECORDED = {
    'first': (
        28972,
        [
            (28713, 1538.202336380, .377428464, .343472647, .784589380),
            (28760, 1539.770324801, .376478088, .323809916, .782317639),
            (28771, 1540.137109759, .376363568, .318129184, .784457986),
            (28794, 1540.904393624, .376220123, .308345044, .783537608),
            (28805, 1541.271227815, .377517754, .304084316, .785330585),
            (28810, 1541.438056799, .377293606, .302740010, .784012977),
            (28812, 1541.504845514, .377305455, .301867954, .784299990),
            (28818, 1541.705015901, .377313883, .298432585, .783809773),
            (28942, 1545.841634109, .374359495, .247924618, .785160370),
            (28972, 1546.842714693, .374363542, .236059949, .784317848),
            (29084, 1550.579872222, .372893896, .192080143, .785148873),
        ],
        (1.2140, 1.2265, 1.1768, 1.2111),
    ),
    'second': (
        33791,
        [
            (33545, 1699.385252255, .378011812, .453320452, .789819151),
            (33580, 1700.552610195, .378399307, .440590357, .784622092),
            (33584, 1700.686114955, .376240532, .437158130, .787878890),
            (33590, 1700.886163788, .378592830, .435112851, .787331793),
            (33597, 1701.119760966, .378421666, .432237637, .785405773),
            (33623, 1701.987376791, .378939185, .420731608, .783181504),
            (33627, 1702.120286560, .377978921, .419536097, .784387553),
            (33638, 1702.487299080, .376490391, .415315796, .783850316),
            (33791, 1707.590921766, .376358091, .350147855, .786256607),
            (33907, 1711.460325765, .376556047, .302473805, .782906288),
        ],
        (1.2769, 1.2704, 1.2321, 1.2559),
    ),
    'third': (
        38124,
        [
            (37919, 1845.322824922, .374282073, .391964470, .787171119),
            (37925, 1845.523223738, .378826952, .388028349, .786270385),
            (37932, 1845.756543278, .378657466, .384734956, .785454428),
            (37947, 1846.256947133, .374271151, .378093272, .785936145),
            (37973, 1847.124324344, .376083258, .365743189, .789595743),
            (37979, 1847.324786004, .378443966, .363998447, .786715666),
            (37983, 1847.458160077, .376916337, .361773412, .788486518),
            (37987, 1847.591021050, .377606424, .359752243, .787957274),
            (38118, 1851.960937286, .375840872, .303107369, .786872498),
            (38124, 1852.161171825, .376732332, .298678133, .787905969),
            (38229, 1855.663483014, .374018111, .256606367, .788588592),
        ],
        (1.3364, 1.3271, 1.2013, 1.2977),
    ),
}


def _track():
    return ThreeFrameTrack('session', 'camera', 1.5, horizontal_only=True,
                           manual_direction='robot_right', collect_speed_history=True)


def _observe(track, row):
    seq, stamp, x, y, z = row
    assert track.observe('session', 'camera', seq, stamp, [x, y, z])


@pytest.mark.parametrize('trial', ('first', 'second', 'third'))
def test_recorded_planning_gap_replay_uses_checked_trend_without_extra_replan(trial):
    replan_seq, rows, (endpoint1, fit1, endpoint2, fit2) = RECORDED[trial]
    track = _track()
    for row in rows[:8]:
        _observe(track, row)
    assert track.freeze_prediction_speed(rows[7][1]+.35)['source'] == 'manual'

    first_end = next(i for i, row in enumerate(rows) if row[0] == replan_seq)
    for row in rows[8:first_end+1]:
        _observe(track, row)
    first = track.launch_speed_drift(rows[first_end][1]+.35, 17.)
    assert first['replan_needed'] and first['launch_allowed']
    assert first['speed_drift_estimator'] == 'quality_checked_multi_frame'
    assert first['gap_endpoint_speed_cm_s'] == pytest.approx(endpoint1, abs=.0001)
    assert first['observed_speed_cm_s'] == pytest.approx(fit1, abs=.0001)

    selected = track.refresh_prediction_speed_for_replan(rows[first_end][1]+.36,
                                                        gap_evidence=first)
    assert selected['source'] == 'visual_gap_recheck'
    assert selected['effective_speed_cm_s'] == pytest.approx(fit1, abs=.0001)
    for row in rows[first_end+1:]:
        _observe(track, row)
    last = rows[-1]
    second = track.launch_speed_drift(last[1]+.35, 9.142857142857142)
    assert not second['replan_needed'] and second['launch_allowed']
    assert second['speed_drift_estimator'] == 'quality_checked_multi_frame'
    assert second['gap_endpoint_speed_cm_s'] == pytest.approx(endpoint2, abs=.0001)
    assert second['observed_speed_cm_s'] == pytest.approx(fit2, abs=.0001)
    assert abs(second['gap_residual_m']) < .004


def test_real_in_band_speed_change_still_requires_a_fresh_plan():
    track = _track()
    initial = [(i, 10.+.3*i, .4, .4-.015*.3*i, .8) for i in range(8)]
    for row in initial:
        _observe(track, row)
    assert track.freeze_prediction_speed(initial[-1][1]+.1)['source'] == 'manual'
    anchor_y = initial[-1][3]
    for seq, stamp in enumerate((13., 14., 15., 16.), 8):
        _observe(track, (seq, stamp, .4, anchor_y-.0175*(stamp-initial[-1][1]), .8))
    evidence = track.launch_speed_drift(16.1, 17.)
    assert evidence['speed_drift_estimator'] == 'quality_checked_multi_frame'
    assert evidence['gap_endpoint_speed_cm_s'] == pytest.approx(1.75)
    assert evidence['observed_speed_cm_s'] > 1.6
    assert evidence['replan_needed'] and evidence['launch_allowed']


def test_unstable_short_early_window_falls_back_to_gap_endpoint():
    # 09:36 run: the first half of the eight rows spans only 0.467 s;
    # its apparent speed also disagrees with the second half.
    rows = [
        (42584, 2001.000785519, .373125261, .116045305, .782697072),
        (42588, 2001.134070393, .371937553, .119485230, .782267882),
        (42590, 2001.200714798, .372406260, .116269403, .783396960),
        (42598, 2001.467772298, .374500352, .108746631, .781989421),
        (42601, 2001.567987277, .372839914, .108658363, .782638877),
        (42745, 2006.371807172, .371608025, .048069766, .783248031),
        (42747, 2006.438203474, .371527016, .047287470, .783352084),
        (42751, 2006.571170449, .370817765, .045642282, .782862397),
    ]
    track = _track()
    for row in rows[:5]:
        _observe(track, row)
    track.freeze_prediction_speed(rows[4][1]+.1)
    for row in rows[5:]:
        _observe(track, row)
    evidence = track.launch_speed_drift(rows[-1][1]+.1, 17.)
    assert evidence['visual_fit'] is None
    assert evidence['speed_drift_estimator'] == 'gap_endpoint'
    assert evidence['observed_speed_cm_s'] == pytest.approx(
        evidence['gap_endpoint_speed_cm_s'])


def test_sparse_history_keeps_existing_gap_endpoint_decision():
    track = _track()
    for i in range(3):
        _observe(track, (i, 10.+.25*i, .4, .3-.015*.25*i, .8))
    track.freeze_prediction_speed(10.6)
    _observe(track, (3, 15., .4, .3-.015*.5-.013*4.5, .8))
    evidence = track.launch_speed_drift(15.1, 17.)
    assert evidence['visual_fit'] is None
    assert evidence['speed_drift_estimator'] == 'gap_endpoint'
    assert evidence['observed_speed_cm_s'] == pytest.approx(
        evidence['gap_endpoint_speed_cm_s'])


def test_cross_axis_gap_is_rejected_before_any_speed_fit():
    track = _track()
    for i in range(8):
        _observe(track, (i, 10.+.25*i, .4, .3-.015*.25*i, .8))
    track.freeze_prediction_speed(11.85)
    _observe(track, (8, 16., .42, .3-.015*(16.-10.), .8))
    evidence = track.launch_speed_drift(16.1, 17.)
    assert evidence['reason'] == 'gap_motion_inconsistent'
    assert not evidence['replan_needed']
