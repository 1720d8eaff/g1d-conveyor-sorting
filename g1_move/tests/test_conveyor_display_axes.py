from copy import deepcopy

import pytest

from g1_move.conveyor_display_axes import coordinate_axes_view
from g1_move.conveyor_hardware_observation import HardwareObservation


def observation(**changes):
    return {**dict(available=True, current=True, sample_id='camera-a:12', camera_serial='D435'), **changes}


def calibration():
    # Camera +X is torso +Y: inverse rotation must put torso +X at camera -Y.
    return dict(camera_serial='D435', camera_status='inherited_unverified', T_torso_camera=[
        [0., -1., 0., .1], [1., 0., 0., .2], [0., 0., 1., .3], [0., 0., 0., 1.]])


def test_direction_basis_uses_inverse_rotation_without_camera_translation():
    source = calibration()
    result = coordinate_axes_view(observation(), source)
    assert result['torso_available']
    assert result['rotation_camera_from_torso'] == [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]
    assert result['calibration_status'] == 'inherited_unverified'
    assert result['projection_frame'] == 'camera_optical_frame'
    assert result['torso_frame'] == 'torso_link'
    assert result['display_only'] and result['direction_guide']
    source['T_torso_camera'][0][3] = 100.
    assert coordinate_axes_view(observation(), source) == result
    assert result['sample_id'] == 'camera-a:12' and result['camera_serial'] == 'D435'


@pytest.mark.parametrize('fault', ['missing', 'serial', 'rotation', 'reflection', 'nonfinite'])
def test_unusable_mount_falls_back_to_optical_axes(fault):
    source = calibration()
    if fault == 'missing': source = None
    elif fault == 'serial': source['camera_serial'] = 'other-camera'
    elif fault == 'rotation': source['T_torso_camera'][0][0] = 2.
    elif fault == 'reflection': source['T_torso_camera'][2][2] = -1.
    else: source['T_torso_camera'][0][0] = float('nan')
    result = coordinate_axes_view(observation(), source)
    assert result['available']
    assert not result['torso_available']
    assert result['rotation_camera_from_torso'] is None


def test_stale_frame_removes_direction_basis():
    frame = observation()
    frame['current'] = False
    result = coordinate_axes_view(frame, calibration())
    assert not result['available'] and not result['torso_available']
    assert result['rotation_camera_from_torso'] is None
    assert result['reason'] == 'frame_unavailable'


def test_fixed_base_guide_undoes_both_waist_and_camera_rotations():
    pose = [[0., -1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    evidence = dict(time_semantics='board_receipt_not_exposure', method='measured_receipt')
    result = coordinate_axes_view(observation(), calibration(), (pose, evidence))
    assert result['base_available']
    assert result['rotation_camera_from_base'] == [[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]]
    assert result['base_frame'] == 'AGV_link'
    assert not coordinate_axes_view(observation(), calibration())['base_available']
    assert not coordinate_axes_view(observation(), calibration(), (pose, {}))['base_available']


def test_display_axes_are_added_without_modifying_the_observation_packet():
    from test_conveyor_target_display import packet
    value = packet()
    before = deepcopy(value)
    class Vision:
        def start(self): return self
        def read_latest(self): return value
        def close(self): pass
    view = HardwareObservation(vision_factory=Vision, calibration_reader=calibration)
    result = view.snapshot()
    assert result['coordinate_axes']['torso_available']
    assert result['localizations'][0]['center_camera_m'] == [0., 0., .5]
    assert result['localizations'][0]['center_torso_m'] is None
    assert result['hardware_commands_sent'] == 0
    assert value == before
    # Loading a missing display calibration must not break the camera view.
    def missing(): raise OSError('missing')
    view._calibration_reader = missing
    result = view.snapshot()
    assert result['available'] and not result['coordinate_axes']['torso_available']
    view.close()
