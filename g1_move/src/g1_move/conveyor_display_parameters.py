"""Bias display and input validation; persistence belongs to HardwareContext."""
import json
import math
from pathlib import Path

from .conveyor_predictive_grasp import load_taught_height_profile


_BIAS_FIELDS = ('camera_right_m', 'robot_left_m', 'robot_forward_m', 'upward_m')


def normalize_grasp_bias_settings(value):
    if not isinstance(value, dict) or set(value) != {'frame_id', 'base_left_m', 'base_forward_m'} or value['frame_id'] != 'AGV_link':
        raise ValueError('抓取偏置需要固定基座方向与左右、近远两个值')
    for key in ('base_left_m', 'base_forward_m'):
        number = value[key]
        if type(number) not in (int, float) or not math.isfinite(number) or abs(number) > .2:
            raise ValueError('抓取偏置需为 -20～20 cm 的有限数字')
    return dict(frame_id='AGV_link', base_left_m=float(value['base_left_m']),
                base_forward_m=float(value['base_forward_m']))


def read_grasp_bias_display(hardware_config_path):
    """Describe the next predictive grasp's shared belt-speed configuration.

    Fixed AGV mode describes the already combined XY correction, preserving
    the capture-frame legacy fields only as historical inputs. Legacy files
    without a frame retain their camera/torso convention. Neither mode claims
    physical calibration or replaces an active run's locked configuration.
    """
    result = dict(available=False, shared_across_belt_speeds=True,
                  **{field: None for field in _BIAS_FIELDS},
                  upward_superseded=None, fixed_tcp_z_m=None, height_mode='unknown',
                  source='config_not_calibration', scope='next_grasp_configuration',
                  reason=None)
    if hardware_config_path is None:
        result['reason'] = 'missing_configuration_path'
        return result
    try:
        path = Path(hardware_config_path)
        config = json.loads(path.read_text())
        if not isinstance(config, dict):
            raise ValueError('Hardware configuration must be an object')
        values = {}
        frame = config.get('conveyor_grasp_bias_frame', 'capture_torso')
        if frame not in ('AGV_link', 'capture_torso'):
            raise ValueError('Unknown grasp bias frame')
        for field in _BIAS_FIELDS:
            key = 'conveyor_grasp_'+field[:-2]+'_offset_m'
            value = config.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Missing or invalid grasp bias: '+key)
            values[field] = float(value)
        fixed = None
        if frame == 'AGV_link':
            fixed = normalize_grasp_bias_settings(dict(frame_id=frame,
                base_left_m=config.get('conveyor_grasp_base_left_offset_m'),
                base_forward_m=config.get('conveyor_grasp_base_forward_offset_m')))
        profile = load_taught_height_profile(path.with_name('conveyor_taught_height.json'))
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        result['reason'] = 'configuration_unavailable: '+str(exc)
        return result
    result.update(available=True, **values,
                  upward_superseded=profile is not None,
                  fixed_tcp_z_m=profile['height_m'] if profile is not None else None,
                  height_mode='fixed_tcp_z' if profile is not None else 'network_candidate_z')
    if fixed is not None:
        result.update(**fixed, legacy_xy_offsets_applied=False,
                      legacy_xy_offsets_included_in_migration=True)
    return result
