"""Shared second-step control selection, independent of preaction waist motion."""
CONTROL_MODES = ('coordinated', 'fixed')
DEFAULT_CONTROL_MODE = 'coordinated'
CONTROL_MODE_LABELS = {'coordinated': '腰臂协同', 'fixed': '仅左臂 · 保持腰角'}


def validate_grasp_control_mode(value):
    if not isinstance(value, str) or value not in CONTROL_MODES:
        raise ValueError('第二步模式须为 coordinated 或 fixed')
    return value
