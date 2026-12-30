"""Read-only validation of an explicitly selected, still-held preaction.

Reloading the web process must neither replay an arm motion nor invent a new
holding pose. This module only reads saved files and an injected board snapshot.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
from uuid import UUID

from .conveyor_planning_recovery import MEASURED_TOLERANCE_RAD, STREAM_JOINTS
from .conveyor_predictive_grasp import load_height_teach_hold, predictive_command_origin
from .conveyor_preaction_mode import validate_preaction_mode
from .conveyor_protection import LOWSTATE_MAX_AGE_S


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_prepared_restore(record, live, config, *, height_hold=None,
                              recovery=None, round_trip_s=0.):
    """Validate saved/live state without making a board request or mutation."""
    if (not isinstance(record, dict)
            or any(record.get(key) is not True for key in
                   ('completed', 'full_preaction_completed', 'holding_observation_pose'))
            or record.get('controller_state') != 'ARMED'
            or record.get('control_released') is not False
            or record.get('motion_scope') == 'waist_only_current_arms_held'):
        raise ValueError('只能恢复完整预动作完成后仍在保持的记录')
    mode = validate_preaction_mode(record.get('preaction_mode', 'with_waist'))
    nominal = record.get('nominal_joint_positions')
    if (not isinstance(nominal, dict) or set(nominal) != set(STREAM_JOINTS)
            or any(not _finite(value) for value in nominal.values())):
        raise ValueError('恢复预动作缺少完整有限九轴保持命令')
    age = live.get('lowstate_age') if isinstance(live, dict) else None
    if (not isinstance(live, dict) or live.get('mode') != 'hardware'
            or live.get('hardware_enabled') is not True
            or live.get('backend_state') != 'ARMED'
            or live.get('control_released') is not False
            or live.get('feedback_fresh') is not True
            or not _finite(age) or age < 0
            or not _finite(round_trip_s) or round_trip_s < 0
            or age + round_trip_s > LOWSTATE_MAX_AGE_S
            or live.get('active_goal_id') or live.get('command_writer_error')):
        raise ValueError('当前控制器未保持预动作，或真机反馈不新鲜')
    stop_id = record.get('control_cycle_stop_id')
    if not isinstance(stop_id, str) or not stop_id or (live.get('stop_status') or {}).get('request_id') != stop_id:
        raise ValueError('当前控制会话已改变，不能恢复旧预动作')
    try:
        boot = str(UUID(live.get('board_clock_id')))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError('恢复预动作无法核验机器人开机标识') from exc
    if not isinstance(config, dict):
        raise ValueError('恢复预动作缺少当前立柱参考')
    saved_source = record.get('lift_reference_source') or {}
    configured_source = config.get('lift_reference_source') or {}
    saved_height, configured_height = record.get('lift_reference_m'), config.get('lift_reference_m')
    if (saved_source.get('boot_id') != boot or configured_source.get('boot_id') != boot
            or not _finite(saved_height) or not _finite(configured_height)
            or abs(saved_height - configured_height) > 1e-9):
        raise ValueError('立柱参考或开机标识已变化，不能恢复旧预动作')
    origin = predictive_command_origin(live, record, height_hold=height_hold, recovery=recovery)
    measured = live.get('positions')
    if (not isinstance(measured, dict)
            or any(not _finite(measured.get(name)) for name in STREAM_JOINTS)):
        raise ValueError('恢复预动作缺少完整真机关节反馈')
    error = max(abs(measured[name] - origin[name]) for name in STREAM_JOINTS)
    if error > MEASURED_TOLERANCE_RAD:
        raise ValueError('当前实测姿态已离开保存的保持命令范围')
    result = deepcopy(record)
    result.update(preaction_mode=mode, restored_without_motion=True,
                  restore_measured_error_rad=error, restore_board_boot_id=boot,
                  restore_origin='height_teaching' if height_hold is not None else
                                 ('planning_recovery' if recovery is not None else 'preaction'))
    return result


def load_prepared_restore(run_dir, live, config, *, round_trip_s=0.):
    """Load only the explicit run; never search for or silently select a run."""
    run = Path(run_dir).resolve()
    record = json.loads((run / 'real_first_step.json').read_text())
    plan_path = run / 'moveit_preaction_plan.json'
    # Existing execution/teaching loaders retain their full plan validation.
    # Requiring this file here avoids publishing a prepared but unusable run.
    if not plan_path.is_file():
        raise ValueError('恢复预动作缺少原完整规划文件')
    height_path = run / 'last_height_teach_hold.json'
    recovery_path = run / 'last_planning_recovery.json'
    height_hold = load_height_teach_hold(height_path)
    recovery = json.loads(recovery_path.read_text()) if recovery_path.exists() and height_hold is None else None
    if recovery_path.exists() and height_hold is None and not isinstance(recovery, dict):
        raise ValueError('保存的规划恢复保持记录必须为对象')
    result = validate_prepared_restore(record, live, config, height_hold=height_hold,
                                      recovery=recovery, round_trip_s=round_trip_s)
    result.update(run_dir=str(run), plan_path=str(plan_path))
    return result
