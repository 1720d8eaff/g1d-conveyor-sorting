"""Fixed real first-step subprocess chain; imports have no ROS/device effects.

``prepare(cancel_event, progress_callback, preaction_mode=...)`` is the requested action.
It joins fresh measured joints to the original taught trajectory and calls
the original runner once. The user-selected web default is supervised_taught:
no first-step collision audit. Explicit cad_checked remains diagnostic. The
runner requires DISARMED and returns holding the
same original writer. This worker never adopts or terminates an older holder.
``plan_only`` uses the same preparation without launching the motion runner.
``without_waist`` holds both newly measured waist axes throughout the arm path.
"""
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4

from .conveyor_preaction_mode import validate_preaction_mode, PREACTION_LABELS
from .conveyor_supervised_preaction import REVIEW_POLICIES
from .conveyor_hardware_scene import scene_baseline, apply_scene_settings


_BUNDLE_ROOT = Path(__file__).resolve().parents[3]
_ROS_ENVIRONMENT = (_BUNDLE_ROOT / 'G1D_Grasp_Project/tracks/predecessor_anygrasp'
                    / 'runtime/tools/ros_environment.sh')
ROS_PREFIX = ['/bin/bash', '-c',
    'set -e; source "$1" laptop; shift; exec /usr/bin/python3 "$@"',
    'conveyor-preaction', str(_ROS_ENVIRONMENT)]
CAD_PYTHON = os.environ.get('G1_MOVE_MUJOCO_PYTHON',
                            str(_BUNDLE_ROOT / '.venv-offline/bin/python'))
DEPARTURE_SHOULDER_ROLL_RAD = .3


def outward_departure_target(current_roll, minimum_roll):
    """Return an outward-only prefix target; never fold an open shoulder inward."""
    if (isinstance(current_roll, bool) or not isinstance(current_roll, (int, float))
            or not math.isfinite(current_roll)):
        raise ValueError('Invalid measured shoulder roll')
    if (isinstance(minimum_roll, bool) or not isinstance(minimum_roll, (int, float))
            or not math.isfinite(minimum_roll) or not .3 <= minimum_roll <= .9):
        raise ValueError('departure roll outside reviewed outward range')
    return minimum_roll if current_roll < minimum_roll - 1e-8 else None


def fixed_scene_geometry(reference):
    """Keep the already observed world objects independent of current waist TF."""
    def vector(values, positive=False):
        if (not isinstance(values, (list, tuple)) or len(values) != 3
                or any(isinstance(x, bool) or not isinstance(x, (int, float))
                       or not math.isfinite(x) or (positive and x <= 0) for x in values)):
            raise ValueError('固定工位包含缺失、非有限或无效几何')
        return list(values)

    try:
        geometry = reference['candidate_geometry']
        if (not isinstance(geometry, list) or len(geometry) != 2
                or {row['id'] for row in geometry} != {'work_table', 'support_table'}):
            raise ValueError('固定工位必须包含原传送带和支撑桌面')
        rows = []
        for row in geometry:
            if row.get('frame') != 'world':
                raise ValueError('固定工位必须使用已保存的 world 坐标')
            rows.append(dict(id=row['id'], frame='world', center=vector(row['center']),
                             padded_size=vector(row['padded_size'], positive=True)))
        return dict(candidate_geometry=rows,
                    model_shoulder_world_m=vector(reference['model_shoulder_world_m']),
                    model_torso_world_m=vector(reference['model_torso_world_m']))
    except (KeyError, TypeError) as exc:
        raise ValueError('固定工位证据不完整') from exc


class RealPreactionWorker:
    """Server-owned paths only; no HTTP-supplied shell, goals or configuration."""
    def __init__(self, root, *, review_policy='supervised_taught'):
        if review_policy not in REVIEW_POLICIES:
            raise ValueError('未知预动作检查策略')
        self.review_policy = review_policy
        self.root = Path(root).resolve()
        self.base = self.root / 'runs/hardware_baseline_20261026'
        self.template = self.base / 'waist_outward_preaction'
        self.fixed_scene_plan = self.template / 'moveit_preaction_plan.json'

    @staticmethod
    def _check_cancel(cancel):
        if cancel.is_set():
            raise RuntimeError('本次预动作已取消')

    def _load_runner(self):
        spec = importlib.util.spec_from_file_location('conveyor_first_step_worker_runner',
                                                     self.root / 'tools/run_conveyor_real_first_step.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _run_process(self, command, run, cancel, phase):
        self._check_cancel(cancel)
        env = dict(os.environ, MUJOCO_GL='egl')
        env['PYTHONPATH'] = str(self.root/'src') + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        with (run / (phase + '.log')).open('w') as log:
            process = subprocess.Popen(command, cwd=self.root, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            cancelled = False
            while process.poll() is None:
                if cancel.wait(.1):
                    # Only this freshly spawned child; never pkill, process-name
                    # matching, a prior holder PID or another process group.
                    if not cancelled:
                        process.terminate()
                        cancelled = True
                    # Execution runner's SIGTERM handler must finish its
                    # original cancel/DISARM cleanup. Do not SIGKILL it.
                    process.wait()
                    break
            if cancelled or cancel.is_set():
                raise RuntimeError('本次预动作已取消；原执行器停止结果以回读为准')
            if process.returncode != 0:
                raise RuntimeError(f'{phase} 失败（退出码 {process.returncode}），详见 {run/(phase+".log")}')

    def preopen_hand(self, cancel_event, progress_callback, run, *, hand_factory=None):
        """Set the original 5 cm PREOPEN before starting the arm trajectory."""
        from .conveyor_real_hand import RealHandStream, DEFAULT_SOCKET, DEFAULT_HOST
        config = json.loads((self.root/'config/hardware.json').read_text())
        hand = (hand_factory or RealHandStream)(
            ssh_socket=config.get('conveyor_control_ssh_socket', DEFAULT_SOCKET),
            host=config.get('board', DEFAULT_HOST))
        progress_callback(stage='preopening', message='第一步先按 5 cm 方块预张开抓取手指')
        sequence = None
        try:
            hand.start()
            deadline = time.monotonic()+7.
            while time.monotonic() < deadline:
                self._check_cancel(cancel_event)
                state = hand.read_latest()
                if state.get('error'):
                    raise RuntimeError('预张手通道异常：'+str(state['error']))
                if sequence is None and state.get('ready'):
                    sequence = hand.preopen(.05)
                if sequence is not None:
                    ack = state.get('command_acks', {}).get(sequence, {})
                    if ack.get('status') == 'controller_ack':
                        result = dict(command='PREOPEN', object_width_m=.05,
                                      command_seq=sequence, controller_ack=ack,
                                      measured_angles=(state.get('angle') or {}).get('values'),
                                      physical_grasp_verified=False)
                        (Path(run)/'first_step_preopen.json').write_text(
                            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
                        return result
                    if ack.get('status') in ('rejected', 'timeout', 'cancelled'):
                        raise RuntimeError('预张手指令被拒绝：'+str(ack))
                cancel_event.wait(.03)
            raise TimeoutError('第一步预张手未收到控制器确认')
        finally:
            if cancel_event.is_set():
                try: hand.stop()
                except Exception: pass
            hand.close_transport()

    def plan_only(self, cancel_event, progress_callback, *, preaction_mode='with_waist'):
        preaction_mode = validate_preaction_mode(preaction_mode)
        self._check_cancel(cancel_event)
        reference = json.loads(self.fixed_scene_plan.read_text())
        fixed_scene_geometry(reference)
        configured = json.loads((self.root/'config/hardware.json').read_text())
        speed_scale = configured.get('conveyor_preaction_speed_scale', 1.)
        if type(speed_scale) not in (int, float) or not 1. <= speed_scale <= 2.:
            raise ValueError('预动作速度倍率必须为 1～2 的有限数字')
        baseline = scene_baseline(reference)
        settings = configured['conveyor_scene_settings'] if 'conveyor_scene_settings' in configured else {
            key: baseline[key] for key in ('shoulder_gap_m', 'lateral_offset_m', 'belt_height_adjust_m')}
        scene = apply_scene_settings(reference, settings)
        fixed_scene_geometry(scene)
        run = self.base / ('web_preaction_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
        run.mkdir(parents=True, exist_ok=False)
        scene_path = run/'fixed_scene_plan.json'
        scene_path.write_text(json.dumps(scene, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        if self.review_policy == 'supervised_taught':
            progress_callback(stage='planning', message='读取当前姿态并平滑接续原示教；预动作按现场看护执行')
            self._run_process([*ROS_PREFIX, str(self.root/'tools/plan_conveyor_supervised_preaction.py'),
                               '--run-dir', str(run), '--fixed-scene-plan', str(scene_path),
                               '--preaction-mode', preaction_mode], run, cancel_event, 'planning')
        else:
            for name in ('plan_measured_preaction.py', 'audit_preaction_cad.py'):
                shutil.copyfile(self.template/name, run/name)
            progress_callback(stage='planning', message='从新鲜实测姿态规划完整示教；桌面保持固定世界坐标')
            self._run_process([*ROS_PREFIX, str(run/'plan_measured_preaction.py'),
                               '--fixed-scene-plan', str(scene_path),
                               '--preaction-mode', preaction_mode,
                               '--departure-shoulder-roll', str(DEPARTURE_SHOULDER_ROLL_RAD)],
                              run, cancel_event, 'planning')
        self._check_cancel(cancel_event)
        path = run/'moveit_preaction_plan.json'
        # Bind timing to this plan before any review; replay never reads a newer
        # live speed setting. Plans saved before this feature retain 1x timing.
        frozen_plan = json.loads(path.read_text())
        frozen_plan['preaction_speed_scale'] = float(speed_scale)
        path.write_text(json.dumps(frozen_plan, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        runner = self._load_runner()
        plan, timing = runner.prepare(path, require_review=False, preaction_mode=preaction_mode)
        timing_path = run/'first_step_timing.json'
        timing_path.write_text(json.dumps(timing, ensure_ascii=False, indent=2, allow_nan=False))
        if self.review_policy == 'cad_checked':
            progress_callback(stage='checking_path', message=f'检查本次{PREACTION_LABELS[preaction_mode]}路径，沿用原碰撞余量')
            self._run_process([CAD_PYTHON, str(run/'audit_preaction_cad.py'), '--trajectories', str(timing_path)],
                              run, cancel_event, 'checking_path')
        self._check_cancel(cancel_event)
        runner.prepare(path, require_review=True, preaction_mode=preaction_mode)
        return dict(plan_path=str(path), run_dir=str(run),
                    scene_path=str(scene_path), scene_settings=scene['operator_scene_settings'],
                    phase=('operator_supervised_replay' if self.review_policy == 'supervised_taught' else 'reviewed_plan'),
                    review_policy=self.review_policy, cad_checked=self.review_policy == 'cad_checked',
                    preaction_mode=preaction_mode,
                    preaction_speed_scale=float(speed_scale), planned_duration_s=timing.get('actual_duration_s'),
                    execution_allowed=False, hardware_commands_sent=0)

    def prepare(self, cancel_event, progress_callback, *, preaction_mode='with_waist'):
        preaction_mode = validate_preaction_mode(preaction_mode)
        prepared = self.plan_only(cancel_event, progress_callback, preaction_mode=preaction_mode)
        self._check_cancel(cancel_event)
        run = Path(prepared['run_dir'])
        self.preopen_hand(cancel_event, progress_callback, run)
        self._check_cancel(cancel_event)
        progress_callback(stage='executing_preaction', message=(
            f"执行{PREACTION_LABELS[preaction_mode]}（运动速度 {prepared.get('preaction_speed_scale', 1.):g}×），完成后保持供第二步"),
            telemetry=dict(preaction_speed_scale=prepared.get('preaction_speed_scale', 1.),
                           planned_duration_s=prepared.get('planned_duration_s')))
        self._run_process([*ROS_PREFIX, str(self.root/'tools/run_conveyor_real_first_step.py'),
                           '--plan', prepared['plan_path'], '--preaction-mode', preaction_mode,
                           '--execute', '--leave-holding'],
                          run, cancel_event, 'executing_preaction')
        self._check_cancel(cancel_event)
        result = json.loads((run/'real_first_step.json').read_text())
        if validate_preaction_mode(result.get('preaction_mode', 'with_waist')) != preaction_mode:
            raise RuntimeError('返回的预动作模式与本次请求不一致')
        if (result.get('completed') is not True or result.get('full_preaction_completed') is not True
                or result.get('holding_observation_pose') is not True or result.get('control_released') is not False
                or not result.get('nominal_joint_positions')):
            raise RuntimeError('完整第一步未确认保持状态，不能进入第二步')
        return dict(deepcopy(result), run_dir=str(run), plan_path=prepared['plan_path'])
