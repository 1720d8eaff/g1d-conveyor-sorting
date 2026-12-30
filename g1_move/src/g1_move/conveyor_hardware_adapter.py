"""Two explicit real steps using the existing controller and licensed network.

This coordinator owns no SDK writer. Imports and construction are passive;
prepare/grasp are called only by the authenticated, explicit UI actions.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.request import Request, build_opener, ProxyHandler
from uuid import uuid4

from .conveyor_hardware_preaction import RealPreactionWorker, ROS_PREFIX, CAD_PYTHON
from .anygrasp_worker import AnyGraspWorkerClient, AnyGraspWorkerCancelled, AnyGraspWorkerError
from .conveyor_preaction_mode import validate_preaction_mode
from .conveyor_control_mode import DEFAULT_CONTROL_MODE, validate_grasp_control_mode
from .conveyor_cube_localization import (localization_mode, camera_center,
                                        CUBE_MODE, LocalizationUnavailable)
from .conveyor_shape_audit import latest_shape_audit, submit_shape_audit


class Cancelled(RuntimeError):
    pass


PREDICTIVE_PLANNING_RETRY_LIMIT = 10
PREDICTIVE_PLANNING_RETRY_DELAY_S = .5
CANDIDATE_CONSISTENCY_RETRY_LIMIT = 2


class RealHardwareAdapter:
    def __init__(self, root, board, *, preaction=None, opener=None, inference=None, execution_mode=None):
        self.root, self.board = Path(root).resolve(), board
        settings = self.root/'config/hardware.json'
        configured = json.loads(settings.read_text()) if settings.exists() else {}
        self._hardware_config = deepcopy(configured)
        from .conveyor_target_motion import normalize_motion_settings
        self.target_motion_settings = normalize_motion_settings(configured.get('conveyor_target_motion',
            dict(mode='manual', manual_speed_cm_s=4.)))
        self.execution_mode = execution_mode or configured.get('conveyor_grasp_execution_mode', 'predictive_topdown')
        if self.execution_mode not in ('legacy_planned', 'continuous_tracking', 'predictive_topdown'):
            raise ValueError('Unknown conveyor grasp execution mode')
        self.grasp_control_mode = validate_grasp_control_mode(configured.get(
            'conveyor_grasp_control_mode', DEFAULT_CONTROL_MODE))
        if self.execution_mode == 'legacy_planned':
            self.grasp_control_mode = 'fixed'
            self.target_motion_settings = dict(mode='vision', manual_speed_cm_s=4.)
        self.preaction = preaction or RealPreactionWorker(self.root)
        self.opener = opener or build_opener(ProxyHandler({}))
        self.prepared = None
        self._stop_lock = threading.Lock()
        self._camera_base = 'http://127.0.0.1:8773'
        self._capture_failure = None
        self._inference_factory = (lambda: inference) if inference is not None else (
            lambda: AnyGraspWorkerClient(self.root.parent/'G1D_Grasp_Project/config/external_paths.json'))
        self.inference = self._inference_factory()
        self._inference_lock = threading.Lock()
        self._inference_generation = 0
        self._warmup_thread = None
        self._select_target_fn = None
        self._target_packet_reader = None
        self._shape_history_reader = None
        self._inference_status = dict(backend='anygrasp', state='cold',
                                      message='模型将在第一步期间提前加载', observation_only=True)

    def inference_status(self):
        with self._inference_lock:
            return deepcopy(self._inference_status)

    def bind_target_observation(self, reader):
        """Use the page's read-only observer; ownership and STOP stay here."""
        if not callable(reader):
            raise ValueError('目标观察读取器必须可调用')
        self._target_packet_reader = reader

    def bind_shape_history(self, reader):
        self._shape_history_reader = reader

    def _set_inference_status(self, state, message, *, generation=None, **fields):
        with self._inference_lock:
            if generation is not None and generation != self._inference_generation:
                return False
            self._inference_status = dict(backend='anygrasp', state=state, message=message,
                last_checked_unix_s=time.time(), observation_only=True, **fields)
            return True

    def _check_inference_request(self, generation, client, cancel):
        with self._inference_lock:
            self.check_cancel(cancel)
            if generation != self._inference_generation or client is not self.inference:
                raise Cancelled('本次推理已停止或被新准备替换')

    def _warmup_reference(self):
        """Latest recorded real network input; used only to prime GPU kernels."""
        directory = self.root/'runs/hardware_baseline_20261026'
        paths = sorted(directory.glob('web_grasp_*/observation_*/request.json'),
                       key=lambda path: path.stat().st_mtime_ns, reverse=True)
        for path in paths:
            try:
                request = json.loads(path.read_text())
                source = Path(request['input_npz_path']).resolve()
                metadata = request.get('input_metadata') or {}
                if (request.get('status') == 'ready'
                        and metadata.get('provenance') == 'recorded_real_single_stream_rgbd'
                        and metadata.get('source_session') and type(metadata.get('seq')) is int
                        and source.is_relative_to(directory.resolve()) and source.is_file()):
                    return source
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    def _start_inference_warmup(self, cancel, *, expected_generation=None):
        self.check_cancel(cancel)
        with self._inference_lock:
            self.check_cancel(cancel)
            if expected_generation is not None and expected_generation != self._inference_generation:
                raise Cancelled('本次推理准备已停止')
            self._inference_generation += 1
            generation, client = self._inference_generation, self.inference
        def publish(state, message, **fields):
            return self._set_inference_status(state, message, generation=generation, **fields)
        def warm():
            if not publish('warming', '正在提前加载 AnyGrasp，随后复用同一个模型'):
                return
            try:
                from .conveyor_real_anygrasp import select_real_anygrasp_target
                self._select_target_fn = select_real_anygrasp_target
                result = client.warmup(cancel_event=cancel, timeout_s=120)
                self.check_cancel(cancel)
                reference = self._warmup_reference() if hasattr(client, 'prime') else None
                priming = None
                if reference is not None:
                    if not publish('warming', '模型已加载，正在提前完成首帧 GPU 热身；热身结果不用于抓取'):
                        return
                    priming = client.prime(reference, cancel_event=cancel, timeout_s=90)
                    self.check_cancel(cancel)
                publish('ready',
                    'AnyGrasp 模型与 GPU 已预热，新帧直接推理' if priming else 'AnyGrasp 模型已加载，后续帧直接推理',
                    warmup=result, gpu_priming=priming)
            except (AnyGraspWorkerCancelled, Cancelled):
                publish('stopped', '推理预热已取消')
            except Exception as exc:
                publish('unavailable', str(exc))
        self._warmup_thread = threading.Thread(target=warm, name='conveyor-anygrasp-warmup', daemon=True)
        self._warmup_thread.start()
        return generation

    def _infer(self, observed, run, cancel):
        self.check_cancel(cancel)
        with self._inference_lock:
            generation, client = self._inference_generation, self.inference
        started = time.monotonic()
        try:
            result = client.infer(observed['input_npz_path'], run/'network.json',
                                  cancel_event=cancel, timeout_s=90)
        except AnyGraspWorkerCancelled as exc:
            raise Cancelled('已取消本次推理') from exc
        except AnyGraspWorkerError as exc:
            self._check_inference_request(generation, client, cancel)
            if not self._set_inference_status('unavailable', str(exc), generation=generation):
                raise Cancelled('本次推理已停止或被新准备替换') from exc
            if 'license' in str(exc).lower():
                return dict(status='inference_unavailable', reason='AnyGrasp 官方许可检查未通过，保持姿态等待授权恢复')
            raise
        self._check_inference_request(generation, client, cancel)
        result = dict(result, request_elapsed_s=time.monotonic()-started)
        (run/'anygrasp.log').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
        self._check_inference_request(generation, client, cancel)
        if not self._set_inference_status('ready', 'AnyGrasp 已完成本帧推理，模型保持加载',
                                          generation=generation, last_request=result):
            raise Cancelled('本次推理已停止或被新准备替换')
        return result

    @staticmethod
    def check_cancel(cancel):
        if cancel.is_set():
            raise Cancelled('已取消本次流程')

    def stop(self):
        # Independent of inference, planning, and the UI action worker lock.
        with self._stop_lock:
            reply = self.board.request('/conveyor/stop', {})
            # STOP reaches the original controller before any worker cleanup.
            with self._inference_lock:
                self._inference_generation += 1
                generation, client = self._inference_generation, self.inference
            try:
                client.close()
                self._set_inference_status('stopped', '推理进程已停止，下次第一步会重新预热',
                                           generation=generation)
            except Exception as exc:
                self._set_inference_status('unavailable', '推理进程清理异常：'+str(exc),
                                           generation=generation)
            deadline = time.monotonic() + 70
            while time.monotonic() < deadline:
                live = self.board.request('/state/live')
                if live.get('control_released') is True and live.get('backend_state') == 'DISARMED':
                    return dict(reply, **dict(live.get('stop_status') or {},
                                backend_state='DISARMED', control_released=True, release_pending=False,
                                measured_stopped=live.get('measured_stopped')))
                error = (live.get('stop_status') or {}).get('error')
                if error:
                    raise RuntimeError('原控制器停止交接未完成：' + str(error))
                time.sleep(.2)
            raise TimeoutError('原控制器未确认交还控制，请使用现场停止')

    def prepare(self, cancel, progress, *, preaction_mode='with_waist', auto_observe=False):
        preaction_mode = validate_preaction_mode(preaction_mode)
        self.check_cancel(cancel)
        self.prepared = None
        live = self.board.request('/state/live')
        if live.get('backend_state') != 'DISARMED' or live.get('control_released') is not True:
            progress(stage='preparing', message='结束上次姿态保持，随后从新鲜实测姿态完成预动作')
            self.stop()
        self.check_cancel(cancel)
        with self._inference_lock:
            self._inference_generation += 1
            generation, previous = self._inference_generation, self.inference
        previous.close()
        self._check_inference_request(generation, previous, cancel)
        client = self._inference_factory()
        with self._inference_lock:
            retired = cancel.is_set() or generation != self._inference_generation
            if not retired:
                self.inference = client
        if retired:
            try:
                client.close()
            except Exception as exc:
                raise Cancelled('本次推理准备已停止，新客户端清理异常：'+str(exc)) from exc
            raise Cancelled('本次推理准备已停止')
        generation = self._start_inference_warmup(cancel, expected_generation=generation)
        self._check_inference_request(generation, client, cancel)
        if auto_observe:
            observation = self._ensure_conveyor_observation(cancel, progress, before_preaction=True)
            if self._target_packet_reader is not None:
                # Start the shared observer even if no browser is polling.
                # Its current packet is deliberately not used for planning.
                try:
                    self._target_packet_reader()
                except (OSError, ValueError, RuntimeError):
                    pass
            self._check_inference_request(generation, client, cancel)
        prepared = self.preaction.prepare(cancel, progress, preaction_mode=preaction_mode)
        self._check_inference_request(generation, client, cancel)
        if prepared.get('preaction_mode', 'with_waist') != preaction_mode:
            raise RuntimeError('预动作返回版本与本次选择不一致')
        if not auto_observe:
            observation = self._ensure_conveyor_observation(cancel, progress)
        prepared = dict(prepared, camera_observation=observation)
        self._check_inference_request(generation, client, cancel)
        self.prepared = deepcopy(prepared)
        return prepared

    def _ensure_conveyor_observation(self, cancel, progress, *, before_preaction=False):
        """Reuse the single existing camera service for conveyor observation.

        Camera failure does not erase a completed preaction or issue robot STOP.
        The second step will wait for actual observations through its own gate.
        """
        self.check_cancel(cancel)
        if before_preaction:
            progress(stage='preparing', message='正在启动相机，预动作期间提前观察方块')
        else:
            progress(stage='watching', message='预动作已完成，正在启用真实相机的绿色传送带检索')
        try:
            status = self._camera('/api/live/status')
            self.check_cancel(cancel)
            already = (status.get('state') in ('running', 'starting')
                       and status.get('conveyor_observation_enabled') is True)
            if not already:
                status = self._camera('/api/live/start', {'conveyor_observation': True},
                                      token=status.get('csrf_token'))
                self.check_cancel(cancel)
            enabled = status.get('conveyor_observation_enabled') is True
            if not enabled:
                raise RuntimeError('当前相机服务尚未支持输送带检索，请更新现有 8773 相机服务')
            return dict(status=status.get('state'), conveyor_observation_enabled=True,
                        existing_camera_service=True, reused_stream=already,
                        message='同一真实相机流已启用绿色传送带检索')
        except Cancelled:
            raise
        except Exception as exc:
            return dict(status='unavailable', conveyor_observation_enabled=False,
                        existing_camera_service=True,
                        message='等待相机观察服务恢复：'+str(exc))

    def _check_hold(self, cancel):
        self.check_cancel(cancel)
        if not self.prepared or self.prepared.get('full_preaction_completed') is not True:
            raise RuntimeError('需要先完成本次完整预动作')
        live = self.board.request('/state/live')
        if (live.get('backend_state') != 'ARMED' or live.get('feedback_fresh') is not True
                or live.get('command_writer_error') or live.get('active_goal_id')
                or (live.get('stop_status') or {}).get('request_id') != self.prepared.get('control_cycle_stop_id')):
            raise RuntimeError('真实姿态保持已结束或反馈异常，未提交抓取动作')
        return live

    def _verify_sorting_return_hold(self, cancel, result):
        """Bind a completed release/return to the live, original preaction hold.

        The subprocess persists its final writer session before returning. A
        result flag alone cannot grant another grasp: the controller must still
        hold that exact session at the taught, waist-turned preaction anchor.
        """
        import math

        from .conveyor_planning_recovery import (STREAM_JOINTS,
            sorting_preaction_arrival_errors, sorting_preaction_arrived)
        from .conveyor_predictive_grasp import predictive_command_origin
        from .conveyor_protection import LOWSTATE_MAX_AGE_S

        sorting = result.get('sorting') if isinstance(result, dict) else None
        returned = sorting.get('return_to_preaction') if isinstance(sorting, dict) else None
        if (not isinstance(result, dict) or not isinstance(sorting, dict)
                or result.get('status') != 'completed' or result.get('completed') is not True
                or result.get('control_released') is not False
                or sorting.get('status') != 'release_command_acknowledged'
                or sorting.get('release_controller_ack') is not True
                or not isinstance(returned, dict)
                or any(returned.get(key) is not True for key in
                       ('returned_to_preaction', 'measured_arrival', 'nominal_arrival'))
                or returned.get('arrival_reference') != 'this_run_measured_first_step'
                or not isinstance(returned.get('stream_session_id'), str)
                or not returned['stream_session_id']):
            raise RuntimeError('分拣未确认正常张手并回到预动作，不能重新开放抓取')
        saved_path = Path(self.prepared['run_dir'])/'last_planning_recovery.json'
        saved = json.loads(saved_path.read_text())
        if saved != returned:
            raise RuntimeError('本次回位结果与持久化保持记录不一致')
        live = self._check_hold(cancel)
        source = self.prepared.get('lift_reference_source') or {}
        age = live.get('lowstate_age')
        if (live.get('control_released') is not False
                or not isinstance(source.get('boot_id'), str)
                or live.get('board_clock_id') != source['boot_id']
                or type(age) not in (int, float) or not math.isfinite(age)
                or not 0 <= age <= LOWSTATE_MAX_AGE_S
                or (live.get('stream') or {}).get('active') is not False):
            raise RuntimeError('回到预动作后机器人反馈、开机会话或控制流不可信')
        predictive_command_origin(live, self.prepared, recovery=saved)
        measured = live.get('positions') or {}
        if any(type(measured.get(name)) not in (int, float)
               or not math.isfinite(measured[name]) for name in STREAM_JOINTS):
            raise RuntimeError('回到预动作后缺少完整九轴实测反馈')
        arrival = sorting_preaction_arrival_errors(measured, self.prepared)
        if not sorting_preaction_arrived(arrival):
            raise RuntimeError('回到预动作后的实测姿态已偏离本轮第一步或原名义包络：'
                               f'相对第一步 {arrival["measured_reference_error_rad"]:.4f} rad，'
                               f'相对名义 {arrival["measured_error_rad"]:.4f} rad')
        return dict(result, prepared_for_next_grasp=True,
                    sorting=dict(sorting, preaction_hold_verified=dict(
                        stream_session_id=saved['stream_session_id'],
                        board_boot_id=live['board_clock_id'],
                        measured_error_rad=arrival['measured_error_rad'],
                        measured_reference_error_rad=arrival['measured_reference_error_rad'])))

    def _camera(self, path, payload=None, token=None):
        headers = {}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode()
            headers = {'Content-Type': 'application/json', 'Origin': self._camera_base,
                       'X-CSRF-Token': token or ''}
        with self.opener.open(Request(self._camera_base+path, data=data, headers=headers), timeout=3) as response:
            return json.loads(response.read(4_000_000))

    def _read_rgbd(self):
        """Read only the existing stream; no snapshot POST or camera startup."""
        from .conveyor_dynamic_vision import validate_url
        url = validate_url(self._camera_base+'/api/live/rgbd.npz')
        with self.opener.open(Request(url), timeout=3) as response:
            validate_url(response.geturl())
            payload = response.read(16_777_217)
        if len(payload) > 16_777_216:
            raise ValueError('oversized_rgbd_response')
        return payload

    def _capture(self, cancel, *, output_root=None):
        self.check_cancel(cancel)
        self._capture_failure = None
        stage = 'camera_status'

        def identity(status):
            preview = status.get('preview') or {}
            session, sample = preview.get('source_session'), preview.get('sample_id')
            age = preview.get('receive_age_s')
            if (status.get('state') != 'running' or preview.get('current_observation_valid') is not True
                    or not isinstance(session, str) or not session
                    or not isinstance(sample, str) or not sample.startswith(session+':')
                    or type(age) not in (int, float) or not 0 <= age <= 1):
                raise ValueError('等待新鲜完整相机帧')
            sequence = int(sample[len(session)+1:])
            if sequence < 0 or sample != f'{session}:{sequence}':
                raise ValueError('相机帧身份无效')
            return session, sequence, age

        try:
            status_requested_at = time.time()
            session, before_seq, age = identity(self._camera('/api/live/status'))
            # This is a conservative receipt lower bound, not processing time.
            received_before = status_requested_at-age
            self.check_cancel(cancel)
            stage = 'rgbd_read'
            from .conveyor_dynamic_vision import boot_clock_id, decode_frame, source_age
            clock_id = boot_clock_id()
            frame = decode_frame(self._read_rgbd(), now=time.monotonic(), clock_id=clock_id)
            metadata = frame['metadata']
            self.check_cancel(cancel)
            stage = 'camera_consistency'
            sequence = metadata.get('seq')
            if (metadata.get('source_session') != session or type(sequence) is not int
                    or sequence < before_seq):
                raise ValueError('RGB-D 与当前状态不是同一采集会话或新鲜帧区间')
            source_age(metadata, time.monotonic(), clock_id)
            stage = 'snapshot_save'
            from .vision_web import _regular
            from PIL import Image
            path = (Path(output_root).absolute() if output_root is not None else
                    self.root/'runs'/('hardware_capture_'+uuid4().hex))
            # The adapter owns these files. The camera service's --session
            # directory can change freely; only the source-frame identity binds
            # them. Keep the existing no-symlink/no-parent-traversal boundary.
            _regular(path.parent, self.root/'runs', directory=True)
            if path.name in ('', '.', '..') or '..' in path.parts:
                raise ValueError('快照输出目录无效')
            path.mkdir(exist_ok=False)
            with (path/'color.png').open('xb') as stream:
                Image.fromarray(frame['color_bgr'][:, :, ::-1]).save(stream, format='PNG')
            with (path/'depth_raw.png').open('xb') as stream:
                Image.fromarray(frame['depth_raw']).save(stream, format='PNG')
            with (path/'metadata.json').open('x') as stream:
                json.dump(metadata, stream, ensure_ascii=False, allow_nan=False)
            self.check_cancel(cancel)
            stage = 'camera_consistency'
            after_session, after_seq, _ = identity(self._camera('/api/live/status'))
            self.check_cancel(cancel)
            if after_session != session or not before_seq <= sequence <= after_seq:
                raise ValueError('保存期间采集会话或新鲜帧区间发生变化')
            receipt_age = source_age(metadata, time.monotonic(), clock_id)
            self._captured_at = min(received_before, time.time()-receipt_age)
            return path
        except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
            # Preserve why capture failed. A missing local file/transport is
            # not evidence that color segmentation failed to see the object.
            self._capture_failure = dict(status='waiting', reason_code='camera_capture_failed',
                failure_stage=stage, diagnostic_error=f'{type(exc).__name__}: {exc}',
                reason='相机帧读取或保存未完成：'+str(exc))
            return None

    def _process(self, argv, run, name, cancel, *, timeout=180, visual_check=None,
                 environment_remove=(), environment_overrides=None, nonzero_statuses=(),
                 progress_callback=None):
        self.check_cancel(cancel)
        env = dict(os.environ, PYTHONPATH=str(self.root/'src'),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        env.pop('PYTHONHOME', None)
        for key in environment_remove:
            env.pop(key, None)
        env.update(environment_overrides or {})
        log_path = run/(name+'.log')
        started = time.monotonic()
        started_unix_s = time.time()
        validated_ready = None
        progress_mtime = None
        with log_path.open('w') as log:
            process = subprocess.Popen(argv, cwd=self.root, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    if cancel.wait(.1):
                        raise Cancelled('已取消本次流程')
                    progress_path = run/'dynamic_progress.json'
                    if progress_callback is not None:
                        try:
                            mtime = progress_path.stat().st_mtime_ns
                            if mtime != progress_mtime:
                                update = json.loads(progress_path.read_text())
                                progress_mtime = mtime
                                progress_callback(update)
                        except (OSError, ValueError):
                            pass  # Atomic replacement may race this read.
                    ready_path = run/'awaiting_visual_validation.json'
                    if visual_check is not None and ready_path.exists():
                        try:
                            ready = json.loads(ready_path.read_text())
                        except (ValueError, OSError):
                            ready = {}
                        ready_id = ready.get('ready_id')
                        if ready_id is not None and ready_id != validated_ready:
                            visual_check(ready)
                            validated_ready = ready_id
                    if time.monotonic()-started > timeout:
                        raise TimeoutError(name+' 未在执行窗口内完成')
            finally:
                if process.poll() is None:
                    process.terminate()
                    # A real executor must finish its cancel/DISARM path.
                    process.wait()
        output = log_path.read_text(errors='replace')
        structured = None
        for line in reversed(output.splitlines()):
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    structured = value
                    break
            except ValueError:
                pass
        if process.returncode:
            if 'AnyGrasp license validation failed' in output:
                return dict(status='inference_unavailable',
                            reason='AnyGrasp 许可校验未通过：当前已查到机器特征不匹配。保持预动作，等待授权恢复。')
            if structured and structured.get('status') in nonzero_statuses:
                return structured
            # The executor writes the result atomically before exiting. Keep
            # its failure visible even if later log output is not structured.
            if name in ('continuous_grasp', 'predictive_grasp', 'executing_grasp'):
                result_path = run/'real_grasp_result.json'
                try:
                    if result_path.stat().st_mtime >= started_unix_s:
                        result = json.loads(result_path.read_text())
                        if isinstance(result, dict) and result.get('error'):
                            structured = result
                except (OSError, ValueError):
                    pass
            detail = (structured or {}).get('error') or (structured or {}).get('reason')
            if isinstance(detail, str) and detail.strip():
                raise RuntimeError(f'{detail}；具体记录：{log_path}')
            raise RuntimeError(f'{name} 未完成，具体记录：{log_path}')
        return structured or {'status': 'process_completed'}

    def _observe(self, run, cancel, object_color='auto'):
        snapshot = self._capture(cancel, output_root=Path(run)/'capture')
        if snapshot is None:
            return deepcopy(self._capture_failure) if self._capture_failure else {
                'status': 'waiting', 'reason': '等待真实相机的新鲜完整画面'}
        # Keep OpenCV in the original system-Python environment. Only the
        # unrelated global belt-shape diagnostic is omitted for live targets.
        result = self._process(['/usr/bin/python3', '-m', 'g1_move.conveyor_real_anygrasp',
            'prepare', '--snapshot', str(snapshot), '--output-dir', str(run),
            '--live-fast', '--color', object_color],
            run, 'observe', cancel, timeout=20, nonzero_statuses=('waiting', 'blocked'))
        result['_observed_at_unix_s'] = self._captured_at
        return result

    def _select(self, request_path, network_path, output_path, cancel):
        """Same validated files and policy, without starting Python per frame."""
        self.check_cancel(cancel)
        if self._select_target_fn is None:
            from .conveyor_real_anygrasp import select_real_anygrasp_target
            self._select_target_fn = select_real_anygrasp_target
        started = time.monotonic()
        strategy = 'taught_reference_se3' if self.execution_mode != 'legacy_planned' else 'legacy_fixed'
        result = self._select_target_fn(request_path, network_path,
            output_path=output_path, pose_mapping=strategy,
            **({'tilt_range_deg': (0., 25.)} if self.execution_mode == 'predictive_topdown' else {}))
        self.check_cancel(cancel)
        result['selection_elapsed_s'] = time.monotonic()-started
        (Path(output_path).parent/'select.log').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
        return result

    def _license_signature(self):
        config = json.loads((self.root.parent/'G1D_Grasp_Project/config/external_paths.json').read_text())
        directory = Path(config['laptop']['anygrasp_sdk_root'])/'license'
        return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                     for p in sorted(directory.iterdir()) if p.is_file())

    def _sorting_layout(self):
        """Resolve this preparation's audited scene, not its completion summary."""
        from .conveyor_sorting_hardware import validate_hardware_sorting_layout
        if not isinstance(self.prepared, dict) or not self.prepared.get('run_dir'):
            raise ValueError('缺少本轮第一步的记录目录，请先完成第一步')
        run = Path(self.prepared['run_dir']).resolve()
        path = run/'moveit_preaction_plan.json'
        declared = self.prepared.get('plan_path')
        if declared and Path(declared).resolve() != path:
            raise ValueError('第一步场景文件不属于本轮记录，拒绝使用其他轮次的布局')
        try:
            plan = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError('无法读取本轮第一步的规划场景，请重新完成第一步') from exc
        if not isinstance(plan, dict) or not isinstance(plan.get('scene_readback'), dict):
            raise ValueError('本轮第一步规划缺少场景回读，请重新完成第一步')
        return validate_hardware_sorting_layout(self.root, plan)

    def execution_contract(self):
        from .conveyor_dynamic_grasp import DynamicGraspConfig
        from .conveyor_protection import MESH_CLEARANCE_M
        from .conveyor_tracking_profile import (resolve_tracking_limits,
            predictive_execution_config, tracking_motion_scale)
        cfg = DynamicGraspConfig()
        streaming = self.execution_mode != 'legacy_planned'
        configured = self._hardware_config
        if self.execution_mode == 'predictive_topdown':
            settings = self.root/'config/hardware.json'
            configured = {**configured, **(json.loads(settings.read_text()) if settings.exists() else {})}
            configured = predictive_execution_config(configured)
        limits = resolve_tracking_limits(configured if streaming
                                         else {'conveyor_tracking_speed_profile': 'legacy'})
        sorting_default = configured.get('conveyor_sort_after_lift_default') is True
        sorting_readiness = dict(available=False, default_enabled=sorting_default,
                                 reason='需要先完成第一步，再核对已登记的分拣布局')
        if self.prepared is not None and self.execution_mode == 'predictive_topdown':
            try:
                layout = self._sorting_layout()
                sorting_readiness = dict(available=True, default_enabled=sorting_default,
                                         zones=layout['zones'],
                                         physical_layout_verified=layout['physical_layout_verified'],
                                         layout_basis=layout.get('registration_mode', 'measured_layout'),
                                         release_height_source=layout.get('surface_height_source', 'measured_tabletop'))
            except (ValueError, OSError, ImportError, KeyError) as exc:
                sorting_readiness['reason'] = str(exc)
        return dict(execution_mode=self.execution_mode, sorting=sorting_readiness,
                    cube_shape_audit=dict(mode='log_only', extra_frame_budget_s=.5,
                        latest=latest_shape_audit()) if (self.execution_mode == 'predictive_topdown'
                        and localization_mode(configured) == CUBE_MODE) else None,
                    localization_mode=localization_mode(configured),
                    localization_experimental=localization_mode(configured) == CUBE_MODE,
                    static_alignment_supported=self.execution_mode == 'predictive_topdown',
                    grasp_mapping='taught_reference_se3' if streaming else 'legacy_fixed',
                    tracking_speed_profile=limits['speed_profile'],
                    grasp_speed_scale=tracking_motion_scale(limits['speed_profile']),
                    arm_speed_rad_s=limits['arm_speed_rad_s'],
                    waist_speed_rad_s=limits['waist_speed_rad_s'],
                    stream_arm_speed_rad_s=limits['stream_arm_speed_rad_s'] if streaming else None,
                    stream_waist_speed_rad_s=limits['stream_waist_speed_rad_s'] if streaming else None,
                    default_grasp_control_mode=self.grasp_control_mode,
                    grasp_control_modes=['coordinated', 'fixed'] if streaming else ['fixed'],
                    countdown_s=2., lift_m=cfg.lift_m,
                    preaction_modes=['with_waist', 'without_waist'],
                    preaction_speed_scale=configured.get('conveyor_preaction_speed_scale', 1.),
                    intermediate_approval_required=False,
                    camera_pose=('measured_frame_waist' if streaming
                                 else 'legacy_fixed_camera'),
                    waist_feedback_history_required=streaming,
                    moving_entry_strategy=('waist_follow_recorded_entry'
                        if self.execution_mode == 'predictive_topdown'
                        and configured.get('conveyor_wait_for_reachable_entry', True) else None),
                    waist_follow_speed_source='target_velocity_and_bearing',
                    policy=dict(source=('predictive_topdown_executor' if self.execution_mode == 'predictive_topdown'
                                        else 'continuous_executor' if streaming else 'legacy_executor'),
                        mesh_clearance_m=MESH_CLEARANCE_M,
                        occlusion_max_horizon_s=cfg.occlusion_timeout_s,
                        motion_fit_prediction_radius_m=cfg.max_prediction_radius_m,
                        target_observation_max_age_s=.5,
                        target_time_basis='board_receipt_not_exposure'))

    def _confirm_predictive_target(self, first, run, cancel, progress, motion_settings,
                                   *, initial_observations=(), max_observations=9,
                                   capture_static_diagnostics=False, localization_mode_override=None):
        """Require three consecutive valid, same-object RGB-D localizations."""
        import numpy as np
        from .conveyor_predictive_grasp import ThreeFrameTrack, load_taught_height_profile
        if motion_settings['mode'] != 'manual':
            raise ValueError('预测式抓取需要网页手填基准速度和方向；稳定视觉校正由本轮规划统一选择')
        first_request = json.loads(Path(first['request_path']).read_text())
        confirmation_color = first_request.get('object_color')
        if confirmation_color not in ('yellow', 'green'):
            confirmation_color = 'auto'
        # The caller binds this once per grasp. An omitted override preserves
        # the original route, independent of later configuration edits.
        mode = localization_mode({'conveyor_localization_mode': localization_mode_override}
                                 if localization_mode_override is not None else {})
        cube_localization = mode == CUBE_MODE
        taught = load_taught_height_profile(self.root/'config/conveyor_taught_height.json') is not None
        moving = motion_settings['manual_speed_cm_s'] > 0.
        frame_matched = moving or cube_localization
        base_confirmation = frame_matched or taught or motion_settings.get('manual_direction') is not None
        torso = None
        held_board_clock_id = None
        if base_confirmation:
            from .conveyor_height_teaching import read_only_link_pose
            self.check_cancel(cancel)
            config = json.loads((self.root/'config/hardware.json').read_text())
            if not frame_matched:
                # Preserve the static held-pose confirmation path.
                held_live = self.board.request('/state/live')
                held_board_clock_id = held_live.get('board_clock_id')
                pose = read_only_link_pose(self.root, held_live, config, 'torso_link')
                torso = np.eye(4)
                torso[:3, :3], torso[:3, 3] = pose['rotation'], pose['position_m']
        track = ThreeFrameTrack(first_request['source_session'], first_request['camera_serial'],
                                motion_settings['manual_speed_cm_s'], horizontal_only=taught,
                                manual_direction=motion_settings.get('manual_direction'))
        rows = []
        confirmation_board_clock_id = None
        def static_frame_diagnostic(request, metadata):
            # Only the explicitly requested high hold collects this extra
            # evidence. The ordinary static mapping above remains unchanged.
            from .conveyor_camera_pose import waist_at_frame, rigid_transform
            identity = {key: request.get(key) for key in ('source_session', 'camera_serial', 'seq')}
            evidence = dict(status='unavailable', same_frame_bound=False,
                applied_to_motion=False, active_mapping='held_torso_snapshot',
                time_semantics='board_receipt_not_exposure', **identity)
            try:
                if (any(metadata.get(key) != value for key, value in identity.items())
                        or type(identity['seq']) is not int
                        or type(metadata.get('seq')) is not int
                        or not all(isinstance(identity[key], str) and identity[key]
                                   for key in ('source_session', 'camera_serial'))):
                    raise ValueError('frame_identity_missing_or_mismatch')
                self.check_cancel(cancel)
                live = self.board.request('/state/live')
                self.check_cancel(cancel)
                clock = live.get('board_clock_id')
                if (not isinstance(clock, str) or not clock or clock != held_board_clock_id
                        or metadata.get('board_clock_id', clock) != clock):
                    raise ValueError('frame_board_clock_missing_or_mismatch')
                waist, pairing = waist_at_frame(live, metadata['board_received_monotonic_s'])
                frame_live = {**live, 'positions': {**live['positions'], **waist}}
                pose = read_only_link_pose(self.root, frame_live, config, 'torso_link')
                frame_torso = np.eye(4)
                frame_torso[:3, :3], frame_torso[:3, 3] = pose['rotation'], pose['position_m']
                evidence.update(status='available', same_frame_bound=True,
                    T_base_torso_at_frame=rigid_transform(frame_torso).tolist(),
                    camera_pose_evidence={**pairing, **identity,
                        'same_frame_bound': True, 'board_clock_id': clock},
                    source_board_s=metadata['board_received_monotonic_s'])
            except Cancelled:
                raise
            except Exception as exc:
                self.check_cancel(cancel)
                evidence.update(reason=str(exc), error_type=type(exc).__name__)
            return evidence
        def add(observed):
            nonlocal confirmation_board_clock_id
            request = json.loads(Path(observed['request_path']).read_text())
            metadata = json.loads((Path(request['snapshot_path'])/'metadata.json').read_text())
            if (request.get('recognition_roi') != first_request.get('recognition_roi')
                    or request.get('T_torso_camera') != first_request.get('T_torso_camera')
                    or request.get('object_color', 'unknown') != first_request.get('object_color', 'unknown')):
                return False
            try:
                center_camera = (camera_center(request, mode, identity=metadata) if cube_localization
                                 else np.asarray(request['observed_object_center_camera_m']))
            except LocalizationUnavailable as exc:
                progress(stage='confirming_target', message='等待方块中心定位',
                         telemetry=dict(localization_mode=mode, localization_reason=str(exc),
                                        confirmation_valid_frames=len(rows),
                                        source_seq=request.get('seq')))
                return False
            frame_torso, pose_evidence = torso, None
            if frame_matched:
                from .conveyor_camera_pose import waist_at_frame, FramePoseUnavailable
                self.check_cancel(cancel)
                live = self.board.request('/state/live')
                self.check_cancel(cancel)
                try:
                    if cube_localization:
                        clock = live.get('board_clock_id')
                        if (not isinstance(clock, str) or not clock
                                or metadata.get('board_clock_id', clock) != clock
                                or (confirmation_board_clock_id is not None
                                    and confirmation_board_clock_id != clock)):
                            raise LocalizationUnavailable('frame_board_clock_missing_or_mismatch')
                        confirmation_board_clock_id = clock
                    waist, pose_evidence = waist_at_frame(live, metadata['board_received_monotonic_s'])
                    frame_live = {**live, 'positions': {**live['positions'], **waist}}
                    pose = read_only_link_pose(self.root, frame_live, config, 'torso_link')
                except (FramePoseUnavailable, LocalizationUnavailable) as exc:
                    progress(stage='confirming_target', message='等待能与腰部实测反馈配对的新相机帧',
                             telemetry=dict(frame_pose_reason=str(exc), source_seq=request['seq']))
                    return False
                except (ValueError, TypeError, KeyError) as exc:
                    if not cube_localization:
                        raise
                    progress(stage='confirming_target', message='方块定位缺少本次启动有效的同帧腰部姿态，等待新帧',
                             telemetry=dict(frame_pose_reason=str(exc), source_seq=request.get('seq')))
                    return False
                frame_torso = np.eye(4)
                frame_torso[:3, :3], frame_torso[:3, 3] = pose['rotation'], pose['position_m']
                pose_evidence = {**pose_evidence, 'board_clock_id': live['board_clock_id']}
                if cube_localization:
                    pose_evidence.update(same_frame_bound=True,
                        **{key: request[key] for key in ('source_session', 'camera_serial', 'seq')})
            transform = np.asarray(request['T_torso_camera'], dtype=float)
            if cube_localization:
                from .conveyor_camera_pose import rigid_transform
                try:
                    transform = rigid_transform(transform)
                except ValueError as exc:
                    progress(stage='confirming_target', message='方块同帧相机变换无效，等待有效定位',
                             telemetry=dict(localization_reason=str(exc), source_seq=request.get('seq')))
                    return False
            center = transform[:3, :3]@center_camera+transform[:3, 3]
            confirmation_center = frame_torso[:3, :3]@center+frame_torso[:3, 3] if base_confirmation else center
            accepted = track.observe(request['source_session'], request['camera_serial'],
                request['seq'], metadata['board_received_monotonic_s'], confirmation_center)
            if accepted:
                rows.append(dict(source_session=request['source_session'], camera_serial=request['camera_serial'],
                    seq=request['seq'], board_received_monotonic_s=metadata['board_received_monotonic_s'],
                    center_torso_m=center.tolist(), request_path=observed['request_path']))
                rows[-1].update(localization_mode=mode,
                    position_definition=('cube_geometric_center' if cube_localization
                                         else 'visible_point_cloud_centroid'))
                if base_confirmation:
                    rows[-1]['center_agv_m'] = confirmation_center.tolist()
                if frame_matched:
                    rows[-1].update(T_base_torso_at_frame=frame_torso.tolist(),
                                    camera_pose_evidence=pose_evidence)
                elif capture_static_diagnostics and base_confirmation:
                    rows[-1]['diagnostic_frame_pose'] = static_frame_diagnostic(request, metadata)
            return accepted
        if not add(first):
            return None
        for observed in initial_observations:
            if not add(observed):
                return None
        latest = first
        started = time.monotonic()
        for index in range(2+len(initial_observations), max_observations+1):
            self.check_cancel(cancel)
            progress(stage='confirming_target', message=('确认同一方块的连续 RGB-D 位置；速度和方向使用本轮手动设置'
                     if track.manual_direction else '确认同一方块的连续 RGB-D 位置与运动方向'),
                     telemetry={'predictive_confirmation': track.snapshot()})
            for retry in range(2):
                confirmation = run/(f'confirmation_{index:02d}'
                    if retry == 0 else f'confirmation_{index:02d}_capture_retry')
                confirmation.mkdir()
                observed = self._observe(confirmation, cancel, confirmation_color)
                if observed.get('status') == 'ready':
                    break
                (confirmation/'capture_failure.json').write_text(json.dumps(
                    observed, ensure_ascii=False, allow_nan=False))
                # Re-read only a raw frame that aged out during consistency checks.
                # The earlier two same-target locations remain bound to this
                # attempt; a detection or identity failure still aborts it.
                stale_during_consistency = (observed.get('reason_code') == 'camera_capture_failed'
                    and observed.get('failure_stage') == 'camera_consistency'
                    and observed.get('diagnostic_error') == 'ValueError: source_frame_stale')
                if retry or not stale_during_consistency or time.monotonic()-started > 8.:
                    return None
                progress(stage='confirming_target', message='相机帧复核时过期，重取最后一帧',
                         telemetry=dict(capture_retry=1,
                                        capture_failure_stage=observed.get('failure_stage'),
                                        predictive_confirmation=track.snapshot()))
            if not add(observed):
                return None
            latest = observed
            if track.ready:
                (run/'predictive_track.json').write_text(json.dumps(dict(
                    source_session=track.session, camera_serial=track.camera_serial,
                    object_color=first_request.get('object_color', 'unknown'),
                    localization_mode=mode,
                    position_definition=('cube_geometric_center' if cube_localization
                                         else 'visible_point_cloud_centroid'),
                    manual_speed_cm_s=track.manual_speed_cm_s, samples=rows,
                    manual_direction=track.manual_direction,
                    confirmation_frame_id='AGV_link' if base_confirmation else 'torso_link',
                    confirmation=track.snapshot()), ensure_ascii=False, indent=2, allow_nan=False))
                return latest
            if time.monotonic()-started > 8.:
                return None
        return None

    def _confirm_live_target(self, run, cancel, progress, motion_settings, *,
                             capture_static_diagnostics=False, localization_mode_override=None,
                             locked_color=None):
        """Two fresh continuous observations, then one original RGB-D request.

        Lightweight samples are local to this attempt. They never replace a
        raw frame or become AnyGrasp input; only the final _observe can do so.
        """
        from .conveyor_dynamic_vision import boot_clock_id, source_age
        from .conveyor_recognition_roi import read_settings
        from .conveyor_real_anygrasp import _center_width
        from .perception_io import read_calibration
        from .conveyor_predictive_grasp import ThreeFrameTrack
        mode = localization_mode({'conveyor_localization_mode': localization_mode_override}
                                 if localization_mode_override is not None else {})
        started = time.monotonic()
        clock_id = boot_clock_id()
        roi_path = self.root/'config/conveyor_recognition_roi.json'
        roi = read_settings(roi_path)
        calibration = read_calibration(self.root/'config/grasp_calibration.json')
        packets = []
        identity, last_seq = None, -1
        while time.monotonic()-started <= 8.:
            self.check_cancel(cancel)
            if read_settings(roi_path) != roi:
                return None
            packet = self._target_packet_reader()
            self.check_cancel(cancel)
            metadata, measurement = packet.get('metadata') or {}, packet.get('measurement') or {}
            # A latest-only worker may expose the same frame repeatedly and
            # later label that cached frame stale. That is no new observation
            # of the target; retain the already accepted sample while waiting
            # for a genuinely newer frame. New frames still pass source_age.
            if (identity is not None
                    and (metadata.get('source_session'), metadata.get('camera_serial')) == identity
                    and metadata.get('host_clock_id') == clock_id
                    and type(metadata.get('seq')) is int and metadata['seq'] <= last_seq):
                if cancel.wait(.02): self.check_cancel(cancel)
                continue
            try:
                source_age(metadata, time.monotonic(), clock_id)
                if metadata['host_received_monotonic_s'] < started:
                    raise ValueError('observation_precedes_current_attempt')
                current_identity = (metadata['source_session'], metadata['camera_serial'])
                if identity is not None and current_identity != identity:
                    return None
                if metadata['seq'] <= last_seq:
                    if cancel.wait(.02): self.check_cancel(cancel)
                    continue
                last_seq = metadata['seq']
                if (packet.get('error') or measurement.get('status') != 'ready'
                        or measurement.get('recognition_roi') != roi
                        or any(measurement.get(key) != metadata[key]
                               for key in ('source_session', 'camera_serial', 'seq'))
                        or measurement.get('sample_id') != f"{metadata['source_session']}:{metadata['seq']}"):
                    raise ValueError('target_or_frame_identity_unavailable')
                if calibration.get('camera_serial') and calibration['camera_serial'] != metadata['camera_serial']:
                    raise ValueError('calibration_camera_changed')
                _center_width(dict(observed_object_center_camera_m=measurement['target_camera_m'],
                                   object_width_m=measurement['width_m']))
                if packets and metadata['board_received_monotonic_s'] <= packets[0]['metadata']['board_received_monotonic_s']:
                    raise ValueError('observation_time_did_not_advance')
                if locked_color is not None and measurement.get('object_color') != locked_color:
                    # The shared display is still discovering by color priority.
                    # Use a fresh, color-specific raw confirmation for this retry.
                    return None
                if packets and measurement.get('object_color', 'unknown') != packets[0]['measurement'].get('object_color', 'unknown'):
                    raise ValueError('observed_object_color_changed')
                identity = current_identity
            except (ValueError, TypeError, KeyError):
                packets.clear()
                if cancel.wait(.02): self.check_cancel(cancel)
                continue
            if not packets:
                packets.append(deepcopy(packet))
            elif metadata['board_received_monotonic_s']-packets[0]['metadata']['board_received_monotonic_s'] >= ThreeFrameTrack.MIN_SPAN_S:
                packets.append(deepcopy(packet))
                break
            progress(stage='confirming_target', message='复用连续视觉确认目标；最后一帧生成抓取网络输入',
                     telemetry=dict(lightweight_confirmation_count=len(packets), source_seq=metadata['seq']))
            if cancel.wait(.02): self.check_cancel(cancel)
        if len(packets) != 2:
            return None
        observations = []
        for index, packet in enumerate(packets, 1):
            self.check_cancel(cancel)
            metadata, measurement = packet['metadata'], packet['measurement']
            folder = Path(run)/f'light_observation_{index:02d}'
            folder.mkdir()
            (folder/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
            request = dict(status='observed_only', input_npz_path=None, execution_allowed=False,
                source_mode='continuous_target_confirmation_only', snapshot_path=str(folder),
                source_session=metadata['source_session'], camera_serial=metadata['camera_serial'], seq=metadata['seq'],
                sample_id=measurement['sample_id'], recognition_roi=roi,
                observed_object_center_camera_m=measurement['target_camera_m'], object_width_m=measurement['width_m'],
                object_color=measurement.get('object_color', 'unknown'),
                T_torso_camera=calibration['T_torso_camera'])
            if mode == CUBE_MODE:
                request['region_observation'] = deepcopy(measurement.get('region_observation'))
            request_path = folder/'request.json'
            request_path.write_text(json.dumps(request, ensure_ascii=False, allow_nan=False))
            observations.append(dict(status='observed_only', request_path=str(request_path)))
        return self._confirm_predictive_target(observations[0], run, cancel, progress, motion_settings,
            initial_observations=observations[1:], max_observations=3,
            **({'localization_mode_override': mode} if mode == CUBE_MODE else {}),
            **({'capture_static_diagnostics': True} if capture_static_diagnostics else {}))

    @staticmethod
    def _predictive_wait(reason):
        return dict(status='planning_failure_recovered', completed=False,
            planning_failure_reason=str(reason), control_released=False,
            physical_grasp_verified=False,
            recovery=dict(returned_to_preaction=True, measured_arrival=True,
                          nominal_arrival=True, motion_started=False))

    def _candidate_consistency(self, target, request, observation_dir):
        """Read-only diagnostic for the existing taught cube-grasp route.

        An unavailable optional surface diagnostic is not a passed assessment
        and does not replace the existing target/planner validation. Only the
        narrowly identified quality combination requests a fresh observation.
        """
        if self.execution_mode != 'predictive_topdown':
            return None
        enabled = self._hardware_config.get('conveyor_candidate_consistency_reobserve', True)
        if type(enabled) is not bool:
            raise ValueError('Candidate consistency setting must be boolean')
        if not enabled:
            return None
        from .conveyor_predictive_grasp import load_taught_height_profile
        if load_taught_height_profile(self.root/'config/conveyor_taught_height.json') is None:
            return None
        from .conveyor_candidate_consistency import evaluate_candidate_consistency
        try:
            network = json.loads((observation_dir/'network.json').read_text())
        except (OSError, ValueError) as exc:
            assessment = dict(schema_version=1, status='unavailable',
                reason_code='network_record_unreadable', reason=f'候选复核记录不可读：{type(exc).__name__}',
                assessment_only=True, execution_allowed=False, motion_target_unchanged=True,
                request_new_observation=False, physical_grasp_verified=False)
        else:
            assessment = evaluate_candidate_consistency(target, network, request)
        (observation_dir/'candidate_consistency.json').write_text(
            json.dumps(assessment, ensure_ascii=False, indent=2, allow_nan=False))
        return assessment

    def grasp(self, cancel, progress, *, grasp_control_mode=None, target_motion=None,
              static_alignment_only=False, operator_static_confirmed=False, sort_after_lift=False):
        if type(sort_after_lift) is not bool:
            raise ValueError('sort_after_lift 必须是布尔值')
        if sort_after_lift and (static_alignment_only or self.execution_mode != 'predictive_topdown'):
            raise ValueError('按色分拣仅支持完整 predictive_topdown 抓取，不能用于静态核对')
        from .conveyor_target_motion import normalize_motion_settings
        motion_settings = normalize_motion_settings(self.target_motion_settings if target_motion is None else target_motion)
        from .conveyor_static_alignment import validate_static_alignment_request
        from .conveyor_predictive_grasp import load_taught_height_profile
        validate_static_alignment_request(enabled=static_alignment_only,
            operator_static_confirmed=operator_static_confirmed, motion=motion_settings,
            execution_mode=self.execution_mode,
            taught_height=(load_taught_height_profile(self.root/'config/conveyor_taught_height.json') is not None
                           if static_alignment_only else True))
        if self.execution_mode == 'legacy_planned' and motion_settings['mode'] == 'manual':
            raise ValueError('历史轨迹入口不支持手填速度预测，请使用当前连续抓取入口')
        grasp_control_mode = validate_grasp_control_mode(
            self.grasp_control_mode if grasp_control_mode is None else grasp_control_mode)
        if sort_after_lift and grasp_control_mode != 'coordinated':
            raise ValueError('抓后分拣需要选择腰臂协同模式')
        if self.execution_mode == 'legacy_planned' and grasp_control_mode != 'fixed':
            raise ValueError('历史规划入口仅支持 fixed；腰臂协同请使用连续抓取入口')
        self._check_hold(cancel)
        if sort_after_lift:
            self._sorting_layout()
        base = self.root/'runs/hardware_baseline_20261026'
        run = base/('web_grasp_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
        run.mkdir(parents=True, exist_ok=False)
        execution = self.execution_contract()
        bound_localization_mode = execution['localization_mode']
        if bound_localization_mode == CUBE_MODE and self.execution_mode != 'predictive_topdown':
            raise ValueError('方块几何中心定位仅支持 predictive_topdown，不能用于其他执行入口')
        localization_kwargs = ({'localization_mode_override': bound_localization_mode}
                               if bound_localization_mode == CUBE_MODE else {})
        (run/'workflow_request.json').write_text(json.dumps(dict(
            preaction_mode=self.prepared.get('preaction_mode', 'with_waist'),
            grasp_control_mode=grasp_control_mode, execution_mode=self.execution_mode,
            grasp_mapping=execution['grasp_mapping'],
            localization_mode=bound_localization_mode,
            localization_experimental=execution['localization_experimental'],
            tracking_speed_profile=execution['tracking_speed_profile'],
            grasp_speed_scale=execution['grasp_speed_scale'],
            target_motion=motion_settings,
            static_alignment_only=static_alignment_only,
            sort_after_lift=sort_after_lift,
            operator_static_confirmed=operator_static_confirmed,
            arm_speed_rad_s=execution['arm_speed_rad_s'],
            waist_speed_rad_s=execution['waist_speed_rad_s'],
            prepared_run=self.prepared['run_dir']), ensure_ascii=False, indent=2))
        sequence = 0
        observation_started = time.monotonic()
        planning_retries = 0
        candidate_consistency_retries = 0
        pending_consistency_assessment = None
        rejected_ik_observation = None
        locked_color = None
        live_confirmation_available = (self.execution_mode == 'predictive_topdown'
                                       and self._target_packet_reader is not None)
        def retry_planning(reason, *, candidate_consistency=False):
            nonlocal planning_retries
            if planning_retries >= PREDICTIVE_PLANNING_RETRY_LIMIT:
                return False
            planning_retries += 1
            message = ('本帧抓点质量异常；0.5 秒后换帧复核' if candidate_consistency
                       else '本次尚无可用抓取规划；0.5 秒后重新观察并规划')
            progress(stage='waiting', message=(message
                + f'（重试 {planning_retries}/{PREDICTIVE_PLANNING_RETRY_LIMIT}）：{reason}'),
                telemetry=dict(planning_retry_count=planning_retries,
                    planning_retry_limit=PREDICTIVE_PLANNING_RETRY_LIMIT,
                    planning_retry_delay_s=PREDICTIVE_PLANNING_RETRY_DELAY_S,
                    candidate_consistency_retry_count=candidate_consistency_retries,
                    candidate_consistency_retry_limit=CANDIDATE_CONSISTENCY_RETRY_LIMIT))
            if cancel.wait(PREDICTIVE_PLANNING_RETRY_DELAY_S):
                self.check_cancel(cancel)
            self._check_hold(cancel)
            return True
        def retry_candidate_consistency(reason):
            nonlocal candidate_consistency_retries
            if (candidate_consistency_retries < CANDIDATE_CONSISTENCY_RETRY_LIMIT
                    and planning_retries < PREDICTIVE_PLANNING_RETRY_LIMIT):
                candidate_consistency_retries += 1
                if retry_planning(reason, candidate_consistency=True):
                    return None
            self._check_hold(cancel)
            reason = f'抓点质量复核未完成，保持预动作；本次未开始抓取：{reason}'
            progress(stage='waiting', message=reason, telemetry=dict(
                candidate_consistency_status='reobserve',
                candidate_consistency_retry_count=candidate_consistency_retries,
                candidate_consistency_retry_limit=CANDIDATE_CONSISTENCY_RETRY_LIMIT))
            return dict(self._predictive_wait(reason), planning_retry_count=planning_retries,
                planning_retry_limit=PREDICTIVE_PLANNING_RETRY_LIMIT,
                candidate_consistency_retry_count=candidate_consistency_retries,
                candidate_consistency_retry_limit=CANDIDATE_CONSISTENCY_RETRY_LIMIT,
                candidate_consistency=pending_consistency_assessment)
        while True:
            self._check_hold(cancel)
            sequence += 1
            observation_dir = run/f'observation_{sequence:04d}'
            observation_dir.mkdir()
            progress(stage='waiting', message=f'请放好方块并移开手。正在观察方块（第 {sequence} 次，第二步已用 '
                     f'{time.monotonic() - observation_started:.1f} 秒）')
            use_live_confirmation = live_confirmation_available
            observed = (self._confirm_live_target(observation_dir, cancel, progress, motion_settings,
                            **localization_kwargs,
                            **({'locked_color': locked_color} if locked_color else {}),
                            **({'capture_static_diagnostics': True} if static_alignment_only else {}))
                        if use_live_confirmation else self._observe(observation_dir, cancel, locked_color or 'auto'))
            if observed is None:
                if use_live_confirmation:
                    # Retry in a fresh observation directory: the shared
                    # attempt may already contain confirmation_03 artifacts.
                    live_confirmation_available = False
                progress(stage='waiting', message=('连续视觉确认未完成，切回原 RGB-D 三帧采样'
                    if use_live_confirmation else '等待本轮同会话、同识别区的三次新鲜定位'))
                if pending_consistency_assessment is not None:
                    waiting = retry_candidate_consistency('换帧后连续视觉确认未完成')
                    if waiting is not None:
                        return waiting
                continue
            if observed.get('status') != 'ready':
                if pending_consistency_assessment is not None:
                    waiting = retry_candidate_consistency(observed.get('reason') or '换帧后尚未看到有效方块')
                    if waiting is not None:
                        return waiting
                    continue
                progress(stage='waiting', message=str(observed.get('reason') or '等待方块出现在相机画面中'))
                if cancel.wait(.3): self.check_cancel(cancel)
                continue
            if self.execution_mode == 'predictive_topdown' and not use_live_confirmation:
                confirmed = self._confirm_predictive_target(
                    observed, observation_dir, cancel, progress, motion_settings,
                    **localization_kwargs,
                    **({'capture_static_diagnostics': True} if static_alignment_only else {}))
                if confirmed is None:
                    progress(stage='waiting', message='连续三次或 0.35 秒确认尚未完成，继续等待同一方块')
                    if pending_consistency_assessment is not None:
                        waiting = retry_candidate_consistency('换帧后同一方块的连续定位尚未确认')
                        if waiting is not None:
                            return waiting
                    continue
                observed = confirmed
            old = json.loads(Path(observed['request_path']).read_text())
            observed_color = old.get('object_color')
            if locked_color is not None and observed_color != locked_color:
                raise RuntimeError('复核结果与本轮已确认的方块颜色不一致')
            if observed_color in ('yellow', 'green'):
                locked_color = observed_color
            if rejected_ik_observation is not None:
                from .conveyor_real_anygrasp import compare_stationary_observation
                comparison = compare_stationary_observation(rejected_ik_observation, old)
                displacement = comparison.get('displacement_m')
                # A new sequence alone is not a new reachable target. Reuse
                # the existing same-camera/session/calibration and 1 cm rule;
                # no repeated inference/planning for the rejected position.
                if displacement is None or displacement <= .01:
                    progress(stage='waiting', message='当前位置暂时无法规划抓取；保持预动作，请调整方块位置后放稳，检测到位置变化会自动重新规划')
                    if cancel.wait(1): self.check_cancel(cancel)
                    continue
                rejected_ik_observation = None
            inference_telemetry = {'object_color': locked_color} if locked_color else {}
            if self.execution_mode == 'predictive_topdown' and bound_localization_mode == CUBE_MODE:
                # This enqueues a directory reference only. No audit result is
                # read by planning, retries, or motion.
                try:
                    submitted = submit_shape_audit(observation_dir, read_live_shapes=self._shape_history_reader)
                except Exception:
                    submitted = 'unavailable'
                inference_telemetry['shape_audit_submission'] = submitted
            progress(stage='inferring', message='已看到目标，正在使用 AnyGrasp 生成抓取姿态',
                     **({'telemetry': inference_telemetry} if inference_telemetry else {}))
            signature = self._license_signature()
            inferred = self._infer(observed, observation_dir, cancel)
            if inferred.get('status') == 'inference_unavailable':
                progress(stage='inference_unavailable', message=inferred['reason'])
                if pending_consistency_assessment is not None:
                    self._check_hold(cancel)
                    return dict(self._predictive_wait(inferred['reason']),
                        planning_retry_count=planning_retries,
                        planning_retry_limit=PREDICTIVE_PLANNING_RETRY_LIMIT,
                        candidate_consistency_retry_count=candidate_consistency_retries,
                        candidate_consistency_retry_limit=CANDIDATE_CONSISTENCY_RETRY_LIMIT,
                        candidate_consistency=pending_consistency_assessment)
                # Wait for an actual authorization-file update. Do not hammer
                # the failed SDK or change the robot posture on a vision error.
                while self._license_signature() == signature:
                    self._check_hold(cancel)
                    if cancel.wait(1): self.check_cancel(cancel)
                continue
            target_path = observation_dir/'real_target.json'
            target = self._select(observed['request_path'], observation_dir/'network.json', target_path, cancel)
            if target.get('status') != 'ready':
                reason = str(target.get('reason') or '本帧尚无合适的抓取姿态，继续观察')
                if self.execution_mode == 'predictive_topdown':
                    if target.get('failure_stage') != 'candidate_selection':
                        raise RuntimeError(f'抓姿目标校验失败，不属于可重试的候选筛选：{reason}')
                    if pending_consistency_assessment is not None:
                        waiting = retry_candidate_consistency(reason)
                        if waiting is not None:
                            return waiting
                        continue
                    if retry_planning(reason):
                        continue
                    return dict(self._predictive_wait(reason), planning_retry_count=planning_retries,
                                planning_retry_limit=PREDICTIVE_PLANNING_RETRY_LIMIT)
                progress(stage='waiting', message=reason)
                if cancel.wait(.5): self.check_cancel(cancel)
                continue
            self._check_hold(cancel)
            assessment = self._candidate_consistency(target, old, observation_dir)
            if assessment is not None and assessment['status'] == 'reobserve':
                pending_consistency_assessment = assessment
                waiting = retry_candidate_consistency(assessment['reason'])
                if waiting is not None:
                    return waiting
                continue
            # A missing diagnostic cannot clear an already observed anomaly.
            if pending_consistency_assessment is not None:
                if assessment is None or assessment['status'] != 'pass':
                    waiting = retry_candidate_consistency('换帧后质量证据不足，尚未解除先前异常')
                    if waiting is not None:
                        return waiting
                    continue
                pending_consistency_assessment = None
            motion_run = observation_dir/'motion'
            motion_run.mkdir()
            if self.execution_mode in ('continuous_tracking', 'predictive_topdown'):
                motion_path = motion_run/'target_motion.json'
                motion_path.write_text(json.dumps(motion_settings, allow_nan=False))
                predictive = self.execution_mode == 'predictive_topdown'
                progress(stage='planning_grasp' if predictive else 'grasping',
                    message=('核对本轮抓点并规划高位对准；不下降、闭手或抓后抬升'
                             if static_alignment_only else '规划预测抓点和俯视路径' if predictive
                             else '连续跟踪目标，边跟随边闭手，随后抬升 5 厘米'))
                result = self._process([CAD_PYTHON, str(self.root/('tools/run_conveyor_predictive_grasp.py'
                                  if predictive else 'tools/run_conveyor_dynamic_grasp.py')),
                    '--target', str(target_path), '--prepared-run', self.prepared['run_dir'],
                    '--run', str(motion_run), '--control-mode', grasp_control_mode,
                    '--target-motion', str(motion_path),
                    *(['--track', str(observation_dir/'predictive_track.json'),
                       '--localization-mode', bound_localization_mode,
                       '--planning-retries-used', str(planning_retries)] if predictive else []),
                    *(['--static-alignment-only', '--operator-static-confirmed'] if static_alignment_only else []),
                    *(['--sort-after-lift'] if sort_after_lift else []),
                    '--execute'], motion_run, 'predictive_grasp' if predictive else 'continuous_grasp', cancel,
                    timeout=180, progress_callback=progress)
                if predictive:
                    used = result.get('planning_retry_count', planning_retries)
                    if type(used) is not int or not planning_retries <= used <= PREDICTIVE_PLANNING_RETRY_LIMIT:
                        raise RuntimeError('执行器返回无效的共享重试计数')
                    planning_retries = used
                if result.get('status') == 'planning_waiting_taught_height':
                    from .conveyor_hardware_workflow import validate_taught_height_waiting
                    from .conveyor_predictive_grasp import load_height_teach_hold, predictive_command_origin
                    validate_taught_height_waiting(result)
                    live = self._check_hold(cancel)
                    height_hold = load_height_teach_hold(Path(self.prepared['run_dir'])/'last_height_teach_hold.json')
                    if height_hold is None:
                        raise RuntimeError('缺少当前手调高度保持记录，不能重新开放第二步')
                    predictive_command_origin(live, self.prepared, height_hold=height_hold)
                    return result
                if result.get('status') == 'planning_failure_recovered':
                    recovery = result.get('recovery') or {}
                    if (result.get('completed') is not False or result.get('control_released') is not False
                            or result.get('physical_grasp_verified') is not False
                            or any(recovery.get(key) is not True for key in
                                   ('returned_to_preaction', 'measured_arrival', 'nominal_arrival'))):
                        raise RuntimeError('执行器未确认返回原预动作，不能重新开放第二步')
                    self._check_hold(cancel)
                    if predictive and retry_planning(result.get('planning_failure_reason') or '规划失败'):
                        continue
                    if predictive:
                        result = dict(result, planning_retry_count=planning_retries,
                                      planning_retry_limit=PREDICTIVE_PLANNING_RETRY_LIMIT)
                    return result
                if result.get('completed') is not True:
                    raise RuntimeError(result.get('error') or '连续抓取未确认结束，请查看本次记录')
                if static_alignment_only:
                    from .conveyor_hardware_workflow import validate_static_alignment_held
                    validate_static_alignment_held(result)
                if (sort_after_lift and isinstance(result.get('sorting'), dict)
                        and result['sorting'].get('status') == 'release_command_acknowledged'):
                    result = self._verify_sorting_return_hold(cancel, result)
                return result
            command = [*ROS_PREFIX, str(self.root/'tools/run_conveyor_real_grasp.py'),
                       '--target', str(target_path), '--prepared-run', self.prepared['run_dir'],
                       '--run', str(motion_run)]
            progress(stage='planning_grasp', message='根据当前实测姿态规划接近、抓取和抬升')
            planned = self._process(command, motion_run, 'planning_grasp', cancel)
            if planned.get('status') == 'needs_new_observation':
                if (planned.get('reason_code') != 'ik_no_solution'
                        or planned.get('planner_reason') not in (
                            'FINAL_GRASP_IK_NO_SOLUTION', 'TOP_DOWN_OVERHEAD_IK_NO_SOLUTION')
                        or planned.get('execution_allowed') is not False
                        or planned.get('completed') is not False
                        or type(planned.get('hardware_commands_sent')) is not int
                        or planned['hardware_commands_sent'] != 0
                        or type(planned.get('hand_commands_sent')) is not int
                        or planned['hand_commands_sent'] != 0
                        or type(planned.get('motion_goals_submitted')) is not int
                        or planned['motion_goals_submitted'] != 0
                        or planned.get('events') != []
                        or planned.get('physical_grasp_verified') is not False):
                    raise RuntimeError('规划等待结果不符合零动作 IK 无解契约')
                rejected_ik_observation = old
                progress(stage='waiting', message=planned.get('reason') or '当前位置暂时无法规划抓取，保持预动作并等待方块移动')
                if cancel.wait(1): self.check_cancel(cancel)
                continue
            def validate_visual(ready):
                from .conveyor_real_anygrasp import compare_stationary_observation
                check_dir = observation_dir/('before_motion_'+uuid4().hex[:8])
                check_dir.mkdir()
                checked = self._observe(check_dir, cancel, locked_color or 'auto')
                validation = dict(ready_id=ready['ready_id'], confirmed=False,
                                  observed_at_unix_s=checked.get('_observed_at_unix_s', time.time()))
                if checked.get('status') == 'ready':
                    new = json.loads(Path(checked['request_path']).read_text())
                    comparison = compare_stationary_observation(old, new)
                    validation.update(source_session=new['source_session'], sample_id=new.get('sample_id'),
                        seq=new['seq'], request_path=checked['request_path'],
                        confirmed=comparison['passed'], object_shift_m=comparison['displacement_m'])
                path = motion_run/'latest_visual_validation.json'
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False))
                tmp.replace(path)
            self._check_hold(cancel)
            progress(stage='grasping', message='连续执行接近、闭手和抬升 5 厘米；无需再次批准')
            self._process([*command, '--execute'], motion_run, 'executing_grasp', cancel,
                          timeout=180, visual_check=validate_visual)
            result = json.loads((motion_run/'real_grasp_result.json').read_text())
            if result.get('status') == 'needs_new_observation':
                progress(stage='waiting', message='目标位置已变化，等待放稳后重新规划')
                continue
            if result.get('completed') is not True:
                raise RuntimeError('真实抓取流程未确认完成，请查看本次执行记录')
            return result
