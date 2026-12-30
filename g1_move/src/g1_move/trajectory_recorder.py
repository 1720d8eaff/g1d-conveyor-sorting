"""Passive, sampled robot trajectories with exclusively human outcome labels.

The callbacks may only read feedback. Nothing here imports a controller or sends
a robot command. Control hooks only enqueue work; background sampling retains
data in bounded RAM. Only an explicit post-run ``save`` writes an episode to
disk. The requested sample rate is a ceiling, not the board control frequency.
"""
from copy import deepcopy
import csv
from datetime import datetime, timezone
import fcntl
import io
import json
import math
from pathlib import Path
import queue
import re
import shutil
import threading
import time
from uuid import uuid4

from .joints import UPPER_JOINTS


_EPISODE_ID = re.compile(r'^[0-9a-f]{32}$')
_LABELS = {'unlabeled', 'success', 'failure'}
_LIFT_FIELDS = {'lift', 'lift_height', 'LZ_mt_Joint', 'LZ_it_Joint'}
_SECRET_PARTS = ('token', 'password', 'passwd', 'secret', 'authorization', 'api_key')
_TELEMETRY_KEYS = {
    'stage', 'phase', 'state', 'message', 'error', 'run_dir', 'target_position',
    'target_position_m', 'target_velocity', 'target_velocity_m_s', 'tcp_position',
    'tcp_position_m', 'position_error_m', 'xy_error_m', 'z_error_m', 'hand',
    'intercept', 'future_grasp', 'locked_trajectory', 'recording',
    'target_id', 'track_id', 'sample_id', 'target_sample_id', 'target_motion',
    'grasp_control_mode', 'planning_time_s', 'inference_time_s', 'elapsed_s',
    'physical_grasp_verified', 'commanded_positions', 'motion_stage',
    'frame_id', 'target_position_source', 'selected_candidate_id', 'rotation_error_rad',
    'alignment_dimensions', 'alignment_position_error_m', 'alignment_relative_speed_m_s',
    'close_vertical_error_m', 'closure', 'predictive_confirmation',
}
_BOARD_KEYS = (
    'board_clock_id', 'backend_instance', 'sample_monotonic',
    'feedback_received_monotonic_s', 'lowstate_age', 'feedback_fresh',
    'backend_state', 'control_released', 'holding', 'active_goal_id',
    'command_writer_error', 'mode_machine', 'mode_pr',
)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _clean(value, depth=0):
    """Bound nested payloads and redact credentials, including nested streams."""
    if depth > 10:
        return '[depth limit]'
    if isinstance(value, dict):
        return {str(k): ('[REDACTED]' if any(part in str(k).lower() for part in _SECRET_PARTS)
                         else _clean(v, depth+1)) for k, v in list(value.items())[:256]}
    if isinstance(value, (list, tuple)):
        return [_clean(v, depth+1) for v in value[:512]]
    if isinstance(value, str):
        return value[:4000]
    if value is None or isinstance(value, bool):
        return value
    if _finite(value):
        return value
    return None


def _numbers(values):
    return {str(k): float(v) for k, v in values.items() if _finite(v)} if isinstance(values, dict) else {}


def _joint_numbers(values):
    return {k: v for k, v in _numbers(values).items() if k not in _LIFT_FIELDS}


def _workflow(value):
    if not isinstance(value, dict):
        return {}
    result = {key: value[key] for key in ('stage', 'operation', 'request_id', 'busy',
              'message', 'error', 'stop_error', 'preaction_mode', 'grasp_control_mode',
              'target_motion') if key in value}
    telemetry = value.get('telemetry')
    if isinstance(telemetry, dict):
        result['telemetry'] = {k: v for k, v in telemetry.items() if k in _TELEMETRY_KEYS}
    outcome = value.get('result')
    if isinstance(outcome, dict):
        result['result'] = {k: outcome[k] for k in ('run_dir', 'status', 'completed',
                           'error', 'message', 'physical_grasp_verified') if k in outcome}
    return _clean(result)


def _atomic_json(path, value):
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class TrajectoryRecorder:
    """Record one trial across preaction and grasp, without assigning success.

    Successful preaction keeps its episode open until grasp finishes. A manual
    recording can also span both. ``stop`` stops recording, never the robot.
    Stop drains queued events, then exposes ``pending_save``. Neither stop nor
    close saves data. Closing discards every unsaved episode from memory.
    """

    def __init__(self, directory, read_state, workflow_snapshot, *, metadata_provider=None,
                 pose_reader=None, rate_hz=10.0, max_buffer_bytes=64*1024*1024):
        if not _finite(rate_hz) or not 0 < rate_hz <= 100:
            raise ValueError('记录频率必须在 0 到 100 Hz 之间')
        self.directory = Path(directory).resolve()
        self.read_state, self.workflow_snapshot = read_state, workflow_snapshot
        self.metadata_provider, self.pose_reader = metadata_provider, pose_reader
        self.rate_hz = float(rate_hz)
        if type(max_buffer_bytes) is not int or max_buffer_bytes <= 0:
            raise ValueError('内存缓存大小必须是正整数')
        self.max_buffer_bytes = max_buffer_bytes
        self._lock = threading.RLock()
        self._annotation_lock = threading.Lock()
        self._queue = queue.Queue()
        self._records, self._active = {}, None
        self._buffers, self._sample_times = {}, {}
        self._buffer_bytes = 0
        self._finish_queued = set()
        self._closed = False
        self._error = None
        self.directory.mkdir(parents=True, exist_ok=True)
        self._directory_lock = (self.directory/'.recorder.lock').open('a')
        try:
            fcntl.flock(self._directory_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._directory_lock.close()
            raise RuntimeError('该记录目录正在被其他记录器使用；请使用独立目录') from exc
        self._recover()
        self._worker = threading.Thread(target=self._run, name='trajectory-recorder', daemon=True)
        self._worker.start()

    def _recover(self):
        """Read existing disk data without modifying its bytes or annotations."""
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            for folder in self.directory.iterdir():
                if not folder.is_dir() or not _EPISODE_ID.fullmatch(folder.name):
                    continue
                try:
                    value = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
                    if value.get('id') != folder.name:
                        continue
                    if value.get('status') in ('recording', 'finishing'):
                        samples = valid_samples = read_errors = 0
                        first = last = None
                        path = folder/'samples.jsonl'
                        if path.exists():
                            with path.open(encoding='utf-8') as stream:
                                for line in stream:
                                    try:
                                        sample = json.loads(line)
                                        if sample.get('type') != 'sample':
                                            continue
                                        samples += 1
                                        valid_samples += sample.get('valid') is True
                                        read_errors += sample.get('read_error') is not None
                                        stamp = sample.get('host_request_started_monotonic_s')
                                        if _finite(stamp):
                                            first = stamp if first is None else first
                                            last = stamp
                                    except (ValueError, AttributeError):
                                        pass
                        value.update(status='interrupted', end_reason='recorder_process_interrupted',
                                     sample_count=samples, valid_sample_count=valid_samples,
                                     read_error_count=read_errors,
                                     effective_rate_hz=((samples-1)/(last-first)
                                         if first is not None and last > first else 0.))
                    value['persisted'] = True
                    value.setdefault('annotation_history', [])
                    value.setdefault('label', 'unlabeled')
                    value.setdefault('note', '')
                    self._records[value['id']] = value
                except (OSError, ValueError, AttributeError) as exc:
                    self._error = '无法恢复记录 '+folder.name+': '+str(exc)
        except OSError as exc:
            self._error = '记录目录不可用: '+str(exc)

    def _summary(self, record):
        keys = ('id', 'started_at', 'ended_at', 'status', 'source', 'sample_count',
                'valid_sample_count', 'read_error_count', 'label', 'note', 'duration_s',
                'effective_rate_hz', 'end_reason', 'error', 'operations', 'persisted',
                'capture_incomplete', 'save_error', 'saved_at')
        result = {key: deepcopy(record.get(key)) for key in keys}
        if record['status'] == 'recording':
            result['duration_s'] = max(0., time.monotonic()-record['_started_monotonic'])
            stamps = self._sample_times.get(record['id'], [])
            result['effective_rate_hz'] = ((record['sample_count']-1)/(stamps[-1]-stamps[0])
                if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.)
        return result

    def status(self):
        with self._lock:
            records = sorted(self._records.values(), key=lambda v: v['started_at'], reverse=True)
            # Unsaved trials must always remain selectable for save/discard.
            # Only already persisted history is limited to the newest 30 rows.
            visible = ([v for v in records if not v.get('persisted')]
                       + [v for v in records if v.get('persisted')][:30])
            visible.sort(key=lambda v: v['started_at'], reverse=True)
            return dict(available=True, recording=self._active is not None,
                        active=self._summary(self._records[self._active]) if self._active else None,
                        recent=[self._summary(v) for v in visible], error=self._error,
                        rate_hz=self.rate_hz, directory=str(self.directory),
                        buffer_bytes=self._buffer_bytes, max_buffer_bytes=self.max_buffer_bytes,
                        persistence_mode='explicit_post_run_save',
                        unsaved_count=sum(not v.get('persisted') for v in records))

    def start(self, source='manual'):
        with self._lock:
            if self._closed:
                result = self.status()
                result.update(accepted=False, error='记录器已关闭')
                return result
            already_recording = self._active is not None
            if not already_recording:
                episode = uuid4().hex
                self._error = None
                self._records[episode] = dict(schema_version=2, id=episode, started_at=_utc(),
                    _started_monotonic=time.monotonic(), status='recording', source=str(source)[:120],
                    persisted=False, capture_incomplete=False, _buffer_bytes=0,
                    requested_rate_hz=self.rate_hz, sample_count=0, valid_sample_count=0,
                    read_error_count=0, label='unlabeled', note='', annotation_history=[],
                    duration_s=0., effective_rate_hz=0., operations=[],
                    units=dict(joint_positions='rad', joint_velocities='rad/s', tcp_position='m',
                               tcp_rotation='3x3 rotation matrix'),
                    clock_semantics='host monotonic and board monotonic are different clock domains',
                    sampling_semantics='read-only observer polling; not every controller cycle',
                    freshness_max_age_including_roundtrip_s=.25,
                    expected_robot_joint_names=list(UPPER_JOINTS), observed_joint_names=[],
                    pose_semantics='forward kinematics derived from measured joints and configured model',
                    outcome_semantics='label is human annotation, independent of execution outcome')
                self._active = episode
                self._buffers[episode] = []
                self._queue.put(('start', episode, None))
            result = self.status()
            result.update(accepted=True, idempotent=already_recording)
            return result

    def stop(self, reason='manual'):
        with self._lock:
            if self._active is not None:
                episode, self._active = self._active, None
                record = self._records[episode]
                record.update(status='finishing', ended_at=_utc(), end_reason=str(reason)[:500],
                              duration_s=max(0., time.monotonic()-record['_started_monotonic']))
                self._finish_queued.add(episode)
                self._queue.put(('finish', episode, None))
            return self.status()

    def operation_started(self, operation, request_id):
        with self._lock:
            self.start(source='automatic')
            if self._active:
                record = self._records[self._active]
                identity = dict(operation=str(operation), request_id=str(request_id))
                if identity not in record['operations']:
                    record['operations'].append(identity)
                    self._queue.put(('event', self._active, dict(event='operation_started', **identity)))

    def operation_finished(self, operation, request_id, workflow):
        with self._lock:
            if self._active is None:
                return
            self._queue.put(('event', self._active, dict(event='operation_finished', operation=str(operation),
                            request_id=str(request_id), workflow=_workflow(workflow))))
            stage = workflow.get('stage') if isinstance(workflow, dict) else None
            if operation == 'grasp' or stage != 'prepared':
                self.stop(reason=str(operation)+':'+str(stage))

    def _append(self, episode, value):
        payload = (json.dumps(_clean(value), ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8')
        # Include bytes-object and list-entry overhead in the capture budget.
        cost = len(payload)+64
        with self._lock:
            if self._closed or episode not in self._buffers:
                return
            if self._buffer_bytes+cost > self.max_buffer_bytes:
                raise MemoryError('内存采集缓存已满；本轮采集不完整，请保存或丢弃待处理数据后再采集')
            self._buffers[episode].append(payload)
            self._buffer_bytes += cost
            self._records[episode]['_buffer_bytes'] += cost

    def _handle(self, action, episode, value):
        if action == 'start':
            self._sample_times[episode] = []
            if self.metadata_provider:
                try:
                    metadata = _clean(self.metadata_provider())
                except Exception as exc:
                    metadata = dict(error='metadata provider: '+str(exc)[:500])
                with self._lock:
                    self._records[episode]['configuration'] = metadata
        elif action == 'event':
            self._append(episode, dict(type='event', wall_time=_utc(), host_monotonic_s=time.monotonic(), **value))
        elif action == 'finish':
            with self._lock:
                record = self._records[episode]
                times = self._sample_times.pop(episode, [])
                record['effective_rate_hz'] = ((record['sample_count']-1)/(times[-1]-times[0])
                    if len(times) > 1 and times[-1] > times[0] else 0.)
                record['status'] = 'pending_save'
                self._finish_queued.discard(episode)

    def _sample(self, episode):
        started, wall = time.monotonic(), _utc()
        live, read_error = {}, None
        try:
            live = self.read_state()
            if not isinstance(live, dict):
                raise ValueError('反馈不是 JSON 对象')
        except Exception as exc:
            read_error, live = str(exc)[:1000], {}
        ended = time.monotonic()
        age = live.get('lowstate_age')
        valid = (read_error is None and live.get('feedback_fresh') is True and
                 _finite(age) and age >= 0 and age+(ended-started) <= .25)
        try:
            workflow = _workflow(self.workflow_snapshot())
        except Exception as exc:
            workflow = dict(error='workflow snapshot: '+str(exc)[:500])
        positions, velocities = _joint_numbers(live.get('positions')), _joint_numbers(live.get('velocities'))
        valid = valid and bool(positions)
        stream = live.get('stream') if isinstance(live.get('stream'), dict) else {}
        commanded = _joint_numbers(live.get('commanded_positions'))
        command_source = 'board reported commanded positions' if commanded else None
        names, values = stream.get('joint_names'), stream.get('positions')
        if not commanded and isinstance(names, list) and isinstance(values, list) and len(names) == len(values):
            commanded = _joint_numbers(dict(zip(names, values)))
            command_source = 'board stream accepted setpoint' if commanded else None
        sample = dict(type='sample', wall_time=wall, host_request_started_monotonic_s=started,
                      host_request_finished_monotonic_s=ended, roundtrip_s=ended-started,
                      valid=valid, read_error=read_error,
                      board={key: live.get(key) for key in _BOARD_KEYS},
                      measured_positions_rad=positions, measured_velocities_rad_s=velocities,
                      commanded_positions_rad=commanded,
                      commanded_positions_source=command_source,
                      stream={key: stream.get(key) for key in ('session_id', 'seq', 'active', 'phase', 'finished')},
                      workflow=workflow)
        lift_values = {key: {k: v for k, v in _numbers(live.get(key)).items() if k in _LIFT_FIELDS}
                       for key in ('positions', 'velocities')}
        if any(lift_values.values()):
            sample['raw_lift_feedback'] = dict(lift_values, units='unverified raw encoder values; not calibrated height')
        if valid and self.pose_reader:
            try:
                sample['tcp_pose'] = dict(self.pose_reader(live),
                    source='forward_kinematics_from_measured_joints_and_model')
            except Exception as exc:
                sample['tcp_pose_error'] = str(exc)[:1000]
        elif not valid:
            sample['gap_reason'] = 'read_error' if read_error else 'feedback_stale_or_unavailable'
        with self._lock:
            # A read started before stop may complete later. Do not append it to
            # a finalized/new episode or extend its motion interval silently.
            if self._active != episode:
                return
            record = self._records[episode]
            sample['sequence'] = record['sample_count']
            sample['elapsed_s'] = started-record['_started_monotonic']
        self._append(episode, sample)
        with self._lock:
            record['sample_count'] += 1
            record['valid_sample_count'] += int(valid)
            record['read_error_count'] += int(read_error is not None)
            record['observed_joint_names'] = sorted(set(record['observed_joint_names']) | positions.keys() | velocities.keys())
            times = self._sample_times[episode]
            times.append(started)
            if len(times) > 2:
                del times[1:-1]

    def _capture_failure(self, episode, exc):
        with self._lock:
            self._error = '轨迹内存采集失败: '+str(exc)[:1000]
            if episode in self._records:
                record = self._records[episode]
                record.update(status='finishing', ended_at=_utc(), end_reason='capture_error',
                              capture_incomplete=True, error=self._error,
                              duration_s=max(0., time.monotonic()-record['_started_monotonic']))
                if episode not in self._finish_queued:
                    self._finish_queued.add(episode)
                    self._queue.put(('finish', episode, None))
            if self._active == episode:
                self._active = None

    def _run(self):
        try:
            self._run_loop()
        finally:
            with self._lock:
                self._records = {k: v for k, v in self._records.items() if v.get('persisted')}
                self._buffers.clear()
                self._buffer_bytes = 0
                self._sample_times.clear()
            self._directory_lock.close()

    def _run_loop(self):
        due = time.monotonic()
        while True:
            with self._lock:
                if self._closed:
                    return
                active = self._active
            timeout = max(0., due-time.monotonic()) if active else .2
            try:
                action, episode, value = self._queue.get(timeout=timeout)
            except queue.Empty:
                action = None
            if action == 'shutdown':
                return
            if action:
                try:
                    self._handle(action, episode, value)
                except Exception as exc:
                    self._capture_failure(episode, exc)
                continue
            with self._lock:
                active = self._active
            if active:
                try:
                    self._sample(active)
                except Exception as exc:
                    self._capture_failure(active, exc)
                due = max(due+1./self.rate_hz, time.monotonic())

    def _id(self, episode_id):
        if not isinstance(episode_id, str) or not _EPISODE_ID.fullmatch(episode_id):
            raise ValueError('无效记录编号')
        with self._lock:
            if episode_id not in self._records:
                raise ValueError('记录不存在')
        return episode_id

    @staticmethod
    def _annotation(label, note):
        if label not in _LABELS:
            raise ValueError('标注必须为 success、failure 或 unlabeled')
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError('失败备注必须是 2000 字以内的文本')

    def _drop_buffer_locked(self, episode):
        self._buffers.pop(episode, None)
        self._buffer_bytes -= self._records[episode].pop('_buffer_bytes', 0)

    def save(self, episode_id, label='unlabeled', note=''):
        """Explicit user consent: persist this completed RAM episode once.

        Slow file I/O never holds the recorder state lock, so control hooks can
        start the next episode while the previous one is being saved.
        """
        episode = self._id(episode_id)
        self._annotation(label, note)
        with self._annotation_lock:
            with self._lock:
                current = self._records[episode]
                if current.get('persisted'):
                    result = self.status()
                    result.update(accepted=True, idempotent=True)
                    return result
                if self._closed or current['status'] != 'pending_save':
                    raise ValueError('请等待本轮采集结束，显示待保存后再点击保存')
                current['status'] = 'saving'
                updated = deepcopy(current)
                updated.update(status='interrupted' if current.get('capture_incomplete') else 'finished',
                               persisted=True, saved_at=_utc(), label=label, note=note,
                               persistence_consent='explicit_post_run_save', save_error=None)
                updated.setdefault('annotation_history', []).append(
                    dict(label=label, note=note, annotated_at=_utc()))
                payloads = list(self._buffers[episode])
                metadata = {k: v for k, v in updated.items() if not k.startswith('_')}
            temporary = self.directory/('.save-'+episode+'-'+uuid4().hex)
            try:
                temporary.mkdir()
                with (temporary/'samples.jsonl').open('wb') as stream:
                    stream.writelines(payloads)
                    stream.flush()
                _atomic_json(temporary/'metadata.json', metadata)
                destination = self.directory/episode
                if destination.exists():
                    raise FileExistsError('记录目录已存在，未覆盖现有数据')
                temporary.replace(destination)
            except Exception as exc:
                cleanup_error = None
                try:
                    if temporary.exists():
                        shutil.rmtree(temporary)
                except OSError as cleanup_exc:
                    cleanup_error = str(cleanup_exc)[:500]
                with self._lock:
                    current['status'] = 'pending_save'
                    current['save_error'] = '保存失败，内存数据仍保留: '+str(exc)[:1000]
                    if cleanup_error:
                        current['save_error'] += '；临时文件清理失败: '+cleanup_error
                    result = self.status()
                    result.update(accepted=False, error=current['save_error'])
                    return result
            with self._lock:
                self._drop_buffer_locked(episode)
                updated.pop('_buffer_bytes', None)
                self._records[episode] = updated
                result = self.status()
                result.update(accepted=True, idempotent=False)
                return result

    def discard(self, episode_id):
        """Forget an unsaved RAM episode; never delete previously saved data."""
        episode = self._id(episode_id)
        with self._annotation_lock:
            with self._lock:
                record = self._records[episode]
                if record.get('persisted') or record['status'] != 'pending_save':
                    raise ValueError('只能丢弃已结束且尚未保存的内存数据')
                self._drop_buffer_locked(episode)
                del self._records[episode]
                result = self.status()
                result.update(accepted=True, discarded_episode_id=episode)
                return result

    def annotate(self, episode_id, label, note):
        episode = self._id(episode_id)
        self._annotation(label, note)
        with self._annotation_lock:
            with self._lock:
                current = self._records[episode]
                if not current.get('persisted') or current['status'] not in ('finished', 'interrupted'):
                    raise ValueError('尚未保存；请填写标注和备注后点击保存')
                updated = deepcopy(current)
                updated.update(label=label, note=note)
                updated.setdefault('annotation_history', []).append(dict(label=label, note=note, annotated_at=_utc()))
            value = {k: v for k, v in updated.items() if not k.startswith('_')}
            _atomic_json(self.directory/episode/'metadata.json', value)
            with self._lock:
                self._records[episode] = updated
        return self.status()

    def artifact(self, episode_id, kind):
        episode = self._id(episode_id)
        if kind not in ('metadata.json', 'samples.jsonl', 'trajectory.csv'):
            raise ValueError('不支持的记录文件')
        with self._lock:
            if not self._records[episode].get('persisted'):
                raise ValueError('点击保存后才能下载文件')
        if kind != 'trajectory.csv':
            return (self.directory/episode/kind).read_bytes()
        rows = []
        with (self.directory/episode/'samples.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    sample = json.loads(line)
                except ValueError:
                    continue  # interrupted process can leave an incomplete final line
                if sample.get('type') == 'sample':
                    rows.append(sample)
        names = sorted({n for row in rows for key in ('measured_positions_rad',
                       'measured_velocities_rad_s', 'commanded_positions_rad') for n in row.get(key, {})})
        columns = ['sequence', 'wall_time', 'elapsed_s', 'host_request_started_monotonic_s',
                   'host_request_finished_monotonic_s', 'roundtrip_s', 'valid', 'gap_reason',
                   'read_error', 'board_clock_id', 'board_sample_monotonic_s', 'lowstate_age_s',
                   'backend_state', 'operation', 'request_id', 'stage', 'tcp_frame_id',
                   'tcp_source', 'tcp_x_m', 'tcp_y_m', 'tcp_z_m']
        columns += [f'tcp_r{i}{j}' for i in range(3) for j in range(3)]
        columns += [prefix+name for prefix in ('q_rad:', 'dq_rad_s:', 'q_command_rad:') for name in names]
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        for sample in rows:
            row = {k: sample.get(k) for k in columns if k in sample}
            board, workflow, pose = sample.get('board', {}), sample.get('workflow', {}), sample.get('tcp_pose', {})
            row.update(board_clock_id=board.get('board_clock_id'), board_sample_monotonic_s=board.get('sample_monotonic'),
                       lowstate_age_s=board.get('lowstate_age'), backend_state=board.get('backend_state'),
                       operation=workflow.get('operation'), request_id=workflow.get('request_id'), stage=workflow.get('stage'),
                       tcp_frame_id=pose.get('frame_id'), tcp_source=pose.get('source'))
            for axis, value in zip('xyz', pose.get('position_m', [])):
                row[f'tcp_{axis}_m'] = value
            rotation = pose.get('rotation', [])
            for i in range(min(3, len(rotation))):
                for j in range(min(3, len(rotation[i]))):
                    row[f'tcp_r{i}{j}'] = rotation[i][j]
            for prefix, key in (('q_rad:', 'measured_positions_rad'), ('dq_rad_s:', 'measured_velocities_rad_s'),
                                ('q_command_rad:', 'commanded_positions_rad')):
                row.update({prefix+name: value for name, value in sample.get(key, {}).items()})
            writer.writerow(row)
        return ('\ufeff'+buffer.getvalue()).encode('utf-8')

    def close(self):
        """Discard unsaved RAM, never save data or stop/disarm robot control."""
        with self._annotation_lock:
            with self._lock:
                if self._closed:
                    return
                self.stop(reason='recorder_closed')
                self._closed = True
                self._queue.put(('shutdown', None, None))
        self._worker.join(timeout=2.)
