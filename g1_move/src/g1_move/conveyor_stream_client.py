"""Authenticated latest-setpoint client for the original board writer."""
import time
import math
import threading
from uuid import uuid4

from .joints import LEFT_JOINTS, WAIST_JOINTS
from .conveyor_tracking_profile import DEFAULT_TRACKING_PROFILE, tracking_profile


class ContinuousArmSession:
    def __init__(self, board, *, clock=time.monotonic, speed_profile=DEFAULT_TRACKING_PROFILE,
                 max_duration_s=60.):
        if (type(max_duration_s) not in (int, float) or not math.isfinite(max_duration_s)
                or not .5 <= max_duration_s <= 120.):
            raise ValueError('Continuous-control duration must be between 0.5 and 120 seconds')
        self.board, self.clock = board, clock
        # The original grasp keeps its 60 second budget. Post-lift transport
        # opts into a longer total session without changing packet freshness.
        self.max_duration_s = float(max_duration_s)
        self.speed_profile = speed_profile
        self._speed_profile = tracking_profile(speed_profile)
        self.session_id, self.token = str(uuid4()), None
        self.sequence = -1
        self._ack_sequence = -1
        self._writer_snapshot_time = None
        self.clock_origin = self.host_origin = None
        self._last_issued_at = None
        self.positions = None
        self.speed_limits = None
        self.acceleration_limits = None
        self.finish_timeout_s = 2.
        self.active = False
        self.finishing = False
        self._lock = threading.RLock()
        self._starting = False
        self._start_unconfirmed = False
        self._stopping = False
        self._started_once = False

    def _request(self, action, payload):
        endpoint = '/conveyor/stream/'+action
        started = self.clock()
        try:
            result = self.board.request(endpoint, payload)
        except (RuntimeError, OSError, ValueError) as exc:
            elapsed = self.clock()-started
            timeout = getattr(self.board, 'timeout', None)
            error_type = ValueError if isinstance(exc, ValueError) else RuntimeError
            raise error_type(f'连续控制 {action} 请求失败（POST {endpoint}，'
                f'耗时 {elapsed:.3f} 秒，timeout_s={timeout}）：{exc}') from exc
        if not isinstance(result, dict):
            raise RuntimeError('连续控制响应不是对象')
        if result.get('accepted') is not True or result.get('success') is not True:
            raise RuntimeError(result.get('message') or result.get('error') or '连续控制请求被拒绝')
        return result

    def _stream_positions(self, stream, *, expected_seq=None):
        names = LEFT_JOINTS+WAIST_JOINTS
        if (not isinstance(stream, dict) or stream.get('session_id') != self.session_id
                or stream.get('stream_token') != self.token):
            raise RuntimeError('连续控制响应与本次会话不匹配')
        if expected_seq is not None and stream.get('seq') != expected_seq:
            raise RuntimeError('连续控制响应序号不匹配')
        values = stream.get('positions')
        if (stream.get('joint_names') != names or not isinstance(values, list) or len(values) != len(names)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise RuntimeError('连续控制响应关节设定值无效')
        return dict(zip(names, values))

    @staticmethod
    def _stream_limits(stream, field):
        names = LEFT_JOINTS+WAIST_JOINTS
        values = stream.get(field)
        if (not isinstance(values, list) or len(values) != len(names)
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0.
                       for value in values)):
            raise RuntimeError('连续控制响应缺少有效的实际限速参数：'+field)
        return dict(zip(names, values))

    def _clock_sample(self, stamp, received):
        """Validate a same-session board sample before changing any state."""
        if (type(stamp) not in (int, float) or not math.isfinite(stamp)
                or type(received) not in (int, float) or not math.isfinite(received)
                or (self.clock_origin is not None and stamp < self.clock_origin)
                or (self.host_origin is not None and received < self.host_origin)):
            raise RuntimeError('连续控制时钟样本无效或倒退')

    def _reanchor_clock(self, stamp, received):
        # The board sampled this before the response reached us. Mapping to
        # local receipt keeps network/validation delay as age, never subtracts
        # it, and bounds relative clock drift to one fresh response interval.
        # Reusing the same old snapshot must not refresh its receipt time.
        if self.clock_origin is None or stamp > self.clock_origin:
            self.clock_origin, self.host_origin = stamp, received

    def start(self):
        with self._lock:
            if self._started_once or self._stopping:
                raise RuntimeError('Continuous-control owner is single-use')
            self._started_once = self._starting = True
            self._start_unconfirmed = True
        started = self.clock()
        try:
            result = self._request('start', dict(session_id=self.session_id,
                joint_names=LEFT_JOINTS+WAIST_JOINTS, command_timeout_s=.5,
                max_duration_s=self.max_duration_s,
                speed_profile=self.speed_profile))
        except Exception:
            with self._lock:
                self._starting = False
            raise
        received = self.clock()
        stream = result['stream']
        with self._lock:
            self._starting = False
            if stream.get('session_id') != self.session_id or not isinstance(stream.get('stream_token'), str) or not stream['stream_token']:
                raise RuntimeError('连续控制起步响应与本次会话不匹配')
            self.token = stream['stream_token']
            self._start_unconfirmed = False
            self.active = True
            self.positions = self._stream_positions(stream)
            self.speed_limits = self._stream_limits(stream, 'speed_limits')
            self.acceleration_limits = self._stream_limits(stream, 'acceleration_limits')
            expected = {**dict.fromkeys(LEFT_JOINTS, self._speed_profile['stream_arm_speed_rad_s']),
                        **dict.fromkeys(WAIST_JOINTS, self._speed_profile['stream_waist_speed_rad_s'])}
            if (stream.get('speed_profile') != self.speed_profile or
                    any(abs(self.speed_limits[name]-value) > 1e-9 for name, value in expected.items())):
                raise RuntimeError('板端未加载本次第二步速度配置，不能以旧限速静默执行')
            # Velocity was raised separately from acceleration. Preserve the
            # writer's bounded braking time, including its final hold/receipt.
            self.finish_timeout_s = max(2., max(self.speed_limits[n]/self.acceleration_limits[n]
                                                for n in expected)+.7)
            backend_time = result.get('backend_monotonic')
            if type(backend_time) not in (int, float) or not math.isfinite(backend_time):
                raise RuntimeError('连续控制起步响应缺少板端时钟')
            if stream.get('backend_monotonic') != backend_time:
                raise RuntimeError('连续控制起步响应板端时钟不一致')
            self._clock_sample(backend_time, received)
            self._reanchor_clock(backend_time, received)
            self._writer_snapshot_time = backend_time
            stopping = self._stopping
        if stopping or received-started > .25:
            self.stop()
            raise RuntimeError('连续控制已取消' if stopping else '连续控制连接延迟超过本轮窗口')
        return self.positions.copy()

    def update(self, positions):
        names = LEFT_JOINTS+WAIST_JOINTS
        with self._lock:
            if not self.active or self.finishing or self._stopping:
                raise RuntimeError('No active continuous-control session')
            now = self.clock()
            self._clock_sample(self.clock_origin, now)
            issued = self.clock_origin+(now-self.host_origin)
            # A conservative new anchor can lie just before the preceding
            # accepted packet. Retain only that acknowledged timestamp; never
            # restamp a rejected/expired packet or use an unverified snapshot.
            if self._last_issued_at is not None:
                issued = max(issued, self._last_issued_at)
            self.sequence += 1
            sequence = self.sequence
        result = self._request('update', dict(session_id=self.session_id, stream_token=self.token,
            seq=sequence, positions=[positions[n] for n in names],
            issued_at_monotonic=issued, valid_for_s=.45))
        received = self.clock()
        with self._lock:
            if not self.active or self._stopping or self.finishing:
                raise RuntimeError('连续控制更新响应到达前，本次会话已停止')
            # The backend rate/acceleration limiter may not yet have reached
            # the requested target. Integrate from its actual writer setpoint.
            actual = self._stream_positions(result.get('stream'), expected_seq=sequence)
            snapshot_time = result['stream'].get('backend_monotonic')
            self._clock_sample(snapshot_time, received)
            if snapshot_time < self._writer_snapshot_time:
                raise RuntimeError('连续控制写入器快照时间无效或倒退')
            if sequence > self._ack_sequence:
                self.positions = actual
                self._ack_sequence = sequence
                self._last_issued_at = issued
                self._writer_snapshot_time = snapshot_time
                self._reanchor_clock(snapshot_time, received)
        return result

    def sync_writer_snapshot(self, stream):
        """Refresh the writer origin from GET live, without issuing a command.

        An update ACK predates subsequent limiter steps. Holding that cached
        ACK would request a backwards move; use the latest writer setpoint.
        Physical feedback remains separate and is not a command origin.
        """
        received = self.clock()
        with self._lock:
            if not self.active or self.finishing or self._stopping:
                raise RuntimeError('No active continuous-control session')
            if self.sequence != self._ack_sequence:
                raise RuntimeError('连续控制更新尚未收到回执')
            actual = self._stream_positions(stream, expected_seq=self._ack_sequence)
            if (stream.get('active') is not True or stream.get('finished') is not False
                    or stream.get('phase') != 'tracking'):
                raise RuntimeError('连续控制写入器已离开跟踪阶段')
            stamp = stream.get('backend_monotonic')
            if (type(stamp) not in (int, float) or not math.isfinite(stamp)
                    or stamp < self._writer_snapshot_time):
                raise RuntimeError('连续控制写入器快照时间无效或倒退')
            self._clock_sample(stamp, received)
            self.positions = actual
            self._writer_snapshot_time = stamp
            self._reanchor_clock(stamp, received)
            return actual.copy()

    def finish(self):
        with self._lock:
            if not self.active or self._stopping:
                raise RuntimeError('No active continuous-control session')
            self.finishing = True
        result = self._request('finish', dict(session_id=self.session_id, stream_token=self.token))
        stream = result.get('stream') or {}
        self._stream_positions(stream)
        if stream.get('finished'):
            self.confirm_finished(stream)
        return result

    def confirm_finished(self, stream):
        with self._lock:
            if (not isinstance(stream, dict) or stream.get('session_id') != self.session_id
                    or stream.get('stream_token') != self.token or stream.get('finished') is not True):
                raise RuntimeError('连续控制结束回读与本次会话不匹配')
            self.active = self.finishing = False
            return stream.get('completed') is True

    def stop(self):
        with self._lock:
            self._stopping = True
            unconfirmed, active = self._start_unconfirmed, self.active
            self.active = False
            self.finishing = False
        if unconfirmed and self.token is None:
            # The start may already be accepted while its response is in
            # transit or lost. Preserve uncertainty until STOP is acknowledged.
            result = self.board.request('/conveyor/stop', {})
            with self._lock:
                self._start_unconfirmed = False
            return result
        if not active:
            return None
        return self._request('stop', dict(session_id=self.session_id, stream_token=self.token))
