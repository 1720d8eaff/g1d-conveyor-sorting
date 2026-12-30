"""Read-only, same-frame RGB-D display from the existing local camera service.

No simulation, control-token, calibration changes or robot commands are used.
The compact view intentionally omits camera-service control tokens and settings.
"""
from copy import deepcopy
from collections import OrderedDict
import base64
import json
import math
import re
import time
import threading
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(v) for v in value)


def observation_view(status, elapsed_s=0.):
    result = status.get('last_result') or {}
    freshness = result.get('freshness') or {}
    geometry = result.get('geometry') or {}
    sample = result.get('sample_id')
    session = result.get('source_session')
    age = freshness.get('receive_age_s')
    age = age + elapsed_s if _number(age) and age >= 0 else None
    available = (status.get('state') == 'running' and isinstance(sample, str)
                 and bool(sample) and isinstance(session, str) and bool(session))
    current = (available and freshness.get('current_observation_valid') is True
               and age is not None and age <= 1.)
    output = dict(source='real_d435', available=available, current=current,
                  sample_id=sample if available else None,
                  source_session=session if available else None,
                  receive_age_s=age, total_age_known=False,
                  status=status.get('state', 'unavailable'),
                  geometry=None, localizations=[], timing=deepcopy(result.get('timing') or {}),
                  coordinate_warning=result.get('coordinate_warning'),
                  processing_ms=result.get('processing_ms'),
                  execution_allowed=False, hardware_commands_sent=0)
    if not available:
        return output
    output['image_url'] = '/hardware-observation.jpg?id=' + quote(sample, safe='')
    points, colors = [], []
    raw_colors = geometry.get('colors') or []
    for index, point in enumerate((geometry.get('points') or [])[:12000]):
        if not _point(point):
            continue
        points.append(list(point))
        color = raw_colors[index] if index < len(raw_colors) else None
        colors.append([max(0., min(1., v)) for v in color] if _point(color) else [.6, .65, .6])
    clusters = []
    for cluster in (geometry.get('clusters') or [])[:32]:
        clusters.append(dict(id=cluster.get('id'), track_id=cluster.get('track_id'),
                             points=[list(p) for p in (cluster.get('points') or [])[:2000] if _point(p)]))
    output['geometry'] = dict(frame=geometry.get('frame'), points=points, colors=colors, clusters=clusters)
    for item in (result.get('localizations') or [])[:32]:
        # All coordinates retain their explicit frame; no implicit torso/base transform.
        location = {key: deepcopy(item.get(key)) for key in ('id', 'track_id', 'state',
                    'tracking_state', 'point_count', 'object_class')}
        for key in ('center_camera_m', 'center_torso_m'):
            location[key] = list(item[key]) if current and _point(item.get(key)) else None
        output['localizations'].append(location)
    return output


class HardwareObservation:
    def __init__(self, get=None, clock=time.monotonic, vision_factory=None, calibration_reader=None,
                 frame_torso_reader=None):
        self.clock = clock
        self.get = get or self._get
        self.opener = build_opener(ProxyHandler({}))
        # Keep the older injectable analysis view for recorded fixtures. The
        # hardware page uses the same fast target algorithm as grasp tracking.
        self._target_display = get is None or vision_factory is not None
        self._vision_factory = vision_factory
        self._calibration_reader = calibration_reader
        self._frame_torso_reader = frame_torso_reader
        self._vision = None
        self._lock = threading.Lock()
        self._images = OrderedDict()
        self._closed = False

    def _get(self, path):
        with self.opener.open('http://127.0.0.1:8773' + path, timeout=1.5) as response:
            body = response.read(16_000_001)
        if len(body) > 16_000_000:
            raise ValueError('相机观察数据过大')
        return body

    def read_target_packet(self):
        """Share the existing latest-only observer without constructing UI data.

        This never supplies an RGB-D substitute: a grasp must still capture
        and prepare its final network input from one original camera frame.
        The worker rechecks freshness whenever its current packet is read.
        """
        from .conveyor_dynamic_vision import LatestVision
        with self._lock:
            if self._closed or not self._target_display:
                raise ValueError('真实目标观察已关闭或未配置轻量定位')
            if self._vision is None:
                self._vision = (self._vision_factory or (
                    lambda: LatestVision(include_display=True)))().start()
            packet = self._vision.read_latest()
            return {key: value for key, value in packet.items() if key != 'display'}

    def read_shape_history(self, *args, **kwargs):
        """Use only an already running display observer, from the audit thread."""
        with self._lock:
            vision = None if self._closed else self._vision
        reader = getattr(vision, 'read_shape_history', None)
        return reader(*args, **kwargs) if reader else dict(status='vision_unavailable')

    def snapshot(self):
        if self._target_display:
            from .conveyor_dynamic_vision import LatestVision
            from .conveyor_target_display import target_observation_view
            from .conveyor_display_axes import coordinate_axes_view, read_display_calibration
            with self._lock:
                if self._closed:
                    raise ValueError('真实目标观察已关闭')
                if self._vision is None:
                    self._vision = (self._vision_factory or (
                        lambda: LatestVision(include_display=True)))().start()
                packet = self._vision.read_latest()
                result = target_observation_view(packet)
                try:
                    calibration = (self._calibration_reader or read_display_calibration)()
                except (OSError, ValueError, TypeError, KeyError):
                    calibration = None
                base_torso = None
                if self._frame_torso_reader is not None and result.get('current') is True:
                    try:
                        base_torso = self._frame_torso_reader(packet.get('metadata') or {})
                    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                        pass
                result['coordinate_axes'] = coordinate_axes_view(result, calibration, base_torso)
                if result['available']:
                    sample = result['sample_id']
                    encoded = packet['display'].get('jpeg_base64', '')
                    if not isinstance(encoded, str) or len(encoded) > 800_000:
                        raise ValueError('目标观察图像大小无效')
                    image = base64.b64decode(encoded, validate=True)
                    if not image.startswith(b'\xff\xd8'):
                        raise ValueError('目标观察图像格式无效')
                    self._images[sample] = image
                    while len(self._images) > 16:
                        self._images.popitem(last=False)
                return result
        started = self.clock()
        status = json.loads(self.get('/api/live/status'))
        return observation_view(status, max(0., self.clock() - started))

    def image(self, sample_id):
        if not isinstance(sample_id, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,160}', sample_id):
            raise ValueError('无效的真实相机帧号')
        if self._target_display:
            with self._lock:
                if sample_id not in self._images:
                    raise ValueError('该目标观察帧已过期，请等待下一帧')
                return self._images[sample_id]
        return self.get('/api/live/image?id=' + quote(sample_id, safe=''))

    def reset(self):
        """Discard observations from the previous ROI before starting a new worker."""
        with self._lock:
            vision, self._vision = self._vision, None
            self._images.clear()
        if vision is not None:
            vision.close()

    def close(self):
        with self._lock:
            self._closed = True
            vision, self._vision = self._vision, None
            self._images.clear()
        if vision is not None:
            vision.close()
