"""Same-frame target annotations and a sampled RGB-D cloud; display only."""
from __future__ import annotations

import base64
from copy import deepcopy
from io import BytesIO
import math
from urllib.parse import quote

import numpy as np
from PIL import Image


def display_payload(frame):
    """Run only in the opt-in display worker, never the control observer."""
    bgr, raw, metadata = frame['color_bgr'], frame['depth_raw'], frame['metadata']
    height, width = raw.shape
    buffer = BytesIO()
    Image.fromarray(bgr[:, :, ::-1]).save(buffer, format='JPEG', quality=82)
    # A regular native-depth sample avoids the slow whole-scene clustering path.
    step = max(1, math.ceil(math.sqrt(width*height/1800)))
    v, u = np.mgrid[0:height:step, 0:width:step]
    z = raw[v, u].astype(float)*metadata['depth_scale_m_per_unit']
    intrinsics = metadata['color_intrinsics']
    valid = np.isfinite(z) & (z >= .1) & (z <= 2.)
    points = np.stack(((u-intrinsics['ppx'])*z/intrinsics['fx'],
                       (v-intrinsics['ppy'])*z/intrinsics['fy'], z), axis=-1)
    return dict(sample_id=f"{metadata['source_session']}:{metadata['seq']}",
        width=width, height=height, jpeg_base64=base64.b64encode(buffer.getvalue()).decode('ascii'),
        geometry=dict(frame='camera_optical_frame', points=np.round(points[valid], 5).tolist(),
            colors=np.round(bgr[v, u][valid][:, ::-1]/255., 3).tolist(), clusters=[]))


def _point(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(
        type(v) in (int, float) and math.isfinite(v) for v in value)


def _bounds(value, width, height):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        return None
    x0, y0, x1, y1 = value
    return list(value) if 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height else None


def target_observation_view(packet):
    metadata, measurement = packet.get('metadata') or {}, packet.get('measurement') or {}
    display = packet.get('display') or {}
    session, seq = metadata.get('source_session'), metadata.get('seq')
    sample = f'{session}:{seq}'
    width, height = display.get('width'), display.get('height')
    available = (isinstance(session, str) and bool(session) and type(seq) is int
        and type(width) is int and type(height) is int and 0 < width*height <= 4_000_000)
    if available and display.get('sample_id') != sample:
        raise ValueError('target_display_frame_identity_mismatch')
    if available and any(measurement.get(k) not in (None, v) for k, v in (
            ('source_session', session), ('seq', seq), ('sample_id', sample))):
        raise ValueError('target_measurement_frame_identity_mismatch')
    age = packet.get('source_age_s')
    current = (available and type(age) in (int, float) and math.isfinite(age)
        and 0 <= age <= .7 and measurement.get('status') != 'error')
    result = dict(source='real_d435', observation_kind='target_detection',
        available=available, current=current, sample_id=sample if available else None,
        source_session=session if available else None, source_seq=seq,
        receive_age_s=age, total_age_known=False, status='running' if available else 'unavailable',
        width=width, height=height, camera_serial=metadata.get('camera_serial'),
        recognition_roi=deepcopy(measurement.get('recognition_roi')), localizations=[], candidates=[],
        geometry=deepcopy(display.get('geometry')) if available else None,
        detection={key: measurement.get(key) for key in ('status', 'reason', 'reason_code',
                                                         'failure_stage', 'object_color')},
        coordinate_warning='位置为相机光学坐标：X 向右、Y 向下、Z 向前；目标为可见表面观测中心。',
        timing=dict(capture_timestamp_ms=metadata.get('depth_timestamp_ms'),
            capture_clock_domain=metadata.get('depth_timestamp_domain'), total_age_known=False),
        processing_ms=packet.get('processing_ms'), execution_allowed=False, hardware_commands_sent=0)
    if available:
        result['image_url'] = '/hardware-observation.jpg?id=' + quote(sample, safe='')
    if not current:
        return result
    color = measurement.get('object_color', 'unknown')
    color_names = {'yellow': '黄色目标', 'green': '绿色目标'}
    bounds = _bounds(measurement.get('pixel_bounds'), width, height)
    if (measurement.get('status') == 'ready' and color in color_names
            and bounds and _point(measurement.get('target_camera_m'))):
        result['localizations'].append(dict(id=color+'-target', object_class=color_names[color],
            object_color=color,
            sample_id=sample, pixel_bounds=bounds, center_camera_m=list(measurement['target_camera_m']),
            center_torso_m=None, state='observed', tracking_state='observed', selected_target=True,
            target_definition=measurement.get('target_definition')))
    else:
        for item in (measurement.get('association_diagnostics') or [])[:16]:
            bounds = _bounds(item.get('pixel_bounds'), width, height)
            if bounds:
                result['candidates'].append(dict(id=color+'-candidate-'+str(item.get('color_component_id')),
                    pixel_bounds=bounds, reason=item.get('reason') or measurement.get('reason_code'),
                    accepted=item.get('accepted') is True))
    return result
