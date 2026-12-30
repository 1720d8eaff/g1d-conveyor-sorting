"""Persisted recognition rectangle in original RGB-D pixels, shared by all readers."""
from copy import deepcopy
import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2]/'config/conveyor_recognition_roi.json'
USE_SAVED_ROI = object()


def normalize_settings(value):
    if not isinstance(value, dict) or set(value) - {'roi', 'image_size', 'camera_serial', 'revision'}:
        raise ValueError('识别区设置字段无效')
    roi, size, serial = value.get('roi'), value.get('image_size'), value.get('camera_serial')
    if roi is not None:
        if (not isinstance(size, list) or len(size) != 2
                or any(type(v) is not int or not 1 <= v <= 4096 for v in size)
                or not isinstance(serial, str) or not 1 <= len(serial) <= 128):
            raise ValueError('识别区必须绑定当前相机和图像尺寸')
        if (not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi)
                or not 0 <= roi[0] < roi[2] <= size[0] or not 0 <= roi[1] < roi[3] <= size[1]):
            raise ValueError('识别区需要图像范围内有面积的四个整数像素坐标')
    else:
        size, serial = None, None
    revision = value.get('revision', 0)
    if type(revision) is not int or revision < 0:
        raise ValueError('识别区版本无效')
    return dict(roi=deepcopy(roi), image_size=deepcopy(size), camera_serial=serial, revision=revision)


def read_settings(path=None):
    path = Path(path) if path is not None else DEFAULT_PATH
    if not path.exists():
        return normalize_settings(dict(roi=None))
    return normalize_settings(json.loads(path.read_text(encoding='utf-8')))


def save_settings(value, path=None):
    path = Path(path) if path is not None else DEFAULT_PATH
    settings = normalize_settings(value)
    settings['revision'] = read_settings(path)['revision'] + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)
    return settings


def source_matches(settings, metadata, shape):
    return settings['roi'] is None or (settings['image_size'] == [shape[1], shape[0]]
        and settings['camera_serial'] == metadata.get('camera_serial'))
