"""Optional camera-frame belt observation; no robot/planner dependency."""
import importlib.util
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _detector():
    source = (Path(__file__).resolve().parents[3] / 'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime'
              / 'onboard/vision/green_belt_observation.py')
    spec = importlib.util.spec_from_file_location('g1d_green_belt_observation', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.detect_green_belt


def process_frame_with_belt(frame, calibration, config, roi, **kwargs):
    from .vision_live import process_frame
    result = process_frame(frame, calibration, config, roi, **kwargs)
    result['green_belt'] = observe_green_belt(frame)
    return result


def observe_green_belt(frame):
    """Analyze the already acquired frame without opening a camera or stream."""
    try:
        metadata = frame['metadata']
        depth_m = frame['depth_raw'].astype('float64') * metadata['depth_scale_m_per_unit']
        result = _detector()(frame['color_bgr'], depth_m, metadata['color_intrinsics'])
        return dict(result, source_session=metadata['source_session'], seq=metadata['seq'],
                    source_sample_id=f"{metadata['source_session']}:{metadata['seq']}",
                    execution_allowed=False)
    except Exception as exc:
        return dict(status='invalid', reason=str(exc), execution_allowed=False)
