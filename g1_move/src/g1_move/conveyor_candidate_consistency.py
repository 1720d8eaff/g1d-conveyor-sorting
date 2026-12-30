"""Pure assessment of one narrow, observed AnyGrasp input-quality combination.

No IO, model inference, device imports, target edits, or motion authorization is
performed here. ``pass`` means only that this combination was not observed; it
does not validate a grasp. A caller may request a bounded fresh observation on
``reobserve`` while retaining its existing identity and execution checks.
"""
from __future__ import annotations

import math


EXTREMELY_LOW_RAW_SCORE = .01
CUBE_WIDTH_RANGE_M = (.04, .06)
_IDENTITY_FIELDS = ('request_id', 'source_session', 'seq', 'sample_id', 'camera_serial')


def _finite_number(value):
    try:
        return (float(value) if type(value) in (int, float) and math.isfinite(value)
                else None)
    except (OverflowError, ValueError):
        return None


def _identifier(value):
    return (type(value) is int and value >= 0 or
            isinstance(value, str) and bool(value.strip()))


def _valid_identity(value):
    return (isinstance(value, dict)
            and all(isinstance(value.get(key), str) and value[key].strip()
                    for key in _IDENTITY_FIELDS if key != 'seq')
            and type(value.get('seq')) is int and value['seq'] >= 0
            and value['sample_id'] == f'{value["source_session"]}:{value["seq"]}')


def evaluate_candidate_consistency(target, network, request=None):
    """Assess a same-frame 4–6 cm cube without changing the supplied records.

    The first version requests a new observation only when ALL are present:
    exactly one retained planning candidate; its original AnyGrasp score <=
    0.01; and the same-frame cube fitter explicitly reports an incomplete top
    face. A general geometry failure, low score, or sole candidate alone does
    not trigger. No absolute point-count or new depth-ratio threshold is used.

    The score cutoff is a conservative field heuristic, not a probability or
    a physical safety guarantee. Source checks compare declared metadata only;
    existing input-content, identity, planning and execution checks still apply.
    ``unavailable`` must not be represented as a passed assessment.
    """
    evidence = {
        'policy': 'single_extremely_low_anygrasp_candidate_with_incomplete_cube_top_v1',
        'raw_score_threshold': EXTREMELY_LOW_RAW_SCORE,
        'score_semantics': 'native_anygrasp_score_not_calibrated_success_probability',
        'cube_width_range_m': list(CUBE_WIDTH_RANGE_M),
        'width_source': 'existing_declared_object_width_not_new_size_measurement',
        'point_count_threshold_used': False, 'depth_ratio_threshold_used': False,
        'declared_frame_identity_matches': False,
        'input_content_revalidated': False,
        'planning_candidate_count': None, 'candidate_scores': [],
        'single_candidate': None, 'extremely_low_raw_score': None,
        'explicit_incomplete_top_face': None,
    }
    def answer(status, code, reason):
        return dict(schema_version=1, status=status, reason_code=code, reason=reason,
                    assessment_only=True, execution_allowed=False,
                    motion_target_unchanged=True, request_new_observation=status == 'reobserve',
                    physical_grasp_verified=False, evidence=evidence)
    def unavailable(code, reason):
        return answer('unavailable', code, reason)

    if not isinstance(target, dict) or not isinstance(network, dict):
        return unavailable('invalid_input_record', '候选一致性评估缺少有效的目标或网络记录')
    if target.get('status') != 'ready':
        return unavailable('target_not_ready', '目标尚未通过原有检查，不能进行候选一致性评估')
    if network.get('backend') != 'anygrasp' or network.get('frame') != 'color_optical_frame':
        return unavailable('unsupported_network', '本评估仅适用于相机坐标系中的原始 AnyGrasp 输出')
    width = _finite_number(target.get('object_width_m'))
    if width is None:
        return unavailable('invalid_object_width', '目标尺寸记录无效')
    evidence['object_width_m'] = width
    if not CUBE_WIDTH_RANGE_M[0] <= width <= CUBE_WIDTH_RANGE_M[1]:
        return unavailable('outside_cube_scope', '本次规则仅适用于现有 4–6 cm 方块范围')
    metadata = network.get('input_metadata')
    if not _valid_identity(target) or not _valid_identity(metadata):
        return unavailable('invalid_frame_identity', '缺少有效的同帧请求、会话、序号或相机标识')
    if any(target[key] != metadata[key] for key in _IDENTITY_FIELDS):
        return unavailable('frame_identity_mismatch', '候选输出与目标的同帧标识不一致')
    if request is not None:
        if not _valid_identity(request):
            return unavailable('invalid_request_identity', '请求记录缺少有效的同帧标识')
        if (any(request[key] != target[key] for key in _IDENTITY_FIELDS)
                or request.get('input_metadata') != metadata):
            return unavailable('request_identity_mismatch', '目标、请求和网络输入元数据不一致')
        request_width = _finite_number(request.get('object_width_m'))
        if request_width is None or abs(request_width-width) > 1e-9:
            return unavailable('request_width_mismatch', '目标与请求的方块尺寸记录不一致')
    evidence.update(declared_frame_identity_matches=True,
                    source_identity={key: target[key] for key in _IDENTITY_FIELDS})

    planning, raw = target.get('planning_candidates'), network.get('candidates')
    if not isinstance(planning, list) or not planning or not isinstance(raw, list):
        return unavailable('invalid_candidate_lists', '缺少有效的规划候选或原始网络候选列表')
    identifiers = [row.get('id') if isinstance(row, dict) else None for row in planning]
    if (not all(_identifier(value) for value in identifiers)
            or len(set(identifiers)) != len(identifiers)):
        return unavailable('invalid_planning_candidate_ids', '规划候选标识无效或重复')
    scores = []
    for identifier in identifiers:
        matches = [row for row in raw if isinstance(row, dict)
                   and type(row.get('id')) is type(identifier) and row.get('id') == identifier]
        if len(matches) != 1:
            return unavailable('raw_candidate_not_unique', '无法唯一匹配规划候选的原始网络评分')
        score = _finite_number(matches[0].get('score'))
        if score is None or score < 0.:
            return unavailable('invalid_raw_score', '原始网络评分无效；不能用综合 rank 替代')
        scores.append({'id': identifier, 'raw_score': score})
    evidence.update(planning_candidate_count=len(planning), candidate_scores=scores,
                    single_candidate=len(planning) == 1,
                    extremely_low_raw_score=(scores[0]['raw_score'] <= EXTREMELY_LOW_RAW_SCORE
                                             if len(planning) == 1 else None))
    if len(planning) != 1:
        return answer('pass', 'multiple_retained_candidates', '有多个保留候选，未出现本次限定的异常组合')
    if scores[0]['raw_score'] > EXTREMELY_LOW_RAW_SCORE:
        return answer('pass', 'raw_score_not_extremely_low', '唯一候选未达到本次极低原始评分条件')

    region = target.get('region_observation')
    if (not isinstance(region, dict) or region.get('accepted') is not True
            or region.get('scope') != 'same_frame_color_cluster_associated_green_support'):
        return unavailable('surface_observation_unavailable', '缺少已通过关联的同帧方块表面观测')
    shadow = region.get('cube_geometry_shadow')
    if not isinstance(shadow, dict):
        return unavailable('cube_surface_diagnostic_missing', '缺少同帧方块顶面诊断，不能判定异常组合')
    if (type(shadow.get('seq')) is not int or any(shadow.get(key) != target[key]
            for key in ('source_session', 'camera_serial', 'seq'))):
        return unavailable('cube_surface_frame_mismatch', '方块顶面诊断与候选不是同一帧')
    if (shadow.get('diagnostic_only') is not True
            or shadow.get('frame_id') != 'color_optical_frame'
            or shadow.get('status') not in ('available', 'unavailable')):
        return unavailable('invalid_cube_surface_diagnostic', '方块顶面诊断格式无效')
    error = shadow.get('diagnostic_error')
    if error is not None and not isinstance(error, str):
        return unavailable('invalid_cube_surface_error', '方块表面诊断原因格式无效')
    reason = shadow.get('reason')
    if not isinstance(reason, str) or not reason:
        return unavailable('missing_cube_surface_reason', '缺少方块表面诊断原因')
    # Match the existing fitter's specific failure, not generic unavailable,
    # missing geometry, low point count, size mismatch, or unrelated exceptions.
    incomplete = (shadow['status'] == 'unavailable'
                  and reason == 'cube_shadow_fit_unavailable'
                  and isinstance(error, str)
                  and error.strip() == 'ValueError: top face is incomplete')
    evidence.update(explicit_incomplete_top_face=incomplete,
                    cube_surface_status=shadow['status'], cube_surface_reason=reason,
                    cube_surface_error=error)
    if not incomplete:
        return answer('pass', 'no_explicit_incomplete_top', '未见明确顶面不完整，单候选和低评分不单独触发换帧')
    return answer('reobserve', 'single_low_score_incomplete_top',
                  '仅剩一个极低原始评分候选，且同帧方块顶面明确不完整；建议有界换帧复核')
