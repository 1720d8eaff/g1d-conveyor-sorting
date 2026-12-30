"""Named first-step variants shared by the UI transport and real planner."""

PREACTION_LABELS = {
    'with_waist': '预动作＋转腰',
    'without_waist': '仅预动作',
}


def validate_preaction_mode(value):
    if not isinstance(value, str) or value not in PREACTION_LABELS:
        raise ValueError('预动作版本必须为 with_waist 或 without_waist')
    return value
