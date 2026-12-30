"""Shared, GPU/ROS-independent input and artifact validation."""
from __future__ import annotations
import copy
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def project_root():
    return Path(os.environ.get('G1_MOVE_ROOT', Path(__file__).resolve().parents[2]))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f'nonfinite JSON: {v}')))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    fd, tmp = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(payload)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def number(value, name='value'):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须是有限数值')
    return float(value)


def vector(value, count, name):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f'{name} 必须包含 {count} 个数值')
    return [number(x, name) for x in value]


def quaternion(value):
    q = vector(value, 4, 'quaternion_xyzw')
    norm = math.sqrt(sum(x*x for x in q))
    if abs(norm - 1) > 1e-3:
        raise ValueError('四元数必须归一化，顺序 xyzw')
    return [x/norm for x in q]


def xyzw_to_wxyz(q):
    q = quaternion(q)
    return [q[3], *q[:3]]


def validate_goal(goal, model=None):
    if not isinstance(goal, dict): raise ValueError('目标必须是 JSON 对象')
    speed_scale=number(goal.get('speed_scale',1.),'speed_scale')
    if not 0<speed_scale<=1: raise ValueError('speed_scale must be in (0,1]')
    speed_field={'speed_scale':speed_scale} if 'speed_scale' in goal else {}
    frame=model['base_link'] if model else 'torso_link'
    if goal.get('frame',frame)!=frame: raise ValueError('目标坐标系与模型不匹配')
    if goal.get('type')=='joint':
        if model is None: raise ValueError('Joint goal requires selected model')
        q=goal.get('joint_positions',{})
        if not isinstance(q,dict) or set(q)!=set(model['joint_names']): raise ValueError('Joint goal must contain exactly selected active joints')
        for n,v in q.items():
            v=number(v,n);lo,hi=model['joint_limits'][n]
            if not lo<=v<=hi: raise ValueError(f'{n} joint goal outside limits')
        return {'type':'joint','frame':frame,'joint_positions':dict(q),**speed_field}
    if goal.get('type') not in (None,'pose'): raise ValueError('Unknown goal type')
    if model and model.get('group') in ('waist','upper_body'): raise ValueError('腰部和全上身只支持关节目标')
    result={'frame':frame,'position':vector(goal.get('position'),3,'position'),**speed_field}
    if goal.get('quaternion_xyzw') is not None: result['quaternion_xyzw']=quaternion(goal['quaternion_xyzw'])
    return result


def validate_scene(scene, frame=None):
    if scene.get('schema_version') != 1 or scene.get('frame') not in ('torso_link','AGV_link') or (frame is not None and scene.get('frame')!=frame):
        raise ValueError('场景版本/坐标系不支持')
    if type(scene.get('revision')) is not int or scene['revision'] < 0: raise ValueError('场景 revision 非法')
    if type(scene.get('onsite_verified')) is not bool: raise ValueError('场景缺少现场确认状态')
    boxes = scene.get('boxes')
    if not isinstance(boxes, list) or len(boxes)>64: raise ValueError('场景支持 0–64 个盒状障碍')
    names = set()
    for box in boxes:
        name = box.get('name')
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',name) or name in names:
            raise ValueError('障碍物名称非法或重复')
        names.add(name)
        vector(box.get('position'),3,'obstacle position')
        if any(x<=0 for x in vector(box.get('size'),3,'obstacle size')): raise ValueError('障碍尺寸必须大于零')
        quaternion(box.get('quaternion_xyzw'))
    return copy.deepcopy(scene)


def validate_state(state, model, require_live=False):
    if state.get('schema_version') != 1: raise ValueError('状态版本不支持')
    if state.get('provenance') not in ('offline','live'): raise ValueError('缺少状态来源标记')
    if require_live and state['provenance'] != 'live': raise ValueError('离线状态不能真机执行')
    positions = state.get('joint_positions', {})
    required = model.get('measured_required_joints',model['joint_names'])
    for name in required:
        number(positions.get(name), f'joint {name}')
    limits = model.get('all_joint_limits',model['joint_limits'])
    for name, q in positions.items():
        number(q,name)
        if name in limits and not limits[name][0]-1e-8 <= q <= limits[name][1]+1e-8:
            raise ValueError(f'关节 {name} 超出模型限位')
    if state['provenance'] == 'live':
        missing = set(required)-set(state.get('measured_joints',[]))
        if missing: raise ValueError(f'缺少实测关节: {sorted(missing)}')
    return state


def validate_trajectory(trajectory,model):
    if trajectory.get('joint_names') != model['joint_names']: raise ValueError('轨迹必须按选定组的标准关节顺序')
    points = trajectory.get('points',[])
    if not isinstance(points,list) or not 2 <= len(points) <= 30002: raise ValueError('轨迹点数量非法')
    previous=None
    for p in points:
        t=number(p.get('time_from_start'),'time_from_start')
        q=vector(p.get('positions'),len(model['joint_names']),'positions')
        if previous is None:
            if abs(t)>1e-9: raise ValueError('轨迹必须从当前姿态的 t=0 开始')
        elif t <= previous[0]: raise ValueError('轨迹时间必须严格递增')
        for i,name in enumerate(model['joint_names']):
            lo,hi=model['joint_limits'][name]
            if not lo-1e-7 <= q[i] <= hi+1e-7: raise ValueError(f'{name} 超限')
            if previous:
                delta=abs(q[i]-previous[1][i])
                speed=min(.35,model.get('velocity_limits',{}).get(name,.35))
                if delta>.12+1e-8 or delta/(t-previous[0])>speed+1e-5:
                    raise ValueError(f'{name} 分段增量/速度超限')
        previous=(t,q)
    if not 0<previous[0]<=60: raise ValueError('轨迹总时长必须在 (0,60] 秒')
    return trajectory


def sample_trajectory(trajectory,dt=.002):
    """Board-equivalent piecewise linear interpolation, including every knot."""
    dt=number(dt,'sample dt')
    if dt<=0: raise ValueError('sample dt must be positive')
    points=trajectory['points']
    end=number(points[-1]['time_from_start'])
    if end<=0 or end>60: raise ValueError('invalid trajectory duration')
    # Include all breakpoints as well as the board tick grid: extrema cannot be omitted.
    times=sorted(set([min(i*dt,end) for i in range(math.ceil(end/dt)+1)] + [p['time_from_start'] for p in points]))
    result=[]; index=0
    for t in times:
        while index<len(points)-2 and t>points[index+1]['time_from_start']: index+=1
        a,b=points[index:index+2]
        ratio=(t-a['time_from_start'])/(b['time_from_start']-a['time_from_start'])
        positions=[float(x+ratio*(y-x)) for x,y in zip(a['positions'],b['positions'])]
        result.append({'time_from_start':float(t),'positions':positions})
    return {'joint_names':list(trajectory['joint_names']),'points':result}


def validate_artifact(artifact,model,scene):
    if artifact.get('schema_version')!=1: raise ValueError('不支持的规划记录版本')
    if artifact.get('model_id')!=model['model_id']: raise ValueError('模型版本已变化')
    if model.get('model_signature') and artifact.get('model_signature')!=model['model_signature']:
        raise ValueError('模型配置已变化，请重新规划')
    if artifact.get('scene')!=scene: raise ValueError('场景已变化，请重新规划')
    if artifact.get('checks',{}).get('passed') is not True: raise ValueError('规划校验未通过')
    validate_goal(artifact['goal'],model)
    validate_scene(scene)
    validate_state(artifact['source_state'],model)
    validate_trajectory(artifact['trajectory'],model)
    return artifact
