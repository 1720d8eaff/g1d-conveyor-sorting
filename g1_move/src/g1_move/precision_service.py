"""Local precision tools shared by CLI/web. Inputs are data, never remote file paths."""
from pathlib import Path
from uuid import uuid4

from .core import save_json, utc_now


def precision_action(root, action, payload=None):
    root=Path(root)
    if not isinstance(payload,dict): raise ValueError('精度请求必须为 JSON 对象')
    if action not in {'manifest','measure','report','replay','register','plan-stage'}:
        raise ValueError('未知精度操作')
    allowed={'manifest':{'manifest_id'},'measure':{'measurement'},
             'report':{'catalog','manifest','attempts','ledger','measurement','baseline'},
             'replay':{'scenario'},'register':{'catalog'},'plan-stage':{'stage','trial','snapshot'}}[action]
    if set(payload)-allowed: raise ValueError('请求包含未知字段；请上传 JSON 内容，不接受服务端文件路径')
    from .sorting import load_catalog, validate_catalog, run_replay
    from .precision import validate_external_measurement, load_precision_config
    from .benchmark import generate_manifest, benchmark_report
    catalog=load_catalog(root)
    config=load_precision_config(root)
    if action=='manifest':
        result=generate_manifest(catalog,manifest_id=payload.get('manifest_id','sorting-v1'))
    elif action=='measure':
        if not isinstance(payload.get('measurement'),dict): raise ValueError('需要独立测量记录 measurement')
        result=validate_external_measurement(payload['measurement'],config=config)
    elif action=='report':
        if payload.get('catalog') is not None:
            catalog=load_catalog(payload['catalog'])
            validation=validate_catalog(catalog)
            if not validation['valid']: raise ValueError('评分目录格式不合格')
        if not isinstance(payload.get('manifest'),dict) or not isinstance(payload.get('attempts'),list):
            raise ValueError('需要完整 manifest 和 attempts 列表')
        # Scoring validates raw held-out observations itself; a derived report
        # cannot stand in for the original measurement evidence.
        external=payload.get('measurement')
        result=benchmark_report(payload['manifest'],payload['attempts'],catalog,config=config,
                                external_validation=external,ledger=payload.get('ledger'),baseline=payload.get('baseline'))
    elif action=='replay':
        scenario=payload.get('scenario')
        if scenario is not None:
            if not isinstance(scenario,dict): raise ValueError('网页回放只接受 JSON 数据，不接受文件路径')
            name=scenario.get('observations_file')
            if not isinstance(name,str) or Path(name).name!=name:
                raise ValueError('回放观测文件必须是 examples 内的本地样例文件名')
        result=run_replay(root,scenario=payload.get('scenario'))
    elif action=='plan-stage':
        from .service import ProjectService
        from .sorting_motion import ProjectMotionAdapter
        service=ProjectService(root)
        try:result=ProjectMotionAdapter(service).plan(payload['stage'],payload['trial'],payload['snapshot'])
        finally:service.close()
    else:
        new=payload.get('catalog')
        if not isinstance(new,dict): raise ValueError('需要物品与工位登记 catalog')
        validation=validate_catalog(new)
        if not validation.get('valid'): raise ValueError('登记格式不合格：'+str(validation.get('issues')))
        save_json(root/'runs'/'catalog_history'/f'{uuid4()}.json',catalog)
        save_json(root/'config'/'sorting_catalog.json',new)
        result={'registration':validation,'note':'已保存本地登记；不授权真机运动或启用补偿。'}
    record={'artifact_kind':action,'created_at':utc_now(),'hardware_action':False,'result':result}
    path=root/'runs'/'precision'/f'{action}-{uuid4()}.json'
    save_json(path,record)
    return {**record,'path':str(path)}
