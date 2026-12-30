"""Read NVIDIA recovery advice without creating a CUDA context or changing the GPU."""
from __future__ import annotations
import subprocess


def gpu_recovery_status():
    report={'status':'unknown','recovery_actions':[],
            'requires_system_recovery':False,'reason':'尚未获得驱动恢复状态。'}
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=gpu_recovery_action','--format=csv,noheader'],
                              capture_output=True,text=True,timeout=3)
    except (OSError,subprocess.TimeoutExpired) as exc:
        report['reason']=f'无法读取驱动恢复状态：{exc}'
        return report
    if result.returncode:
        report['reason']='当前驱动未提供恢复状态；CUDA 是否可用需由规划进程检查。'
        return report
    actions=[line.strip() for line in result.stdout.splitlines() if line.strip()]
    report['recovery_actions']=actions
    lowered=[action.lower() for action in actions]
    if any('reboot' in action for action in lowered):
        report.update(status='recovery_required',requires_system_recovery=True,
                      reason='GPU 驱动要求重启电脑；请保存工作后重启。当前未进行轨迹求解，改变目标位置无法恢复 GPU。')
    elif any(action in ('reset','drain and reset','drain p2p') for action in lowered):
        report.update(status='recovery_required',requires_system_recovery=True,
                      reason='GPU 驱动要求系统级恢复（'+', '.join(actions)+'）；当前暂停规划，请检查显卡状态。程序不会自行重置显卡。')
    elif lowered and all(action=='none' for action in lowered):
        report.update(status='no_recovery_requested',reason='驱动未请求系统恢复；此项不代表 CUDA 运算已验证。')
    else:
        report['reason']='驱动恢复状态不可用；CUDA 是否可用需由规划进程检查。'
    return report
