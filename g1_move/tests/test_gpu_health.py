from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('answer,blocked',[('Reboot',True),('Reset',True),('Drain and Reset',True),('None',False),('N/A',False)])
def test_read_only_recovery_action(monkeypatch,answer,blocked):
    from g1_move.gpu_health import gpu_recovery_status
    import g1_move.gpu_health as health
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0,stdout=answer+'\n',stderr='')
    monkeypatch.setattr(health.subprocess,'run',run)
    result=gpu_recovery_status()
    assert result['requires_system_recovery'] is blocked
    assert calls==[['nvidia-smi','--query-gpu=gpu_recovery_action','--format=csv,noheader']]
    if answer=='Reboot':assert '重启电脑' in result['reason']
    if answer=='N/A':assert result['status']=='unknown'


def test_query_failure_is_unknown_not_healthy(monkeypatch):
    from g1_move.gpu_health import gpu_recovery_status
    import g1_move.gpu_health as health
    monkeypatch.setattr(health.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout='',stderr='unsupported'))
    result=gpu_recovery_status()
    assert result['status']=='unknown'
    assert result['requires_system_recovery'] is False
