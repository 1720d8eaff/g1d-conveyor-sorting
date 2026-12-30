"""Reference-command lifecycle tests; none asserts physical robot stopping."""
import importlib
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'onboard/trajectory_bridge'))

def module():
    try:return importlib.import_module('g1_d_trajectory_bridge.shoulder_support_lifecycle')
    except ModuleNotFoundError:pytest.fail('support lifecycle not implemented')

def ready():
    c=module().SupportLifecycle(kp=40.,q_command=.86,tau=0.,torque_cap=6.,torque_rate=1.,reference_rate=.05,lower=-.5,upper=2.)
    c.prepare(q_measured=.73,dq=0.,age=0.,support_nm=5.2)
    for _ in range(60):c.step(dt=.1,q=.73,dq=0.,age=0.)
    assert c.snapshot()['phase']=='ready'
    return c

def test_prepare_transfers_support_without_altering_ideal_total_torque():
    c=module().SupportLifecycle(kp=40.,q_command=.86,tau=0.,torque_cap=6.,torque_rate=1.,reference_rate=.05,lower=-.5,upper=2.)
    c.prepare(q_measured=.73,dq=0.,age=0.,support_nm=5.2)
    for _ in range(60):
        o=c.step(dt=.1,q=.73,dq=0.,age=0.)
        assert 40*(o['q_command']-.73)+o['tau_nm']==pytest.approx(5.2)
    assert o['q_command']==pytest.approx(.73)

def test_tracking_requires_ready_and_cannot_jump_reference():
    c=ready();c.track(reference=.9,support_nm=5.3)
    old=c.snapshot();o=c.step(dt=.1,q=.73,dq=.01,age=0.)
    assert o['phase']=='tracking'
    assert abs(o['reference']-old['reference'])<=.005+1e-12
    assert abs(o['tau_nm']-old['tau_nm'])<=.1+1e-12

def test_cancel_removes_position_error_drive_but_keeps_feedforward_then_settles():
    c=ready();c.track(reference=.9,support_nm=5.3)
    c.step(dt=.1,q=.73,dq=.01,age=0.);before=c.snapshot()
    c.cancel(q=.731,dq=.01,age=0.)
    o=c.snapshot();assert o['q_command']==pytest.approx(.731)
    assert o['tau_nm']==before['tau_nm']
    assert o['phase']=='stopping'
    for _ in range(20):o=c.step(dt=.1,q=.731,dq=.04,age=0.)
    assert o['phase']=='stopping'
    for _ in range(5):o=c.step(dt=.1,q=.731,dq=0.,age=0.)
    assert o['phase']=='holding'

def test_exit_transfers_feedforward_back_without_dropping_support():
    c=ready();c.withdraw();before=c.snapshot();initial=40*before['q_command']+before['tau_nm']
    for _ in range(60):
        o=c.step(dt=.1,q=.73,dq=0.,age=0.)
        assert 40*o['q_command']+o['tau_nm']==pytest.approx(initial)
    assert o['phase']=='disabled' and o['tau_nm']==0.

def test_stale_state_latches_no_new_output_and_forbids_resume():
    c=ready();before=c.snapshot();out=c.step(dt=.1,q=.73,dq=0.,age=.11)
    assert out['phase']=='recovery_required'
    assert (out['q_command'],out['tau_nm'])==(before['q_command'],before['tau_nm'])
    with pytest.raises(ValueError):c.track(reference=.8,support_nm=5.)
    assert c.step(dt=.1,q=.73,dq=0.,age=0.)==out

def test_hard_speed_blocks_tracking_without_increasing_torque():
    c=ready();c.track(reference=.9,support_nm=5.8);old=c.snapshot()
    out=c.step(dt=.1,q=.73,dq=.101,age=0.)
    assert out['phase']=='recovery_required' and out['tau_nm']==old['tau_nm']

def test_withdraw_rejected_during_tracking():
    c=ready();c.track(reference=.9,support_nm=5.5)
    with pytest.raises(ValueError):c.withdraw()

def test_excess_support_rejected_without_changing_existing_request():
    c=ready();old=c.snapshot()
    with pytest.raises(ValueError):c.track(reference=.9,support_nm=7.)
    assert c.snapshot()==old

def test_inconsistent_initial_support_cannot_mark_ready():
    c=module().SupportLifecycle(kp=40.,q_command=.86,tau=0.,torque_cap=6.,torque_rate=1.,reference_rate=.05,lower=-.5,upper=2.)
    with pytest.raises(ValueError):c.prepare(q_measured=.73,dq=0.,age=0.,support_nm=1.)

def test_stopping_timeout_does_not_report_success():
    c=ready();c.cancel(q=.73,dq=.04,age=0.)
    for _ in range(81):o=c.step(dt=.1,q=.73,dq=.04,age=0.)
    assert o['phase']=='recovery_required'

def test_ready_does_not_silently_slew_reference_after_support_transfer():
    c=module().SupportLifecycle(kp=40.,q_command=.86,tau=0.,torque_cap=6.,torque_rate=1.,reference_rate=.05,lower=-.5,upper=2.)
    c.prepare(q_measured=.73,dq=0.,age=0.,support_nm=5.4)
    for _ in range(60):out=c.step(dt=.1,q=.73,dq=0.,age=0.)
    assert out['phase']=='ready'
    before=out['q_command']
    for _ in range(10):out=c.step(dt=.1,q=.73,dq=0.,age=0.)
    assert out['q_command']==pytest.approx(.725)
    assert out['q_command']==before
