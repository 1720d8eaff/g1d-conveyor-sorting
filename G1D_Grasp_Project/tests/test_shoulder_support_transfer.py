"""Offline command-transfer checks, not physical stop validation."""
import importlib
import math
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'onboard/trajectory_bridge'))

def cls():
    try:
        mod = importlib.import_module('g1_d_trajectory_bridge.shoulder_support_transfer')
    except ModuleNotFoundError:
        pytest.fail('shoulder support transfer implementation missing')
    return mod.SupportTransfer

def make(**kw):
    return cls()(kp=40., held_q=.86, initial_tau=0., cap_nm=6., rate_nm_s=.25,
                 lower_q=-.5, upper_q=2., **kw)

def test_transfer_preserves_total_pd_plus_feedforward_at_every_measured_angle():
    t=make()
    for _ in range(100):
        out=t.step(target_nm=5.5, dt=.1, age=.01, dq=0.)
        for measured in [.7,.731,.8]:
            assert 40*(out['q_cmd']-measured)+out['tau_nm'] == pytest.approx(40*(.86-measured))
    assert out['tau_nm'] == pytest.approx(2.5)
    assert out['q_cmd'] == pytest.approx(.7975)

def test_reverse_transfer_is_continuous_and_restores_original_command():
    t=make()
    for _ in range(10):t.step(target_nm=2.,dt=.1,age=0.,dq=0.)
    out=t.step(target_nm=0.,dt=.1,age=0.,dq=0.)
    assert out['tau_nm']==pytest.approx(.225)
    for _ in range(20):out=t.step(target_nm=0.,dt=.1,age=0.,dq=0.)
    assert out['tau_nm']==0.
    assert out['q_cmd']==pytest.approx(.86)

@pytest.mark.parametrize('field,value',[('age',.11),('age',-1.),('dq',.031),('dt',.101),('dt',0.),('target_nm',float('nan'))])
def test_invalid_sample_latches_and_does_not_reset_support(field,value):
    t=make();before=t.step(target_nm=1.,dt=.1,age=0.,dq=0.)
    args=dict(target_nm=1.,dt=.1,age=0.,dq=0.);args[field]=value
    out=t.step(**args)
    assert out['fault']
    assert out['tau_nm']==before['tau_nm'] and out['q_cmd']==before['q_cmd']
    assert t.step(target_nm=1.,dt=.1,age=0.,dq=0.)==out

def test_cap_rejects_instead_of_silently_clipping_requested_support():
    t=make();out=t.step(target_nm=7.,dt=.1,age=0.,dq=0.)
    assert out['fault'] and out['tau_nm']==0.

def test_position_limit_fault_leaves_previous_pair_intact():
    t=cls()(kp=40,held_q=0,initial_tau=0,cap_nm=6,rate_nm_s=.25,lower_q=0,upper_q=2)
    out=t.step(target_nm=1,dt=.1,age=0,dq=0)
    assert out['fault'] and out['q_cmd']==0 and out['tau_nm']==0

@pytest.mark.parametrize('name,value',[('kp',0),('held_q',float('nan')),('rate_nm_s',-1),('initial_tau',7),('cap_nm',float('inf'))])
def test_bad_initialization_rejected(name,value):
    args=dict(kp=40,held_q=.86,initial_tau=0,cap_nm=6,rate_nm_s=.25,lower_q=-.5,upper_q=2);args[name]=value
    with pytest.raises(ValueError):cls()(**args)
