import json
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]

def test_pinocchio_gravity_matches_independent_energy_gradient():
    pytest.importorskip('pinocchio', reason='Optional isolated dynamics runtime')
    from g1_move.dynamics import GravityCandidate
    from g1_move.model import load_model
    candidate=GravityCandidate(load_model(ROOT,group='upper_body'))
    q=json.loads((ROOT/'config/offline_state.json').read_text())['joint_positions']
    result=candidate.evaluate(q)
    assert len(result['gravity_nm'])==16
    for n,tau in zip(result['joint_names'],result['gravity_nm']):
        plus=dict(q);minus=dict(q);plus[n]+=.000001;minus[n]-=.000001
        numeric=(candidate.potential_energy(plus)-candidate.potential_energy(minus))/.000002
        assert abs(tau-numeric)<1e-5
    q['left_elbow_joint']+=.2
    assert not np.allclose(candidate.evaluate(q)['gravity_nm'],result['gravity_nm'])
    assert result['verified'] is False and result['execution_allowed'] is False

def test_control_proposal_continuity_slew_and_saturation():
    from g1_move.dynamics import bounded_control_proposal
    p=bounded_control_proposal([.1,.2],[.3,.4],[1.,-1.],[99.,-99.],dt=.01,progress=0.,torque_limit_nm=2.,torque_slew_nm_s=3.)
    assert p['q_reference']==[.1,.2] and p['tau_reference_nm']==[1.,-1.]
    p=bounded_control_proposal([.1,.2],[.3,.4],[1.,-1.],[99.,-99.],dt=.01,progress=1.,torque_limit_nm=2.,torque_slew_nm_s=3.)
    np.testing.assert_allclose(p['tau_reference_nm'],[1.03,-1.03])
    assert p['execution_allowed'] is False
    with pytest.raises(ValueError):bounded_control_proposal([0],[0],[0],[0],dt=0,progress=.2)

def test_payload_gravity_frame_and_input_bounds():
    pytest.importorskip('pinocchio', reason='Optional isolated dynamics runtime')
    from g1_move.dynamics import GravityCandidate
    from g1_move.model import load_model,link_transforms
    q=json.loads((ROOT/'config/offline_state.json').read_text())['joint_positions']
    payload={'id':'test','attachment_link':'right_grasp_tcp','mass_kg':.2,'com_m':[.01,0,0],
             'inertia_kg_m2':[.0001,0,0,.0001,0,.0001],
             'collision':{'center_m':[0,0,0],'size_m':[.04,.04,.04]},'verified':False}
    empty=GravityCandidate(load_model(ROOT,group='upper_body'))
    loaded=GravityCandidate(load_model(ROOT,group='upper_body',payload=payload))
    t=link_transforms(loaded.config,q)['right_grasp_tcp']
    height=(t@np.array([.01,0,0,1]))[2]
    assert loaded.potential_energy(q)-empty.potential_energy(q)==pytest.approx(.2*9.80665*height,abs=1e-10)
    result=loaded.evaluate(q)
    for name,tau in zip(result['joint_names'],result['gravity_nm']):
        plus=dict(q);minus=dict(q);plus[name]+=1e-6;minus[name]-=1e-6
        assert tau==pytest.approx((loaded.potential_energy(plus)-loaded.potential_energy(minus))/2e-6,abs=1e-5)
    with pytest.raises(ValueError):loaded.evaluate(dict(q,left_elbow_joint=float('nan')))
    with pytest.raises(ValueError):loaded.evaluate(dict(q,torso_Joint=99))
    with pytest.raises(ValueError):loaded.evaluate(dict(q,LZ_mt_Joint=.2))
