"""Gravity predictions and shadow limiting only; never hardware control."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'onboard/trajectory_bridge'))
from g1_d_trajectory_bridge.gravity_shadow import GravityModel, ShadowLimiter, decode_snapshot, load_config

PENDULUM = '''<robot name="test"><link name="torso_link"/><link name="arm">
<inertial><origin xyz="1 0 0"/><mass value="2"/></inertial></link>
<joint name="shoulder" type="revolute"><parent link="torso_link"/>
<child link="arm"/><axis xyz="0 1 0"/></joint></robot>'''


def model(xml=PENDULUM):
    return GravityModel(xml, 'torso_link', ['shoulder'], {})


def test_horizontal_pendulum_sign_and_magnitude():
    result = model().evaluate({'shoulder': 0.}, [0, 0, -9.80665])
    assert result['torque_nm']['shoulder'] == pytest.approx(-2 * 9.80665)


def test_vertical_pendulum_needs_zero_torque():
    result = model().evaluate({'shoulder': np.pi/2}, [0, 0, -9.80665])
    assert result['torque_nm']['shoulder'] == pytest.approx(0, abs=1e-12)


def test_fixed_payload_is_included():
    xml=PENDULUM.replace('</robot>', '''<link name="payload"><inertial><mass value="1"/></inertial></link>
    <joint name="mount" type="fixed"><parent link="arm"/><child link="payload"/><origin xyz="2 0 0"/></joint></robot>''')
    assert model(xml).evaluate({'shoulder':0}, [0,0,-9.80665])['torque_nm']['shoulder'] == pytest.approx(-4*9.80665)


def test_nontrivial_gravity_matches_potential_derivative():
    m=model(PENDULUM.replace('<axis xyz="0 1 0"/>', '<origin xyz=".1 .2 .3" rpy=".2 .3 .4"/><axis xyz="0 1 0"/>'))
    g=[.5,-2.,-9.4];h=1e-6
    a=m.evaluate({'shoulder':.41},g)
    numerical=(m.evaluate({'shoulder':.41+h},g)['potential_j']-m.evaluate({'shoulder':.41-h},g)['potential_j'])/(2*h)
    assert a['torque_nm']['shoulder'] == pytest.approx(numerical,abs=1e-7)


@pytest.mark.parametrize('q', [{}, {'shoulder':float('nan')}])
def test_invalid_or_missing_joint_position_rejected(q):
    with pytest.raises(ValueError):model().evaluate(q,[0,0,-9.8])


def test_moving_descendants_require_explicit_defaults():
    xml=PENDULUM.replace('</robot>', '<link name="finger"/><joint name="finger_j" type="revolute"><parent link="arm"/><child link="finger"/><axis xyz="1 0 0"/></joint></robot>')
    with pytest.raises(ValueError):model(xml)
    m=GravityModel(xml,'torso_link',['shoulder'],{'finger_j':0.})
    assert 'finger_j' in m.assumed_positions


def test_limiter_starts_at_zero_caps_rate_and_magnitude():
    l=ShadowLimiter({'shoulder':2.}, .5, max_dt=.2)
    assert l.step({'shoulder':10.},0.)['shoulder'] == 0.
    assert l.step({'shoulder':10.},.1)['shoulder'] == pytest.approx(.05)
    assert l.step({'shoulder':10.},100.)['shoulder'] == pytest.approx(.15)
    for i in range(1,100):out=l.step({'shoulder':10.},100.+.1*i)
    assert out['shoulder'] == pytest.approx(2.)
    assert l.step({'shoulder':-10.},110.)['shoulder'] >= 1.9-1e-12


def test_limiter_rejects_bad_time_or_values_without_mutating():
    l=ShadowLimiter({'shoulder':2.},.5,max_dt=.2);l.step({'shoulder':1.},1.)
    with pytest.raises(ValueError):l.step({'shoulder':float('nan')},1.1)
    with pytest.raises(ValueError):l.step({'shoulder':1.},.9)
    assert l.step({'shoulder':1.},1.1)['shoulder'] == pytest.approx(.05)


def snapshot():return {'position':[0.]*14,'velocity':[0.]*14,'effort':[0.]*14}


def test_snapshot_mapping_and_stationary_flag():
    d=snapshot();d['position'][1]=.7314;d['effort'][1]=5.1875
    r=decode_snapshot(d,.02)
    assert r['q']['left_shoulder_roll_joint']==.7314
    assert r['effort_nm']['left_shoulder_roll_joint']==5.1875
    assert r['stationary']
    d['velocity'][1]=.2
    assert not decode_snapshot(d,.02)['stationary']


@pytest.mark.parametrize('age', [.101, -.1, float('nan')])
def test_stale_or_invalid_age_rejected(age):
    with pytest.raises(ValueError):decode_snapshot(snapshot(),age)


def test_missing_effort_cannot_look_like_zero():
    d=snapshot();del d['effort']
    with pytest.raises(ValueError):decode_snapshot(d,.01)


def test_default_config_is_disabled_and_live_output_impossible():
    cfg=load_config(ROOT/'config/gravity_shadow.json')
    assert cfg['mode']=='disabled' and cfg['execution_allowed'] is False
    assert cfg['model_verified'] is False


def test_cli_default_disabled_does_not_read_or_create_files(tmp_path):
    import subprocess
    r=subprocess.run([sys.executable,str(ROOT/'tools/gravity_shadow_monitor.py'),
        '--state-file',str(tmp_path/'missing'), '--output',str(tmp_path/'out.jsonl')],capture_output=True,text=True)
    assert r.returncode==0, r.stderr
    assert 'disabled' in r.stdout
    assert not (tmp_path/'out.jsonl').exists()


def test_config_cannot_enable_live_output(tmp_path):
    cfg=json.loads((ROOT/'config/gravity_shadow.json').read_text());cfg['mode']='active'
    p=tmp_path/'bad.json';p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):load_config(p)


def test_live_model_matches_independent_potential_gradient():
    cfg=load_config(ROOT/'config/gravity_shadow.json')
    path=(ROOT/'config'/cfg['model_path']).resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['model_sha256']
    from g1_d_trajectory_bridge.gravity_shadow import LEFT_JOINTS
    m=GravityModel(path.read_text(),cfg['root_link'],LEFT_JOINTS,cfg['assumed_joint_positions'])
    q=dict(zip(LEFT_JOINTS,[.08379369974,.73139727116,-.16268585622,1.51302039623,.18158498406,-.13639247417,-.37595713139]))
    result=m.evaluate(q,cfg['gravity_torso_m_s2'])
    assert result['torque_nm']['left_shoulder_roll_joint']==pytest.approx(5.5469,abs=1e-4)
    for joint in LEFT_JOINTS:
        plus=dict(q);minus=dict(q);plus[joint]+=1e-6;minus[joint]-=1e-6
        gradient=(m.evaluate(plus,cfg['gravity_torso_m_s2'])['potential_j']-m.evaluate(minus,cfg['gravity_torso_m_s2'])['potential_j'])/2e-6
        assert result['torque_nm'][joint]==pytest.approx(gradient,abs=1e-6)


def test_shadow_cli_records_fresh_state_without_modifying_input(tmp_path):
    import subprocess, threading, time, os
    path=tmp_path/'state.json';out=tmp_path/'shadow.jsonl';stop=threading.Event()
    text=json.dumps(snapshot());path.write_text(text)
    def refresh():
        while not stop.wait(.01):os.utime(path,None)
    t=threading.Thread(target=refresh);t.start()
    try:
        r=subprocess.run([sys.executable,str(ROOT/'tools/gravity_shadow_monitor.py'),'--shadow',
            '--state-file',str(path),'--output',str(out),'--duration','.35','--hz','20'],capture_output=True,text=True,timeout=10)
    finally:stop.set();t.join()
    assert r.returncode==0,r.stderr
    assert path.read_text()==text
    rows=[json.loads(x) for x in out.read_text().splitlines()]
    assert rows[0]['execution_allowed'] is False
    assert rows[-1]['accepted']>=2
    assert all(row['command_messages_sent']==0 for row in rows)
    samples=[row for row in rows if row['kind']=='sample']
    assert all(v==0 for v in samples[0]['limited_shadow_nm'].values())
    assert all(s['live_compensation_allowed'] is False for s in samples)


def test_shadow_cli_rejects_stale_state_and_never_emits_torque_proposal(tmp_path):
    import subprocess,os
    path=tmp_path/'state.json';path.write_text(json.dumps(snapshot()));os.utime(path,(1,1))
    out=tmp_path/'out.jsonl'
    r=subprocess.run([sys.executable,str(ROOT/'tools/gravity_shadow_monitor.py'),'--shadow',
        '--state-file',str(path),'--output',str(out),'--duration','.1'],capture_output=True,text=True)
    assert r.returncode==2
    rows=[json.loads(x) for x in out.read_text().splitlines()]
    assert rows[-1]['accepted']==0 and rows[-1]['rejected']>0
    assert all(row.get('limited_shadow_nm') is None for row in rows if row['kind']=='rejected')


def test_shadow_cli_rejects_tampered_model_before_opening_output(tmp_path):
    import subprocess
    cfg=json.loads((ROOT/'config/gravity_shadow.json').read_text())
    model_path=tmp_path/'model.urdf';model_path.write_text(PENDULUM)
    cfg['model_path']=str(model_path)
    config=tmp_path/'cfg.json';config.write_text(json.dumps(cfg));out=tmp_path/'out.jsonl'
    r=subprocess.run([sys.executable,str(ROOT/'tools/gravity_shadow_monitor.py'),'--shadow',
        '--config',str(config),'--output',str(out)],capture_output=True,text=True)
    assert r.returncode!=0
    assert 'checksum mismatch' in r.stderr
    assert not out.exists()


def test_diagnostic_has_no_hardware_imports_and_python38_syntax():
    import ast
    allowed={'argparse','hashlib','json','math','os','pathlib','sys','time','xml','numpy','g1_d_trajectory_bridge'}
    for file in [ROOT/'tools/gravity_shadow_monitor.py',ROOT/'onboard/trajectory_bridge/g1_d_trajectory_bridge/gravity_shadow.py']:
        tree=ast.parse(file.read_text(),feature_version=(3,8))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert all(n.name.split('.')[0] in allowed for n in node.names)
            elif isinstance(node,ast.ImportFrom):
                assert node.module.split('.')[0] in allowed
                assert node.module!='g1_d_trajectory_bridge.trajectory_backend'
