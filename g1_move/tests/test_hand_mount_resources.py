import importlib.util
import json
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from g1_move.model import _origin,load_model,link_transforms
ROOT=Path(__file__).resolve().parents[1]
BEFORE=json.loads((ROOT/'tests/fixtures/hand_mount_before_clocking.json').read_text())

def correction(side):
    sign=-1 if side=='left' else 1
    C=np.eye(4);C[:3,:3]=[[1,0,0],[0,0,-sign],[0,sign,0]]
    pivot=np.array([.0415,.003 if side=='left' else -.003,0])
    C[:3,3]=pivot-C[:3,:3]@pivot
    return C,pivot

def test_mount_resources_apply_user_confirmed_clocking_once():
    new=ET.parse(ROOT/'models/g1_move.urdf')
    inertial_new=ET.parse(ROOT/'models/inertial_candidate.urdf')
    for side in ('left','right'):
        C,pivot=correction(side)
        np.testing.assert_allclose((C@np.r_[pivot,1])[:3],pivot,atol=1e-15)
        for name in (side+'_hand_palm_joint',):
            np.testing.assert_allclose(_origin(new.find("joint[@name='%s']/origin"%name)),C@_origin(ET.Element('origin',**BEFORE[side]['palm_origin'])),atol=1e-12)
        path="link[@name='%s_rh56h1_collision_link']/visual/origin"%side
        np.testing.assert_allclose(_origin(new.find(path)),C@_origin(ET.Element('origin',**BEFORE[side]['visual_origin'])),atol=1e-12)
        path="joint[@name='%s_rh56h1_mount_joint']/origin"%side
        np.testing.assert_allclose(_origin(inertial_new.find(path)),C@_origin(ET.Element('origin',**BEFORE[side]['inertia_origin'])),atol=1e-12)
        name=side+'_rh56h1_payload_link'
        assert BEFORE[side]['inertial_parameters']==[[e.tag,e.attrib] for e in inertial_new.find("link[@name='%s']/inertial"%name).iter()]

def test_full_mesh_inside_corrected_envelope_and_tcp_rotates_with_palm():
    spec=importlib.util.spec_from_file_location('builder',ROOT/'tools/build_model.py');builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    model=load_model(ROOT,group='upper_body');q=json.loads((ROOT/'config/offline_state.json').read_text())['joint_positions']
    old_tree=ET.parse(ROOT/'models/g1_move.urdf')
    for side in ('left','right'):
        old_tree.find("joint[@name='%s_hand_palm_joint']/origin"%side).attrib=dict(BEFORE[side]['palm_origin'])
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'before.urdf';old_tree.write(path,encoding='unicode')
        oldT=link_transforms(dict(model,urdf_path=str(path)),q)
    newT=link_transforms(model,q)
    tree=ET.parse(ROOT/'models/g1_move.urdf');geometry=json.loads((ROOT/'models/collision_geometry.json').read_text())
    for side in ('left','right'):
        C,_=correction(side);link=side+'_rh56h1_collision_link'
        mount=_origin(tree.find("link[@name='%s']/visual/origin"%link))
        v=builder.read_stl_vertices(ROOT/'models/meshes'/('rh56h1_'+side+'.stl'))*.001
        v=v@mount[:3,:3].T+mount[:3,3]
        box=geometry['links'][link]['boxes'][0];center=np.array(box['center']);half=np.array(box['size'])/2
        assert np.all(v>=center-half+.015-1e-10) and np.all(v<=center+half-.015+1e-10)
        wrist=oldT[side+'_wrist_yaw_link'];tcp=side+'_grasp_tcp'
        expected=wrist@C@np.linalg.inv(wrist)@oldT[tcp]
        np.testing.assert_allclose(newT[tcp],expected,atol=1e-12)
    assert model['model_verified'] is False and model['tcp_verified'] is False


def test_same_revision_changed_config_rejected_and_rebuild_invalidates_calibration(tmp_path):
    import shutil
    import pytest
    spec=importlib.util.spec_from_file_location('builder',ROOT/'tools/build_model.py');builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    (tmp_path/'config').mkdir();(tmp_path/'models').mkdir()
    shutil.copy2(ROOT/'models/PROVENANCE.json',tmp_path/'models/PROVENANCE.json')
    config=json.loads((ROOT/'config/hand_mount.json').read_text())
    (tmp_path/'config/hand_mount.json').write_text(json.dumps(config))
    assert builder.apply_mount_correction_to_resources(tmp_path)['changed'] is False
    config['sides']['left']['pivot_m'][0]+=.001
    (tmp_path/'config/hand_mount.json').write_text(json.dumps(config))
    with pytest.raises(ValueError,match='without a new revision'):
        builder.apply_mount_correction_to_resources(tmp_path)
    model={'model_verified':True,'tcp_verified':True,'collision_verified':True,'station_verified':True,
           'velocity_limits':{'a':.15},'dynamics':{'model_verified':True,'gravity_frame_verified':True,
           'load_dynamics':True,'torque_compensation_enabled':True}}
    out=builder.reset_model_verification(model)
    assert not any(out[k] for k in ('model_verified','tcp_verified','collision_verified'))
    assert not any(out['dynamics'].values())
    assert out['station_verified'] and out['velocity_limits']=={'a':.15}
