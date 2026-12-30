"""Export comparison and standalone timing interface (no robot)."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import pytest
ROOT=Path(__file__).resolve().parents[1]

def test_export_matches_numpy_and_standalone_rejects_unbounded_iterations():
    pytest.importorskip('pinocchio')
    tool=ROOT/'tools/export_gravity_benchmark.py'
    assert tool.exists(), 'offline gravity benchmark exporter is missing'
    with tempfile.TemporaryDirectory() as directory:
        target=Path(directory)/'bundle'
        subprocess.run([sys.executable,str(tool),'--root',str(ROOT),'--output',str(target)],check=True)
        fixture=json.loads((target/'fixtures.json').read_text())
        assert len(fixture['joint_names'])==16 and len(fixture['poses'])>=5
        assert all(p['max_torque_difference_nm']<1e-7 for p in fixture['poses'])
        tree=ET.parse(target/'upper16.urdf')
        assert len([j for j in tree.findall('joint') if j.get('type')!='fixed'])==16
        assert not tree.findall("joint[@type='prismatic']")
        result=target/'timing.json'
        subprocess.run([sys.executable,str(target/'benchmark.py'),'--iterations','10','--warmup','2','--output',str(result)],check=True)
        report=json.loads(result.read_text())
        assert report['numeric_pass'] is True and report['execution_allowed'] is False
        assert report['timing_ms']['p50']<=report['timing_ms']['p95']<=report['timing_ms']['max']
        failed=subprocess.run([sys.executable,str(target/'benchmark.py'),'--iterations','10001','--output',str(result)],capture_output=True)
        assert failed.returncode!=0
