"""CLI wiring only: the server and hardware factory are injected fakes."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest


@pytest.mark.parametrize('execution', [None,'predictive_topdown','continuous_tracking','legacy_planned'])
def test_hardware_launcher_keeps_loaded_baseline_and_explicit_execution_choice(tmp_path,monkeypatch,execution):
    source=Path(__file__).resolve().parents[1]/'tools/run_conveyor_hardware_preview.py'
    spec=importlib.util.spec_from_file_location('offline_hardware_launcher',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    baseline=tmp_path/'yesterday'
    (baseline/'src/g1_move').mkdir(parents=True)
    (baseline/'config').mkdir()
    (baseline/'manifest.json').write_text('{"restored":true}')
    (baseline/'src/g1_move/conveyor_sim.py').write_text('loaded_baseline=True\n')
    config=dict(mode='coordinated',column_raise_m=.15,shoulder_gap_m=.25)
    (baseline/'config/conveyor_web_preset.json').write_text(json.dumps(config))
    import g1_move.conveyor_hardware_context as context
    import g1_move.conveyor_web as web
    calls=[]
    def factory(root,**kwargs):calls.append(('context',kwargs));return 'fake-context'
    def serve(root,port,settings,**kwargs):calls.append(('serve',port,settings,kwargs))
    monkeypatch.setattr(context,'create_hardware_context',factory)
    monkeypatch.setattr(web,'serve',serve)
    monkeypatch.setattr(module.signal,'signal',lambda *args:None)
    # main replaces this one import for its historical model. Restore it when
    # the test ends; no MuJoCo model or camera is constructed.
    monkeypatch.setitem(sys.modules,'g1_move.conveyor_sim',sys.modules.get('g1_move.conveyor_sim'))
    argv=['preview','--baseline',str(baseline),'--port','18875']
    if execution:argv.extend(['--grasp-execution',execution])
    monkeypatch.setattr(sys,'argv',argv)
    module.main()
    assert calls[0][1]['enable_execution'] is True
    assert calls[0][1]['grasp_execution_mode'] is execution
    assert calls[0][1]['baseline_config']==config
    assert calls[0][1]['baseline_source']==str(baseline)
    assert calls[1]==('serve',18875,config,{'hardware_context':'fake-context'})
