"""Run the production static observation check without device imports."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def check(track,locked,now):
    path=Path(__file__).parents[1]/'tools/run_conveyor_predictive_grasp.py'
    tree=ast.parse(path.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef)
                  and n.name=='static_alignment_visual_check')
    namespace={'np':np}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['static_alignment_visual_check'](track,locked,now)


def fixture(*,ready=True,stamp=10.,shift=0.):
    track=SimpleNamespace(ready=ready,last_seq=4,
        samples=[(4,stamp,np.array([.4,.1+shift,.8]))])
    locked=SimpleNamespace(center_m=np.array([.4,.1,.8]))
    return track,locked


def test_fresh_same_target_records_diagnostics_without_retargeting():
    track,locked=fixture(shift=.003)
    before=locked.center_m.copy()
    result=check(track,locked,10.1)
    assert result['applied_to_target'] is False
    assert result['observation_age_s']==pytest.approx(.1)
    assert result['center_shift_agv_m']==pytest.approx([0,.003,0])
    np.testing.assert_array_equal(locked.center_m,before)


@pytest.mark.parametrize('kwargs,now',[
    ({'ready':False},10.1), ({'stamp':9.},10.1),
    ({'stamp':11.},10.1), ({'shift':.01001},10.1),
    ({'shift':float('nan')},10.1), ({},float('nan')),
])
def test_missing_stale_future_or_moved_target_rejects_hold(kwargs,now):
    with pytest.raises(RuntimeError):
        check(*fixture(**kwargs),now)
