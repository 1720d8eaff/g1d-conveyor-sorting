from types import SimpleNamespace
import numpy as np


def test_no_result_is_not_reported_as_proven_unreachable():
    from g1_move.planner import solver_diagnostics
    details=solver_diagnostics(None)
    assert details['result_returned'] is False
    assert details['stage']=='ik_or_graph_search'
    assert '不可达' not in details['reason']


def test_failed_solver_preserves_constraints_and_pose_errors():
    from g1_move.planner import solver_diagnostics
    result=SimpleNamespace(success=np.array([False]),feasible=np.array([True]),
        position_error=np.array([.012]),rotation_error=np.array([.004]),
        interpolated_metrics=SimpleNamespace(feasible=np.array([[True,False]])),
        js_solution=SimpleNamespace(dt=np.array([.05])))
    details=solver_diagnostics(result)
    assert details['stage']=='trajectory_optimization'
    assert details['feasible']==[True]
    assert details['position_error_m']==[.012]
    assert details['interpolated_feasible']==[[True,False]]
    assert details['trajectory_dt_sec']==[.05]


def test_diagnostics_do_not_emit_nonfinite_json_numbers():
    import json
    from g1_move.planner import solver_diagnostics
    result=SimpleNamespace(success=np.array([False]),position_error=np.array([np.inf,np.nan]))
    details=solver_diagnostics(result)
    assert details['position_error_m']==[None,None]
    json.dumps(details,allow_nan=False)
