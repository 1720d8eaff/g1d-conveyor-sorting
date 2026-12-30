"""The trial's state query must not alter control ownership."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).parents[1] / 'onboard/trajectory_bridge/g1_d_trajectory_bridge/trajectory_frontend.py'


def callback():
    tree = ast.parse(SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrajectoryFrontend')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_get_control_callback')
    ns = {'json': json, 'COMMAND_ACK_TIMEOUT': 5.}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), 'exec'), ns)
    return ns['_get_control_callback']


def test_query_preserves_authoritative_state_without_control_mutation():
    calls = []
    payload = {'state': 'RECOVERY_REQUIRED', 'lowcmd_active': True, 'lowstate_age': .01}
    def request(op, **kwargs):
        calls.append((op, kwargs))
        return True, 'snapshot', payload
    result = callback()(SimpleNamespace(_client=SimpleNamespace(request=request)), None, SimpleNamespace())
    assert result.success is True
    assert json.loads(result.message) == payload
    assert calls == [('get_state', {'timeout': 5.})]


def test_query_failure_does_not_report_disarmed():
    def request(*args, **kwargs):
        return False, 'backend disconnected', {}
    result = callback()(SimpleNamespace(_client=SimpleNamespace(request=request)), None, SimpleNamespace())
    assert result.success is False
    assert json.loads(result.message) == {'error': 'backend disconnected'}
