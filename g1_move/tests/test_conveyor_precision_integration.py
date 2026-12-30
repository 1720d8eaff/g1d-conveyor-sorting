"""Exercise production cleanup/persistence without importing device code."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


RUNNER = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'


@pytest.mark.parametrize('completed', [True, False])
@pytest.mark.parametrize('fault', ['finish', 'analysis', 'analysis_and_event'])
def test_optional_precision_failure_keeps_stop_and_resource_cleanup(completed, fault):
    tree = ast.parse(RUNNER.read_text())
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    final = next(node.finalbody for node in run.body
                 if isinstance(node, ast.Try) and node.finalbody)
    wrapper = ast.parse('def cleanup():\n    pass').body[0]
    wrapper.body = final
    calls = []

    def finish(**kwargs):
        calls.append('finish')
        assert kwargs['timeout_s'] == .2
        if fault == 'finish':
            raise OSError('optional sampler failed')
        return dict(frames=[], stats={})

    def analyze(*args):
        calls.append('analysis')
        raise OSError('optional report disk write failed')

    def event(*args, **kwargs):
        calls.append('event')
        if fault == 'analysis_and_event':
            raise OSError('event disk write failed')

    namespace = dict(motion_started=True, completed=completed, recovered=False,
        sys=SimpleNamespace(exc_info=lambda: (None, None, None)),
        precision_shadow=SimpleNamespace(finish=finish), precision_lock={}, online_visual=None,
        board=SimpleNamespace(request=lambda *args: calls.append('board_stop')),
        hand=SimpleNamespace(stop=lambda: calls.append('hand_stop'),
                             close_transport=lambda: calls.append('hand_close_transport')),
        vision=SimpleNamespace(close=lambda: calls.append('vision_close')),
        model=SimpleNamespace(close=lambda: calls.append('model_close')),
        write_precision_evidence=analyze, args=SimpleNamespace(run='unused'),
        request={'T_torso_camera':None}, event=event)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(RUNNER), 'exec'), namespace)
    namespace['cleanup']()
    assert calls[-1] == 'model_close'
    assert 'vision_close' in calls and 'hand_close_transport' in calls
    if completed:
        assert 'board_stop' not in calls
    else:
        assert calls[:2] == ['board_stop', 'hand_stop']
    assert ('analysis' in calls) == (fault != 'finish')


def test_production_evidence_writer_populates_attempt_report_without_claiming_a_grasp(tmp_path):
    tree = ast.parse(RUNNER.read_text())
    writer = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'write_precision_evidence')
    locked = dict(source_session='s', camera_serial='c', latest_seq=1,
        source_board_s=10., center_agv_m=[.3,.4,.8], velocity_agv_m_s=[0.,-.015,0.])
    events = [dict(event='trajectory_locked', at_monotonic_s=100., **locked,
                   precision_shadow_mode='asynchronous_recording_only'),
              dict(event='close_sent', at_monotonic_s=115., close_precommand_board_sample_s=25.,
                   close_command_invoked_host_monotonic_s=115.,
                   close_command_returned_host_monotonic_s=115.01)]
    event_path = tmp_path/'dynamic_events.jsonl'
    event_path.write_text(''.join(json.dumps(event)+'\n' for event in events))

    def emit(name, **fields):
        with event_path.open('a') as stream:
            stream.write(json.dumps(dict(event=name, at_monotonic_s=120., **fields))+'\n')

    def save(path, value):
        path.write_text(json.dumps(value, allow_nan=False))

    namespace = dict(Path=Path, json=json, save=save)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[writer], type_ignores=[])),
                 str(RUNNER), 'exec'), namespace)
    snapshot = dict(frames=[], stats=dict(buffered_frame_count=0,
        reasons={'measurement_not_ready':5}, worker_still_running=False))
    namespace['write_precision_evidence'](tmp_path, snapshot, locked, None, None, emit)
    row, = json.loads((tmp_path/'precision_attempt_report.json').read_text())
    assert row['physical_outcome'] == 'unknown'
    assert row['vision']['precision_shadow_mode'] == 'asynchronous_recording_only'
    assert row['vision']['paired_frames'] == 0
    assert row['vision']['observation_covers_close'] is False
    assert row['vision']['precision_shadow_sampler']['reasons'] == {'measurement_not_ready':5}
