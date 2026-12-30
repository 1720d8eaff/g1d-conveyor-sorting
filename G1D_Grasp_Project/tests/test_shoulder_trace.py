import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_trace_detects_target_advancing_while_actual_pauses():
    analyzer = module("analyze_shoulder_trace")
    records = []
    for i in range(40):
        t = i * 0.02
        target = 0.01 * i
        actual = min(target, 0.10)
        records.append(dict(kind="command", received=t, q=target, tau=0., kp=40., kd=1.))
        records.append(dict(kind="state", received=t + 0.001, q=actual,
                            dq=0. if i > 10 else 0.5, tau_est=5.))
    result = analyzer.summarize(records)
    assert result["paired_samples"] == 40
    assert len(result["possible_plateau_windows"]) == 1
    assert result["possible_plateau_windows"][0]["actual_change_rad"] == 0
    assert result["peak_abs_error_rad"] == pytest.approx(0.29)


def test_trace_requires_fresh_command_before_feedback():
    analyzer = module("analyze_shoulder_trace")
    with pytest.raises(ValueError, match="no state samples"):
        analyzer.summarize([dict(kind="command", received=0., q=0.),
                            dict(kind="state", received=0.2, q=0., dq=0., tau_est=0.)])


def test_recorder_extracts_motor_16_and_mode():
    recorder = module("record_shoulder_trace")
    command = SimpleNamespace(mode_machine=5, mode_pr=0,
                              motor_cmd=[None] * 16 + [SimpleNamespace(
                                  q=.86, dq=0., kp=40., kd=1., tau=0., mode=1)])
    state = SimpleNamespace(mode_machine=5, mode_pr=0,
                            motor_state=[None] * 16 + [SimpleNamespace(
                                q=.73, dq=.01, tau_est=5.2, motorstate=0)])
    c = recorder.command_record(command, 1., 2.)
    s = recorder.state_record(state, 1.001, 2.001)
    assert c["q"] == .86 and c["kp"] == 40.
    assert s["q"] == .73 and s["tau_est"] == 5.2
    assert c["mode_machine"] == s["mode_machine"] == 5


def full_message():
    motors = [SimpleNamespace(q=i / 100., dq=0., tau_est=1., motorstate=0,
                              kp=40., kd=1., tau=0., mode=1) for i in range(35)]
    return SimpleNamespace(mode_machine=5, mode_pr=0, tick=12345,
                           motor_cmd=motors, motor_state=motors)


def test_all_joints_preserves_shoulder_fields_and_tick():
    recorder = module('record_shoulder_trace')
    msg = full_message()
    s = recorder.state_record(msg, 11., 22., all_joints=True)
    c = recorder.command_record(msg, 12., 23., all_joints=True)
    assert s['tick'] == 12345
    assert len(s['motors']) == len(c['motors']) == 35
    assert s['motors'][16] == {'q': .16, 'dq': 0., 'tau_est': 1., 'motorstate': 0}
    assert c['motors'][16] == {'q': .16, 'dq': 0., 'kp': 40., 'kd': 1., 'tau': 0., 'mode': 1}
    assert s['q'] == c['q'] == .16
    assert s['received'] == 11.
    assert s['mode_machine'] == 5 and s['mode_pr'] == 0


@pytest.mark.parametrize('kind', ['command', 'state'])
def test_all_joints_rejects_missing_slots(kind):
    recorder = module('record_shoulder_trace')
    msg = full_message()
    msg.motor_cmd.pop()
    msg.motor_state.pop()
    with pytest.raises(ValueError, match='35'):
        getattr(recorder, kind + '_record')(msg, 1., 2., all_joints=True)


def recorder_process(tmp_path, flags, stdin=''):
    """Run the real CLI in a process, replacing only the absent DDS SDK."""
    script = r'''
import importlib.util, os, sys, types
from types import SimpleNamespace
source, output = sys.argv[1:3]
bad_motor = '--fake-nan-slot-zero' in sys.argv
if bad_motor:
    sys.argv.remove('--fake-nan-slot-zero')
names = ['unitree_sdk2py', 'unitree_sdk2py.core', 'unitree_sdk2py.core.channel',
         'unitree_sdk2py.idl', 'unitree_sdk2py.idl.unitree_hg',
         'unitree_sdk2py.idl.unitree_hg.msg', 'unitree_sdk2py.idl.unitree_hg.msg.dds_']
for name in names:
    sys.modules[name] = types.ModuleType(name)
channel = sys.modules['unitree_sdk2py.core.channel']
channel.ChannelFactoryInitialize = lambda *a: os.write(1, b'SDK native log\n')
class Subscriber:
    def __init__(self, topic, msg_type):
        self.topic = topic
        print('SUBSCRIBED ' + topic, file=sys.stderr, flush=True)
    def Init(self, callback, depth):
        motors = [SimpleNamespace(q=i / 100., dq=0., tau_est=1., motorstate=0,
                    kp=40., kd=1., tau=0., mode=1) for i in range(35)]
        if bad_motor:
            motors[0].q = float('nan')
        for tick in range(100):
            callback(SimpleNamespace(mode_machine=5, mode_pr=0, tick=tick,
                          motor_state=motors, motor_cmd=motors))
    def Close(self):
        pass
channel.ChannelSubscriber = Subscriber
messages = sys.modules['unitree_sdk2py.idl.unitree_hg.msg.dds_']
messages.LowCmd_ = messages.LowState_ = object
spec = importlib.util.spec_from_file_location('recorder', source)
recorder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recorder)
sys.argv = [source, '--output', output, '--duration', '.08'] + sys.argv[3:]
raise SystemExit(recorder.main())
'''
    output = tmp_path / 'trace.jsonl'
    result = subprocess.run([sys.executable, '-c', script,
        str(ROOT / 'tools/record_shoulder_trace.py'), str(output), *flags],
        input=stdin, text=True, capture_output=True, timeout=5)
    records = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    return result, records


def test_stream_is_json_only_even_when_sdk_prints_native_logs(tmp_path):
    result, raw = recorder_process(tmp_path, ['--all-joints', '--stream-jsonl'])
    assert result.returncode == 0, result.stderr
    streamed = [json.loads(line) for line in result.stdout.splitlines()]
    assert 'SDK native log' in result.stderr and 'TRACE_LOG=' in result.stderr
    assert len([r for r in raw if r['kind'] == 'state']) == 100
    assert 1 <= len([r for r in streamed if r['kind'] == 'state']) <= 8
    assert [r for r in streamed if r['kind'] == 'state'][-1]['tick'] == 99
    assert streamed[-1]['kind'] == 'summary'
    assert streamed[-1]['command_messages_sent'] == 0


def test_deferred_subscriber_stays_absent_until_explicit_enable(tmp_path):
    result, raw = recorder_process(tmp_path, ['--defer-command', '--stream-jsonl'])
    assert 'SUBSCRIBED rt/lowstate' in result.stderr
    assert 'SUBSCRIBED rt/lowcmd' not in result.stderr
    assert raw[-1]['command'] == 0 and raw[-1]['state'] == 100
    assert raw[-1]['exit_reason'] == 'stdin_eof'


def test_enable_commands_activates_subscriber_once_and_eof_exits(tmp_path):
    result, raw = recorder_process(tmp_path, ['--defer-command', '--stream-jsonl'],
                                   'enable_commands\nenable_commands\n')
    assert result.returncode == 0, result.stderr
    assert result.stderr.count('SUBSCRIBED rt/lowcmd') == 1
    assert raw[-1]['command'] == 100 and raw[-1]['state'] == 100
    assert raw[-1]['exit_reason'] == 'stdin_eof'
    assert raw[-1]['command_messages_sent'] == 0


def test_stdin_stop_exits_without_ever_creating_command_subscriber(tmp_path):
    result, raw = recorder_process(tmp_path, ['--defer-command', '--stream-jsonl'], 'stop\n')
    assert 'SUBSCRIBED rt/lowcmd' not in result.stderr
    assert raw[-1]['exit_reason'] == 'stdin_stop'
    assert raw[-1]['command_messages_sent'] == 0


def test_all_joints_rejects_nonfinite_data_outside_shoulder(tmp_path):
    result, raw = recorder_process(tmp_path,
        ['--all-joints', '--stream-jsonl', '--fake-nan-slot-zero'])
    assert result.returncode == 2
    assert raw[-1]['invalid'] == 200
    assert raw[-1]['state'] == raw[-1]['command'] == 0
    assert not [r for r in raw if r['kind'] in {'state', 'command'}]
