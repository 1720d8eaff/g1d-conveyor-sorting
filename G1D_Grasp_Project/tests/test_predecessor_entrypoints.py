"""No ROS nodes or hardware: predecessor entrypoint and install-source contracts."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TRACK = ROOT / "tracks/predecessor_anygrasp"
RUNTIME = TRACK / "runtime"


def run(*args):
    return subprocess.run(args, text=True, capture_output=True, check=False)


def test_wrappers_are_runtime_local():
    targets = {
        "run": "g1dctl", "board-start": "g1d-board-start",
        "laptop-start": "g1d-laptop-start", "hand-board-start": "g1d-hand-board-start",
        "hand-laptop-start": "g1d-hand-laptop-start",
    }
    for name, target in targets.items():
        source = (TRACK / name).read_text()
        assert '/runtime' in source
        assert f'$RUNTIME_DIR/{target}' in source
        assert '/../..' not in source
    source = (TRACK / "anygrasp").read_text()
    assert 'parent / "runtime" / "tools"' in source


def test_execute_requires_explicit_run_before_loading_ros():
    result = run(str(TRACK / "execute"))
    assert result.returncode == 2
    assert '--run' in result.stderr
    assert 'rclpy' not in result.stderr
    assert 'ARM' not in result.stdout


def test_execute_dry_run_keeps_original_cycle_and_confirmation(tmp_path):
    result = run(str(TRACK / "execute"), '--run', str(tmp_path), '--dry-run', '--object-width-m', '0.05')
    assert result.returncode == 0, result.stderr
    specification = json.loads(result.stdout)
    assert specification['env']['G1D_RUN_DIR'] == str(tmp_path)
    command = specification['command']
    assert str(RUNTIME / 'laptop/pipeline/execute_full_taught_to_anygrasp_continuous.py') in command
    assert '--execute-saved' in command and '--grasp-cycle' in command
    assert '--object-width-m' in command
    assert not any('set_trajectory_control' in value for value in command)
    source = (RUNTIME / 'tools/execute_saved.py').read_text()
    assert 'input(' not in source  # Original sequencer retains its phrase confirmation.


def test_install_plan_uses_only_isolated_workspace_and_restored_sources():
    expected = {
        'laptop': {'g1_d_description', 'g1_d_moveit_config', 'g1_d_moveit_bridge'},
        'board': {'g1_d_state_bridge', 'g1_d_trajectory_bridge', 'service_interfaces', 'rh56h1_udp_driver'},
    }
    for role, names in expected.items():
        result = run(str(TRACK / 'install-ros'), role, '--dry-run')
        assert result.returncode == 0, result.stderr
        spec = json.loads(result.stdout)
        assert Path(spec['workspace']) == Path.home() / '.local/share/g1d-predecessor/ros_ws'
        assert set(spec['packages']) == names
        for source in spec['packages'].values():
            assert Path(source).is_relative_to(RUNTIME)
        assert '--packages-select' in spec['build_command']
        assert '--symlink-install' in spec['build_command']
        assert 'sudo' not in spec['build_command']


def test_startup_does_not_source_old_overlays_or_external_launchers():
    paths = list((RUNTIME / 'laptop/startup').glob('*.sh'))
    paths += [RUNTIME / 'onboard/startup' / name for name in
              ('start_g1_control.sh', 'start_g1_state.sh', 'run_rh56h1_service.sh', 'g1_trajectory_bridge_env.sh')]
    for path in paths:
        text = path.read_text()
        assert '/home/user' not in text
        assert '$HOME/g1_ws/install' not in text
        assert '/ros2_ws/install' not in text
        assert '/home/unitree/.local/bin/start_g1_state' not in text
    state = (RUNTIME / 'onboard/startup/start_g1_state.sh').read_text()
    assert '$PROJECT_DIR/onboard/state/unitree_reader.py' in state
    env = (RUNTIME / 'tools/ros_environment.sh').read_text()
    assert '/install/local_setup.bash' in env
    assert 'ros2 pkg prefix' in env
    config = json.loads((RUNTIME / 'config/processes_board.json').read_text())
    assert '@PROJECT_ROOT@/onboard/startup/start_g1_control.sh' in config['processes'][0]['command']
    laptop = json.loads((RUNTIME / 'config/processes_laptop.json').read_text())
    server = next(item for item in laptop['processes'] if item['name'] == 'anygrasp_server')
    assert 'tools/anygrasp_runtime.py' in server['command']
    assert '--no-visualization' in server['command']


def test_hand_mapping_uses_previously_selected_left_hand():
    config = json.loads((RUNTIME / 'config/processes_hand_laptop.json').read_text())
    command = config['processes'][0]['command']
    assert '/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG00RE8B-if00-port0' in command
    assert 'BG024PHA' not in command
    gateway = (RUNTIME / 'hand/laptop/rh56h1_gateway_v2.py').read_text()
    assert 'RH56H1_SERIAL_PORT' in gateway
    assert 'ttyUSB0' not in gateway


def test_anygrasp_launcher_only_exposes_restored_perception_commands():
    result = run(str(TRACK / 'anygrasp'), '--help')
    assert result.returncode == 0, result.stderr
    assert '{check,server}' in result.stdout
    assert 'replay-pipeline' not in result.stdout


def test_board_bundle_members_and_prefix_are_isolated():
    import ast
    tree = ast.parse((RUNTIME / 'tools/package_board_bundle.py').read_text())
    assignments = {node.targets[0].id: node.value for node in tree.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    prefix = assignments['PREFIX'].args[0].value
    assert prefix == 'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime'
    members = {item.args[0].value for item in assignments['INCLUDE'].elts}
    assert {'tools/ros_environment.sh', 'tools/install_ros.py'} <= members
    assert all((RUNTIME / member).exists() for member in members)
    result = run(str(TRACK / 'run'), 'terminals')
    assert result.returncode == 0, result.stderr
    assert 'cd /home/unitree/G1D_Grasp_Project\n' not in result.stdout
    assert 'cd /home/unitree/G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime' in result.stdout


def test_environment_role_argument_reaches_overlay_lookup(tmp_path):
    result = subprocess.run(
        ['bash', '-c', 'source "$1" laptop', 'check-predecessor-environment',
         str(RUNTIME / 'tools/ros_environment.sh')],
        env={**os.environ, 'HOME': str(tmp_path)}, text=True, capture_output=True,
    )
    assert result.returncode == 1
    assert 'Missing predecessor overlay:' in result.stderr
    assert 'Unknown predecessor role:' not in result.stderr


def test_runtime_g1dctl_selects_overlay_only_for_ros_commands(tmp_path):
    import shutil
    tools = tmp_path / 'tools'
    tools.mkdir()
    launcher = tmp_path / 'g1dctl'
    shutil.copy2(RUNTIME / 'g1dctl', launcher)
    (tools / 'ros_environment.sh').write_text('export PREDECESSOR_TEST_ROLE="$1"\n')
    (tools / 'g1dctl.py').write_text(
        'import json, os, sys\n'
        'print(json.dumps({"role": os.environ.get("PREDECESSOR_TEST_ROLE"), '
        '"python": sys.executable, "args": sys.argv[1:]}))\n'
    )
    env = {key: value for key, value in os.environ.items()
           if key != 'PREDECESSOR_TEST_ROLE'}
    for command in ('plan', 'teach-calibrate', 'doctor', '--help', 'terminals'):
        result = subprocess.run([str(launcher), command], env=env, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        output = json.loads(result.stdout)
        assert output['role'] == ('laptop' if command in ('plan', 'teach-calibrate') else None)
        assert output['python'] == '/usr/bin/python3'
        assert output['args'] == [command]


def test_server_consumes_single_grasp_group_from_sdk_adapter():
    import ast
    from types import SimpleNamespace
    source = RUNTIME / 'laptop/anygrasp/server_slanted_stable.py'
    tree = ast.parse(source.read_text())
    assignment = next(node for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == 'get_grasp')
    group = object()  # Adapter returns one GraspGroup, not legacy (group, cloud).
    namespace = dict(anygrasp=SimpleNamespace(get_grasp=lambda *a, **kw: group),
                     points=object(), colors=object(), lims=[])
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['gg'] is group
