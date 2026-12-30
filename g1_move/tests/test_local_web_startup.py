"""Run the real Bash entry point with every service/network command mocked."""
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def launch(tmp_path, scenario):
    commands = {
        'systemctl': '''case "$*" in
          *show-environment*) [[ "$STARTUP_TEST_SCENARIO" != no_manager ]];;
          *is-active*) [[ "$STARTUP_TEST_SCENARIO" == active_wrong ]];;
          *) exit 99;; esac''',
        'systemd-run': 'touch "$STARTUP_TEST_DIR/launched"',
        'sleep': ':',
        'curl': '''
          case "$STARTUP_TEST_SCENARIO" in
            unrelated|active_wrong) echo '<html>unrelated service</html>'; exit 0;;
            wrong_page) cat "$STARTUP_TEST_ROOT/src/g1_move/static/control.html"; exit 0;;
            no_response) exit 7;;
            startup) [[ -e "$STARTUP_TEST_DIR/launched" ]] || exit 7;;
          esac
          case "${!#}" in
            *:8772/*) cat "$STARTUP_TEST_ROOT/src/g1_move/static/deployment.html";;
            *:8765/*) cat "$STARTUP_TEST_ROOT/src/g1_move/static/index.html";;
            *:8767/*) cat "$STARTUP_TEST_ROOT/src/g1_move/static/control.html";;
            *) exit 99;;
          esac''',
    }
    for name, body in commands.items():
        path = tmp_path / name
        path.write_text('#!/bin/bash\n'
            + f'echo {name} >> "$STARTUP_TEST_DIR/calls"\n' + body + '\n')
        path.chmod(0o700)
    env = dict(os.environ, PATH=str(tmp_path)+':/usr/bin:/bin',
               STARTUP_TEST_DIR=str(tmp_path), STARTUP_TEST_ROOT=str(ROOT),
               STARTUP_TEST_SCENARIO=scenario)
    result = subprocess.run(['/bin/bash', str(ROOT/'tools/start_local_web.sh')],
                            env=env, capture_output=True, text=True, timeout=5)
    calls = (tmp_path/'calls').read_text().splitlines()
    return result, calls


@pytest.mark.parametrize('scenario', ['unrelated', 'active_wrong', 'wrong_page'])
def test_unrelated_http_success_is_never_reported_as_project_ready(tmp_path, scenario):
    result, calls = launch(tmp_path, scenario)
    assert result.returncode != 0
    assert '可访问：http' not in result.stdout
    assert '8772' in result.stderr
    assert 'systemd-run' not in calls, 'leave the existing service untouched'


def test_existing_matching_project_pages_are_reused_without_restarting(tmp_path):
    result, calls = launch(tmp_path, 'matching')
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('可访问：http') == 3
    assert 'systemd-run' not in calls


def test_success_is_reported_only_after_new_page_matches_project_identity(tmp_path):
    result, calls = launch(tmp_path, 'startup')
    assert result.returncode == 0, result.stderr
    assert 'systemd-run' in calls
    assert result.stdout.count('可访问：http') == 3


@pytest.mark.parametrize('scenario', ['no_response', 'no_manager'])
def test_unavailable_service_manager_or_page_remains_an_error(tmp_path, scenario):
    result, _ = launch(tmp_path, scenario)
    assert result.returncode != 0
    assert '可访问：http' not in result.stdout
