"""Replay must source ROS while retaining the chosen SDK interpreter and isolation."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def test_pipeline_command_isolates_ros_and_preserves_arguments(tmp_path):
    source = Path(__file__).resolve().parents[1] / "tools/anygrasp_runtime.py"
    spec = importlib.util.spec_from_file_location("runtime", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ros = tmp_path / "ros setup.bash"
    ros.write_text("export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0\nexport RMW_IMPLEMENTATION=rmw_cyclonedds_cpp\nexport PYTHONPATH=/ros/modules\n")
    workspace = tmp_path / "workspace setup.bash"
    workspace.write_text("export CYCLONEDDS_URI=/live/config.xml\n")
    client = tmp_path / "client.py"
    client.write_text("import os,sys,json\nprint(json.dumps({'argv':sys.argv[1:],'domain':os.environ['ROS_DOMAIN_ID'],'local':os.environ['ROS_LOCALHOST_ONLY'],'rmw':os.environ['RMW_IMPLEMENTATION'],'cyclone':os.environ.get('CYCLONEDDS_URI'),'pythonpath':os.environ['PYTHONPATH']}))\n")
    command = module.pipeline_command(sys.executable, client, ["--cases", "a b;$HOME.json"], workspace, ros)
    result = subprocess.run(command, capture_output=True, text=True, check=True, env=dict(os.environ))
    actual = json.loads(result.stdout)
    assert actual == {"argv": ["--cases", "a b;$HOME.json"], "domain": "91", "local": "1",
                      "rmw": "rmw_fastrtps_cpp", "cyclone": None, "pythonpath": "/ros/modules"}
