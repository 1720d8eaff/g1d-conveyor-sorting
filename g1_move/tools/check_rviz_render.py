#!/usr/bin/env python3
"""Render only in a private X display and isolated ROS domain; no hardware topics."""
import os,subprocess,time
from pathlib import Path
from PIL import ImageGrab
root=Path(__file__).resolve().parents[1]
display=':93'
if Path('/tmp/.X11-unix/X93').exists():raise SystemExit('private display already occupied')
xvfb=subprocess.Popen([str(root/'.tools/xvfb/runtime/usr/bin/Xvfb'),display,'-screen','0','1280x900x24','-nolisten','tcp'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
try:
    time.sleep(.5)
    if xvfb.poll() is not None:raise RuntimeError(xvfb.stderr.read().decode())
    env=dict(os.environ,DISPLAY=display,LIBGL_ALWAYS_SOFTWARE='1')
    with (root/'runs/rviz_render.log').open('w') as log:
        process=subprocess.Popen([str(root/'tools/rviz.sh'),str(root/'runs/9342c62f-4d15-4b5c-aef1-cf84c161da62/plan.json'),'--duration','8'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            time.sleep(6)
            ImageGrab.grab(xdisplay=display).save(root/'runs/rviz-preview.png')
            code=process.wait(timeout=8)
            print('RViz preview process exit:',code)
        finally:
            if process.poll() is None:process.terminate();process.wait(timeout=5)
finally:
    xvfb.terminate();xvfb.wait(timeout=5)
