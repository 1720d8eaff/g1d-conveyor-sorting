#!/usr/bin/env python3
"""Read-only SDK mode query, isolated from the ROS DDS domain configuration."""
import sys


def main():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    ChannelFactoryInitialize(0, sys.argv[1])
    client = MotionSwitcherClient()
    client.SetTimeout(3)
    client.Init()
    code, mode = client.CheckMode()
    if code != 0 or not isinstance(mode, dict) or mode.get('name') != 'ai':
        raise RuntimeError(f'当前未确认 ai 模式；请先完成机械臂 DISARM (code={code}, mode={mode})')
    print('ai mode confirmed')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
