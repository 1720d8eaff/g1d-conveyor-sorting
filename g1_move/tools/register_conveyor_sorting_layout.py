#!/usr/bin/env python3
"""Register an explicitly approved existing scene without robot communication.

This writes nominal geometry, not physical calibration. It preserves all padded
collision boxes and uses their upper surface as a conservative release bound.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from g1_move.conveyor_sorting_hardware import (  # noqa: E402
    register_existing_sorting_scene, validate_hardware_sorting_layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-scene', type=Path, required=True,
                        help='Exact prepared/fixed scene JSON used for this station')
    parser.add_argument('--approve-existing-scene', action='store_true',
                        help='Explicit operator approval to use the unmeasured conservative envelope')
    parser.add_argument('--approval-source', required=True,
                        help='Verbatim operator approval or its durable reference')
    parser.add_argument('--output', type=Path, default=ROOT/'config/hardware_sorting_layout.json')
    args = parser.parse_args()
    if not args.approve_existing_scene:
        parser.error('--approve-existing-scene is required; no registration was written')
    source = args.prepared_scene.resolve()
    prepared = json.loads(source.read_text())
    registration = register_existing_sorting_scene(prepared,
        approve_existing_scene=True, approval_source=args.approval_source,
        reference_source=str(source))
    layout = validate_hardware_sorting_layout(ROOT, prepared, registration)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent,
                                         prefix=output.name+'.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(registration, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print(json.dumps(dict(output=str(output), physical_layout_verified=False,
        registration_mode=layout['registration_mode'], zones=layout['zones'],
        hardware_commands_sent=False), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
