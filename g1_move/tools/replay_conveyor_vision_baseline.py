#!/usr/bin/env python3
"""Compare saved same-frame conveyor localization, with no device/network access.

The ungrouped arm is the previous color-component identity rule. This does not
claim to run the predecessor's YOLO model or AnyGrasp grasp generation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from g1_move.conveyor_real_anygrasp import _read_target_region


def compact(value):
    keys = ('status', 'reason', 'reason_code', 'failure_stage', 'sample_id', 'target_camera_m',
            'color_component_count', 'supported_color_fragment_count', 'supported_object_count',
            'association_diagnostics', 'fragment_grouping', 'region_observation')
    return {key: value[key] for key in keys if key in value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for request in sorted(args.baseline.glob('web_grasp_*/observation_*/request.json')):
        saved = json.loads(request.read_text())
        snapshot = Path(saved['snapshot_path'])
        with patch('g1_move.conveyor_color_fragments.group_supported_fragments',
                   lambda associations, *unused, **kwargs: (associations, [])):
            start = time.perf_counter()
            before = _read_target_region(snapshot, live_fast=True)
            before_s = time.perf_counter()-start
        start = time.perf_counter()
        after = _read_target_region(snapshot, live_fast=True)
        after_s = time.perf_counter()-start
        rows.append(dict(request=str(request.resolve()), snapshot=str(snapshot),
                         saved_status=saved['status'], same_frame=before['sample_id'] == after['sample_id'],
                         ungrouped=compact(before), grouped=compact(after),
                         ungrouped_wall_s=before_s, grouped_wall_s=after_s))
    report = dict(scope='offline_same_recorded_rgbd_conveyor_component_identity_ab',
                  predecessor_yolo_inference_run=False,
                  predecessor_limitation='Local best.pt checkpoint was not available; YOLO/AnyGrasp are not replayed here.',
                  hardware_commands_sent=0, physical_grasp_verified=False,
                  summary=dict(frames=len(rows), all_same_frame=all(row['same_frame'] for row in rows),
                      before=dict(Counter(row['ungrouped']['status'] for row in rows)),
                      after=dict(Counter(row['grouped']['status'] for row in rows)),
                      repaired=sum(row['ungrouped']['status'] != 'ready' and row['grouped']['status'] == 'ready' for row in rows),
                      regressed=sum(row['ungrouped']['status'] == 'ready' and row['grouped']['status'] != 'ready' for row in rows),
                      already_ready_geometry_unchanged=all(
                          row['ungrouped'].get('target_camera_m') == row['grouped'].get('target_camera_m')
                          for row in rows if row['ungrouped']['status'] == 'ready')),
                  frames=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
