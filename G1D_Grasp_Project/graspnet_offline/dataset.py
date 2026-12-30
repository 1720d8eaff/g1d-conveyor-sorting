"""Grouped, hash-bound RGB-D evaluation. No ROS or robot commands."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .data import load_snapshot, sha256
from .rh56h1_adapter import ROOT, read, save

FILES = ('metadata.json', 'color.png', 'depth_raw.png')


def case_record(path, color, setup, split, condition):
    path = Path(path).resolve()
    data = load_snapshot(path)
    return dict(id=path.name, snapshot=str(path), color=color, setup_id=setup,
                split=split, condition=condition, input_sha256=data['hashes'])


def validate(manifest):
    if manifest.get('schema') != 'g1d_grasp_dataset_v1' or not manifest.get('cases'):
        raise ValueError('empty or incompatible dataset')
    ids, hashes, groups = set(), {}, {}
    for case in manifest['cases']:
        if not case.get('id') or case['id'] in ids:
            raise ValueError('duplicate/empty case id')
        ids.add(case['id'])
        if case['color'] not in ('yellow', 'green') or case['split'] not in ('development', 'heldout'):
            raise ValueError('unsupported color/split')
        if not isinstance(case['setup_id'], str) or not case['setup_id'].strip():
            raise ValueError('setup_id is required; repeated frames must share setup_id')
        split = case['split']
        if groups.setdefault(case['setup_id'], split) != split:
            raise ValueError('setup leakage across development/heldout')
        path = Path(case['snapshot'])
        if not path.is_absolute():
            raise ValueError('snapshot paths must be absolute')
        data = load_snapshot(path)
        if data['hashes'] != case['input_sha256']:
            raise ValueError('snapshot changed: '+case['id'])
        # Metadata timestamps may differ for copied identical images.
        key = (data['hashes']['color.png'], data['hashes']['depth_raw.png'])
        if key in hashes:
            raise ValueError('duplicate RGB-D pair: '+case['id'])
        hashes[key] = split
    return dict(frames=len(ids), independent_setups=len(groups),
                development_setups=sum(s == 'development' for s in groups.values()),
                heldout_setups=sum(s == 'heldout' for s in groups.values()))


def summarize(manifest, reports):
    indexed = {}
    for report in reports:
        for result in report.get('cases', []):
            key = (str(Path(result['snapshot']).resolve()), result['color'])
            if key in indexed:
                raise ValueError('duplicate evaluation result')
            indexed[key] = result
    cases = []
    for c in manifest['cases']:
        result = indexed.get((c['snapshot'], c['color']))
        item = {k: c[k] for k in ('id', 'setup_id', 'split', 'color', 'condition')}
        if result is None:
            item.update(status='not_evaluated', failure='missing report case')
        elif result.get('input_sha256') != c['input_sha256']:
            item.update(status='failed', failure='report input hashes mismatch')
        else:
            repeats = result.get('repeats', [])
            item.update(status=result['status'], failure=result.get('error'),
                        model_usable_counts=[r.get('usable_count', 0) for r in repeats],
                        inference_s=[r.get('inference_s') for r in repeats],
                        peak_allocated_mib=[r.get('peak_allocated_mib') for r in repeats],
                        geometry_usable_count=result.get('geometric_proxy', {}).get('usable_count'),
                        geometry_rejected=result.get('geometry_rejected'),
                        same_frame_sampling_spread_m=result.get('top_position_sampling_spread_m'),
                        model_all_seeds_have_candidates=bool(repeats) and all(r.get('usable_count', 0) > 0 for r in repeats))
        cases.append(item)
    groups = []
    for setup in sorted({c['setup_id'] for c in cases}):
        members = [c for c in cases if c['setup_id'] == setup]
        groups.append(dict(setup_id=setup, split=members[0]['split'], frames=len(members),
                           all_frames_have_model_candidates=all(c.get('model_all_seeds_have_candidates', False) for c in members)))
    return dict(schema='g1d_grasp_dataset_evaluation_v1', execution_allowed=False,
                cases=cases, groups=groups,
                limitations=['Candidate coverage is not physical grasp success.',
                             'Seed repeats are not temporal stability measurements.',
                             'setup_id and condition are operator annotations, not inferred ground truth.',
                             'Geometry comparison uses parallel-jaw proxies, not verified RH56H1 grasps.'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    add = sub.add_parser('add')
    add.add_argument('--manifest', type=Path, required=True)
    add.add_argument('--snapshot', type=Path, action='append', required=True)
    add.add_argument('--color', choices=['yellow', 'green'], required=True)
    add.add_argument('--setup-id', required=True)
    add.add_argument('--split', choices=['development', 'heldout'], default='development')
    add.add_argument('--condition', required=True)
    check = sub.add_parser('check')
    check.add_argument('--manifest', type=Path, required=True)
    run = sub.add_parser('evaluate')
    run.add_argument('--manifest', type=Path, required=True)
    run.add_argument('--output-dir', type=Path, required=True)
    run.add_argument('--repeats', type=int, default=3)
    run.add_argument('--prepare-only', action='store_true')
    run.add_argument('--report', type=Path, action='append', default=[], help='Import existing reports; no inference when present')
    args = p.parse_args()
    if args.command == 'add':
        manifest = read(args.manifest) if args.manifest.exists() else dict(schema='g1d_grasp_dataset_v1', cases=[])
        manifest['cases'].extend(case_record(s, args.color, args.setup_id, args.split, args.condition) for s in args.snapshot)
        stats = validate(manifest)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        # Replace only after the entire revised manifest passes validation.
        temp = args.manifest.with_suffix('.json.tmp')
        save(temp, manifest)
        temp.replace(args.manifest)
        print(json.dumps(stats))
        return 0
    manifest = read(args.manifest)
    stats = validate(manifest)
    if args.command == 'check':
        print(json.dumps(stats))
        return 0
    if args.repeats < 1:
        raise ValueError('repeats must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save(args.output_dir/'dataset.json', manifest)
    reports, provenance = [], []
    if args.report:
        for path in args.report:
            reports.append(read(path))
            provenance.append(dict(path=str(path.resolve()), sha256=sha256(path)))
    else:
        for color in sorted({c['color'] for c in manifest['cases']}):
            out = args.output_dir/color
            # This legacy dataset workflow binds reports to its registered input hashes.
            argv = [str(ROOT/'g1d-graspnet-offline'), '--verify-artifacts',
                    '--color', color, '--repeats', str(args.repeats), '--output', str(out)]
            if args.prepare_only:
                argv.append('--prepare-only')
            for case in manifest['cases']:
                if case['color'] == color:
                    argv += ['--snapshot', case['snapshot']]
            with (args.output_dir/(color+'.log')).open('w') as stream:
                code = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
            report_path = out/'report.json'
            reports.append(read(report_path) if report_path.exists() else {'cases': [], 'error': 'process exit '+str(code)})
            provenance.append(dict(argv=argv, returncode=code, report_sha256=sha256(report_path) if report_path.exists() else None))
    result = summarize(manifest, reports)
    result.update(dataset_statistics=stats, dataset_sha256=sha256(args.manifest), provenance=provenance)
    save(args.output_dir/'report.json', result)
    print('REPORT='+str(args.output_dir/'report.json'))
    return 2 if any(c['status'] in ('failed', 'not_evaluated') for c in result['cases']) else 0

if __name__ == '__main__':
    sys.exit(main())
