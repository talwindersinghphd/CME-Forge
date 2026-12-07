"""Internal workflow to generate GCS ensembles and fit their deformations."""
import argparse
import csv
from datetime import datetime
import json
import signal
from pathlib import Path
import threading
import time

import numpy as np


def load_observations(example, session):
    if example:
        from .example import bundled_maps, bundled_annotations, DATE
        maps = bundled_maps()
        return bundled_annotations(), {0: maps['STA'], 1: maps['STB']}, DATE
    from sunpy.map import Map
    annotation = json.loads((session/'manual_traces.json').read_text())
    with np.load(session/'images.npz', allow_pickle=False) as cache:
        images = {i: Map(cache['data_'+str(i)], json.loads(str(cache['metadata_'+str(i)])))
                  for i in range(len(annotation['images']))}
    date = datetime.fromisoformat(str(annotation['epoch_utc']).rstrip('Z'))
    return annotation, images, date


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    observations = parser.add_mutually_exclusive_group(required=True)
    observations.add_argument('--example', action='store_true', help='Use the offline STA/STB example.')
    observations.add_argument('--session', type=Path, help='Existing per-time GUI session folder.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--members', type=int, default=100, help='Target accepted GCS seeds; default 100.')
    parser.add_argument('--cpus', type=int, default=8, help='Total CPU allowance for the workflow.')
    parser.add_argument('--evaluations', type=int, default=1000, help='Maximum solver trials per member, including derivative shape probes.')
    parser.add_argument('--controls', type=int, help='Requested movable controls; nearest supported count (minimum 7, no fixed upper limit). Default 215; resume retains its grid unless specified.')
    parser.add_argument('--gcs-proposals', type=int, default=262144)
    parser.add_argument('--gcs-batch-exponent', type=int, default=11, help='Scrambled Sobol batch size is 2**exponent.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gcs-ensemble', type=Path, help='Portable gcs_seeds.json or an original GCS uncertainty export folder.')
    parser.add_argument('--gcs-only', action='store_true', help='Save accepted GCS seeds without fitting deformations.')
    parser.add_argument('--resume', action='store_true', help='Resume output/ensemble.json without regenerating GCS seeds.')
    parser.add_argument('--fit-mode', choices=['joint', 'fixed_gcs'],
                        help='Joint GCS/deformation fitting (default), or deformation at fixed starting GCS parameters. Resume defaults to the checkpoint method.')
    parser.add_argument('--tier1', type=float, help='Final clear-outline RMS limit in Rsun; defaults to saved limits or 0.05.')
    parser.add_argument('--tier2', type=float, help='Final uncertain-outline RMS limit in Rsun; defaults to saved limits or 0.20.')
    parser.add_argument('--export-members', action='store_true', help='Also write shape.json/NPZ/VTK for every checked member.')
    args = parser.parse_args()
    if args.members < 1 or args.cpus < 1 or args.evaluations < 5:
        parser.error('Use positive members/CPUs and at least 5 evaluations per member.')
    if args.controls is not None and args.controls < 1:
        parser.error('--controls must be a positive integer.')
    if args.resume and (args.gcs_only or args.gcs_ensemble):
        parser.error('--resume uses the checkpoint seeds; omit --gcs-only and --gcs-ensemble.')
    from .gcs_ensemble import generate_gcs, seed_records
    from .deform_fit import make_checks, Projector
    from .ensemble_workflow import fit_ensemble, export_ensemble
    from .deformation import FIT_GRID, fit_grid, nearest_fit_grid, control_count
    from .outline_uncertainty import DEFAULT_SCALES
    from .distance_metric import PHYSICAL_UNIT
    from .tiered_outlines import PERCENT_ALLOWANCE, DEFAULT_ALLOWANCES, annotation_curve_inputs
    from .historical_sampling import DEFAULT_HISTORY
    from .shape_io import write_json, signature
    from .outline_spline import curve_inputs
    annotation, images, date = load_observations(args.example, args.session)
    annotation_curve_inputs(annotation)
    cancelled = threading.Event()
    signal.signal(signal.SIGINT, lambda *unused: cancelled.set())
    if hasattr(signal, 'SIGTERM'):
        signal.signal(signal.SIGTERM, lambda *unused: cancelled.set())
    last = [0.]
    def progress(info):
        now = time.monotonic()
        if now-last[0] < 1 and info.get('member') is None:
            return
        last[0] = now
        if info['phase'] == 'gcs':
            print('GCS proposals checked: {}; accepted: {} / {}'.format(info['tested'], info['accepted'], info['target']), flush=True)
        elif info['phase'] == 'representative':
            print('Member 1: fit stage {}; evaluations {}'.format(info.get('stage_index'), info.get('evaluations')), flush=True)
        elif limits is None:
            print('Members finished: {} / {}; trials: {}'.format(
                info['completed'], info['target'], info['evaluations']), flush=True)
        else:
            print('Members finished: {} / {}; passing final RMS checks: {}'.format(
                info['completed'], info['target'], info['compatible']), flush=True)
    outlines = annotation['tier_outlines']
    limits = {str(i): {'1': .05, '2': .20} for i in images}
    saved = args.session/'deformable.json' if args.session else None
    if saved is not None and saved.exists():
        stored = json.loads(saved.read_text())
        for key in ['images', 'tier_outlines']:
            if signature(stored['inputs'][key]) != signature(annotation[key]):
                raise ValueError('Saved shape and observations disagree on '+key+'.')
        if signature(curve_inputs(stored['inputs'])) != signature(curve_inputs(annotation)):
            raise ValueError('Saved shape and observations disagree on smooth outline curves.')
        limits = stored['inputs'].get('tolerances_rsun', limits)
        if (stored['inputs'].get('deformation_objective') == 'mean_squared_rms_rsun'
                and args.tier1 is None and args.tier2 is None):
            limits = None
    for row in (limits or {}).values():
        if args.tier1 is not None:
            row['1'] = args.tier1
        if args.tier2 is not None:
            row['2'] = args.tier2
    inputs = dict(date=date.isoformat(), images=annotation['images'], tier_outlines=outlines,
                  **curve_inputs(annotation))
    inputs.update(dict(deformation_objective='mean_squared_rms_rsun') if limits is None
                  else dict(tolerances_rsun=limits))
    checks = make_checks(outlines, images, limits, **curve_inputs(annotation))
    images = {c['view']: images[c['view']] for c in checks}
    checkpoint = args.output/'ensemble.json'
    resume = json.loads(checkpoint.read_text()) if args.resume else None
    from .shape_models import is_cone
    fit_mode = args.fit_mode or (resume or {}).get('fit_mode', 'fixed_gcs' if is_cone(annotation['reference']) else 'joint')
    saved_grid = fit_grid((resume or {}).get('deformation_grid',FIT_GRID))
    grid = nearest_fit_grid(args.controls) if args.controls is not None else saved_grid
    if resume is not None and control_count(grid) == control_count(saved_grid):
        # A count-only request has no axis-order intent. Retain the checkpoint's
        # actual orientation when an equivalent count was requested.
        grid = saved_grid
    if args.controls is not None:
        print('Requested controls: {}; using {} controls.'.format(args.controls,control_count(grid)),flush=True)
    else:
        print('Using {} deformation controls.'.format(control_count(grid)),flush=True)
    if resume is not None:
        seeds, source = resume['seeds'], resume['source']
    else:
        if checkpoint.exists():
            parser.error('Output already contains an ensemble. Use --resume or a new directory.')
        if args.gcs_ensemble:
            if args.gcs_ensemble.is_dir():
                source = json.loads((args.gcs_ensemble/'search.json').read_text())
                with np.load(args.gcs_ensemble/'accepted_arrays.npz', allow_pickle=False) as arrays:
                    source['accepted'] = arrays['parameters'][:args.members]
                    source['errors'] = arrays['errors'][:args.members]
                seeds = seed_records(source)
                lineage = args.gcs_ensemble/'accepted_all.csv'
                if lineage.exists():
                    with lineage.open(newline='') as stream:
                        for seed, row in zip(seeds, csv.DictReader(stream)):
                            seed['proposal_source'] = row.get('proposal_source', 'unspecified')
                            seed['historical_case'] = int(row.get('historical_case', -1))
                source.pop('accepted')
                source.pop('errors')
            else:
                source = json.loads(args.gcs_ensemble.read_text())
                seeds = seed_records(source)[:args.members]
            config = source['config']
            for key, expected in [('tier_outlines', outlines), ('image_identity', annotation['images'])]:
                if ((key in config or curve_inputs(annotation)) and
                        signature(config.get(key)) != signature(expected)):
                    raise ValueError('Loaded GCS ensemble has different '+key+'.')
            if signature(curve_inputs(config)) != signature(curve_inputs(annotation)):
                raise ValueError('Loaded GCS ensemble has different smooth outline curves. Run its GCS search again.')
        else:
            settings = annotation.get('search_settings', {})
            config = dict(reference=annotation['reference'], tier_outlines=outlines,
                score_unit=PHYSICAL_UNIT, allowance_mode=PERCENT_ALLOWANCE,
                tier_tolerances=annotation.get('tier_tolerances') if annotation.get('allowance_mode') == PERCENT_ALLOWANCE
                    else {str(i): dict(DEFAULT_ALLOWANCES) for i in images},
                scales=settings.get('scales', DEFAULT_SCALES), multiplier=settings.get('multiplier', 1.),
                exponent=args.gcs_batch_exponent, seed=args.seed, cpus=args.cpus,
                target_accepted=args.members, max_proposals=args.gcs_proposals,
                resolution=settings.get('resolution', 1024), mesh_density=settings.get('mesh_density', 1),
                date=date.isoformat(), sampling=settings.get('sampling', 'historical-mixture'),
                broad_fraction=settings.get('broad_fraction', 30.)/100., history_path=str(DEFAULT_HISTORY),
                image_identity=annotation['images'])
            config.update(curve_inputs(annotation))
            source = generate_gcs(config, images, date, cancelled=cancelled, progress=progress)
            seeds = source['seeds']
        write_json(args.output/'gcs_seeds.json', dict(source, seeds=seeds))
    if args.gcs_only or cancelled.is_set():
        print('Saved {} GCS seeds to {}'.format(len(seeds), args.output/'gcs_seeds.json'))
        return
    result = fit_ensemble(seeds, checks, Projector(images, date, 2048, 2), inputs, args.output,
                          fit_mode=fit_mode,
        budget=args.evaluations, cpus=args.cpus, source=source, resume=resume,
        cancelled=cancelled, progress=progress, grid=grid)
    if args.export_members:
        export_ensemble(args.output, result)
    if limits is None:
        print('{}: {} seeds, {} finished. Checkpoint: {}'.format(
            result['status'], len(seeds), result['completed_members'], checkpoint))
    else:
        print('{}: {} seeds, {} finished, {} passing final RMS checks. Checkpoint: {}'.format(
            result['status'], len(seeds), result['completed_members'], result['compatible_members'], checkpoint))


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
