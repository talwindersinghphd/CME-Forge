"""One independently initialized joint fit per GCS seed, with durable checkpoints.

The representative member uses candidate parallelism. Remaining members share
one persistent member pool; each member runs the same fitting workflow with one
CPU. The same frozen warm deformation is considered for every seed, so scheduling
cannot change warm-start choices. No nested CPU pools are created.
"""

from .shape_models import reference_scale

from .shape_models import copy_parameters, is_cone, model_kind, CONE_PARAMETERS
import copy
import csv
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing
from numbers import Integral
from pathlib import Path
from queue import Empty, Full
import time

import numpy as np

from .deformation import (Deformation, validate_reference, reference_mesh, native_to_hgs,
                          CERTIFICATE_METHOD, FIT_GRID, FIT_ANCHOR, fit_grid)
from .deform_fit import compatibility, objective_name, Projector, scores_for, score_rows, validate_checks, verification_density
from .joint_fit import fit_joint_workflow, canonical_orientation, TESTED_BUDGET
from .multiscale_fit import FIXED_WORKFLOW
from .outline_uncertainty import PARAMETERS
from .search_scoring import available_cpus
from .shape_io import signature, write_json, normalize_epoch

FORMAT = 'gcs-deformed-ensemble-v1'
GRID = FIT_GRID
ENSEMBLE_ANCHOR = FIT_ANCHOR
ENSEMBLE_POLICY = 'independent_joint_contour_mixed_adaptive_v4'
MINIMIZE_POLICY = 'independent_joint_physical_rms_v1'
JOINT_MODE, FIXED_GCS_MODE = 'joint', 'fixed_gcs'
FIXED_MINIMIZE_POLICY = 'independent_fixed_gcs_physical_rms_v1'
FIXED_ENSEMBLE_POLICY = 'independent_fixed_gcs_contour_mixed_adaptive_v1'
_worker_checks = _worker_projector = _worker_cancel = _worker_progress = None


def validate_fit_mode(mode):
    if mode not in (JOINT_MODE, FIXED_GCS_MODE):
        raise ValueError('Choose joint or fixed_gcs fitting.')
    return mode


def _progress_snapshot(info):
    """Small immutable display record: no residual vectors or camera rasters."""
    result = {k: info[k] for k in ['member_id', 'status', 'member_evaluations', 'evaluation_budget',
        'elapsed_seconds', 'stage_index', 'stage_count', 'stage_name', 'pass_index', 'pass_count'] if k in info}
    best = info.get('best')
    if best is not None:
        result['best'] = copy.deepcopy({k: best[k] for k in ['parameters', 'deformation', 'scores', 'cost'] if k in best})
    return result


class _WorkerProgress:
    """Bounded, nonblocking reports; GUI speed never controls solver throughput."""
    def __init__(self, channel):
        self.channel, self.last, self.stage = channel, 0., None

    def __call__(self, info):
        now = time.monotonic()
        stage = (info.get('pass_index'), info.get('stage_index'), info.get('status'))
        if stage == self.stage and now-self.last < .5:
            return
        try:
            self.channel.put_nowait(_progress_snapshot(info))
        except (Full, OSError, ValueError):
            return
        self.last, self.stage = now, stage


def _verification(p, d, checks, projector):
    d.validate()
    validate_reference(p)
    density = verification_density(d.grid)
    if projector.density < density:
        projector = Projector(projector.images, projector.date, max(2048,projector.resolution), density)
    errors, ratios = scores_for(checks, projector(p, d))
    if not np.isfinite(ratios).all():
        raise ValueError('Nonfinite final outline error.')
    return dict(scores=score_rows(checks, errors), compatible=compatibility(checks, errors), objective=objective_name(checks),
                cost=float(np.mean(ratios**2)), resolution=projector.resolution, mesh_density=projector.density)


def fit_member(member_id, seed, checks, projector, budget, cpus=1, warm=None,
               previous=None, cancelled=None, progress=None, grid=FIT_GRID, fit_mode=JOINT_MODE):
    """A warm start supplies only displacements; this seed supplies the GCS."""
    grid = fit_grid(grid)
    fit_mode = validate_fit_mode(fit_mode)
    fit_gcs = fit_mode == JOINT_MODE
    started = time.monotonic()
    origin = copy_parameters(seed['parameters'])
    record = copy.deepcopy(previous) if previous is not None else dict(
        member_id=member_id, seed=copy.deepcopy(seed), starting_gcs=origin.copy(),
        parameters=origin.copy(), deformation=Deformation.identity(grid, ENSEMBLE_ANCHOR).to_dict(),
        total_evaluations=0, attempts=[], warm_start_member=None)
    def stopped():
        return cancelled is not None and cancelled.is_set()
    def report(info):
        if progress is not None:
            progress(dict(info, member_id=member_id,
                member_evaluations=record['total_evaluations']+info.get('evaluations', 0),
                evaluation_budget=budget, elapsed_seconds=record.get('elapsed_seconds', 0)+time.monotonic()-started))
    try:
        validate_reference(origin)
        if previous is not None and previous.get('fit_mode', JOINT_MODE) != fit_mode:
            raise ValueError('Previous member used a different fitting method.')
        record['fit_mode'] = fit_mode
        if previous is None and seed.get('initial_deformation') is not None:
            record['parameters'] = copy.deepcopy(seed.get('initial_parameters', origin))
            record['deformation'] = copy.deepcopy(seed['initial_deformation'])
            validate_reference(record['parameters'])
        if stopped():
            record.update(status='cancelled')
            record.setdefault('compatible', False)
            return record
        p = dict(record['parameters'])
        frozen = copy_parameters(seed.get('initial_parameters', origin))
        if not fit_gcs:
            validate_reference(frozen)
            if p != frozen:
                raise ValueError('Fixed-GCS member parameters differ from its starting reference.')
            record['fixed_gcs_parameters'] = frozen.copy()
        d = Deformation.from_dict(record['deformation'])
        if d.anchor_mode != ENSEMBLE_ANCHOR or d.grid != grid:
            raise ValueError('Member uses a different deformation grid or base constraint.')
        report(dict(status='initializing', stage_name='Choosing starting deformation',
                    best=dict(parameters=p, deformation=d.to_dict(), scores=[])))
        if 'initial_deformation' not in record and warm is not None:
            # Compare at this member's own GCS, not at the warm member's final GCS.
            candidate = Deformation.from_dict(warm['deformation'])
            if candidate.anchor_mode != ENSEMBLE_ANCHOR or candidate.grid != grid:
                raise ValueError('Transferred shape uses a different deformation grid or base constraint.')
            try:
                cold_score = _verification(origin, d, checks, projector)
            except (ValueError, FloatingPointError):
                cold_score = None
            try:
                warm_score = _verification(origin, candidate, checks, projector)
            except (ValueError, FloatingPointError):
                warm_score = None
            if warm_score is not None and (cold_score is None or warm_score['cost'] < cold_score['cost']):
                d = candidate
                record['warm_start_member'] = warm['member_id']
            record['initialization_scores'] = dict(identity=cold_score['cost'] if cold_score else None,
                                                   transferred=warm_score['cost'] if warm_score else None)
        record.setdefault('initial_parameters', p.copy())
        record.setdefault('initial_deformation', d.to_dict())
        remaining = budget-record['total_evaluations']
        # Minimize continuously until progress stalls or the remaining budget
        # ends. Passing an RMS limit is a quality label, not a stopping rule.
        allocations = [remaining]
        verification = None
        attempt_offset = len(record['attempts'])
        for index, allowance in enumerate(allocations):
            if allowance < 5 or stopped():
                break
            def fitting_progress(info):
                report(dict(info, status='fitting', pass_index=attempt_offset+index+1,
                            pass_count=attempt_offset+len(allocations)))
            options = {} if fit_gcs else dict(fit_gcs=False)
            if not fit_gcs and record['attempts']:
                state = record['attempts'][-1].get('refinement_state')
                if state is not None:
                    options['refinement_state'] = state
            fit = fit_joint_workflow(p, d, checks, projector, max_evaluations=allowance,
                                     cpus=cpus, cancelled=cancelled,
                                     progress=fitting_progress if progress is not None else None,
                                     **options)
            p, d = fit['parameters'], Deformation.from_dict(fit['deformation'])
            if fit_gcs:
                p, d = canonical_orientation(p, d)
            elif p != frozen:
                raise ValueError('Fixed-GCS solver changed a GCS parameter.')
            if d.anchor_mode != ENSEMBLE_ANCHOR or d.grid != grid:
                raise ValueError('Joint solver returned a different deformation grid or base constraint.')
            record['total_evaluations'] += fit['total_evaluations']
            record['attempts'].append(fit)
            record.update(parameters=p, deformation=d.to_dict())
            report(dict(status='verifying', stage_name='Independent fine RMS check',
                        best=dict(parameters=p, deformation=d.to_dict(), scores=[])))
            verification = _verification(p, d, checks, projector)
        if verification is None:
            verification = _verification(p, d, checks, projector)
        histories = [attempt.get('workflow_stages') for attempt in record['attempts']]
        if histories and all(stages is not None for stages in histories):
            record['joint_gradient_attempted'] = fit_gcs and any(
                stage.get('result', {}).get('settings', {}).get('iterations', 0) > 0
                for stages in histories for stage in stages)
        record.update(verification=verification, compatible=verification['compatible'],
            status='cancelled' if stopped() else 'finished',
            joint_parameters_changed=any(p[k] != origin[k] for k in PARAMETERS))
    except Exception as error:
        record.update(status='failed', compatible=False, verification=None, error=type(error).__name__+': '+str(error))
    record['elapsed_seconds'] = record.get('elapsed_seconds', 0)+time.monotonic()-started
    return record


def _init_member_worker(settings, cancel, progress_channel=None):
    from . import deform_batch
    deform_batch._init_candidate_worker(settings)
    global _worker_checks, _worker_projector, _worker_cancel, _worker_progress
    _worker_checks = deform_batch._worker_problem.checks
    _worker_projector = deform_batch._worker_problem.projector
    _worker_cancel = cancel
    _worker_progress = _WorkerProgress(progress_channel) if progress_channel is not None else None
    if progress_channel is not None:
        # Losing a last provisional update is safe; blocking worker exit on a
        # display queue after cancellation or a parent failure is not.
        progress_channel.cancel_join_thread()


def _fit_member_worker(args):
    member_id, seed, budget, warm, previous, grid, fit_mode = args
    return fit_member(member_id, seed, _worker_checks, _worker_projector, budget,
                      warm=warm, previous=previous, cancelled=_worker_cancel, progress=_worker_progress, grid=grid,
                      fit_mode=fit_mode)


def _geometry_summary(records):
    shapes, ids = [], []
    for row in records:
        if row.get('verification') is None:
            continue
        p = row['parameters']
        d = Deformation.from_dict(row['deformation'])
        q = reference_mesh(p, 4, 8, 16)
        shapes.append(d.evaluate(q, reference_scale(p)) @ native_to_hgs(p).T)
        ids.append(row['member_id'])
    pairs = []
    for i, points in enumerate(shapes):
        for j in range(i):
            error = float(np.sqrt(np.mean(np.sum((points-shapes[j])**2, axis=1))))
            if error < .001:
                pairs.append(dict(members=[ids[j], ids[i]], rms_rsun=error))
    return dict(checked_members=len(shapes), near_duplicate_threshold_rsun=.001,
                near_duplicate_pairs=pairs,
                metric='RMS separation of corresponding HGS surface vertices; not a confidence measure.')


def fit_ensemble(seeds, checks, projector, inputs, output, budget=TESTED_BUDGET,
                 cpus=1, source=None, resume=None, cancelled=None, progress=None, grid=FIT_GRID, fit_mode=JOINT_MODE):
    """Fit every seed and retain incompatible, failed and interrupted members."""
    started = time.monotonic()
    grid = fit_grid(grid)
    fit_mode = validate_fit_mode(fit_mode)
    previous_elapsed = float((resume or {}).get('elapsed_seconds', 0))
    if not seeds:
        raise ValueError('Generate or load a nonempty GCS ensemble first.')
    if len({model_kind(seed['parameters']) for seed in seeds}) != 1:
        raise ValueError('An ensemble must contain a single reference model.')
    if is_cone(seeds[0]['parameters']) and fit_mode == JOINT_MODE:
        raise ValueError('Cone deformation keeps reference parameters fixed. Use fit_mode="fixed_gcs" (the shared fixed-reference backend).')
    # A manifest is a scientific snapshot. Later GUI edits or public-caller
    # mutations must not rewrite its target while retaining an old fingerprint.
    seeds, inputs = copy.deepcopy(seeds), copy.deepcopy(inputs)
    for name, value, minimum in [('budget', budget, 5), ('CPU count', cpus, 1)]:
        if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
            raise ValueError('Use an integer '+name+' of at least '+str(minimum)+'.')
    validate_checks(checks)
    dense = Projector(projector.images, projector.date, max(2048, projector.resolution), verification_density(grid))
    capacity = min(int(cpus), available_cpus())
    contract = dict(seeds=seeds, inputs=inputs, evaluation_budget_per_member=int(budget),
                    policy=((MINIMIZE_POLICY if fit_mode == JOINT_MODE else FIXED_MINIMIZE_POLICY)
                            if objective_name(checks) == 'mean_squared_rms_rsun' else
                            (ENSEMBLE_POLICY if fit_mode == JOINT_MODE else FIXED_ENSEMBLE_POLICY)),
                    deformation_certificate=CERTIFICATE_METHOD,
                    deformation_grid=list(grid), deformation_anchor=ENSEMBLE_ANCHOR)
    if fit_mode == FIXED_GCS_MODE:
        contract['refinement_workflow'] = FIXED_WORKFLOW
    fingerprint = signature(contract)
    output = Path(output)
    if resume is not None:
        if resume.get('fit_mode', JOINT_MODE) != fit_mode:
            raise ValueError('Checkpoint fitting method differs. Start a new run or restore its fitting method.')
        if fit_mode == FIXED_GCS_MODE and resume.get('refinement_workflow') != FIXED_WORKFLOW:
            raise ValueError('Checkpoint used an earlier deformation workflow. Start a new run using the saved seeds.')
        if resume.get('deformation_certificate') != CERTIFICATE_METHOD:
            raise ValueError('Checkpoint deformation certificate differs from this solver. '
                             'Start a new run using the saved GCS seeds.')
        if resume.get('deformation_grid') != list(grid) or resume.get('deformation_anchor') != ENSEMBLE_ANCHOR:
            raise ValueError('Checkpoint deformation grid or base constraint differs from this solver. '
                             'Start a new run using the saved GCS seeds.')
        if resume.get('format') != FORMAT or resume.get('input_signature') != fingerprint:
            raise ValueError('Checkpoint seeds, observations, RMS limits or per-member budget do not match.')
        result = copy.deepcopy(resume)
    else:
        if (output/'ensemble.json').exists():
            raise ValueError('An ensemble already exists here. Resume it or choose a new output directory.')
        result = dict(format=FORMAT, input_signature=fingerprint, fit_mode=fit_mode, **contract, source=copy.deepcopy(source or {}),
            members=[], representative_member=0, status='running',
            interpretation=('One joint optimum per proposal-dependent GCS seed. ' if fit_mode == JOINT_MODE else
                            'One deformation optimum per GCS seed with its starting GCS parameters fixed. ')+
                           'Not posterior samples or calibrated confidence intervals.')
    members = {row['member_id']: row for row in result['members']}
    live, running, last_report = {}, set(), [0.]
    if any(not isinstance(i, int) or not 0 <= i < len(seeds) for i in members):
        raise ValueError('Invalid checkpoint member IDs.')
    for i, row in members.items():
        if signature(row['seed']) != signature(seeds[i]) or row['total_evaluations'] > budget:
            raise ValueError('Checkpoint member does not match its seed or budget.')
        if row['status'] != 'failed':
            validate_reference(row['parameters'])
            if fit_mode == FIXED_GCS_MODE:
                frozen = seeds[i].get('initial_parameters', seeds[i]['parameters'])
                if row['parameters'] != frozen:
                    raise ValueError('Fixed-GCS checkpoint parameters differ from their starting reference.')
        saved_shape = Deformation.from_dict(row['deformation'])
        if saved_shape.anchor_mode != ENSEMBLE_ANCHOR or saved_shape.grid != grid:
            raise ValueError('Checkpoint member has a different deformation grid or base constraint.')
    def stopped():
        return cancelled is not None and cancelled.is_set()
    def complete(i):
        return i in members and (members[i]['status'] in ('finished', 'failed') or
                                 members[i]['total_evaluations'] >= budget)
    def notify(row=None, force=False):
        if progress is None:
            return
        now = time.monotonic()
        if not force and now-last_report[0] < .25:
            return
        last_report[0] = now
        evaluations = sum(r['total_evaluations'] for i, r in members.items() if i not in running)
        evaluations += sum(live.get(i, {}).get('member_evaluations',
                           members.get(i, {}).get('total_evaluations', 0)) for i in running)
        progress(dict(phase='deformation', completed=result['completed_members'], target=len(seeds),
            compatible=result['compatible_members'], member=row, evaluations=evaluations,
            finalized_evaluations=result['total_evaluations'], active_members=sorted(running),
            members_live=list(live.values()), elapsed_seconds=previous_elapsed+now-started))
    def member_progress(info):
        i = info['member_id']
        if i in running:
            live[i] = _progress_snapshot(info)
            notify()
    def checkpoint(row=None):
        if row is not None:
            members[row['member_id']] = row
            live.pop(row['member_id'], None)
            running.discard(row['member_id'])
        result['members'] = [members[i] for i in sorted(members)]
        result['completed_members'] = sum(complete(i) for i in range(len(seeds)))
        result['compatible_members'] = sum(bool(r.get('compatible')) and r.get('verification') is not None for r in members.values())
        result['total_evaluations'] = sum(r['total_evaluations'] for r in members.values())
        result['cpu_workers'] = capacity
        result['elapsed_seconds'] = previous_elapsed+time.monotonic()-started
        result['status'] = 'cancelled' if stopped() else 'completed' if result['completed_members'] == len(seeds) else 'running'
        write_json(output/'ensemble.json', result)
        notify(row, force=True)
    checkpoint()
    if not complete(0) and not stopped():
        running.add(0)
        notify(force=True)
        checkpoint(fit_member(0, seeds[0], checks, dense, budget, cpus=capacity,
            previous=members.get(0), cancelled=cancelled, progress=member_progress, grid=grid, fit_mode=fit_mode))
    first = members.get(0)
    warm = first if first and first.get('verification') is not None and first.get('status') == 'finished' else None
    pending_ids = [i for i in range(1, len(seeds)) if not complete(i)]
    if capacity == 1:
        for i in pending_ids:
            if stopped():
                break
            running.add(i)
            notify(force=True)
            checkpoint(fit_member(i, seeds[i], checks, dense, budget, warm=warm,
                                  previous=members.get(i), cancelled=cancelled, progress=member_progress, grid=grid,
                                  fit_mode=fit_mode))
    elif pending_ids and not stopped():
        from .deform_batch import DeformationProblem
        context = multiprocessing.get_context('spawn')
        event = context.Event()
        channel = context.Queue(maxsize=4*capacity) if progress is not None else None
        def drain_progress():
            if channel is None:
                return
            while True:
                try:
                    member_progress(channel.get_nowait())
                except Empty:
                    break
        # Only WCS, image sizes and prepared outline samples cross into workers.
        valid_reference = None
        for seed in seeds:
            try:
                validate_reference(seed['parameters'])
                valid_reference = seed['parameters']
                break
            except ValueError:
                pass
        if valid_reference is None:
            if channel is not None:
                channel.close()
                channel.join_thread()
            for i in pending_ids:
                if stopped():
                    break
                checkpoint(fit_member(i, seeds[i], checks, dense, budget, cancelled=cancelled, grid=grid, fit_mode=fit_mode))
            result['geometry_summary'] = _geometry_summary(result['members'])
            checkpoint()
            write_member_csv(output/'members.csv', result)
            return result
        settings = DeformationProblem(valid_reference, Deformation.identity(grid, ENSEMBLE_ANCHOR), checks, dense).worker_inputs()
        pool = ProcessPoolExecutor(max_workers=min(capacity, len(pending_ids)),
            mp_context=context, initializer=_init_member_worker, initargs=(settings, event, channel))
        inflight, cursor, last_active = {}, 0, None
        try:
            while inflight or (cursor < len(pending_ids) and not stopped()):
                if stopped():
                    event.set()
                while not stopped() and cursor < len(pending_ids) and len(inflight) < capacity:
                    i = pending_ids[cursor]
                    cursor += 1
                    future = pool.submit(_fit_member_worker, (i, seeds[i], budget, warm, members.get(i), grid, fit_mode))
                    inflight[future] = i
                    running.add(i)
                if not inflight:
                    break
                active = tuple(sorted(inflight.values()))
                if active != last_active and progress is not None:
                    notify(force=True)
                    last_active = active
                drain_progress()
                notify()
                done, _ = wait(inflight, timeout=.1, return_when=FIRST_COMPLETED)
                drain_progress()
                for future in sorted(done, key=lambda f: inflight[f]):
                    i = inflight.pop(future)
                    try:
                        row = future.result()
                    except Exception:
                        # The last durable checkpoint remains resumable after a pool failure.
                        event.set()
                        raise
                    checkpoint(row)
        finally:
            if stopped():
                event.set()
            pool.shutdown(wait=True)
            drain_progress()
            if channel is not None:
                channel.close()
                channel.join_thread()
    result['geometry_summary'] = _geometry_summary(result['members'])
    checkpoint()
    write_member_csv(output/'members.csv', result)
    return result


def write_member_csv(path, result):
    fields = ['member_id', 'status', 'compatible', 'total_evaluations', 'warm_start_member']
    columns = CONE_PARAMETERS if is_cone(result['seeds'][0]['parameters']) else PARAMETERS
    fields += [prefix+k for prefix in ['seed_', 'final_'] for k in columns]
    components = [(str(view), str(tier)) for view, tiers in result['inputs']['tier_outlines'].items()
                  for tier, arcs in tiers.items() if any(len(arc) for arc in arcs)]
    for view, tier in components:
        fields += ['rms_v{}_t{}'.format(view, tier)]
        if result.get('policy') not in (MINIMIZE_POLICY, FIXED_MINIMIZE_POLICY):
            fields += ['allowed_v{}_t{}'.format(view, tier)]
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in result['members']:
            data = {k: row.get(k) for k in fields[:5]}
            data.update({'seed_'+k: row['starting_gcs'][k] for k in columns})
            data.update({'final_'+k: row['parameters'][k] for k in columns})
            for score in (row.get('verification') or {}).get('scores', []):
                suffix = 'v{}_t{}'.format(score['view'], score['tier'])
                data['rms_'+suffix] = score['rms_rsun']
                if 'tolerance_rsun' in score:
                    data['allowed_'+suffix] = score['tolerance_rsun']
            writer.writerow(data)


def export_ensemble(folder, result, magnetic_inputs=None, *, include_shapes=True,
                    include_magnetic=False, cancelled=None, progress=None):
    """Export checked members; geometry-only remains the default for callers."""
    from .volume_export import export_records
    if not include_shapes and not include_magnetic:
        raise ValueError('Choose shapes, magnetic fields, or both.')
    if include_magnetic:
        from .magnetic_field import MagneticInputs
        if magnetic_inputs is None:
            raise ValueError('Set magnetic values in Event setup before exporting magnetic fields.')
        MagneticInputs.from_dict(magnetic_inputs)
    folder = Path(folder)
    write_json(folder/'ensemble.json', result)
    write_member_csv(folder/'members.csv', result)
    source = result.get('source', {})
    includes_seed = source.get('includes_manual_seed') or source.get('manual_seed')
    records = []
    for row in result['members']:
        if row.get('verification') is None:
            continue
        provenance = dict(result['inputs'], starting_gcs=row['starting_gcs'], member_id=row['member_id'],
                          seed=row['seed'] if 'seed' in row else result['seeds'][row['member_id']], magnetic_inputs=magnetic_inputs)
        records.append(dict(member_id=row['member_id'],
            member_number=row['member_id'] if includes_seed else row['member_id']+1, parameters=row['parameters'],
            deformation=row['deformation'], provenance=provenance,
            fit=dict(row['verification'], optimizer_result=row)))
    export_records(folder, records, result['inputs']['date'], include_shapes=include_shapes,
        include_magnetic=include_magnetic, magnetic_inputs=magnetic_inputs,
        cancelled=cancelled, progress=progress)
    return folder/'ensemble.json'
