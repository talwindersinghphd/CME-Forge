"""Automatic coarse-to-fine deformation at fixed reference parameters."""
from numbers import Integral

import numpy as np
from threadpoolctl import threadpool_limits

from .constrained_step import certificate_steps
from .contour_model import linearize
from .deformation import Deformation, control_count, fit_grid, SAFETY_LIMIT
from .deform_fit import (CancelledFit, Projector, compatibility, objective_name,
                         score_rows, scores_for, verification_density)

FIXED_WORKFLOW = 'fixed_reference_coarse_to_fine_certificate_v1'


def refinement_grids(target):
    """Nested grids, preserving explicit axis order and the final requested grid."""
    target = fit_grid(target)
    grid = tuple(min(n, 6) for n in target)
    grids = [grid]
    while grid != target:
        grid = tuple(min(n, max(a+1, round(a*1.7))) for a, n in zip(grid, target))
        grids.append(grid)
    return grids


def _public(record):
    return {k: v for k, v in record.items() if k not in ('residual', '_boundaries')}


def fit_certificate_contour(parameters, deformation, checks, projector, max_evaluations,
                            cpus=1, cancelled=None, progress=None):
    """The certificate-aware Seed refinement, with a strict shared trial budget."""
    from .deform_batch import DeformationProblem
    from .joint_fit import JointProblem, JointEvaluator

    if (not isinstance(max_evaluations, Integral) or isinstance(max_evaluations, bool)
            or max_evaluations < 1):
        raise ValueError('Use a positive integer evaluation budget.')
    bound = max(1., float(np.max(np.abs(deformation.vector())))+.02)
    base = DeformationProblem(parameters, deformation, checks, projector,
                              magnitude=0, smoothness=0, displacement_bound=bound)
    problem = JointProblem(base, fit_gcs=False)
    center = problem.initial.copy()
    best = None
    count = invalid = iterations = accepted = stale = 0
    trust = .08
    history, models = [], []
    status, reason = 'evaluation_limit', 'evaluation_limit'

    def stopped():
        return cancelled is not None and cancelled.is_set()

    def report(phase):
        if progress is not None:
            progress(dict(phase=phase, evaluations=count, best=_public(best) if best else None,
                          iterations=iterations, cpu_workers=evaluator.cpu_workers))

    def remember(x, record):
        nonlocal best, center, count, invalid
        count += 1
        if record is None:
            invalid += 1
        elif best is None or record['cost'] < best['cost']:
            best, center = record, x.copy()
            history.append(dict(evaluation=count, cost=record['cost']))

    with JointEvaluator(problem, cpus) as evaluator, threadpool_limits(limits=1):
        if not stopped():
            remember(center, problem.evaluate(center))
        if best is None and not stopped():
            raise ValueError('Initial shape has no valid projection.')
        while not stopped() and count < max_evaluations:
            if best['cost'] == 0:
                status, reason = 'completed', 'zero_rms'
                break
            iterations += 1
            origin, incumbent = center.copy(), best
            current = Deformation.from_dict(incumbent['deformation'])
            report('Calculating outline response')
            try:
                local = linearize(parameters, current, checks, projector, fit_gcs=False)
                r, J = local['residual'], local['jacobian'][:, :problem.n]
                report('Refining constrained deformation')
                for vector in certificate_steps(r, J, current, trust, cancelled,
                                                 coefficient_bound=problem.coefficient_bound):
                    proposals = []
                    for alpha in (1., .5, .25):
                        x = origin.copy()
                        x[:problem.n] += alpha*(vector-origin[:problem.n])
                        x = np.clip(x, problem.lower, problem.upper)
                        trial = deformation.with_vector(x[:problem.n])
                        value = trial.derivative_bound
                        if value >= SAFETY_LIMIT-.00001:
                            x[:problem.n] *= (SAFETY_LIMIT-.00002)/value
                        proposals.append(x)
                    for x, record in evaluator.evaluate(proposals[:max_evaluations-count], cancelled):
                        remember(x, record)
                    report('Scoring refined shapes')
                    if stopped() or count >= max_evaluations:
                        break
            except (CancelledFit, InterruptedError):
                break
            except (ValueError, FloatingPointError) as error:
                status, reason = 'optimizer_stopped', 'linearization_failed'
                models.append(dict(iteration=iterations, error=str(error)))
                break
            gain = (incumbent['cost']-best['cost'])/max(incumbent['cost'], 1e-30)
            improved = best['cost'] < incumbent['cost']
            accepted += int(improved)
            models.append(dict(iteration=iterations, evaluations=count, cost=best['cost'],
                               trust_radius=trust, accepted=bool(improved), relative_cost_improvement=float(gain)))
            if gain < 1e-5:
                stale += 1
                trust *= .5
            else:
                stale = 0
                trust = min(.15, trust*1.2)
            if stale >= 4:
                status, reason = 'completed', 'rms_stagnation'
                break
        if stopped():
            status, reason = 'cancelled', 'cancelled'
        if best is None:
            best = dict(parameters=dict(parameters), deformation=deformation.to_dict(),
                        cost=None, scores=[], compatible=None)
        report('Finished')
        return dict(_public(best), status=status, stop_reason=reason, stage='deform',
                    optimizer='certificate_gradient_contour', objective=objective_name(checks),
                    total_evaluations=count, exact_evaluations=count, derivative_evaluations=0,
                    invalid_evaluations=invalid, history=history, local_models=models,
                    cpu_workers=evaluator.cpu_workers, worker_processes_used=len(evaluator.pids),
                    settings=dict(joint=False, iterations=iterations, accepted_iterations=accepted,
                                  coefficient_bound=problem.coefficient_bound,
                                  acceptance='exact_raster_and_volume_certificate',
                                  feasibility='certificate_gradient_refinement_and_exact_projection',
                                  relative_cost_tolerance=1e-5, stagnation_window=4,
                                  final_trust_radius=trust))


def fit_coarse_to_fine(parameters, deformation, checks, projector, max_evaluations=1000,
                       cpus=1, cancelled=None, progress=None, refinement_state=None):
    """Refine every fixed-reference shape under one budget, preserving incumbents.

    Cancelled results retain their best shape on the target grid and the current
    stage separately. Resuming therefore continues a coarse stage without
    approximating a previously saved fine deformation.
    """
    if (not isinstance(max_evaluations, Integral) or isinstance(max_evaluations, bool)
            or max_evaluations < 1):
        raise ValueError('Use a positive integer evaluation budget.')
    deformation.validate()
    target = fit_grid(deformation.grid)
    grids = refinement_grids(target)
    dense = Projector(projector.images, projector.date, max(2048, projector.resolution), 2)
    verifier = Projector(projector.images, projector.date, max(2048, projector.resolution),
                         max(projector.density, verification_density(target)))
    def checked(model):
        model.validate()
        errors, ratios = scores_for(checks, verifier(parameters, model))
        if not np.isfinite(ratios).all():
            raise ValueError('Nonfinite final outline error.')
        return dict(parameters=dict(parameters), deformation=model.to_dict(),
                    cost=float(np.mean(ratios**2)), scores=score_rows(checks, errors),
                    compatible=compatibility(checks, errors))
    def stopped():
        return cancelled is not None and cancelled.is_set()

    original = checked(deformation)
    incumbent = original
    chain = Deformation.identity(grids[0], deformation.anchor_mode)
    next_stage = 0
    if refinement_state is not None:
        if (refinement_state.get('workflow') != FIXED_WORKFLOW or
                refinement_state.get('target_grid') != list(target)):
            raise ValueError('Saved refinement stages use a different workflow or target grid.')
        next_stage = refinement_state['stage_index']
        if (not isinstance(next_stage, int) or isinstance(next_stage, bool)
                or not 0 <= next_stage <= len(grids)):
            raise ValueError('Invalid saved refinement stage.')
        chain = Deformation.from_dict(refinement_state['deformation'])
        if chain.anchor_mode != deformation.anchor_mode or any(a>b for a,b in zip(chain.grid,target)):
            raise ValueError('Saved refinement stage cannot preserve the target deformation.')
    stages, history = [], [dict(evaluation=0, cost=incumbent['cost'])]
    used = 0
    status, reason = 'completed', 'rms_stagnation'
    for index in range(next_stage, len(grids)):
        if stopped() or used >= max_evaluations:
            break
        grid = grids[index]
        chain = chain.elevated(grid)
        # A retained fine map competes as soon as its degrees fit this stage.
        retained = Deformation.from_dict(incumbent['deformation'])
        if all(a<=b for a,b in zip(retained.grid,grid)):
            retained_score, chain_score = incumbent, checked(chain)
            if retained_score['cost'] <= chain_score['cost']:
                chain = retained.elevated(grid)
        allowance = max(1, (max_evaluations-used)//(len(grids)-index))
        label = ('Coarse fit' if index == 0 and len(grids)>1 else 'Fine refinement')
        label += ' ({} controls)'.format(control_count(grid))
        offset = used
        def report(info):
            if progress is not None:
                progress(dict(info, evaluations=offset+info.get('evaluations',0),
                              evaluation_budget=int(max_evaluations), stage_index=index+1,
                              stage_count=len(grids), stage_name=label,
                              objective=objective_name(checks)))
        result = fit_certificate_contour(parameters, chain, checks, dense, allowance,
                                         cpus, cancelled, report)
        used += result['total_evaluations']
        if result['parameters'] != parameters:
            raise ValueError('Fixed-reference refinement changed a reference parameter.')
        chain = Deformation.from_dict(result['deformation'])
        verification = checked(chain)
        if verification['cost'] < incumbent['cost']:
            incumbent = verification
            history.append(dict(evaluation=used,cost=incumbent['cost']))
        stages.append(dict(name=label, grid=list(grid), budget=allowance, result=result,
                           verification={k:v for k,v in verification.items()
                                         if k not in ('parameters','deformation')}))
        next_stage = index if result['status'] == 'cancelled' else index+1
        if result['status'] == 'cancelled' or stopped():
            break
    if stopped() or (stages and stages[-1]['result']['status'] == 'cancelled'):
        status, reason = 'cancelled', 'cancelled'
    elif next_stage < len(grids):
        status, reason = 'evaluation_limit', 'evaluation_limit'
    elif stages:
        status, reason = stages[-1]['result']['status'], stages[-1]['result']['stop_reason']
    model = Deformation.from_dict(incumbent['deformation']).elevated(target)
    final = checked(model)
    # Degree elevation is exact mathematically, but final rasterization can
    # change at a pixel boundary through roundoff. Protect the saved incumbent
    # using the actual final-grid score as well as the per-stage comparisons.
    if final['cost'] > original['cost']:
        final = original
        history = history[:1]
    return dict(final, stage='deform', optimizer='coarse_to_fine_certificate_contour',
                status=status, stop_reason=reason, total_evaluations=used,
                message=('Cancelled; the best checked shape and current stage are retained.' if status == 'cancelled'
                         else 'Automatic coarse-to-fine refinement finished; best checked shape retained.'),
                exact_evaluations=used, derivative_evaluations=0,
                starting_gcs=dict(parameters), requested_cpus=cpus, parallelism='candidate_batches',
                objective=objective_name(checks), history=history, workflow_stages=stages,
                verification=dict({k:v for k,v in final.items() if k not in ('parameters','deformation')},
                                  resolution=verifier.resolution, mesh_density=verifier.density),
                refinement_state=dict(workflow=FIXED_WORKFLOW,target_grid=list(target),
                                      stage_index=next_stage,deformation=chain.to_dict()),
                settings=dict(workflow=FIXED_WORKFLOW, evaluation_budget=int(max_evaluations),
                              initial_grid=list(target), refinement_grids=[list(g) for g in grids],
                              resolution=dense.resolution, joint_mesh_density=dense.density,
                              smoothness=0, magnitude=0, joint=False,
                              acceptance='independent_fine_raster_and_volume_certificate'))
