"""Budgeted joint trust-region steps from source-aware outline derivatives.

Only complete, certified shapes scored with the original raster objective can
be retained. The local contour model proposes moves; it never certifies a fit.
"""

from .shape_models import row_parameters
from numbers import Integral
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .contour_model import linearize, GCS_MESH_PROBES
from .deformation import Deformation, validate_reference
from .deform_fit import objective_name, CancelledFit
from .linear_step import DAMPING, local_steps

RMS_RELATIVE_TOLERANCE = 1e-4
STAGNATION_WINDOW = 4


def fit_joint_contour(parameters, deformation, checks, projector, cpus=1,
                      max_evaluations=1000, cancelled=None, progress=None, fit_gcs=True):
    from . import deform_batch
    from .joint_fit import JointProblem, JointEvaluator

    if (not isinstance(max_evaluations, Integral) or isinstance(max_evaluations, bool)
            or max_evaluations < 1):
        raise ValueError('Use a positive integer evaluation budget.')
    base = deform_batch.DeformationProblem(parameters, deformation, checks, projector,
        magnitude=0, smoothness=0,
        displacement_bound=max(.5, float(np.max(np.abs(deformation.vector())))+.02))
    problem = JointProblem(base, fit_gcs=fit_gcs)
    probe_budget = GCS_MESH_PROBES if fit_gcs else 0
    best, best_x = None, problem.initial.copy()
    count = exact_count = derivative_count = invalid = iterations = 0
    accepted = linearizations = reused_models = factorizations = precision_fallbacks = 0
    constrained_refinements = 0
    cached_x = cached_local = cached_steps = None
    history, model_history = [], []
    trust, stale, last_report = .04, 0, 0.
    rms_history = []
    status, message = 'evaluation_limit', 'Evaluation budget reached; best exact-scored shape retained.'
    stop_reason = 'evaluation_limit'

    def stopped():
        return cancelled is not None and cancelled.is_set()

    with JointEvaluator(problem, cpus) as evaluator, threadpool_limits(limits=1):
        def report(force=False, phase='Scoring shapes'):
            nonlocal last_report
            now = time.monotonic()
            if progress is not None and (force or now-last_report > .8):
                public = {k: v for k, v in best.items() if k not in ('residual', '_boundaries')} if best else None
                progress(dict(evaluations=count, best=public, cpu_workers=evaluator.cpu_workers,
                              phase=phase, iterations=iterations,
                              exact_evaluations=exact_count, derivative_evaluations=derivative_count))
                last_report = now

        def remember(x, record):
            nonlocal best, best_x, count, exact_count, invalid
            count += 1
            exact_count += 1
            if record is None:
                invalid += 1
            elif best is None or record['cost'] < best['cost']:
                best, best_x = record, x.copy()
                # The score is always from a complete rasterized valid volume.
                history.append(dict(evaluation=count, cost=record['cost']))
                report()
                return True
            report()
            return False

        def feasible(candidate, center):
            """Return the actual feasible candidate that will receive the full score.

            The certificate is homogeneous in the controls. Explicit radial
            projection avoids being stuck against its boundary; unlike hidden
            scorer clipping, the returned optimization vector matches the map.
            """
            candidate = np.clip(candidate, problem.lower, problem.upper)
            for _ in range(10):
                try:
                    p = row_parameters(problem.origin+problem.scales*candidate[problem.n:], parameters)
                    validate_reference(p)
                    d = deformation.with_vector(candidate[:problem.n])
                    bound = d.derivative_bound
                    if bound >= .84999:
                        candidate = candidate.copy()
                        candidate[:problem.n] *= .84998/bound
                        d = deformation.with_vector(candidate[:problem.n])
                        d.validate()
                    return candidate
                except (ValueError, FloatingPointError):
                    pass
                candidate = .5*(center+candidate)
            return None

        if not stopped():
            remember(best_x, problem.evaluate(best_x))
        if best is None and not stopped():
            raise ValueError('Initial joint shape has no valid projection.')
        # Four parameter-only mesh probes complete the GCS columns. Count
        # these in the trial budget as well as exact raster evaluations. The
        # three Cartesian camera derivatives are not candidate shape trials.
        while not stopped() and count < max_evaluations:
            if best['cost'] == 0:
                status, stop_reason = 'completed', 'zero_rms'
                message = 'The exact outline RMS objective is zero.'
                break
            center, incumbent = best_x.copy(), best
            reused = cached_x is not None and np.array_equal(center, cached_x)
            if not reused and count+probe_budget+1 > max_evaluations:
                break
            iterations += 1
            if reused:
                local = cached_local
                reused_models += 1
                report(True, 'Reusing outline response')
            else:
                report(True, 'Calculating outline response')
                try:
                    current = Deformation.from_dict(incumbent['deformation'])
                    options = {} if fit_gcs else dict(fit_gcs=False)
                    local = linearize(incumbent['parameters'], current, checks, projector,
                                      boundaries=incumbent.get('_boundaries'),
                                      cancelled=cancelled, scales=problem.scales, **options)
                except (InterruptedError, CancelledFit) as error:
                    probes = int(getattr(error, 'gcs_mesh_probes', 0))
                    count += probes
                    derivative_count += probes
                    break
                except (ValueError, FloatingPointError) as error:
                    probes = int(getattr(error, 'gcs_mesh_probes', 0))
                    count += probes
                    derivative_count += probes
                    status = 'optimizer_stopped'
                    stop_reason = 'linearization_failed'
                    message = 'No reliable visible-outline derivative: '+str(error)
                    break
                probes = int(local.get('metadata', {}).get('gcs_mesh_probes', probe_budget))
                if not 0 <= probes <= probe_budget:
                    raise ValueError('Local derivative exceeded the reserved probe allowance.')
                count += probes
                derivative_count += probes
                linearizations += 1
                cached_x, cached_local = center.copy(), local
                r, J = np.asarray(local['residual']), np.asarray(local['jacobian'])
                if (J.ndim != 2 or J.shape != (len(r), len(center)) or
                        not np.isfinite(J).all() or not np.isfinite(r).all()):
                    raise ValueError('Invalid local outline Jacobian.')
                try:
                    r, J, cached_steps, precision = local_steps(r, J)
                except ValueError as error:
                    status, stop_reason = 'optimizer_stopped', 'linear_solve_failed'
                    message = str(error)
                    break
                factorizations += 1
                precision_fallbacks += int(precision != 'float32')
                cached_local = local = dict(local, residual=r, jacobian=J)
            report(True, 'Testing joint adjustments' if fit_gcs else 'Testing deformation adjustments')
            if stopped():
                break
            r, J = np.asarray(local['residual']), np.asarray(local['jacobian'])
            if (J.ndim != 2 or J.shape != (len(r), len(center)) or
                    not np.isfinite(J).all() or not np.isfinite(r).all()):
                raise ValueError('Invalid local outline Jacobian.')
            if not cached_steps:
                status, stop_reason = 'completed', 'no_measurable_response'
                message = 'No measurable local outline response.'
                break
            deltas = []
            for delta in cached_steps:
                ratio = max(1., float(np.max(np.abs(delta[:problem.n])))/trust,
                            float(np.max(np.abs(delta[problem.n:])))/(2.5*trust))
                deltas.append(delta/ratio)
            seen, scored, selected_alpha = set(), 0, None
            # Fill one eight-candidate batch. Check quarter steps when the best
            # move is shorter or progress is small; omit them during clear
            # full-step progress. Near stagnation, test the full scale range.
            for scales in [(1., .5), (.25,)]:
                proposals = []
                alphas = {}
                for alpha in scales:
                    for delta in deltas:
                        candidate = feasible(center+alpha*delta, center)
                        if candidate is None or np.max(np.abs(candidate-center)) < 1e-12:
                            continue
                        key = tuple(candidate)
                        if key not in seen:
                            seen.add(key)
                            proposals.append(candidate)
                            alphas[key] = alpha
                proposals = proposals[:max_evaluations-count]
                for x, record in evaluator.evaluate(proposals, cancelled):
                    if remember(x, record):
                        selected_alpha = alphas[tuple(x)]
                    scored += 1
                gain = (np.sqrt(incumbent['cost'])-np.sqrt(best['cost']))/max(np.sqrt(incumbent['cost']), 1e-30)
                if stopped() or (selected_alpha == 1. and gain >= .01):
                    break
                if count >= max_evaluations:
                    break
            # On strongly deformed fixed-GCS shapes the certificate can bind
            # before the outlines fit. Refine the local step with that bound
            # included, instead of repeatedly shrinking the entire candidate.
            gain = (np.sqrt(incumbent['cost'])-np.sqrt(best['cost']))/max(np.sqrt(incumbent['cost']), 1e-30)
            if (not fit_gcs and gain < .01 and count < max_evaluations and not stopped()
                    and current.derivative_bound >= .8):
                from .constrained_step import certificate_steps
                constrained_refinements += 1
                report(True, 'Refining constrained deformation')
                try:
                    for vector in certificate_steps(r, J[:, :problem.n], current, trust, cancelled):
                        proposals = []
                        for alpha in (1., .5, .25):
                            raw = center.copy()
                            raw[:problem.n] += alpha*(vector-center[:problem.n])
                            candidate = feasible(raw, center)
                            if candidate is None or np.max(np.abs(candidate-center)) < 1e-12:
                                continue
                            key = tuple(candidate)
                            if key not in seen:
                                seen.add(key)
                                proposals.append(candidate)
                        proposals = proposals[:max_evaluations-count]
                        for x, record in evaluator.evaluate(proposals, cancelled):
                            if remember(x, record):
                                selected_alpha = None
                            scored += 1
                        if stopped() or count >= max_evaluations:
                            break
                except (InterruptedError, CancelledFit):
                    break
            improved = best['cost'] < incumbent['cost']
            old_rms, new_rms = np.sqrt(incumbent['cost']), np.sqrt(best['cost'])
            relative = (old_rms-new_rms)/max(old_rms, 1e-30)
            if not rms_history:
                rms_history.append(float(old_rms))
            rms_history.append(float(new_rms))
            model_history.append(dict(iteration=iterations, evaluations=count,
                cost=best['cost'], trust_radius=trust, accepted=bool(improved), model_reused=bool(reused),
                exact_trials=scored, accepted_step_scale=selected_alpha if improved else None,
                relative_rms_improvement=float(relative),
                derivative=local.get('metadata', {})))
            if improved:
                accepted += 1
                stale = 0
                trust = min(.08, trust*1.25)
            else:
                stale += 1
                trust *= .5
            stagnant = (len(rms_history) > STAGNATION_WINDOW and
                        (rms_history[-STAGNATION_WINDOW-1]-new_rms) <=
                        RMS_RELATIVE_TOLERANCE*max(rms_history[-STAGNATION_WINDOW-1], 1e-30))
            if stale >= STAGNATION_WINDOW or stagnant or trust < .001:
                status = 'completed'
                stop_reason = 'step_tolerance' if trust < .001 else 'rms_stagnation'
                message = 'Local joint refinement stopped improving the exact outline score.'
                break
        if stopped():
            stop_reason = 'cancelled'
            status, message = 'cancelled', 'Cancelled; completed exact-scored candidates retained.'
        if best is None:
            best = dict(parameters=dict(parameters), deformation=deformation.to_dict(),
                        cost=None, scores=[], compatible=False)
        report(True, 'Finished')
        result = {k: v for k, v in best.items() if k not in ('residual', '_boundaries')}
        result.update(stage='joint' if fit_gcs else 'deform',
            optimizer='joint_contour_gauss_newton' if fit_gcs else 'fixed_gcs_contour_gauss_newton', status=status,
            stop_reason=stop_reason,
            message=message, total_evaluations=count, exact_evaluations=exact_count,
            derivative_evaluations=derivative_count, invalid_evaluations=invalid,
            cpu_workers=evaluator.cpu_workers, worker_processes_used=len(evaluator.pids),
            history=history, objective=objective_name(checks),
            settings=dict(joint=fit_gcs, iterations=iterations, accepted_iterations=accepted,
                linearizations=linearizations, reused_local_models=reused_models,
                certificate_refinements=constrained_refinements,
                factorizations=factorizations, precision_fallbacks=precision_fallbacks,
                linear_solve_precision='float32_with_float64_refinement_and_fallback', geometry_precision='float64',
                linear_solver='smaller_gram_eigh_with_residual_check_and_svd_fallback',
                proposal_policy='full_and_half_steps_then_small_gain_refinement',
                relative_rms_tolerance=RMS_RELATIVE_TOLERANCE, stagnation_window=STAGNATION_WINDOW,
                control_derivatives='analytic_bernstein',
                gcs_derivatives='analytic_orientation_height_centered_half_angle_kappa' if fit_gcs else 'locked',
                acceptance='exact_raster_and_volume_certificate',
                feasibility=('explicit_certificate_projection_and_gcs_backtracking' if fit_gcs else
                             'certificate_gradient_refinement_and_exact_projection'),
                final_trust_radius=trust, radial_certificate_cap=.84999,
                residual_power=2, coefficient_bound=problem.coefficient_bound),
            local_models=model_history)
        return result
