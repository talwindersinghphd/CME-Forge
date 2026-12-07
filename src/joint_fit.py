"""Joint fitting and automatic fixed-reference deformation refinement.

Joint mode optimizes the free controls and GCS parameters together. Fixed mode
uses a coarse-to-fine sequence. Certified full raster scores select the shapes.
"""

from .shape_models import is_cone, copy_parameters
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait
import multiprocessing
from numbers import Integral
import os
import time

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from . import deform_batch
from .deformation import Deformation, validate_reference
from .deform_fit import compatibility, objective_name, Projector, fit_shape, score_rows
from .search_scoring import available_cpus

DEFAULT_BUDGET = 1000
# Retained import name for older headless integrations.
TESTED_BUDGET = DEFAULT_BUDGET
_joint_problem = None


def canonical_orientation(parameters, deformation):
    """Wrap tilt for the GUI while preserving the complete physical volume map."""
    p = dict(parameters)
    d = deformation
    while p['tilt'] < -90 or p['tilt'] > 90:
        p['tilt'] += 180 if p['tilt'] < -90 else -180
        d = Deformation(d.coefficients[::-1, ::-1, :, :] * np.array([-1., -1., 1.]), d.anchor_mode)
    p['lon'] %= 360
    return p, d


class JointProblem:
    def __init__(self, base, fit_gcs=True):
        if not isinstance(fit_gcs, bool):
            raise ValueError('fit_gcs must be true or false.')
        if fit_gcs and is_cone(base.parameters):
            raise ValueError('Cone deformation keeps its four reference parameters fixed; joint mode is GCS-only.')
        self.fit_gcs = fit_gcs
        self.base = base
        self.n = len(base.vector)
        self.keys = ['lat', 'lon', 'tilt', 'height', 'half_angle', 'kappa']
        self.origin = np.array([base.parameters[k] for k in self.keys])
        self.scales = np.array([10., 10., 15., base.parameters['height']*.2, 10., .1])
        self.initial = np.r_[base.vector, np.zeros(6)]
        self.coefficient_bound = max(.5 if fit_gcs else 1., float(np.max(np.abs(base.vector))) + .02)
        # The old four joint passes could recenter their one-scale GCS boxes.
        # Keep that total room in this single continuous solve.
        self.lower = np.r_[np.full(self.n, -self.coefficient_bound), -4*np.ones(6)]
        self.upper = -self.lower
        self.lower[self.n] = max(self.lower[self.n], (-90-self.origin[0])/self.scales[0])
        self.upper[self.n] = min(self.upper[self.n], (90-self.origin[0])/self.scales[0])
        # Height scales were recentered with H in each of the four old passes.
        self.lower[self.n+3] = (.8**4-1)/.2
        self.upper[self.n+3] = (1.2**4-1)/.2
        if not fit_gcs:
            self.lower[self.n:] = self.upper[self.n:] = 0.

    def evaluate(self, x):
        try:
            if not self.fit_gcs and np.any(x[self.n:] != 0):
                return None
            p = (dict(zip(self.keys, self.origin + self.scales*x[self.n:])) if self.fit_gcs
                 else self.base.parameters.copy())
            validate_reference(p)
            d = self.base.deformation.with_vector(x[:self.n])
            d.validate()
            boundaries = self.base.projector(p, d)
            residual, errors, cache = [], [], {}
            for check in self.base.checks:
                view, metric = check['view'], check.get('metric')
                key = view, id(metric)
                if key not in cache:
                    q = boundaries[view]
                    if metric is not None:
                        q = metric.transform(q)
                    cache[key] = cKDTree(q)
                points, weights = check['sample']
                distances = cache[key].query(points)[0]
                errors.append(float(np.sqrt(np.average(distances**2, weights=weights))))
                residual.extend(distances * np.sqrt(weights/np.sum(weights)/len(self.base.checks)) / check['allowance'])
            residual = np.asarray(residual)
            if not np.isfinite(residual).all():
                return None
            return dict(parameters=copy_parameters(p), deformation=d.to_dict(),
                        cost=float(residual @ residual), residual=residual,
                        scores=score_rows(self.base.checks, errors),
                        compatible=compatibility(self.base.checks, errors),
                        _boundaries=boundaries)
        except (ValueError, FloatingPointError):
            return None


def _init_joint_worker(settings, fit_gcs=True):
    deform_batch._init_candidate_worker(settings)
    global _joint_problem
    _joint_problem = JointProblem(deform_batch._worker_problem, fit_gcs=fit_gcs)


def _score_joint(x):
    return os.getpid(), _joint_problem.evaluate(x)


class JointEvaluator:
    def __init__(self, problem, cpus):
        if not isinstance(cpus, Integral) or isinstance(cpus, bool) or cpus < 1:
            raise ValueError('CPU count must be a positive integer.')
        if cpus > 1 and not isinstance(problem.base.projector, Projector):
            raise ValueError('Parallel joint fitting requires the WCS Projector.')
        self.problem, self.cpu_workers = problem, min(int(cpus), available_cpus())
        self.pool, self.pids = None, set()

    def __enter__(self):
        return self

    def evaluate(self, values, cancelled):
        def stopped():
            return cancelled is not None and cancelled.is_set()
        if self.cpu_workers == 1:
            for x in values:
                if stopped():
                    break
                yield x, self.problem.evaluate(x)
            return
        if stopped() or not len(values):
            return
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=self.cpu_workers,
                mp_context=multiprocessing.get_context('spawn'), initializer=_init_joint_worker,
                initargs=(self.problem.base.worker_inputs(), self.problem.fit_gcs))
        pending, cursor = deque(), 0
        try:
            while pending or (cursor < len(values) and not stopped()):
                while cursor < len(values) and len(pending) < self.cpu_workers and not stopped():
                    x = values[cursor]
                    cursor += 1
                    pending.append((x, self.pool.submit(_score_joint, x)))
                if not pending:
                    break
                x, future = pending.popleft()
                while not future.done():
                    wait((future,), timeout=.1)
                pid, record = future.result()
                self.pids.add(pid)
                yield x, record
        finally:
            for _, future in pending:
                future.cancel()

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None


def fit_joint_step(parameters, deformation, checks, projector, cpus=1,
                   max_evaluations=DEFAULT_BUDGET, cancelled=None, progress=None, fit_gcs=True):
    from .contour_fit import fit_joint_contour
    return fit_joint_contour(parameters, deformation, checks, projector, cpus,
                             max_evaluations, cancelled, progress, fit_gcs=fit_gcs)


def fit_joint_workflow(parameters, deformation, checks, projector,
                       max_evaluations=DEFAULT_BUDGET, cpus=1,
                       cancelled=None, progress=None, fit_gcs=True, refinement_state=None):
    """Refine a shape, using automatic multiscale fitting for fixed references."""
    if not isinstance(fit_gcs, bool):
        raise ValueError('fit_gcs must be true or false.')
    if not isinstance(projector, Projector):
        raise ValueError('The joint workflow requires the WCS Projector.')
    if not fit_gcs:
        from .multiscale_fit import fit_coarse_to_fine
        return fit_coarse_to_fine(parameters, deformation, checks, projector,
                                 max_evaluations, cpus, cancelled, progress, refinement_state)
    dense = Projector(projector.images, projector.date, max(2048, projector.resolution), 2)
    def report(info):
        if progress is not None:
            progress(dict(info, stage_index=1, stage_count=1,
                stage_name=info.get('phase', 'Joint outline refinement'),
                evaluation_budget=max_evaluations,
                objective=objective_name(checks)))
    options = {} if fit_gcs else dict(fit_gcs=False)
    result = fit_joint_step(parameters, deformation, checks, dense,
        cpus=cpus, max_evaluations=max_evaluations, cancelled=cancelled, progress=report, **options)
    p, d = result['parameters'], Deformation.from_dict(result['deformation'])
    if fit_gcs:
        p, d = canonical_orientation(p, d)
    elif p != parameters:
        raise ValueError('Fixed-GCS solver changed a GCS parameter.')
    result.update(parameters=p, deformation=d.to_dict())
    result['settings'].update(evaluation_budget=int(max_evaluations),
        initial_grid=list(deformation.grid), resolution=dense.resolution,
        joint_mesh_density=2, smoothness=0, magnitude=0,
        workflow='source_contour_joint_mixed_adaptive_v2' if fit_gcs else 'source_contour_fixed_gcs_adaptive_v1')
    return dict(result, starting_gcs=dict(parameters), requested_cpus=cpus,
        parallelism='candidate_batches',
        workflow_stages=[dict(name='Joint contour refinement' if fit_gcs else 'Deformation with fixed GCS', budget=max_evaluations,
                              grid=list(d.grid), result=result)])
