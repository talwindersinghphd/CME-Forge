"""Persistent spawn workers for reference candidates and camera projections."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait
import multiprocessing
from numbers import Integral
import os

import numpy as np

from .deformation import Deformation, shape_coordinates
from .deform_fit import Projector, project_view
from .distance_metric import ProjectedDistance
from .search_scoring import available_cpus
from .tiered_outlines import check_errors

_worker_projectors = None
_worker_checks = None
_worker_identity = None
_worker_thread_limit = None


def projection_maps(views):
    """Private WCS objects and zero-stride buffers; image intensities are unused."""
    from sunpy.map import Map
    return {view: Map(np.broadcast_to(np.zeros((1, 1)), shape), metadata)
            for view, (shape, metadata) in views.items()}


def _init_reference_worker(views, date, meshes, checks):
    from threadpoolctl import threadpool_limits
    global _worker_projectors, _worker_checks, _worker_identity, _worker_thread_limit
    _worker_thread_limit = threadpool_limits(limits=1)
    images = projection_maps(views)
    _worker_projectors = [Projector(images, date, resolution, density)
                          for resolution, density in meshes]
    metrics = {view: ProjectedDistance(image) for view, image in images.items()}
    _worker_checks = [dict(check, metric=metrics[check['view']]) for check in checks]
    _worker_identity = Deformation.identity((2, 2, 2))


def _score_reference(parameters, dense, view=None):
    p = _worker_projectors[int(dense)]
    checks = _worker_checks
    try:
        if view is None:
            boundaries = p(parameters, _worker_identity)
        else:
            checks = [check for check in checks if check['view'] == view]
            mesh = shape_coordinates(parameters, _worker_identity, p.date,
                                     p.straight, p.front, p.circle)
            boundaries = {view: project_view(mesh, p.images[view], p.faces, p.resolution)}
        errors = np.asarray(check_errors(checks, boundaries))
        if not np.isfinite(errors).all():
            errors = None
    except (ValueError, FloatingPointError):
        errors = None
    return os.getpid(), errors


class ReferenceEvaluator:
    """One CPU allowance for all phases, without nested process pools.

    Population candidates run independently across all selected workers. A local
    optimizer's single candidate instead distributes its views across that same
    pool. Ordered, bounded submissions preserve the candidate/evaluation budget.
    """
    def __init__(self, checks, projector, verification_projector, cpus=1):
        if not isinstance(cpus, Integral) or isinstance(cpus, bool) or cpus < 1:
            raise ValueError('CPU count must be a positive integer.')
        self.requested_cpus = int(cpus)
        self.cpu_workers = min(int(cpus), available_cpus())
        if self.cpu_workers > 1 and not all(isinstance(p, Projector)
                for p in (projector, verification_projector)):
            raise ValueError('Parallel fitting requires WCS Projectors; use cpus=1 for custom projectors.')
        self.checks = checks
        self.projectors = [projector, verification_projector]
        self.identity = Deformation.identity((2, 2, 2))
        self.pool = None
        self.worker_pids = set()

    def __enter__(self):
        return self

    def _pool(self):
        if self.pool is None:
            p = self.projectors[0]
            views = {view: (image.data.shape, dict(image.meta)) for view, image in p.images.items()}
            checks = [{key: value for key, value in check.items() if key != 'metric'}
                      for check in self.checks]
            self.pool = ProcessPoolExecutor(max_workers=self.cpu_workers,
                mp_context=multiprocessing.get_context('spawn'), initializer=_init_reference_worker,
                initargs=(views, p.date, [(x.resolution, x.density) for x in self.projectors], checks))
        return self.pool

    def _wait(self, future, heartbeat):
        while not future.done():
            wait((future,), timeout=.1)
            if heartbeat is not None:
                heartbeat()
        pid, errors = future.result()
        self.worker_pids.add(pid)
        return errors

    def score(self, parameters, dense=False, heartbeat=None):
        if self.cpu_workers == 1:
            try:
                return np.asarray(check_errors(self.checks,
                    self.projectors[int(dense)](parameters, self.identity)))
            except (ValueError, FloatingPointError):
                return None
        # Local refinement has one shared shape, with independent camera tasks.
        views = sorted({check['view'] for check in self.checks})
        pending = [self._pool().submit(_score_reference, parameters, dense, view) for view in views]
        try:
            scores = [self._wait(future, heartbeat) for future in pending]
            if any(errors is None for errors in scores):
                return None
            result = np.empty(len(self.checks))
            for view, errors in zip(views, scores):
                result[[i for i, check in enumerate(self.checks) if check['view'] == view]] = errors
            return result
        finally:
            wait(pending)

    def iter_scores(self, parameters, dense=False, cancelled=None, heartbeat=None):
        """Yield in submission order and drain started candidates on Cancel."""
        pending = deque()
        rows = iter(enumerate(parameters))
        def stopped():
            return cancelled is not None and cancelled.is_set()
        if self.cpu_workers == 1:
            for index, p in rows:
                if stopped():
                    break
                yield index, self.score(p, dense, heartbeat)
            return
        try:
            while True:
                while len(pending) < self.cpu_workers and not stopped():
                    row = next(rows, None)
                    if row is None:
                        break
                    index, p = row
                    pending.append((index, self._pool().submit(_score_reference, p, dense)))
                if not pending:
                    break
                index, future = pending.popleft()
                yield index, self._wait(future, heartbeat)
        finally:
            if pending:
                wait([future for _, future in pending])

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
