"""Spawn-based, persistent per-view projection workers for shape fitting.

Powell still evaluates one shared 3D candidate at a time. Each worker projects
that same candidate in one view; no independent per-camera shapes are fitted.
"""
from concurrent.futures import ProcessPoolExecutor, wait
import multiprocessing
from numbers import Integral
import os

import numpy as np

from .deform_fit import Projector, project_view
from .deformation import shape_coordinates
from .search_scoring import available_cpus

_worker_projector = None
_worker_thread_limit = None


def _init_projection_worker(views, date, resolution, density):
    from sunpy.map import Map
    from threadpoolctl import threadpool_limits
    global _worker_projector, _worker_thread_limit
    # The image pixels are unnecessary: retain WCS and dimensions without
    # copying full image arrays to each process. Avoid nested BLAS CPU threads.
    _worker_thread_limit = threadpool_limits(limits=1)
    images = {view: Map(np.broadcast_to(np.zeros((1, 1)), shape), metadata)
              for view, (shape, metadata) in views.items()}
    _worker_projector = Projector(images, date, resolution, density)


def _project_shape_view(view, xyz_cm):
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    from sunpy.coordinates import frames
    p = _worker_projector
    mesh = SkyCoord(*(xyz_cm.T*u.cm), frame=frames.HeliographicStonyhurst,
                    obstime=p.date, representation_type='cartesian')
    boundary = project_view(mesh, p.images[view], p.faces, p.resolution)
    return os.getpid(), view, boundary


class ParallelProjector:
    """Reuse a bounded process pool throughout a fit; 1 CPU stays in-process.

    A started candidate is drained before returning, including on cancellation.
    The optimizer can retain that complete candidate and sees cancellation before
    its next evaluation. At most one projection per traced view is in flight.
    """
    def __init__(self, projector, cpus=1):
        if not isinstance(cpus, Integral) or isinstance(cpus, bool) or cpus < 1:
            raise ValueError('CPU count must be a positive integer.')
        if cpus > 1 and not isinstance(projector, Projector):
            raise ValueError('Parallel fitting requires the WCS Projector; use cpus=1 for a custom projector.')
        self.projector = projector
        views = len(projector.images) if isinstance(projector, Projector) else 1
        self.cpu_workers = min(int(cpus), available_cpus(), max(1, views))
        self.requested_cpus = int(cpus)
        self.pool = None
        self.worker_pids = set()
        self.active = False

    def __enter__(self):
        self.active = True
        return self

    def __call__(self, parameters, deformation):
        if not self.active:
            raise RuntimeError('Use ParallelProjector inside its context manager.')
        if self.cpu_workers == 1:
            return self.projector(parameters, deformation)
        p = self.projector
        # Build the shared shape once, in the coordinating worker, then pass
        # only Cartesian coordinates to the camera processes.
        mesh = shape_coordinates(parameters, deformation, p.date,
                                 p.straight, p.front, p.circle)
        xyz_cm = mesh.cartesian.xyz.to_value('cm').T
        if self.pool is None:
            views = {view: (image.data.shape, dict(image.meta)) for view, image in p.images.items()}
            self.pool = ProcessPoolExecutor(max_workers=self.cpu_workers,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=_init_projection_worker,
                initargs=(views, p.date, p.resolution, p.density))
        pending = []
        try:
            for view in p.images:
                pending.append(self.pool.submit(_project_shape_view, view, xyz_cm))
            # Drain all views even if a projection fails. Subsequent candidates
            # cannot queue work behind abandoned projections of this one.
            wait(pending)
            boundaries = {}
            for future in pending:
                pid, view, boundary = future.result()
                self.worker_pids.add(pid)
                boundaries[view] = boundary
            return boundaries
        finally:
            for future in pending:
                future.cancel()

    def __exit__(self, *exc):
        self.active = False
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
