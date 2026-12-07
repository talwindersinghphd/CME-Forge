"""Fit undeformed GCS/cone references to partial, multi-view outlines.

Direction planes provide starting guesses, not constraints. Global search and
multiple local solves use the physical outline objective. Final selection uses
an independently denser mesh and raster and includes the original reference.
"""
from numbers import Integral
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from .deformation import validate_reference
from .deform_fit import Projector, CancelledFit, EvaluationLimit, score_rows
from .shape_models import copy_parameters, is_cone
from .reference_fit_parallel import ReferenceEvaluator

METHOD = 'outline_reference_global_multistart_v1'


def sky_basis(image):
    """West, north and Sun-to-observer vectors in Stonyhurst coordinates."""
    from astropy import units as u
    from sunpy.coordinates import frames
    observer = image.observer_coordinate.transform_to(frames.HeliographicStonyhurst(obstime=image.date))
    lon, lat = observer.lon.to_value(u.rad), observer.lat.to_value(u.rad)
    west = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    return west, north, np.cross(west, north)


def direction_guesses(observations):
    """Intersect direction planes, retaining the front/back ambiguity.

    Observations contain physical outline points, quadrature weights and sky
    bases. Symmetric halos supply no position angle. One usable view supplies
    several inclinations instead of a false depth estimate.
    """
    planes, directions, records = [], [], []
    for points, weights, basis in observations:
        radii = np.linalg.norm(points, axis=1)
        outer = radii >= .65*np.max(radii)
        if not np.any(outer) or np.max(radii) <= 1e-10:
            continue
        unit = points[outer]/np.maximum(radii[outer, None], 1e-12)
        mean = np.average(unit, axis=0, weights=weights[outer])
        strength = np.linalg.norm(mean)
        if strength < .15:
            continue
        mean /= strength
        west, north, sight = basis
        direction = mean[0]*west+mean[1]*north
        planes.append(strength*(-mean[1]*west+mean[0]*north))
        directions.append(direction)
        records.append((points, mean, sight))
    if not planes:
        return [], []
    _, singular, vectors = np.linalg.svd(np.asarray(planes), full_matrices=True)
    if len(singular) >= 2 and singular[1] > .05*singular[0]:
        axis = vectors[-1]
        if sum(np.dot(axis, d) for d in directions) < 0:
            axis = -axis
        axes = [axis, -axis]
    else:
        axes = [np.cos(a)*directions[0]+np.sin(a)*records[0][2]
                for a in np.deg2rad([0., -60., 60.])]
    return axes, records


def initial_guesses(initial, checks, images):
    """Analytic axis, deprojected extent and angular-width starting estimates."""
    observations = []
    for view in sorted({c['view'] for c in checks}):
        group = [c for c in checks if c['view'] == view]
        points = np.concatenate([c['sample'][0] for c in group])
        weights = np.concatenate([c['sample'][1]/np.sum(c['sample'][1]) for c in group])
        observations.append((points, weights, sky_basis(images[view])))
    axes, records = direction_guesses(observations)
    guesses = []
    for axis in axes:
        p = copy_parameters(initial)
        p.update(lat=float(np.rad2deg(np.arcsin(np.clip(axis[2], -1., 1.)))),
                 lon=float(np.rad2deg(np.arctan2(axis[1], axis[0])) % 360))
        heights, widths = [], []
        for points, mean, sight in records:
            extent = np.percentile(np.linalg.norm(points, axis=1), 95)
            projected = np.sqrt(max(0., 1.-np.dot(axis, sight)**2))
            if projected > .2:
                heights.append(extent/projected)
            angle = np.arctan2(points[:, 1], points[:, 0])-np.arctan2(mean[1], mean[0])
            angle = (angle+np.pi) % (2*np.pi)-np.pi
            widths.append(np.rad2deg(np.percentile(np.abs(angle), 90)))
        p['height'] = float(np.clip(np.median(heights) if heights else initial['height'], .25, 70.))
        width = float(np.clip(np.median(widths), 5., 75.)) if widths else 35.
        p['half_angle'] = width if is_cone(p) else max(5., .7*width)
        if not is_cone(p):
            p['kappa'] = float(.45*np.sin(np.deg2rad(p['half_angle'])))
        guesses.append(p)
    return guesses


class ParameterSpace:
    """Scaled coordinates with strictly non-overlapping GCS sections.

    Longitude stays unwrapped during optimization. The last GCS coordinate is
    kappa/sin(half_angle), making every proposal a valid reference volume.
    """
    def __init__(self, initial):
        self.initial = copy_parameters(initial)
        self.keys = (('lat', 'lon', 'height', 'half_angle') if is_cone(initial) else
                     ('lat', 'lon', 'tilt', 'height', 'half_angle', 'kappa'))
        fraction = initial.get('kappa', .25)/np.sin(np.deg2rad(initial['half_angle']))
        limits = dict(lat=(-90., 90.), lon=(initial['lon']-180., initial['lon']+180.),
                      tilt=(initial['tilt']-90., initial['tilt']+90.), height=(min(.25, initial['height']), 70.),
                      half_angle=(min(.5, initial['half_angle']), max(85., initial['half_angle'])),
                      kappa=(min(.005, fraction), max(.995, fraction)))
        self.lower = np.array([limits[k][0] for k in self.keys])
        self.width = np.array([limits[k][1]-limits[k][0] for k in self.keys])

    def encode(self, parameters):
        p = copy_parameters(parameters)
        p['lon'] = self.initial['lon']+(p['lon']-self.initial['lon']+180.) % 360.-180.
        if not is_cone(p):
            p['tilt'] = self.initial['tilt']+(p['tilt']-self.initial['tilt']+90.) % 180.-90.
            p['kappa'] /= np.sin(np.deg2rad(p['half_angle']))
        return np.clip((np.array([p[k] for k in self.keys])-self.lower)/self.width, 0., 1.)

    def decode(self, x):
        p = copy_parameters(self.initial)
        p.update(zip(self.keys, map(float, self.lower+self.width*np.asarray(x))))
        p['lon'] %= 360.
        if not is_cone(p):
            p['tilt'] = (p['tilt']+90.) % 180.-90.
            p['kappa'] *= np.sin(np.deg2rad(p['half_angle']))
        return p


def fit_reference(initial, checks, projector, max_evaluations=4000, seed=2022,
                  cancelled=None, progress=None, verification_projector=None, cpus=1):
    """Fit with a bounded CPU allowance and retain only densely checked results."""
    verification_projector = verification_projector or Projector(
        projector.images, projector.date, resolution=max(2048, projector.resolution),
        density=max(2, projector.density))
    with ReferenceEvaluator(checks, projector, verification_projector, cpus) as evaluator:
        result = _fit_reference(initial, checks, projector, max_evaluations, seed,
                                cancelled, progress, verification_projector, evaluator)
        result.update(requested_cpus=evaluator.requested_cpus, cpu_workers=evaluator.cpu_workers,
            worker_processes_used=len(evaluator.worker_pids),
            parallelism=('candidate_batches_and_per_view_refinement' if evaluator.cpu_workers > 1 else 'serial'),
            global_updating='deferred' if evaluator.cpu_workers > 1 else 'immediate')
        return result


def _fit_reference(initial, checks, projector, max_evaluations, seed,
                   cancelled, progress, verification_projector, evaluator):
    """Return the best checked reference found within a finite search budget.

    View/tier components have equal weight and retain physical arclength
    quadrature within each component. Uncertainty allowances do not enter this
    minimization. Global optimality is not claimed. Cancellation stops search
    and checks only a short retained list before returning.
    """
    validate_reference(initial)
    if (not isinstance(max_evaluations, Integral) or isinstance(max_evaluations, bool)
            or max_evaluations < 32):
        raise ValueError('Use at least 32 model evaluations.')
    if not checks or any(c.get('metric') is None or not c.get('minimize_only') for c in checks):
        raise ValueError('Prepare physical outline checks without uncertainty tolerances.')
    if initial['height'] > 70.:
        raise ValueError('Reference height must fit the application range (up to 70 RSun).')
    space = ParameterSpace(initial)
    guesses = initial_guesses(initial, checks, projector.images)
    starts = [space.encode(initial)]+[space.encode(p) for p in guesses]
    count, failures, last = 0, 0, 0.
    history, archive = [], []
    best, baseline = None, None
    phase, stage_limit = 'Estimating direction and searching parameters', max_evaluations

    def stopped():
        return cancelled is not None and cancelled.is_set()

    def report(force=False):
        nonlocal last
        now = time.monotonic()
        if progress is not None and (force or now-last >= .5):
            preview = None
            if archive and phase != 'Checking and refining at higher surface density':
                preview = dict(parameters=space.decode(archive[0][1]),
                               rms_rsun=float(np.sqrt(archive[0][0])), verified=False)
            elif best is not None:
                preview = dict(parameters=copy_parameters(best['parameters']),
                               rms_rsun=best['rms_rsun'], verified=True)
            progress(dict(phase=phase, evaluations=count, max_evaluations=max_evaluations,
                          rms_rsun=None if best is None else best['rms_rsun'],
                          search_rms_rsun=None if not archive else float(np.sqrt(archive[0][0])),
                          preview=preview, cpu_workers=evaluator.cpu_workers))
            last = now

    def remember(x, errors, dense=False):
        nonlocal count, failures, best
        count += 1
        p = space.decode(x)
        try:
            if errors is None or not np.isfinite(errors).all():
                raise ValueError('Unusable model outline.')
            cost = float(np.mean(errors**2))
            record = dict(parameters=p, cost=cost, rms_rsun=float(np.sqrt(cost)),
                          scores=score_rows(checks, errors), verified=dense)
            if dense:
                if best is None or cost < best['cost']:
                    best = record
                    history.append(dict(evaluation=count, rms_rsun=record['rms_rsun'], verified=True))
            else:
                archive.append((cost, np.array(x, copy=True)))
                archive.sort(key=lambda item: item[0])
                unique = []
                for entry in archive:
                    if all(np.linalg.norm(entry[1]-other[1]) > .025 for other in unique):
                        unique.append(entry)
                    if len(unique) == 6:
                        break
                archive[:] = unique
            report()
            return cost
        except (ValueError, FloatingPointError):
            failures += 1
            report()
            return 1e12

    def evaluate(x, dense=False):
        if stopped():
            raise CancelledFit()
        if count >= stage_limit or count >= max_evaluations:
            raise EvaluationLimit()
        return remember(x, evaluator.score(space.decode(x), dense, heartbeat=report), dense)

    def batch(values, dense=False, finishing=False):
        if not finishing and stopped():
            raise CancelledFit()
        values = list(values)
        remaining = max(0, min(stage_limit, max_evaluations)-count)
        selected = values[:remaining]
        costs = []
        for index, errors in evaluator.iter_scores([space.decode(x) for x in selected], dense,
                cancelled=None if finishing else cancelled, heartbeat=report):
            costs.append(remember(selected[index], errors, dense))
        if not finishing and stopped():
            raise CancelledFit()
        if len(costs) != len(values):
            raise EvaluationLimit()
        return costs

    def population_scores(unused_function, values):
        # SciPy invokes this map in the coordinating thread; only prepared
        # parameters and scores cross the process boundary, never closures/Qt.
        return batch(values)

    status = 'completed'
    try:
        # A verified baseline prevents coarse raster changes from worsening it.
        evaluate(starts[0], dense=True)
        baseline = None if best is None else dict(best)
        stage_limit = max(8, int(.45*max_evaluations))
        batch(starts)
        n = len(space.keys)
        population = qmc.Sobol(n, scramble=True, seed=seed).random_base2(6)
        rng = np.random.RandomState(seed)
        for index in range(32):
            anchor = starts[index % len(starts)]
            population[index] = np.clip(anchor+rng.normal(0., .13, n), 0., 1.)
        population[:len(starts)] = starts
        try:
            differential_evolution(evaluate, [(0., 1.)]*n, init=population,
                seed=seed, maxiter=max_evaluations, tol=1e-6, atol=1e-10,
                polish=False, updating='deferred' if evaluator.cpu_workers > 1 else 'immediate',
                workers=population_scores if evaluator.cpu_workers > 1 else 1)
        except EvaluationLimit:
            pass
        phase = 'Refining the best parameter sets'
        report(True)
        local_starts = [x.copy() for _, x in archive[:3]]
        for index, x in enumerate(local_starts):
            stage_limit = int(.45*max_evaluations+(index+1)*.30*max_evaluations/len(local_starts))
            try:
                minimize(evaluate, x, method='Powell',
                    bounds=list(zip(np.maximum(0., x-.2), np.minimum(1., x+.2))),
                    options=dict(maxfev=max(1, stage_limit-count), xtol=1e-4, ftol=1e-7))
            except EvaluationLimit:
                pass
    except CancelledFit:
        status = 'cancelled'

    phase = 'Checking and refining at higher surface density'
    stage_limit = max_evaluations
    report(True)
    if count < max_evaluations and (archive or baseline is not None or not stopped()):
        # Cancellation still checks this bounded list; coarse fits are never applied.
        batch([x for _, x in archive[:min(5, max_evaluations-count)]], dense=True, finishing=True)
        if best is not None and not stopped():
            try:
                center = space.encode(best['parameters'])
                result = minimize(lambda x: evaluate(x, dense=True), center,
                    method='Powell',
                    bounds=list(zip(np.maximum(0., center-.08), np.minimum(1., center+.08))),
                    options=dict(maxfev=max(1, max_evaluations-count), xtol=5e-5, ftol=1e-8))
                if not result.success:
                    status = 'evaluation_limit' if count >= max_evaluations else 'optimizer_stopped'
            except EvaluationLimit:
                status = 'evaluation_limit'
            except CancelledFit:
                status = 'cancelled'
    if stopped():
        status = 'cancelled'
    if best is None and not stopped():
        raise ValueError('No valid model silhouette could be checked. Check the outlines and initial height.')
    result = dict(best or dict(parameters=copy_parameters(initial), verified=False,
                              cost=None, rms_rsun=None, scores=[]))
    result.update(method=METHOD, status=status, total_evaluations=count,
        projection_failures=failures, seed=int(seed), max_evaluations=int(max_evaluations),
        initial_parameters=copy_parameters(initial),
        initial_rms_rsun=None if baseline is None else baseline['rms_rsun'],
        analytic_guesses=guesses, history=history, objective='mean_squared_rms_rsun',
        verification=dict(resolution=verification_projector.resolution, density=verification_projector.density),
        interpretation='Best checked undeformed reference found within the search budget; not a proof of global optimality.')
    report(True)
    return result
