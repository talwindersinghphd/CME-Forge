"""Joint silhouette fitting and conditional compatible-shape sampling.

Fixed, absolute per-view/per-tier tolerances in projected solar radii. No error
threshold is derived from the current residual. Ensembles are compatibility
samples of the stated proposal, not posterior or confidence samples.
"""

from .shape_models import copy_parameters, row_parameters
import time
import numpy as np
from scipy.optimize import minimize
from .deformation import Deformation, validate_reference, shape_coordinates, fit_grid
from .outline_uncertainty import surface_faces, silhouette_boundary, PARAMETERS
from .tiered_outlines import prepare_checks, check_errors
from .distance_metric import PHYSICAL_UNIT, ProjectedDistance
from .outline_spline import curve_inputs

DEFAULT_TOLERANCES = {'1': .05, '2': .20}
_UNSET_CURVE_INPUT = object()


class CancelledFit(Exception):
    pass


class EvaluationLimit(Exception):
    pass


def project_view(mesh, image, faces, resolution):
    from .wcs_projection import pixel_coordinates
    x, y = pixel_coordinates(image, mesh)
    return silhouette_boundary(np.column_stack([x, y]), faces, image.data.shape, resolution)


def make_checks(annotations, images, tolerances=None, outline_curve_policy=_UNSET_CURVE_INPUT,
                outline_splines=_UNSET_CURVE_INPUT):
    minimize_only = tolerances is None
    if minimize_only:
        # Unit scale preserves physical Rsun errors; it is not an acceptance limit.
        tolerances = {str(v): {str(t): 1.0 for t in tiers} for v, tiers in annotations.items()}
    config = dict(score_unit=PHYSICAL_UNIT, allowance_mode='absolute',
                  tier_outlines=annotations, tier_tolerances=tolerances)
    if outline_curve_policy is not _UNSET_CURVE_INPUT:
        config['outline_curve_policy'] = outline_curve_policy
    if outline_splines is not _UNSET_CURVE_INPUT:
        config['outline_splines'] = outline_splines
    # Validation and canonicalization keep absent/legacy polylines unchanged.
    config.update(curve_inputs(config))
    checks = prepare_checks(config, images)
    for check in checks:
        if minimize_only:
            check['minimize_only'] = True
        if check['allowance'] <= 0:
            raise ValueError('Outline RMS tolerances must be positive and independent of the fit.')
    return checks


class Projector:
    def __init__(self, images, date, resolution=1024, density=1):
        self.images, self.date = images, date
        if int(resolution)!=resolution or resolution<64 or int(density)!=density or density<1:
            raise ValueError('Use a raster resolution >=64 and a positive integer surface density.')
        self.resolution = int(resolution);self.density = int(density)
        self.straight, self.front, self.circle = 10*density, 24*density, 48*density
        self.faces = surface_faces((self.front+self.straight)*2-3, self.circle)

    def __call__(self, parameters, deformation):
        mesh = shape_coordinates(parameters, deformation, self.date, self.straight, self.front, self.circle)
        return {view:project_view(mesh,image,self.faces,self.resolution) for view,image in self.images.items()}



def verification_density(grid):
    """Use a denser independent surface for the extended higher-degree grids."""
    return 3 if max(fit_grid(grid)) > 6 else 2


def scores_for(checks, boundaries):
    errors = np.asarray(check_errors(checks, boundaries))
    limits = np.array([c['allowance'] for c in checks])
    return errors, errors/limits


def score_rows(checks, errors):
    rows = []
    for c, e in zip(checks, errors):
        row = dict(view=c['view'], tier=c['tier'], rms_rsun=float(e))
        if not c.get('minimize_only'):
            row.update(tolerance_rsun=float(c['allowance']), compatible=bool(e <= c['allowance']))
        rows.append(row)
    return rows


def objective_name(checks):
    return ('mean_squared_rms_rsun' if all(c.get('minimize_only') for c in checks)
            else 'mean_squared_normalized_rms')


def compatibility(checks, errors):
    # None means no pass/fail criterion was requested.
    if all(c.get('minimize_only') for c in checks):
        return None
    return bool(all(e <= c['allowance'] for c, e in zip(checks, errors)))


def regularity(deformation, magnitude=.01, smoothness=.05):
    c = deformation.coefficients
    value = magnitude*np.mean(c*c)
    for axis, n in enumerate(deformation.grid):
        if n > 2:
            value += smoothness*np.mean(np.diff(c, n=2, axis=axis)**2)
    return float(value)


def validate_checks(checks):
    if not checks or any(not np.isfinite(c['allowance']) or c['allowance']<=0 for c in checks):
        raise ValueError('At least one outline check and positive independent RMS limits are required.')


def fit_shape(parameters, deformation, checks, projector, stage='deform', max_evaluations=1800,
              magnitude=.01, smoothness=.05, displacement_bound=.3, cancelled=None, progress=None,
              active=None, parameter_bounds=None, cpus=1, deform_optimizer='batch',project_feasible=False):
    """Fit one common 3D shape, optionally scoring its views in CPU processes."""
    if deform_optimizer not in ('batch','powell'):
        raise ValueError('Choose batch or powell for the deformation optimizer.')
    if stage=='deform' and deform_optimizer=='batch':
        from .deform_batch import fit_deformation_batch
        return fit_deformation_batch(parameters,deformation,checks,projector,max_evaluations,
                                     magnitude,smoothness,displacement_bound,cancelled,progress,active,cpus,project_feasible)
    from .deform_parallel import ParallelProjector
    with ParallelProjector(projector,cpus) as parallel:
        def report(info):
            if progress is not None:
                progress(dict(info,cpu_workers=parallel.cpu_workers))
        result=_fit_shape(parameters,deformation,checks,parallel,stage,max_evaluations,
                          magnitude,smoothness,displacement_bound,cancelled,report,
                          active,parameter_bounds)
        result.update(cpu_workers=parallel.cpu_workers,requested_cpus=parallel.requested_cpus,
                      worker_processes_used=len(parallel.worker_pids),
                      parallelism='per_view_projection' if parallel.cpu_workers>1 else 'serial',optimizer='powell')
    return result


def _fit_shape(parameters, deformation, checks, projector, stage='deform', max_evaluations=1800,
               magnitude=.01, smoothness=.05, displacement_bound=.3, cancelled=None, progress=None,
               active=None, parameter_bounds=None):
    """Budgeted derivative-free fit. Rasterized silhouettes are not differentiable.

    stage='gcs' fits the six GCS parameters, holding the deformation fixed.
    stage='deform' fits lattice displacements at fixed baseline geometry. Stops
    pushing residuals lower once every component reaches its independent limit.
    """
    validate_reference(parameters);deformation.validate();validate_checks(checks)
    if stage not in ('gcs','deform') or max_evaluations < 1:
        raise ValueError('Choose gcs/deform and a positive evaluation budget.')
    if not np.isfinite([magnitude,smoothness,displacement_bound]).all() or min(magnitude, smoothness) < 0 or displacement_bound <= 0:
        raise ValueError('Regularization must be nonnegative; displacement bound must be positive.')
    reference = copy_parameters(parameters)
    vector = deformation.vector()
    active = np.arange(len(vector)) if active is None else np.asarray(active, dtype=int)
    if not len(active) or len(np.unique(active)) != len(active) or np.any(active < 0) or np.any(active >= len(vector)):
        raise ValueError('Select distinct valid free-control coordinates.')
    if stage == 'gcs':
        # Scale the parameters to similar-sized optimization coordinates.
        scales=np.array([10.,10.,20.,max(.1,reference['height']*.1),10.,.1])
        origin=np.array([reference[k] for k in PARAMETERS])
        initial=np.zeros(6)
        bounds=[(-min(3.,(origin[0]+90)/10),min(3.,(90-origin[0])/10)),(-3,3),(-min(3.,(origin[2]+90)/20),min(3.,(90-origin[2])/20)),
                (-min(3.,(origin[3]-.05)/scales[3]),3),(-min(3.,(origin[4]-.1)/10),min(3.,(89.9-origin[4])/10)),
                (-min(3.,(origin[5]-.001)/.1),min(3.,(.999999-origin[5])/.1))]
        for i,key in enumerate(PARAMETERS):
            if key in (parameter_bounds or {}):
                lower,upper=parameter_bounds[key]
                if not np.isfinite([lower,upper]).all() or not lower<=origin[i]<=upper:
                    raise ValueError('Initial GCS value is outside the requested parameter limits: '+key)
                bounds[i]=(max(bounds[i][0],(lower-origin[i])/scales[i]),
                           min(bounds[i][1],(upper-origin[i])/scales[i]))
    else:
        initial=vector[active].copy()
        if np.max(np.abs(initial)) > displacement_bound:
            raise ValueError('Displacement search bound is smaller than the current controls.')
        bounds=[(-displacement_bound,displacement_bound)]*len(initial)
    best=None;count=0;last=0.;history=[]

    def objective(x):
        nonlocal best,count,last
        if cancelled is not None and cancelled.is_set():raise CancelledFit()
        if count>=max_evaluations:raise EvaluationLimit()
        count+=1
        p=reference.copy();d=deformation
        try:
            if stage=='gcs':p=row_parameters(origin+scales*x, reference);validate_reference(p)
            else:
                v=vector.copy();v[active]=x;d=deformation.with_vector(v)
            d.validate()
            boundaries=projector(p,d)
            errors, ratios=scores_for(checks,boundaries)
            if not np.isfinite(ratios).all():raise ValueError('Nonfinite outline score.')
            data=float(np.mean(ratios**2)) if stage=='gcs' else float(np.mean(np.maximum(0.,ratios-1.)**2))
            cost=data+regularity(d,magnitude,smoothness)
            if best is None or cost<best['cost']:
                best=dict(parameters=copy_parameters(p), deformation=d.to_dict(),
                          cost=cost, scores=score_rows(checks,errors), boundaries=boundaries,
                          compatible=bool(np.all(ratios<=1)), evaluations=count)
                history.append(dict(evaluation=count,cost=cost,max_ratio=float(ratios.max())))
        except (ValueError,FloatingPointError):cost=1e8+float(np.dot(x,x))
        now=time.monotonic()
        if progress is not None and now-last>.8:
            progress(dict(evaluations=count,best=best));last=now
        return cost

    status='completed';message=''
    try:
        objective(initial)
        result=minimize(objective,initial,method='Powell',bounds=bounds,
                        options=dict(maxfev=max(1,max_evaluations-1),xtol=2e-3,ftol=1e-5)) if max_evaluations>1 else None
        if result is not None:
            message=str(result.message)
            if not result.success:status='evaluation_limit' if result.nfev>=max_evaluations-1 else 'optimizer_stopped'
    except EvaluationLimit:
        status='evaluation_limit';message='Evaluation budget reached; best valid shape retained.'
    except CancelledFit:
        status='cancelled';message='Cancelled; best valid shape retained.'
    if best is None and status=='cancelled':
        best=dict(parameters=reference,deformation=deformation.to_dict(),cost=None,scores=[],compatible=False,evaluations=0)
    if best is None:raise ValueError('No valid projected shape could be evaluated.')
    best.update(stage=stage,status=status,message=message,total_evaluations=count,history=history,
                settings=dict(magnitude=magnitude,smoothness=smoothness,displacement_bound=displacement_bound),
                interpretation='Regularized silhouette fit; compatibility is checked separately for every view/tier.')
    return best


def sample_compatible(parameters,deformation,checks,projector,target=32,proposals=2000,scale=.015,seed=0,
                      gcs_widths=None,cancelled=None,progress=None):
    if target<1 or proposals<1 or not np.isfinite(scale) or scale<=0:raise ValueError('Use positive sample counts and perturbation scale.')
    deformation.validate();validate_reference(parameters);validate_checks(checks)
    for key,width in (gcs_widths or {}).items():
        if key not in PARAMETERS or not np.isfinite(width) or width<0:
            raise ValueError('Invalid GCS proposal width.')
    rng=np.random.RandomState(seed);accepted=[];attempted=0;invalid=0
    for i in range(proposals):
        if cancelled is not None and cancelled.is_set():break
        attempted=i+1
        p=copy_parameters(parameters)
        for key,width in (gcs_widths or {}).items():
            p[key]+=rng.uniform(-width,width)
        try:
            validate_reference(p)
            d=deformation.with_vector(deformation.vector()+rng.uniform(-scale,scale,len(deformation.vector())))
            d.validate();boundaries=projector(p,d);errors,ratios=scores_for(checks,boundaries)
            if np.isfinite(ratios).all() and np.all(ratios<=1):
                accepted.append(dict(parameters=p,deformation=d.to_dict(),scores=score_rows(checks,errors)))
        except (ValueError,FloatingPointError):invalid+=1
        if progress is not None and (i%10==0 or len(accepted)>=target):
            progress(dict(evaluations=attempted,accepted=len(accepted),target=target))
        if len(accepted)>=target:break
    return dict(format='gcs-compatible-shapes-v1',scoring=dict(resolution=getattr(projector,'resolution',None),mesh_density=getattr(projector,'density',None),tolerances=[dict(view=c['view'],tier=c['tier'],rms_limit_rsun=c['allowance']) for c in checks]),accepted=accepted,attempted=attempted,invalid=invalid,
                target=target,seed=seed,proposal=dict(type='independent_uniform_control_displacements',
                half_width_fraction_of_height=scale,gcs_half_widths=gcs_widths or {}),
                status='cancelled' if cancelled is not None and cancelled.is_set() else
                       'target_reached' if len(accepted)>=target else 'proposal_limit',
                interpretation='Proposal-dependent compatible shapes; not calibrated posterior, credible or confidence samples.')
