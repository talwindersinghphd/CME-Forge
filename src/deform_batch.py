"""Deterministic batch direct search over complete 3D deformation candidates.

Complete coordinate polls, combined moves and pattern extrapolations share a
single evaluation budget. Fixed candidate order makes results independent of CPU
count when a run finishes without cancellation. Each process scores all views
of one candidate; no nested per-camera pools are created.
"""

from .shape_models import copy_parameters
from concurrent.futures import ProcessPoolExecutor, wait
import multiprocessing
from numbers import Integral
import os
import time

import numpy as np

from .deformation import Deformation, validate_reference
from .deform_fit import compatibility, objective_name, Projector, regularity, scores_for, score_rows, validate_checks
from .search_scoring import available_cpus

_worker_problem = None
_worker_thread_limit = None


class DeformationProblem:
    def __init__(self, parameters, deformation, checks, projector, magnitude=.01,
                 smoothness=.05, displacement_bound=.3, active=None, project_feasible=False):
        validate_reference(parameters);deformation.validate();validate_checks(checks)
        if not np.isfinite([magnitude,smoothness,displacement_bound]).all() or min(magnitude,smoothness)<0 or displacement_bound<=0:
            raise ValueError('Regularization must be nonnegative; displacement bound must be positive.')
        self.parameters=copy_parameters(parameters)
        self.deformation=deformation
        self.checks=checks;self.projector=projector
        self.magnitude=magnitude;self.smoothness=smoothness;self.bound=displacement_bound
        self.project_feasible=bool(project_feasible)
        self.vector=deformation.vector()
        if active is None:active=np.arange(len(self.vector))
        values=np.asarray(active)
        if values.ndim!=1 or not len(values) or values.dtype.kind not in 'iu':
            raise ValueError('Select distinct integer free-control coordinates.')
        self.active=values.astype(int)
        if len(np.unique(self.active))!=len(self.active) or np.any(self.active<0) or np.any(self.active>=len(self.vector)):
            raise ValueError('Select distinct valid free-control coordinates.')
        self.initial=self.vector[self.active].copy()
        if np.max(np.abs(self.initial))>self.bound:
            raise ValueError('Displacement search bound is smaller than the current controls.')

    def evaluate(self,x):
        try:
            vector=self.vector.copy();vector[self.active]=x
            d=self.deformation.with_vector(vector)
            if self.project_feasible:
                bound=d.derivative_bound
                if bound>.84999:d=Deformation(d.coefficients*(.84999/bound),d.anchor_mode)
            d.validate()
            errors,ratios=scores_for(self.checks,self.projector(self.parameters,d))
            if not np.isfinite(ratios).all():raise ValueError('Nonfinite outline score.')
            penalty = ratios if objective_name(self.checks) == 'mean_squared_rms_rsun' else np.maximum(0., ratios-1.)
            cost=float(np.mean(penalty**2))+regularity(d,self.magnitude,self.smoothness)
            return dict(parameters=self.parameters.copy(),deformation=d.to_dict(),cost=cost,
                        scores=score_rows(self.checks,errors),compatible=compatibility(self.checks, errors))
        except (ValueError,FloatingPointError):
            return None

    def worker_inputs(self):
        p=self.projector
        views={}
        for view,image in p.images.items():
            metadata=dict(image.meta)
            # Preserve the map's actual radius convention explicitly. Otherwise
            # worker-local WCS transforms repeatedly log the same fallback.
            if 'rsun_ref' not in metadata:metadata['rsun_ref']=float(image.rsun_meters.to_value('m'))
            views[view]=(image.data.shape,metadata)
        # Keep the already converted trace samples, but replace each distance
        # metric's image with worker-local WCS instead of pickling image pixels.
        checks=[dict(c,metric=bool(c.get('metric') is not None)) for c in self.checks]
        return dict(parameters=self.parameters,deformation=self.deformation.to_dict(),checks=checks,
                    views=views,date=p.date,resolution=p.resolution,density=p.density,
                    magnitude=self.magnitude,smoothness=self.smoothness,
                    displacement_bound=self.bound,active=self.active,project_feasible=self.project_feasible)


def _init_candidate_worker(settings):
    from sunpy.map import Map
    from threadpoolctl import threadpool_limits
    from .distance_metric import ProjectedDistance
    global _worker_problem,_worker_thread_limit
    _worker_thread_limit=threadpool_limits(limits=1)
    settings=dict(settings)
    views=settings.pop('views')
    images={view:Map(np.broadcast_to(np.zeros((1,1)),shape),metadata)
            for view,(shape,metadata) in views.items()}
    projector=Projector(images,settings.pop('date'),settings.pop('resolution'),settings.pop('density'))
    metrics={view:ProjectedDistance(images[view]) for view in
             {c['view'] for c in settings['checks'] if c['metric']}}
    settings['checks']=[dict(c,metric=metrics[c['view']] if c['metric'] else None) for c in settings['checks']]
    settings['deformation']=Deformation.from_dict(settings['deformation'])
    _worker_problem=DeformationProblem(projector=projector,**settings)


def _evaluate_candidate(x):
    return os.getpid(),_worker_problem.evaluate(x)


class CandidateEvaluator:
    """Ordered, bounded submissions with a single persistent spawn pool."""
    def __init__(self,problem,cpus):
        if not isinstance(cpus,Integral) or isinstance(cpus,bool) or cpus<1:
            raise ValueError('CPU count must be a positive integer.')
        if cpus>1 and not isinstance(problem.projector,Projector):
            raise ValueError('Parallel fitting requires the WCS Projector; use cpus=1 for a custom projector.')
        self.problem=problem;self.requested_cpus=int(cpus)
        self.cpu_workers=min(int(cpus),available_cpus(),2*len(problem.active))
        self.pool=None;self.worker_pids=set()

    def __enter__(self):return self

    def evaluate(self,values,cancelled=None):
        def stopped():return cancelled is not None and cancelled.is_set()
        if self.cpu_workers==1:
            for x in values:
                if stopped():break
                yield x,self.problem.evaluate(x)
            return
        if stopped() or not len(values):return
        if self.pool is None:
            self.pool=ProcessPoolExecutor(max_workers=self.cpu_workers,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=_init_candidate_worker,initargs=(self.problem.worker_inputs(),))
        pending=[];cursor=0
        try:
            while pending or (cursor<len(values) and not stopped()):
                while cursor<len(values) and len(pending)<self.cpu_workers and not stopped():
                    x=values[cursor];cursor+=1
                    pending.append((x,self.pool.submit(_evaluate_candidate,x)))
                if not pending:break
                x,future=pending.pop(0)
                while not future.done():wait((future,),timeout=.1)
                pid,record=future.result();self.worker_pids.add(pid)
                yield x,record
                # On cancellation, stop submissions but retain every candidate
                # already in flight. Completion order cannot decide the winner.
        finally:
            for _,future in pending:future.cancel()

    def __exit__(self,*exc):
        if self.pool is not None:self.pool.shutdown(wait=True);self.pool=None


def fit_deformation_batch(parameters,deformation,checks,projector,max_evaluations=1800,
                          magnitude=.01,smoothness=.05,displacement_bound=.3,
                          cancelled=None,progress=None,active=None,cpus=1,project_feasible=False):
    if not isinstance(max_evaluations,Integral) or isinstance(max_evaluations,bool) or max_evaluations<1:
        raise ValueError('Use a positive integer evaluation budget.')
    problem=DeformationProblem(parameters,deformation,checks,projector,magnitude,smoothness,displacement_bound,active,project_feasible)
    best=None;best_x=problem.initial.copy();count=0;invalid=0;last=0.;history=[];rounds=0
    step=.04;minimum_step=.000625;seen=set()

    def stopped():return cancelled is not None and cancelled.is_set()

    def remember(x,record):
        nonlocal best,best_x,count,invalid,last
        count+=1
        if record is None:invalid+=1
        elif best is None or record['cost']<best['cost']:
            best=dict(record,evaluations=count);best_x=x.copy()
            entry = dict(evaluation=count, cost=record['cost'])
            if objective_name(checks) == 'mean_squared_rms_rsun':
                entry['max_rms_rsun'] = max(r['rms_rsun'] for r in record['scores'])
            else:
                entry['max_ratio'] = max(r['rms_rsun']/r['tolerance_rsun'] for r in record['scores'])
            history.append(entry)
        now=time.monotonic()
        if progress is not None and now-last>.8:
            progress(dict(evaluations=count,best=best,cpu_workers=evaluator.cpu_workers))
            last=now

    def candidates(raw):
        values=[]
        for x in raw:
            x=np.clip(x,-problem.bound,problem.bound)
            key=tuple(x)
            if key not in seen:
                seen.add(key);values.append(x.copy())
        return values[:max_evaluations-count]

    with CandidateEvaluator(problem,cpus) as evaluator:
        # A cheap first complete score gives cancellation an incumbent before
        # process startup. It also consumes exactly one shared-budget slot.
        if not stopped():
            x=problem.initial.copy();seen.add(tuple(x));remember(x,problem.evaluate(x))
        if best is None and not stopped():raise ValueError('No valid initial projected shape could be evaluated.')
        previous=None
        while not stopped() and count<max_evaluations and step>=minimum_step:
            center=best_x.copy();center_cost=best['cost'];rounds+=1
            raw=[]
            for axis in range(len(center)):
                for sign in [1.,-1.]:
                    x=center.copy();x[axis]+=sign*step;raw.append(x)
            poll=candidates(raw);records=[]
            for x,record in evaluator.evaluate(poll,cancelled):
                remember(x,record);records.append((x,record))
            if stopped() or count>=max_evaluations:break
            # Independent coordinate improvements suggest a joint move. Every
            # combined/extrapolated candidate still receives a full valid score.
            delta=np.zeros_like(center)
            direction_costs=np.full(len(center),center_cost)
            for x,record in records:
                if record is None or record['cost']>=center_cost:continue
                axis=int(np.argmax(np.abs(x-center)))
                if record['cost']<direction_costs[axis]:
                    direction_costs[axis]=record['cost'];delta[axis]=x[axis]-center[axis]
            extra=[center+factor*delta for factor in [1.,.5,.25]] if np.any(delta) else []
            if best['cost']<center_cost:
                move=best_x-center
                extra.extend(center+factor*move for factor in [2.,4.])
            if previous is not None:
                extra.extend(center+factor*(center-previous) for factor in [1.,2.])
            for x,record in evaluator.evaluate(candidates(extra),cancelled):remember(x,record)
            if best['cost']<center_cost-1e-12*max(1.,abs(center_cost)):
                previous=center
            else:
                previous=None;step*=.5
        status='cancelled' if stopped() else 'evaluation_limit' if count>=max_evaluations else 'completed'
        if best is None:
            best=dict(parameters=problem.parameters,deformation=deformation.to_dict(),cost=None,
                      scores=[],compatible=False,evaluations=0)
        best.update(stage='deform',optimizer='batch_pattern',status=status,
                    message={'cancelled':'Cancelled; best evaluated valid shape retained.',
                             'evaluation_limit':'Evaluation budget reached; best evaluated valid shape retained.',
                             'completed':'No improving batch move at the minimum control step.'}[status],
                    total_evaluations=count,invalid_evaluations=invalid,history=history,
                    cpu_workers=evaluator.cpu_workers,requested_cpus=evaluator.requested_cpus,
                    worker_processes_used=len(evaluator.worker_pids),parallelism='candidate_batches',
                    settings=dict(magnitude=magnitude,smoothness=smoothness,displacement_bound=displacement_bound,
                                  evaluation_budget=int(max_evaluations),active_controls=problem.active.tolist(),
                                  project_feasible=bool(project_feasible),
                                  initial_step=.04,minimum_step=minimum_step,poll_rounds=rounds,final_step=step),
                    interpretation='Regularized batch direct search; every candidate is scored against all traced views. Compatibility is checked separately for every view/tier.')
        return best
