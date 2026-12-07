"""Internal headless shape fitting and export using saved sessions or the example."""

from .shape_models import cone_parameters
import argparse
from pathlib import Path
import json
import numpy as np
from datetime import datetime


def main():
    parser=argparse.ArgumentParser(description='Fit and export CME geometry from saved observations or the bundled example.')
    parser.add_argument('--session',type=Path,help='Saved per-time folder containing manual_traces.json and images.npz.')
    parser.add_argument('--example',action='store_true',help='Use the bundled offline July 12 STA/STB maps and traces.')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=['gcs','deform','joint','both','export'],default='joint')
    controls=parser.add_mutually_exclusive_group()
    controls.add_argument('--grid',choices=['coarse','detailed','fine','flexible','high'],help='Explicit research-grid alias; omitted for automatic control-count selection.')
    controls.add_argument('--controls',type=int,help='Requested movable controls; uses the nearest supported count (minimum 7, no fixed upper limit). Default: saved selection or 215.')
    parser.add_argument('--shape',type=Path,help='Continue from an exported shape.json.')
    parser.add_argument('--evaluations',type=int,help='Evaluation budget: default 1800 per ordinary stage, or 1000 total for joint fitting.')
    parser.add_argument('--cpus',type=int,default=1,help='CPU processes for candidate batches (deformation) or camera projections (GCS). Default: 1.')
    parser.add_argument('--deform-optimizer',choices=['batch','powell'],default='batch',help='Deformation search method. Batch uses parallel candidate scoring; Powell is the legacy sequential search.')
    parser.add_argument('--tier1',type=float,help='Independent Tier 1 RMS limit [projected Rsun]; defaults to saved joint-session limits or 0.05.')
    parser.add_argument('--tier2',type=float,help='Independent Tier 2 RMS limit [projected Rsun]; defaults to saved joint-session limits or 0.20.')
    parser.add_argument('--resolution',type=int,default=1024)
    parser.add_argument('--ensemble',type=int,default=0,help='Target compatible-shape count; 0 disables sampling.')
    parser.add_argument('--proposals',type=int,default=2000)
    parser.add_argument('--scale',type=float,default=.015,help='Uniform control proposal half-width as fraction of height.')
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    if args.cpus<1:parser.error('--cpus must be a positive integer.')
    if args.evaluations is not None and args.evaluations<1:parser.error('--evaluations must be positive.')
    if args.controls is not None and args.controls<1:parser.error('--controls must be a positive integer.')
    if bool(args.example)==bool(args.session):parser.error('Choose exactly one of --example and --session.')
    from .deformation import (Deformation, FIT_GRID, FIT_GRIDS, FIT_ANCHOR, fit_grid,
                                 nearest_fit_grid, control_count)
    from .deform_fit import make_checks,Projector,fit_shape,sample_compatible,score_rows,scores_for,verification_density
    from .shape_io import export_shape,read_shape,write_json,signature
    from .joint_fit import TESTED_BUDGET,fit_joint_workflow
    from .outline_spline import curve_inputs
    from .tiered_outlines import annotation_curve_inputs
    saved=None
    if args.example:
        from .example import bundled_maps,bundled_annotations,DATE
        maps=bundled_maps();images=dict(enumerate([maps['STA'],maps['STB']]))
        annotation=bundled_annotations();date=DATE
    else:
        from sunpy.map import Map
        annotation=json.loads((args.session/'manual_traces.json').read_text())
        with np.load(args.session/'images.npz',allow_pickle=False) as cache:
            count=len(annotation['images'])
            images={i:Map(cache['data_'+str(i)],json.loads(str(cache['metadata_'+str(i)]))) for i in range(count)}
        raw=annotation.get('epoch_utc') or annotation.get('date') or annotation['images'][0]['date']
        date=datetime.fromisoformat(str(raw).rstrip('Z'))
    annotation_curve_inputs(annotation)
    grids={'coarse':(2,3,3),'detailed':(3,3,4),'fine':(4,4,5),'flexible':FIT_GRIDS[0],'high':FIT_GRIDS[1]}
    initial_grid = (nearest_fit_grid(args.controls) if args.controls is not None
                    else grids[args.grid] if args.grid else FIT_GRID)
    p=annotation['reference'];d=Deformation.identity(initial_grid,FIT_ANCHOR)
    if args.session and args.stage=='joint' and (args.session/'deformable.json').exists():
        saved=json.loads((args.session/'deformable.json').read_text())
        for key in ['images','reference','tier_outlines']:
            if signature(saved['inputs'][key])!=signature(annotation[key]):
                raise ValueError('Saved joint session has inconsistent '+key+'.')
        if signature(curve_inputs(saved['inputs'])) != signature(curve_inputs(annotation)):
            raise ValueError('Saved joint session has inconsistent smooth outline curves.')
        p=saved['inputs']['reference'];d=Deformation.from_dict(saved['deformation'])
    if args.shape:
        stored,d=read_shape(args.shape);p=(cone_parameters(dict(stored['reference_cone'],model='cone')) if stored.get('model')=='cone' else stored['reference_gcs'])
    d=d.with_anchor(FIT_ANCHOR)
    if args.controls is not None:
        target = nearest_fit_grid(args.controls)
        if (saved is not None or args.shape) and control_count(target) == control_count(d.grid):
            target = fit_grid(d.grid)
    elif args.grid:
        target = grids[args.grid]
    elif args.shape:
        target = fit_grid(d.grid)
    elif saved is not None:
        stored_grid = saved.get('settings',{}).get('deformation_grid')
        target = fit_grid(stored_grid) if stored_grid is not None else (FIT_GRIDS[0]
            if all(a<=b for a,b in zip(d.grid,FIT_GRIDS[0])) else FIT_GRID)
    else:
        target = FIT_GRID
    if any(a>b for a,b in zip(d.grid,target)):
        if np.any(d.coefficients):
            raise ValueError('Selected resolution cannot preserve the saved deformation exactly. Reset the shape or choose a grid that retains every current axis degree.')
        d=Deformation.identity(target,FIT_ANCHOR)
    else:
        d=d.elevated(target)
    requested = args.controls
    if requested is None and args.grid is None:
        if args.shape:
            hint = stored.get('provenance',{}).get('requested_controls')
            try:
                requested = (hint if hint is not None and
                    control_count(nearest_fit_grid(hint)) == control_count(target)
                    else control_count(target))
            except ValueError:
                # Optional export preferences cannot change a valid physical map.
                requested = control_count(target)
        elif saved is not None:
            requested = saved.get('settings',{}).get('requested_controls')
            if requested is not None and control_count(nearest_fit_grid(requested)) != control_count(target):
                raise ValueError('Saved requested and actual deformation controls disagree.')
    if requested is not None:
        print('Requested controls: {}; using {} controls.'.format(requested,control_count(d.grid)),flush=True)
    else:
        print('Using {} deformation controls.'.format(control_count(d.grid)),flush=True)
    outlines=annotation.get('tier_outlines')
    if outlines is None:outlines={v:{'1':[arc]} for v,arc in annotation['outlines'].items()}
    tolerances={str(v):dict((saved or {}).get('inputs',{}).get('tolerances_rsun',{}).get(str(v),{'1':.05,'2':.20})) for v in images}
    for limits in tolerances.values():
        if args.tier1 is not None:limits['1']=args.tier1
        if args.tier2 is not None:limits['2']=args.tier2
    checks=make_checks(outlines,images,tolerances,**curve_inputs(annotation))
    traced={c['view']:images[c['view']] for c in checks}
    projector=Projector(traced,date,args.resolution)
    stages=['gcs','deform'] if args.stage=='both' else [args.stage]
    fit=None
    def progress(info):
        best=info.get('best')
        label='{}/{} {}: '.format(info['stage_index'],info['stage_count'],info['stage_name']) if 'stage_index' in info else ''
        print(label+'Evaluations:',info['evaluations'],'best cost:',best['cost'] if best else None,flush=True)
    for stage in stages:
        if stage=='export':continue
        if stage=='joint':
            fit=fit_joint_workflow(p,d,checks,projector,max_evaluations=args.evaluations or TESTED_BUDGET,
                                   cpus=args.cpus,progress=progress)
        else:
            fit=fit_shape(p,d,checks,projector,stage=stage,max_evaluations=args.evaluations or 1800,progress=progress,
                          cpus=args.cpus,deform_optimizer=args.deform_optimizer)
        p=fit['parameters'];d=Deformation.from_dict(fit['deformation'])
        fit.pop('boundaries',None)
        print(stage,fit['status'],'all components compatible:',fit['compatible'],flush=True)
    verification=Projector(traced,date,max(2048,args.resolution),density=verification_density(d.grid))
    ensemble=sample_compatible(p,d,checks,verification,target=args.ensemble,proposals=args.proposals,
                               scale=args.scale,seed=args.seed) if args.ensemble else None
    errors,ratios=scores_for(checks,verification(p,d))
    final=dict(scores=score_rows(checks,errors),compatible=bool(np.all(ratios<=1)),resolution=max(2048,args.resolution),mesh_density=verification.density,
               optimizer_result=fit)
    result=export_shape(args.output,p,d,date.isoformat()+'Z',
                        provenance=dict(annotations=annotation,tolerances_rsun=tolerances,
                                        requested_controls=requested if requested is not None else control_count(d.grid)),fit=final,ensemble=ensemble)
    write_json(args.output/'fit_report.json',final)
    print('Export:',result,'All final high-resolution checks pass:',final['compatible'],flush=True)


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
