"""The original bounded GCS compatibility search, available without a Qt worker."""

from .shape_models import is_cone, row_parameters, CONE_POLICY
import copy
from numbers import Integral
import threading

import numpy as np

from .historical_sampling import guided_candidates, load_history, DEFAULT_HISTORY
from .outline_uncertainty import PARAMETERS, search_candidates, search_halfwidth, GCS_GEOMETRY_POLICY
from .tiered_outlines import prepare_checks, check_error, allowed_rms
from .search_scoring import (available_cpus, project_boundaries, score_candidate,
                             create_scoring_pool, parallel_scores)
from .outline_spline import curve_inputs


def validate_candidate_design(config):
    """Validate search controls without generating the proposal batch."""
    if is_cone(config['reference']) and config.get('sampling') == 'historical-mixture':
        raise ValueError('Historical GCS differences do not describe cone parameters. Use bounded ranges in cone mode.')
    if is_cone(config['reference']) and any(config['scales'].get(k, 0) != 0 for k in ('tilt','kappa')):
        raise ValueError('Cone searches vary latitude, longitude, height and half opening angle only.')
    halfwidth = search_halfwidth(config['scales'], config['multiplier'], config['exponent'])
    if config.get('sampling') == 'historical-mixture':
        fraction = config.get('broad_fraction', .30)
        if not 0 <= fraction <= 1:
            raise ValueError('Broad fraction must be 0..1.')
        load_history(config.get('history_path', DEFAULT_HISTORY), config['date'][:10])
    return halfwidth


def candidate_design(config, cancelled=None):
    args = (config['reference'], config['scales'], config['multiplier'],
            config['exponent'], config['seed'])
    if config.get('sampling') == 'historical-mixture':
        return guided_candidates(*args, history_path=config.get('history_path', DEFAULT_HISTORY),
            exclude_date=config['date'][:10], broad_fraction=config.get('broad_fraction', .30),
            cancelled=cancelled)
    values, offsets, invalid, halfwidth = search_candidates(*args)
    return (values, offsets, invalid, halfwidth, np.full(len(values), 'broad'),
            np.full(len(values), -1), dict(method='Uniform bounded Sobol search.', geometry_policy=CONE_POLICY if is_cone(config['reference']) else GCS_GEOMETRY_POLICY))


def generate_gcs(config, images, date, cancelled=None, progress=None):
    """Keep the first N compatible, distinct GCS proposals in proposal order.

    Acceptance is exactly the original per-view/per-tier rule. It is separate
    from the independent absolute RMS limits used for final deformed members.
    """
    c = copy.deepcopy(config)
    c.update(curve_inputs(c))
    c['geometry_policy'] = CONE_POLICY if is_cone(c['reference']) else GCS_GEOMETRY_POLICY
    from .deformation import validate_reference
    validate_reference(c['reference'])
    if cancelled is None:
        cancelled = threading.Event()
    target, budget, cpus = c['target_accepted'], c['max_proposals'], c.get('cpus', 1)
    for name, value in [('member count', target), ('proposal budget', budget), ('CPUs', cpus)]:
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError('Use a positive integer '+name+'.')
    if not isinstance(c['exponent'], Integral) or isinstance(c['exponent'], bool) or not 1 <= c['exponent'] <= 20:
        raise ValueError('Use a Sobol batch exponent from 1 to 20.')
    batch_size = 2**c['exponent']
    if not batch_size <= budget <= 2**20:
        raise ValueError('Proposal budget must cover a complete batch and be at most 1048576.')
    checks = prepare_checks(c, images)
    if not checks:
        raise ValueError('Draw at least one outline before generating a GCS ensemble.')
    boundaries = project_boundaries(c['reference'], date, images, c['resolution'], c.get('mesh_density', 1))
    baseline = {check['key']: check_error(check, boundaries[check['view']]) for check in checks}
    if not np.isfinite(list(baseline.values())).all():
        raise ValueError('Reference GCS must have finite outline scores.')
    cpus = min(int(cpus), available_cpus())
    pool, records, seen, batches = None, [], set(), []
    proposed = tested = invalid = duplicates = 0
    def stopped():
        return cancelled is not None and cancelled.is_set()
    try:
        while proposed+batch_size <= budget and len(records) < target and not stopped():
            design = dict(c, seed=(c['seed']+len(batches)) % 2**32)
            values, offsets, bad, _, labels, cases, info = candidate_design(design)
            keep = []
            for i, row in enumerate(values):
                key = tuple(row)
                if key not in seen:
                    seen.add(key)
                    keep.append(i)
            duplicates += len(values)-len(keep)
            invalid += int(bad)
            values, offsets, labels, cases = [a[keep] for a in (values, offsets, labels, cases)]
            start = proposed
            proposed += batch_size
            if cpus > 1 and pool is None and len(values):
                pool = create_scoring_pool(c, images, date, baseline, cpus)
            if cpus > 1:
                rows = parallel_scores(values, c, images, date, baseline, cpus, cancelled, pool=pool)
            else:
                rows = ((i, *score_candidate(row, c, images, date, checks, baseline))
                        for i, row in enumerate(values))
            try:
                for i, scores, outline in rows:
                    if stopped():
                        break
                    tested += 1
                    if outline is not None:
                        records.append(dict(parameters=row_parameters(values[i], c['reference']),
                            offsets=offsets[i].tolist(), scores=np.asarray(scores).tolist(),
                            proposal_source=str(labels[i]), historical_case=int(cases[i]),
                            candidate_ordinal=start+int(i)))
                    if progress is not None:
                        progress(dict(phase='gcs', tested=tested, accepted=len(records), target=target))
                    if len(records) >= target:
                        break
            finally:
                rows.close()
            batches.append(dict(seed=design['seed'], sampling_info=info))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return dict(format='gcs-seed-ensemble-v1', config=c, seeds=records, tested=tested,
        proposed=proposed, invalid_geometry=invalid, duplicate_proposals=duplicates, batches=batches,
        score_components=[dict(view=c['view'], tier=c['tier'], manual_rms=baseline[c['key']],
                               allowed_rms=allowed_rms(c, baseline[c['key']])) for c in checks],
        stop_reason='cancelled' if stopped() else 'target_reached' if len(records) >= target else 'proposal_limit',
        interpretation='Proposal-dependent GCS compatibility ensemble; not calibrated confidence or posterior samples.')


def seed_records(search):
    """Accept both the original GUI search result and the portable seed format."""
    if 'seeds' in search:
        return copy.deepcopy(search['seeds'])
    labels, cases = search.get('accepted_sampling_labels', []), search.get('accepted_history_cases', [])
    errors = search.get('errors', [])
    return [dict(parameters=row_parameters(row, search.get('config', {}).get('reference', {})),
                 scores=np.asarray(errors[i]).tolist() if i < len(errors) else [],
                 proposal_source=str(labels[i]) if i < len(labels) else 'unspecified',
                 historical_case=int(cases[i]) if i < len(cases) else -1)
            for i, row in enumerate(search['accepted'])]
