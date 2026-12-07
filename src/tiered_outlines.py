"""Separate, baseline-relative outline checks for each view and confidence tier."""
import numpy as np
from scipy.spatial import cKDTree
from .distance_metric import PHYSICAL_UNIT, ProjectedDistance, score_unit
from .outline_uncertainty import resample_trace, outline_error
from .outline_spline import OutlineSpline, SPLINE_POLICY, curve_inputs, clean_points

TIERS = ('1', '2')
COLORS = {'1': 'cyan', '2': '#ffcc33'}
PERCENT_ALLOWANCE = 'percent_of_manual_rms'
ABSOLUTE_ALLOWANCE = 'absolute'
DEFAULT_ALLOWANCES = {'1': 10., '2': 20.}


def annotation_curve_inputs(payload):
    """Validate a saved annotation's version before using its target geometry."""
    version = payload.get('format')
    known = tuple('gcs-outlines-v{}'.format(i) for i in range(1, 6))
    if version is not None and version not in known:
        raise ValueError('Unknown outline annotation format: ' + str(version))
    curves = curve_inputs(payload)
    if version == 'gcs-outlines-v5' and not curves:
        raise ValueError('Version 5 annotations require a supported smooth outline policy.')
    if curves and version is not None and version != 'gcs-outlines-v5':
        raise ValueError('Smooth outlines require gcs-outlines-v5 annotations.')
    return curves


def allowance_mode(config):
    # Untagged configurations retain their historical additive meaning.
    mode = config.get('allowance_mode', ABSOLUTE_ALLOWANCE)
    if mode not in (PERCENT_ALLOWANCE, ABSOLUTE_ALLOWANCE):
        raise ValueError('Unknown RMS allowance mode: ' + str(mode))
    return mode


def allowed_rms(check, manual_rms):
    if allowance_mode(check) == PERCENT_ALLOWANCE:
        return manual_rms * (1 + check['allowance'] / 100.)
    return manual_rms + check['allowance']


def sample_arcs(arcs):
    """Arclength quadrature over disconnected arcs, never joining their gaps."""
    points, weights = [], []
    for arc in arcs:
        if not len(arc):
            continue
        raw = np.asarray(arc, dtype=float)
        sampled = resample_trace(raw)
        length = np.linalg.norm(np.diff(raw, axis=0), axis=1).sum()
        w = np.full(len(sampled), length / (len(sampled) - 1))
        w[[0, -1]] *= .5
        points.append(sampled)
        weights.append(w)
    if not points:
        raise ValueError('Draw at least one arc with two distinct points.')
    return np.concatenate(points), np.concatenate(weights)


def sample_spline_arcs(arcs, specs=None, transform=None):
    """Sample the same pixel-space curves displayed by the editor.

    Coordinate conversion happens along the curve, before physical arclength
    resampling. Interpolating already converted anchors would define a different
    target under a nonlinear observation WCS.
    """
    if specs is not None and len(specs) != len(arcs):
        raise ValueError('Spline metadata must match every outline arc.')
    points, weights = [], []
    for index, arc in enumerate(arcs):
        raw = np.asarray(arc, dtype=float)
        if len(raw) and (raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all()):
            raise ValueError('Outline anchors must be finite image coordinates.')
        spec = None if specs is None else specs[index]
        if len(raw) < 2:
            if spec is not None:
                raise ValueError('Incomplete outline arcs cannot contain spline metadata.')
            continue
        if spec is None:
            raw, _ = clean_points(raw)
            if len(raw) < 2:
                continue
            curve = OutlineSpline.from_points(raw)
        else:
            curve = OutlineSpline.from_dict(raw, spec)
        sampled, quadrature = curve.weighted_samples(128, transform=transform)
        points.append(sampled)
        weights.append(quadrature)
    if not points:
        raise ValueError('Draw at least one arc with two distinct points.')
    return np.concatenate(points), np.concatenate(weights)


def weighted_error(sample, boundary):
    points, weights = sample
    distances = cKDTree(boundary).query(points)[0]
    return float(np.sqrt(np.average(distances ** 2, weights=weights)))


def prepare_checks(config, images=None):
    """Each check is independent; no tier can compensate for another tier."""
    checks = []
    mode = allowance_mode(config)
    physical = score_unit(config) == PHYSICAL_UNIT
    curves = curve_inputs(config)
    spline = curves.get('outline_curve_policy') == SPLINE_POLICY
    metadata = curves.get('outline_splines', {})
    if spline and 'tier_outlines' not in config:
        raise ValueError('Spline outlines require tiered image-coordinate arcs.')
    outlines = config.get('tier_outlines', {})
    if spline:
        normalized = {}
        for view, groups in outlines.items():
            key = str(int(view))
            if key in normalized:
                raise ValueError('An outline view must occur only once.')
            normalized[key] = groups
        outlines = normalized
    for view, groups in metadata.items():
        raw_groups = outlines.get(view)
        if raw_groups is None:
            raise ValueError('Spline metadata refers to an untraced view.')
        for tier, specs in groups.items():
            if tier not in raw_groups or len(specs) != len(raw_groups[tier]):
                raise ValueError('Spline metadata must match its view, tier and arc count.')
            for arc, spec in zip(raw_groups[tier], specs):
                if spec is not None:
                    # Validate even incomplete or otherwise unscored arcs. Metadata
                    # may never be silently discarded when restoring a target.
                    OutlineSpline.from_dict(arc, spec)
    metrics = {}
    def metric_for(view):
        if not physical:
            return None
        view = int(view)
        if images is None or view not in images:
            raise ValueError('Physical scoring needs the observation map for every traced view.')
        if view not in metrics:
            metrics[view] = ProjectedDistance(images[view])
        return metrics[view]
    def convert(view, points):
        metric = metric_for(view)
        return points if metric is None else metric.transform(points)
    if 'tier_outlines' not in config:
        for view, points in sorted(config['outlines'].items(), key=lambda p: int(p[0])):
            allowance = float(config['tolerances'][str(view)])
            if not np.isfinite(allowance) or allowance < 0:
                raise ValueError('Allowances must be finite and nonnegative.')
            checks.append(dict(key=int(view), view=int(view), tier=None,
                sample=resample_trace(convert(view, points)), metric=metrics.get(int(view)),
                allowance=allowance, allowance_mode=mode))
        return checks
    for view, tiers in sorted(outlines.items(), key=lambda p: int(p[0])):
        minimum = 2 if spline else 1
        nonempty = {tier: [a for a in arcs if len(a) >= minimum] for tier, arcs in tiers.items()
                    if any(len(a) >= minimum for a in arcs)}
        if any(t not in TIERS for t in nonempty):
            raise ValueError('Tier must be 1 or 2.')
        allowances = config['tier_tolerances'][str(view)]
        if mode == ABSOLUTE_ALLOWANCE and '1' in nonempty and '2' in nonempty and allowances['2'] < allowances['1']:
            raise ValueError('Tier 2 must have at least as much additional flexibility as Tier 1.')
        for tier in TIERS:
            if tier not in nonempty:
                continue
            allowance = float(allowances[tier])
            if not np.isfinite(allowance) or allowance < 0:
                raise ValueError('Tier allowances must be finite and nonnegative.')
            if spline:
                specs = metadata.get(str(view), {}).get(tier)
                def transform(points, view=view):
                    pixels = np.asarray(points, dtype=float)
                    if images is not None and int(view) in images:
                        height, width = images[int(view)].data.shape
                        if ((pixels[:, 0] < 0).any() or (pixels[:, 0] >= width).any() or
                                (pixels[:, 1] < 0).any() or (pixels[:, 1] >= height).any()):
                            raise ValueError('The smooth outline leaves the image; move its control points inward.')
                    return convert(view, pixels)
                sample = sample_spline_arcs(tiers[tier], specs, transform=transform)
            else:
                sample = sample_arcs([convert(view, arc) for arc in nonempty[tier]])
            checks.append(dict(key='view_{}_tier_{}'.format(view, tier), view=int(view), tier=tier,
                               sample=sample, metric=metrics.get(int(view)),
                               allowance=allowance, allowance_mode=mode))
    if not checks:
        raise ValueError('Draw at least one outline arc with two distinct points.')
    return checks


def check_error(check, boundary):
    if check.get('metric') is not None:
        boundary = check['metric'].transform(boundary)
    return weighted_error(check['sample'], boundary) if check['tier'] is not None else outline_error(check['sample'], boundary)


def check_errors(checks, boundaries):
    """Score all tiers, transforming/indexing each view's boundary just once."""
    trees, scores = {}, []
    for check in checks:
        metric = check.get('metric')
        key = (check['view'], id(metric))
        if key not in trees:
            boundary = boundaries[check['view']]
            if metric is not None:
                boundary = metric.transform(boundary)
            trees[key] = cKDTree(boundary)
        if check['tier'] is not None:
            points, weights = check['sample']
            distances = trees[key].query(points)[0]
            scores.append(float(np.sqrt(np.average(distances ** 2, weights=weights))))
        else:
            distances = trees[key].query(check['sample'])[0]
            scores.append(float(np.sqrt(np.mean(distances ** 2))))
    return scores


def passes_checks(scores, baseline, checks):
    if len(scores) != len(checks):
        raise ValueError('Every view/tier needs a score.')
    return all(np.isfinite(score) and score <= allowed_rms(check, baseline[check['key']])
               for score, check in zip(scores, checks))


def move_segment(tiers, source_tier, arc_index, segment_index, target_tier):
    """Move one edge without inventing bridges or discarding adjacent edges."""
    if source_tier == target_tier:
        return
    arc = tiers[source_tier][arc_index]
    if not 0 <= segment_index < len(arc) - 1:
        raise ValueError('Invalid segment index.')
    edge = arc[segment_index:segment_index + 2]
    pieces = [p for p in (arc[:segment_index + 1], arc[segment_index + 1:]) if len(p) >= 2]
    tiers[source_tier][arc_index:arc_index + 1] = pieces
    tiers.setdefault(target_tier, []).append(edge)
