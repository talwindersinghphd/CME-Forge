"""Editable, source-preserving cubic outlines in observation pixels.

Fresh curves interpolate their anchors with limited, common knot tangents.
Explicit parameters and tangents are stored so inserting a point on a curve or
splitting an arc never refits or moves the existing curve.  Scoring transforms
the pixel curve before sampling by physical arclength.
"""
from numbers import Integral

import numpy as np
from scipy.interpolate import CubicHermiteSpline

SPLINE_POLICY = 'cubic-hermite-v1'
LINEAR_POLICY = 'polyline-v1'
_POINT_TOL = 1e-9


def _has_boolean(value):
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype.kind == 'b' or (value.dtype.kind == 'O' and
                                          any(_has_boolean(v) for v in value.flat))
    return isinstance(value, (list, tuple)) and any(_has_boolean(v) for v in value)


def _array(value, name):
    try:
        if _has_boolean(value):
            raise ValueError()
        raw = np.asarray(value)
        if raw.dtype.kind not in 'iuf' or raw.dtype.kind == 'b':
            raise ValueError()
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError('{} must contain finite numeric values.'.format(name))
    if not np.isfinite(result).all():
        raise ValueError('{} must contain finite numeric values.'.format(name))
    return result.copy()


def clean_points(points):
    """Explicitly remove consecutive duplicate clicks and return retained IDs.

    This helper never runs silently when loading a stored spline: its parameter
    and tangent arrays refer to specific anchor indices.
    """
    if isinstance(points, (list, tuple)) and not len(points):
        return np.empty((0, 2)), np.empty(0, dtype=int)
    values = _array(points, 'Outline points')
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError('Outline points must have shape (N, 2).')
    if not len(values):
        return values, np.empty(0, dtype=int)
    keep = [0]
    for index in range(1, len(values)):
        if np.linalg.norm(values[index]-values[keep[-1]]) > _POINT_TOL:
            keep.append(index)
    keep = np.asarray(keep, dtype=int)
    return values[keep], keep


def _points(points):
    values = _array(points, 'Spline points')
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
        raise ValueError('A spline needs at least two points with shape (N, 2).')
    if np.any(np.linalg.norm(np.diff(values, axis=0), axis=1) <= _POINT_TOL):
        raise ValueError('Consecutive spline points must be distinct; clean duplicate clicks explicitly.')
    return values


def _spec_arrays(spec):
    if not isinstance(spec, dict) or spec.get('format') != SPLINE_POLICY:
        raise ValueError('Unsupported outline spline format.')
    if 'parameters' not in spec or 'tangents' not in spec:
        raise ValueError('Stored spline needs parameters and tangents.')
    parameters = _array(spec['parameters'], 'Spline parameters')
    tangents = _array(spec['tangents'], 'Spline tangents')
    with np.errstate(over='ignore', invalid='ignore'):
        intervals = np.diff(parameters)
    if (parameters.ndim != 1 or len(parameters) < 2 or
            not np.isfinite(intervals).all() or np.any(intervals <= 0)):
        raise ValueError('Spline parameters must be a strictly increasing one-dimensional array.')
    if tangents.shape != (len(parameters), 2):
        raise ValueError('Spline tangents must have shape (N, 2), matching the parameters.')
    return parameters, tangents


def _limited_tangents(points, parameters):
    h = np.diff(parameters)
    directions = np.diff(points, axis=0)
    lengths = np.linalg.norm(directions, axis=1)
    unit = directions/lengths[:, None]
    speeds = lengths/h
    tangents = np.empty_like(points)
    tangents[0] = directions[0]/h[0]
    tangents[-1] = directions[-1]/h[-1]

    def between(before, after, speed_before, speed_after):
        direction = before+after
        norm = np.linalg.norm(direction)
        if norm <= 1e-12:
            return np.zeros(2)
        harmonic = 2*min(speed_before, speed_after)/(1+min(speed_before, speed_after)/max(speed_before, speed_after))
        # Each Bezier handle is at most half of either adjacent chord. The
        # bisector points forward along both chords, so every span is monotone
        # along its own chord and cannot acquire a loop or a reversal.
        speed = min(harmonic, 1.5*min(speed_before, speed_after))
        return direction/norm*speed

    for index in range(1, len(points)-1):
        tangents[index] = between(unit[index-1], unit[index], speeds[index-1], speeds[index])
    if len(points) >= 4 and np.linalg.norm(points[0]-points[-1]) <= _POINT_TOL:
        shared = between(unit[-1], unit[0], speeds[-1], speeds[0])
        tangents[0] = tangents[-1] = shared
    return tangents


def _replace_tangents(points, parameters, retained, affected):
    """Refit only knots whose adjacent chords changed during a local edit."""
    affected = set(int(index) for index in affected if 0 <= index < len(points))
    if (len(points) >= 4 and np.linalg.norm(points[0]-points[-1]) <= _POINT_TOL
            and (0 in affected or len(points)-1 in affected)):
        affected.update((0, len(points)-1))
    fresh = _limited_tangents(points, parameters)
    result = retained.copy()
    indices = sorted(affected)
    result[indices] = fresh[indices]
    return result


def _bounds(bounds):
    value = _array(bounds, 'Spline bounds')
    if value.shape != (4,):
        raise ValueError('Spline bounds must be (xmin, xmax, ymin, ymax).')
    xmin, xmax, ymin, ymax = value
    if not xmin < xmax or not ymin < ymax:
        raise ValueError('Spline bounds must have positive width and height.')
    return np.array([xmin, ymin]), np.array([xmax, ymax])


class OutlineSpline:
    """An immutable interpolating cubic Hermite curve in image pixels."""
    def __init__(self, points, parameters, tangents):
        points = _points(points)
        parameters, tangents = _spec_arrays(dict(format=SPLINE_POLICY,
            parameters=parameters, tangents=tangents))
        if len(points) != len(parameters):
            raise ValueError('Spline points, parameters and tangents must have the same length.')
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                polynomial = CubicHermiteSpline(parameters, points, tangents, axis=0,
                                                extrapolate=False)
            if not np.isfinite(polynomial.c).all():
                raise ValueError('Nonfinite spline coefficients.')
        except (ValueError, FloatingPointError):
            raise ValueError('Spline parameters or tangents are numerically invalid.')
        for array in (points, parameters, tangents):
            array.setflags(write=False)
        self.points, self.parameters, self.tangents = points, parameters, tangents
        self._polynomial = polynomial

    @classmethod
    def from_points(cls, points):
        points = _points(points)
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        parameters = distance/distance[-1]
        return cls(points, parameters, _limited_tangents(points, parameters))

    @classmethod
    def from_dict(cls, points, spec):
        if spec is None:
            return cls.from_points(points)
        parameters, tangents = _spec_arrays(spec)
        return cls(points, parameters, tangents)

    def to_dict(self):
        return dict(format=SPLINE_POLICY, parameters=self.parameters.tolist(),
                    tangents=self.tangents.tolist())

    def _query(self, parameter):
        parameter = _array(parameter, 'Spline evaluation parameters')
        lower, upper = self.parameters[[0, -1]]
        tolerance = 1e-12*max(1., abs(lower), abs(upper), upper-lower)
        if np.any(parameter < lower-tolerance) or np.any(parameter > upper+tolerance):
            raise ValueError('Spline evaluation cannot extrapolate beyond the traced arc.')
        return np.clip(parameter, lower, upper)

    def evaluate(self, parameter):
        return np.asarray(self._polynomial(self._query(parameter)), dtype=float)

    def derivative(self, parameter):
        return np.asarray(self._polynomial(self._query(parameter), 1), dtype=float)

    def dense(self, count=512):
        if not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or count < 2:
            raise ValueError('Use at least two integer curve samples.')
        values = self._dense_parameters(int(count), 16)
        return values, self.evaluate(values)

    def _dense_parameters(self, count, per_span):
        # An inserted anchor can later be dragged far away inside a tiny frozen
        # parameter interval. Include every span, irrespective of its width.
        local = np.linspace(0., 1., int(per_span)+1)
        span = self.parameters[:-1, None]+np.diff(self.parameters)[:, None]*local
        return np.unique(np.r_[np.linspace(self.parameters[0], self.parameters[-1], count),
                                span.ravel(), self.parameters])

    def with_tangents(self, tangents):
        return type(self)(self.points, self.parameters, tangents)

    def move(self, index, point):
        if (not isinstance(index, Integral) or isinstance(index, (bool, np.bool_))
                or not 0 <= index < len(self.points)):
            raise ValueError('Choose an existing spline point.')
        point = _array(point, 'Moved spline point')
        if point.shape != (2,):
            raise ValueError('A moved point must contain two coordinates.')
        points = self.points.copy()
        closed = len(points) >= 4 and np.linalg.norm(points[0]-points[-1]) <= _POINT_TOL
        points[index] = point
        if closed and index in (0, len(points)-1):
            points[0] = points[-1] = point
        points = _points(points)
        changed = (0, len(points)-1) if closed and index in (0, len(points)-1) else (index,)
        affected = [neighbor for knot in changed for neighbor in (knot-1, knot, knot+1)]
        tangents = _replace_tangents(points, self.parameters, self.tangents, affected)
        return type(self)(points, self.parameters, tangents)

    def insert(self, parameter):
        value = self._query(parameter)
        if value.ndim != 0:
            raise ValueError('Insert one spline parameter at a time.')
        value = float(value)
        tolerance = 1e-11*max(1., self.parameters[-1]-self.parameters[0])
        point = self.evaluate(value)
        # Frozen parameters can have a tiny interval with a large visible
        # feature after dragging. Parameter proximity alone must not swallow
        # an insertion halfway along that feature.
        existing = np.flatnonzero((np.abs(self.parameters-value) <= tolerance) &
                                 (np.linalg.norm(self.points-point, axis=1) <= _POINT_TOL))
        if len(existing):
            return self, int(existing[0])
        index = int(np.searchsorted(self.parameters, value))
        points = np.insert(self.points, index, point, axis=0)
        parameters = np.insert(self.parameters, index, value)
        tangents = np.insert(self.tangents, index, self.derivative(value), axis=0)
        return type(self)(points, parameters, tangents), index

    def slice(self, start, end):
        """An inclusive index slice, retaining the exact original polynomial."""
        if (not isinstance(start, Integral) or not isinstance(end, Integral) or
                isinstance(start, (bool, np.bool_)) or isinstance(end, (bool, np.bool_)) or
                not 0 <= start < end < len(self.points)):
            raise ValueError('A spline slice needs two distinct ordered anchor indices.')
        take = slice(int(start), int(end)+1)
        return type(self)(self.points[take], self.parameters[take], self.tangents[take])

    def append(self, point):
        point = _array(point, 'Appended spline point')
        if point.shape != (2,):
            raise ValueError('An appended point must contain two coordinates.')
        length = np.linalg.norm(point-self.points[-1])
        if length <= _POINT_TOL:
            raise ValueError('Consecutive spline points must be distinct.')
        old_length = np.linalg.norm(self.points[-1]-self.points[-2])
        step = (self.parameters[-1]-self.parameters[-2])*length/old_length
        points = np.vstack([self.points, point])
        parameters = np.r_[self.parameters, self.parameters[-1]+step]
        retained = np.vstack([self.tangents, np.zeros(2)])
        affected = [len(points)-2, len(points)-1]
        # Appending opens a previously closed arc, so its initial endpoint no
        # longer shares a tangent with the former final endpoint.
        if len(self.points) >= 4 and np.linalg.norm(self.points[0]-self.points[-1]) <= _POINT_TOL:
            affected.append(0)
        tangents = _replace_tangents(points, parameters, retained, affected)
        return type(self)(points, parameters, tangents)

    def remove(self, index):
        if len(self.points) <= 2:
            raise ValueError('Removing this point would leave fewer than two spline anchors.')
        if (not isinstance(index, Integral) or isinstance(index, (bool, np.bool_))
                or not 0 <= index < len(self.points)):
            raise ValueError('Choose an existing spline point.')
        points = np.delete(self.points, index, axis=0)
        parameters = np.delete(self.parameters, index)
        retained = np.delete(self.tangents, index, axis=0)
        affected = [index-1, index]
        if (len(self.points) >= 4 and np.linalg.norm(self.points[0]-self.points[-1]) <= _POINT_TOL
                and index in (0, len(self.points)-1)):
            affected.extend((0, len(points)-1))
        tangents = _replace_tangents(points, parameters, retained, affected)
        return type(self)(points, parameters, tangents)

    def _handles(self):
        h = np.diff(self.parameters)[:, None]/3
        return np.concatenate([self.points[:-1]+h*self.tangents[:-1],
                               self.points[1:]-h*self.tangents[1:]], axis=0)

    def within_bounds(self, bounds, tolerance=1e-9):
        lower, upper = _bounds(bounds)
        values = np.vstack([self.points, self._handles()])
        return bool(np.all(values >= lower-tolerance) and np.all(values <= upper+tolerance))

    def bounded(self, bounds):
        """Keep every Bezier handle inside an image rectangle without moving anchors.

        Convex-hull containment then bounds every point of the complete curve.
        One scale per anchor preserves its common tangent for adjacent spans
        without flattening distant parts of the curve.
        Call this only for a fresh or deliberately edited curve, never silently
        while loading stored geometry.
        """
        lower, upper = _bounds(bounds)
        if np.any(self.points < lower-1e-9) or np.any(self.points > upper+1e-9):
            raise ValueError('Spline anchors must lie inside the image bounds.')
        h = np.diff(self.parameters)/3
        scales = np.ones(len(self.points))
        for index, (point, tangent) in enumerate(zip(self.points, self.tangents)):
            deltas = []
            if index > 0:
                deltas.append(-h[index-1]*tangent)
            if index < len(h):
                deltas.append(h[index]*tangent)
            for delta in deltas:
                for axis in range(2):
                    if delta[axis] > 0:
                        scales[index] = min(scales[index], (upper[axis]-point[axis])/delta[axis])
                    elif delta[axis] < 0:
                        scales[index] = min(scales[index], (lower[axis]-point[axis])/delta[axis])
        scales = np.clip(scales, 0., 1.)
        if len(self.points) >= 4 and np.linalg.norm(self.points[0]-self.points[-1]) <= _POINT_TOL:
            scales[0] = scales[-1] = min(scales[0], scales[-1])
        if np.all(scales == 1.):
            return self
        return self.with_tangents(self.tangents*scales[:, None])

    def weighted_samples(self, count=128, transform=None):
        """Uniform arclength samples after the pixel curve is transformed.

        Fine quadrature resolves every frozen parameter span; inserting an
        on-curve handle does not increase the scoring sample budget.  The final samples are evaluated on the
        actual curve, rather than linearly interpolating between its anchors.
        """
        if not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or count < 2:
            raise ValueError('Use at least two integer arclength samples.')
        mapper = transform
        if mapper is not None and not callable(mapper):
            mapper = getattr(mapper, 'transform', None)
        if transform is not None and not callable(mapper):
            raise ValueError('The curve transform must be callable.')
        def convert(points):
            values = points if mapper is None else mapper(points)
            values = _array(values, 'Transformed spline points')
            if values.shape != points.shape:
                raise ValueError('The curve transform must preserve shape (N, 2).')
            return values
        parameter = self._dense_parameters(max(4097, int(count)*32+1), 64)
        physical = convert(self.evaluate(parameter))
        lengths = np.linalg.norm(np.diff(physical, axis=0), axis=1)
        distance = np.r_[0., np.cumsum(lengths)]
        total = float(np.sum(lengths))
        if not np.isfinite(total) or total <= 1e-12:
            raise ValueError('The traced spline must have positive transformed length.')
        # Pairwise summation gives the total more accurately than the final
        # cumulative sum, especially for thousands of short straight segments.
        distance *= total/distance[-1]
        distance[-1] = total
        keep = np.r_[True, np.diff(distance) > 0]
        locations = np.linspace(0., total, int(count))
        sampled_u = np.interp(locations, distance[keep], parameter[keep])
        sampled_u[0], sampled_u[-1] = self.parameters[[0, -1]]
        result = convert(self.evaluate(sampled_u))
        weights = np.full(int(count), total/(int(count)-1))
        weights[[0, -1]] *= .5
        return result, weights


def curve_inputs(payload):
    """Canonical scientific curve inputs; absent policy preserves old polylines."""
    if not isinstance(payload, dict):
        raise ValueError('Outline inputs must be a dictionary.')
    policy = payload.get('outline_curve_policy', LINEAR_POLICY)
    metadata = payload.get('outline_splines', {})
    if policy is None:
        policy = LINEAR_POLICY
    if policy == LINEAR_POLICY:
        if metadata is not None and metadata != {}:
            raise ValueError('Spline geometry needs an explicit spline outline policy.')
        return {}
    if policy != SPLINE_POLICY:
        raise ValueError('Unsupported outline curve policy.')
    if not isinstance(metadata, dict):
        raise ValueError('Spline outline metadata must be a dictionary.')
    result = {}
    for view, tiers in metadata.items():
        if isinstance(view, (bool, np.bool_)):
            raise ValueError('Spline view keys must be nonnegative integer indices.')
        try:
            index = int(view)
        except (TypeError, ValueError, OverflowError):
            raise ValueError('Spline view keys must be nonnegative integer indices.')
        if index < 0 or (not isinstance(view, (str, Integral))):
            raise ValueError('Spline view keys must be nonnegative integer indices.')
        key = str(index)
        if key in result or not isinstance(tiers, dict):
            raise ValueError('Spline view metadata is duplicated or malformed.')
        rows = {}
        for tier, arcs in tiers.items():
            tier = str(tier)
            if tier not in ('1', '2') or tier in rows or not isinstance(arcs, (list, tuple)):
                raise ValueError('Spline tier metadata is duplicated or malformed.')
            values = []
            for spec in arcs:
                if spec is None:
                    values.append(None)
                else:
                    parameters, tangents = _spec_arrays(spec)
                    values.append(dict(format=SPLINE_POLICY, parameters=parameters.tolist(),
                                       tangents=tangents.tolist()))
            rows[tier] = values
        result[key] = rows
    return dict(outline_curve_policy=SPLINE_POLICY, outline_splines=result)
