"""Source-aware segments of the union of a projected triangle surface.

Each returned point remains attached to an original mesh edge.  The union is
computed in two dimensions: an edge is exposed only where triangles cover one
side of it and leave the other side empty.  This preserves concavities and
clips edges hidden by overlapping projected faces, without a convex hull or a
new geometry dependency.  An optional filled-exterior raster boundary removes
hole boundaries and image-crop portions to the raster's own resolution.
"""
import numpy as np
from scipy.spatial import cKDTree


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _empty():
    return dict(ids=np.empty((0, 2), dtype=int),
                intervals=np.empty((0, 2), dtype=float),
                points=np.empty((0, 2, 2), dtype=float))


def _triangles(faces):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] not in (3, 4) or faces.dtype.kind not in 'iu':
        raise ValueError('Faces must contain integer triangle or quad vertex indices.')
    if faces.shape[1] == 3:
        return faces.astype(int, copy=False)
    return faces[:, (0, 1, 2, 0, 2, 3)].reshape(-1, 3).astype(int, copy=False)


def _candidate_edges(triangles, points):
    # Evaluate which side of each sorted source edge a face occupies.  An edge
    # shared by faces on both sides is interior irrespective of face winding.
    edges = np.concatenate([triangles[:, (0, 1)], triangles[:, (1, 2)],
                            triangles[:, (2, 0)]])
    third = np.concatenate([triangles[:, 2], triangles[:, 0], triangles[:, 1]])
    edges = np.sort(edges, axis=1)
    sides = _cross(points[edges[:, 1]]-points[edges[:, 0]],
                   points[third]-points[edges[:, 0]])
    unique, inverse = np.unique(edges, axis=0, return_inverse=True)
    positive = np.zeros(len(unique), dtype=bool)
    negative = np.zeros(len(unique), dtype=bool)
    np.logical_or.at(positive, inverse, sides > 0)
    np.logical_or.at(negative, inverse, sides < 0)
    return unique[positive != negative]


def _exposed_intervals(start, finish, triangles, low, high, epsilon):
    direction = finish-start
    length = np.linalg.norm(direction)
    if length <= epsilon:
        return []
    # Bounding boxes are a cheap rejection before half-plane clipping.
    xmin, ymin = np.minimum(start, finish)-epsilon
    xmax, ymax = np.maximum(start, finish)+epsilon
    select = (high[:, 0] >= xmin) & (high[:, 1] >= ymin) & \
             (low[:, 0] <= xmax) & (low[:, 1] <= ymax)
    tri = triangles[select]
    if not len(tri):
        return []
    edge = np.roll(tri, -1, axis=1)-tri
    norms = np.linalg.norm(edge, axis=2)
    a = _cross(edge, direction)
    b = _cross(edge, start-tri)
    parallel = np.abs(a) <= np.maximum(norms*length, 1.)*1e-12
    tolerance = np.maximum(norms, 1.)*epsilon
    valid = ~np.any(parallel & (b < -tolerance), axis=1)
    roots = np.zeros_like(a)
    np.divide(-b, a, out=roots, where=~parallel)
    lower = np.maximum(0., np.max(np.where((a > 0) & ~parallel, roots, -np.inf), axis=1))
    upper = np.minimum(1., np.min(np.where((a < 0) & ~parallel, roots, np.inf), axis=1))
    valid &= upper-lower > 1e-11
    if not np.any(valid):
        return []
    # A triangle whose edge is collinear with the tested line covers only one
    # infinitesimal side.  All strictly crossing triangles cover both sides.
    on_line = parallel & (np.abs(b) <= tolerance)
    normal = np.array([-direction[1], direction[0]])/length
    side = _cross(edge, normal)
    left = ~np.any(on_line & (side < -np.maximum(norms, 1.)*1e-12), axis=1)
    right = ~np.any(on_line & (side > np.maximum(norms, 1.)*1e-12), axis=1)
    lower, upper, left, right = lower[valid], upper[valid], left[valid], right[valid]
    events = np.r_[0., 1., lower, upper]
    values, inverse = np.unique(events, return_inverse=True)
    changes = np.zeros((len(values), 2), dtype=int)
    n = len(lower)
    np.add.at(changes, inverse[2:2+n], np.column_stack((left, right)).astype(int))
    np.add.at(changes, inverse[2+n:], -np.column_stack((left, right)).astype(int))
    counts = np.cumsum(changes, axis=0)[:-1]
    exposed = (counts[:, 0] > 0) != (counts[:, 1] > 0)
    exposed &= np.diff(values) > 1e-11
    # Join neighboring exposed intervals on the same source edge.  Tiny
    # roundoff splits at coincident triangle intersections are immaterial.
    result = []
    for a0, a1 in zip(values[:-1][exposed], values[1:][exposed]):
        if result and a0-result[-1][1] <= 1e-10:
            result[-1][1] = float(a1)
        else:
            result.append([float(a0), float(a1)])
    return result


def _raster_parts(interval, start, finish, tree, pixel_scale):
    """Keep pieces near the filled exterior at the raster's spatial accuracy."""
    a, b = interval
    length = (b-a)*np.linalg.norm(finish-start)
    count = max(1, int(np.ceil(length/(2*pixel_scale))))
    centers = a+(np.arange(count)+.5)*(b-a)/count
    sample = start+centers[:, None]*(finish-start)
    keep = tree.query(sample)[0] <= 2.5*pixel_scale
    changes = np.diff(np.r_[False, keep, False].astype(int))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return [[a+i*(b-a)/count, a+j*(b-a)/count] for i, j in zip(starts, ends)]


def exterior_segments(projected, faces, boundary=None, pixel_scale=1.0):
    """Return exposed source edges as ``ids``, ``intervals`` and ``points``.

    ``ids[k]`` are two original mesh vertices. ``intervals[k]`` specifies the
    retained range along that edge, so the endpoints are exactly
    ``(1-t)*projected[i] + t*projected[j]``.  Triangle winding may be arbitrary.
    Supplying the existing, hole-filled raster exterior removes inner hole
    loops and cropped regions within 2.5 raster pixels; the analytic union
    itself does not fill holes.  No field-of-view edge is invented.
    """
    projected = np.asarray(projected, dtype=float)
    if projected.ndim != 2 or projected.shape[1] != 2 or not np.isfinite(projected).all():
        raise ValueError('Use finite projected coordinates with shape (N, 2).')
    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError('Pixel scale must be positive and finite.')
    triangles = _triangles(faces)
    if triangles.size and (triangles.min() < 0 or triangles.max() >= len(projected)):
        raise ValueError('A face refers to a missing projected vertex.')
    if not triangles.size or not len(projected):
        return _empty()
    coordinates = projected[triangles]
    extent = max(1., float(np.ptp(projected, axis=0).max()))
    epsilon = extent*1e-10
    areas = _cross(coordinates[:, 1]-coordinates[:, 0], coordinates[:, 2]-coordinates[:, 0])
    usable = np.abs(areas) > epsilon*epsilon
    triangles, coordinates, areas = triangles[usable], coordinates[usable], areas[usable]
    if not len(triangles):
        return _empty()
    candidates = _candidate_edges(triangles, projected)
    coordinates = coordinates.copy()
    coordinates[areas < 0] = coordinates[areas < 0][:, (0, 2, 1)]
    low, high = coordinates.min(axis=1), coordinates.max(axis=1)
    tree = None
    if boundary is not None:
        boundary = np.asarray(boundary, dtype=float)
        if boundary.ndim != 2 or boundary.shape[1] != 2 or not np.isfinite(boundary).all():
            raise ValueError('Use a finite raster boundary with shape (N, 2).')
        if not len(boundary):
            return _empty()
        tree = cKDTree(boundary)
        # Reject edges that cannot reach the supplied raster exterior before
        # the more costly triangle clipping. Sampling has a conservative
        # Lipschitz margin, so a short exposed piece between samples survives.
        sample_points, sample_lengths, margins = [], [], []
        for i, j in candidates:
            start, finish = projected[i], projected[j]
            length = np.linalg.norm(finish-start)
            count = max(1, int(np.ceil(length/(4*pixel_scale))))
            local = (np.arange(count)+.5)/count
            sample_points.append(start+local[:, None]*(finish-start))
            sample_lengths.append(count)
            margins.append(2.5*pixel_scale+length/(2*count))
        if sample_points:
            distances = tree.query(np.concatenate(sample_points))[0]
            offsets = np.r_[0, np.cumsum(sample_lengths)[:-1]]
            near = np.minimum.reduceat(distances, offsets) <= np.asarray(margins)
            candidates = candidates[near]
    # A triangle that meets a segment has its bounding-box center within the
    # sum of the segment half-length and triangle half-diagonal. This exact
    # broad phase avoids scanning every surface triangle for every edge.
    radius = float(np.linalg.norm(high-low, axis=1).max())/2
    spatial = cKDTree((low+high)*.5)
    starts, finishes = projected[candidates[:, 0]], projected[candidates[:, 1]]
    neighborhoods = spatial.query_ball_point((starts+finishes)*.5,
        np.linalg.norm(finishes-starts, axis=1)/2+radius+epsilon)
    ids, intervals, points = [], [], []
    for (i, j), nearby in zip(candidates, neighborhoods):
        start, finish = projected[i], projected[j]
        for interval in _exposed_intervals(start, finish, coordinates[nearby], low[nearby], high[nearby], epsilon):
            parts = [interval] if tree is None else _raster_parts(interval, start, finish, tree, pixel_scale)
            for part in parts:
                if part[1]-part[0] <= 1e-10:
                    continue
                ids.append((i, j))
                intervals.append(part)
                points.append(start+np.asarray(part)[:, None]*(finish-start))
    if not ids:
        return _empty()
    return dict(ids=np.asarray(ids, dtype=int), intervals=np.asarray(intervals, dtype=float),
                points=np.asarray(points, dtype=float))


def nearest_segments(points, segments):
    """Return nearest segment indices, local fractions and closest coordinates.

    Fractions parameterize the *returned segment*, from 0 to 1. Combine them
    with ``segments['intervals']`` to recover the source-edge interpolation.
    Distances are exact Euclidean point-to-segment distances, not vertex-only
    distances. Chunking bounds temporary storage for long traced outlines.
    """
    points = np.asarray(points, dtype=float)
    lines = np.asarray(segments['points'] if isinstance(segments, dict) else segments, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('Use finite query coordinates with shape (N, 2).')
    if lines.ndim != 3 or lines.shape[1:] != (2, 2) or not np.isfinite(lines).all():
        raise ValueError('Use finite segment endpoints with shape (M, 2, 2).')
    if not len(points):
        return np.empty(0, dtype=int), np.empty(0), np.empty((0, 2))
    if not len(lines):
        raise ValueError('No exterior segments are available for correspondence.')
    start, direction = lines[:, 0], lines[:, 1]-lines[:, 0]
    norm2 = np.einsum('ij,ij->i', direction, direction)
    denominator = np.where(norm2 > 0, norm2, 1.)
    indices, fractions, closest = [], [], []
    chunk = max(1, min(128, 262144//len(lines)))
    for offset in range(0, len(points), chunk):
        delta = points[offset:offset+chunk, None, :]-start
        local = np.clip(np.einsum('nmi,mi->nm', delta, direction)/denominator, 0., 1.)
        q = start+local[:, :, None]*direction
        distance2 = np.sum((points[offset:offset+chunk, None, :]-q)**2, axis=2)
        index = np.argmin(distance2, axis=1)
        row = np.arange(len(index))
        indices.append(index)
        fractions.append(local[row, index])
        closest.append(q[row, index])
    return np.concatenate(indices), np.concatenate(fractions), np.concatenate(closest)
