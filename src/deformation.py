"""Smooth, invertible volume deformations of a GCS reference shape.

A tensor Bernstein displacement lattice acts in native GCS Cartesian coordinates,
BEFORE orientation. Coefficients are fractions of the reference leading height.
The base plane or only the Sun-center point is fixed. Exact Bernstein subdivision tightens a convex-hull
derivative bound certifying ||Du||<1 throughout [-H,H] x [-H,H] x [0,H], so
identity+u is injective there.
No magnetic field is prescribed by this module.
"""

from .shape_models import is_cone, cone_parameters, cone_mesh, reference_scale
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
from numbers import Real, Integral
from scipy.special import comb, gammaln, xlogy, xlog1py
import numpy as np
from scipy.spatial.transform import Rotation

FORMAT = 'gcs-deformation-v1'
ORIGIN_FORMAT = 'gcs-deformation-v2'
PLANE_ANCHOR = 'base_plane'
ORIGIN_ANCHOR = 'sun_center'
DEFAULT_GRID = (2, 3, 3)
# Standard fitting controls. Legacy base-plane maps remain readable and can be
# elevated and re-anchored without changing their physical geometry.
FIT_GRIDS = ((4, 6, 6), (6, 6, 6))
FIT_GRID = FIT_GRIDS[-1]
CONTROL_COUNT_MIN = 7
FIT_ANCHOR = ORIGIN_ANCHOR
SAFETY_LIMIT = .85
CERTIFICATE_DEPTH = 2
CERTIFICATE_METHOD = 'subdivided_bernstein_spectral_norm_v1'
SOLAR_RADIUS_CM = 6.957e10  # IAU nominal radius used by the image projection.



def fit_grid(grid):
    """Validate a supported tensor grid without accepting booleans or truncation."""
    try:
        values = tuple(grid)
    except TypeError:
        raise ValueError('Use three integer deformation-grid dimensions of at least 2.')
    if len(values) != 3 or any(not isinstance(n, Integral) or isinstance(n, (bool, np.bool_))
                               or n < 2 for n in values):
        raise ValueError('Use three integer deformation-grid dimensions of at least 2.')
    return tuple(int(n) for n in values)



def control_count(grid):
    """Independent vector controls with the Sun-center displacement fixed."""
    nx, ny, nz = fit_grid(grid)
    return nx*ny*nz-1


def nearest_fit_grid(requested):
    """Choose the nearest supported count, preferring higher counts on ties.

    The search grows with the requested count, retaining the original grids for
    smaller requests. Equal-count factorizations prefer a balanced grid, then a
    deterministic canonical axis order. There is no fixed upper grid size.
    """
    if (not isinstance(requested, Integral) or isinstance(requested, (bool, np.bool_))
            or requested < 1):
        raise ValueError('Request a positive integer number of deformation controls.')
    requested = int(requested)
    target = requested+1
    # Find ceil(cube_root(target)) with integer arithmetic. Keep the original
    # search extent for small requests so saved control preferences stay valid.
    low, high = 2, 1 << ((target.bit_length()+2)//3)
    while low < high:
        middle = (low+high)//2
        if middle**3 < target:
            low = middle+1
        else:
            high = middle
    nodes = max(10, low)

    def candidates():
        for nx in range(2, nodes+1):
            for ny in range(nx, nodes+1):
                # For each first pair, only the closest products below/above
                # the target can win. Avoid enumerating every third dimension.
                nz = max(ny, min(nodes, target//(nx*ny)))
                yield nx, ny, nz
                if nz < nodes:
                    yield nx, ny, nz+1

    def rank(grid):
        count = control_count(grid)
        variance = 3*sum(n*n for n in grid)-sum(grid)**2
        return (abs(count-requested), -count, Fraction(grid[-1], grid[0]), variance, grid)
    return min(candidates(), key=rank)


def bernstein(n, t):
    t = np.asarray(t)
    if n > 512:
        # Direct binomial coefficients overflow for high-degree lattices even
        # though the final basis values remain finite, including at endpoints.
        i = np.arange(n+1)
        log_choose = gammaln(n+1)-gammaln(i+1)-gammaln(n-i+1)
        return np.exp(log_choose+xlogy(i, t[..., None])+xlog1py(n-i, -t[..., None]))
    return np.stack([comb(n, i) * t**i * (1-t)**(n-i) for i in range(n+1)], axis=-1)


def derivative_basis(n, t):
    b = bernstein(n-1, t)
    padded = np.pad(b, ((0, 0), (1, 1)))
    return n * (padded[:, :n+1] - padded[:, 1:n+2])


def _contract_displacement(bases, coefficients):
    """Evaluate the same float64 tensor polynomial with smaller intermediates."""
    first = np.tensordot(bases[2], coefficients, axes=(1, 2))
    second = np.einsum('nj,nijd->nid', bases[1], first)
    return np.einsum('ni,nid->nd', bases[0], second)


def _split_bernstein(controls, axis):
    """Exact control arrays for the two halves of a polynomial's domain."""
    current = np.moveaxis(controls, axis, 0).copy()
    left, right = np.empty_like(current), np.empty_like(current)
    left[0], right[-1] = current[0], current[-1]
    for level in range(1, len(current)):
        current = .5 * (current[:-1] + current[1:])
        left[level], right[-1-level] = current[0], current[-1]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


@lru_cache(maxsize=16)
def _certificate_restrictions(grid, depth):
    """Linear restriction matrices in the same cell order as the certificate."""
    identities = tuple(np.eye(n) for n in grid)
    halves = [_split_bernstein(identity, 0) for identity in identities]
    cells = [identities]
    for _ in range(depth):
        for axis in range(3):
            left, right = [], []
            for cell in cells:
                for result, side in ((left, 0), (right, 1)):
                    matrices = list(cell)
                    matrices[axis] = halves[axis][side] @ cell[axis]
                    result.append(tuple(matrices))
            cells = left+right
    return tuple(cells)


@lru_cache(maxsize=None)
def _base_nullspace(nx, ny):
    """Orthonormal base-control directions whose displacement at (0,0,0) is zero."""
    wx = bernstein(nx-1, np.array(.5))
    wy = bernstein(ny-1, np.array(.5))
    weights = np.outer(wx, wy).ravel()
    unit = weights / np.linalg.norm(weights)
    reflector = unit.copy()
    reflector[0] += 1.
    reflector /= np.linalg.norm(reflector)
    basis = (np.eye(len(weights)) - 2*np.outer(reflector, reflector))[:, 1:]
    basis.setflags(write=False)
    return weights, basis


@dataclass
class Deformation:
    coefficients: np.ndarray
    anchor_mode: str = PLANE_ANCHOR

    def __post_init__(self):
        self.coefficients = np.asarray(self.coefficients, dtype=float).copy()
        c = self.coefficients
        if c.ndim != 4 or c.shape[-1] != 3 or any(n < 2 for n in c.shape[:3]):
            raise ValueError('Control lattice must have at least 2 nodes per axis and three displacements.')
        if not np.isfinite(c).all():
            raise ValueError('Control displacements must be finite.')
        if self.anchor_mode == PLANE_ANCHOR:
            if np.any(c[:, :, 0] != 0):
                raise ValueError('The z=0 control layer must stay anchored.')
        elif self.anchor_mode == ORIGIN_ANCHOR:
            weights, _ = _base_nullspace(*c.shape[:2])
            root = weights @ c[:, :, 0, :].reshape(-1, 3)
            if np.max(np.abs(root)) > 1e-12:
                raise ValueError('The displacement at the Sun-center point must be zero.')
        else:
            raise ValueError('Unknown deformation anchor mode.')

    @classmethod
    def identity(cls, grid=DEFAULT_GRID, anchor_mode=PLANE_ANCHOR):
        return cls(np.zeros(fit_grid(grid)+(3,)), anchor_mode)

    @property
    def grid(self):
        return self.coefficients.shape[:3]

    def vector(self):
        interior = self.coefficients[:, :, 1:, :].ravel().copy()
        if self.anchor_mode == PLANE_ANCHOR:
            return interior
        _, basis = _base_nullspace(*self.grid[:2])
        base = self.coefficients[:, :, 0, :].reshape(-1, 3)
        return np.r_[interior, (basis.T @ base).ravel()]

    def with_vector(self, vector):
        vector = np.asarray(vector, dtype=float)
        c = self.coefficients.copy()
        count = c[:, :, 1:, :].size
        c[:, :, 1:, :] = vector[:count].reshape(c[:, :, 1:, :].shape)
        if self.anchor_mode == ORIGIN_ANCHOR:
            _, basis = _base_nullspace(*self.grid[:2])
            c[:, :, 0, :] = (basis @ vector[count:].reshape(-1, 3)).reshape(c[:, :, 0, :].shape)
        elif vector.size != count:
            raise ValueError('Incorrect number of deformation controls.')
        return Deformation(c, self.anchor_mode)

    def with_anchor(self, anchor_mode):
        """Change the permitted controls without changing the current map."""
        c = self.coefficients.copy()
        if anchor_mode == PLANE_ANCHOR and self.anchor_mode != PLANE_ANCHOR:
            if np.max(np.abs(c[:, :, 0, :])) > 1e-14:
                raise ValueError('Reset shape before fixing a base plane that has moved.')
            c[:, :, 0, :] = 0.
        return Deformation(c, anchor_mode)

    def elevated(self, grid):
        """Raise Bernstein degree exactly, retaining the complete volume map."""
        grid = fit_grid(grid)
        if any(new < old for new, old in zip(grid, self.grid)):
            raise ValueError('Degree elevation can only increase lattice dimensions.')
        c = self.coefficients.copy()
        for axis, target in enumerate(grid):
            while c.shape[axis] < target:
                p = np.moveaxis(c, axis, 0)
                m = len(p)
                q = np.empty((m+1,) + p.shape[1:])
                q[0], q[-1] = p[0], p[-1]
                for i in range(1, m):
                    q[i] = (i/m)*p[i-1] + (1-i/m)*p[i]
                c = np.moveaxis(q, 0, axis)
        result = Deformation(c, self.anchor_mode)
        result.validate()
        return result

    @property
    def coarse_derivative_bound(self):
        # Each derivative entry is a convex combination of adjacent control differences.
        # A componentwise nonnegative matrix bounds the operator norm everywhere.
        bounds = np.empty((3, 3))
        for axis, extent in enumerate((2., 2., 1.)):
            d = np.diff(self.coefficients, axis=axis) * (self.grid[axis]-1)/extent
            bounds[:, axis] = np.max(np.abs(d), axis=(0, 1, 2))
        return float(np.linalg.norm(bounds, 2))

    @property
    def derivative_bound(self):
        # Restrict the SAME polynomial to 4x4x4 subboxes, without sampling or
        # changing the control grid. Each subbox has its own convex-hull bound.
        # Their maximum still certifies the whole box, while avoiding maxima
        # from distant regions being combined into one overly restrictive matrix.
        cells = self.coefficients[None, ...]
        for _ in range(CERTIFICATE_DEPTH):
            for axis in (1, 2, 3):
                cells = np.concatenate(_split_bernstein(cells, axis), axis=0)
        bounds = np.stack([
            np.max(np.abs(np.diff(cells, axis=axis+1)), axis=(1, 2, 3))
            * (self.grid[axis]-1) * 2**CERTIFICATE_DEPTH / extent
            for axis, extent in enumerate((2., 2., 1.))], axis=-1)
        refined = float(np.linalg.norm(bounds, ord=2, axis=(1, 2)).max())
        return min(self.coarse_derivative_bound, refined)

    def derivative_bound_gradient(self):
        """Certificate value and a gradient with respect to ``vector()``.

        Differentiate the active cell, componentwise maxima and largest singular
        value, then apply the adjoint of exact Bernstein restriction. At ties,
        choose one active branch. This guides local steps; ``validate()`` still
        independently certifies every accepted deformation.
        """
        cells = self.coefficients[None, ...]
        for _ in range(CERTIFICATE_DEPTH):
            for axis in (1, 2, 3):
                cells = np.concatenate(_split_bernstein(cells, axis), axis=0)
        scales = (np.array(self.grid)-1)*2**CERTIFICATE_DEPTH/[2., 2., 1.]
        differences = [np.diff(cells, axis=axis+1)*scales[axis] for axis in range(3)]
        bounds = np.stack([np.max(np.abs(d), axis=(1, 2, 3)) for d in differences], axis=-1)
        norms = np.linalg.norm(bounds, ord=2, axis=(1, 2))
        cell = int(np.argmax(norms))
        value = float(norms[cell])
        refined = value < self.coarse_derivative_bound
        if refined:
            differences = [d[cell] for d in differences]
            matrix = bounds[cell]
        else:
            scales = (np.array(self.grid)-1)/[2., 2., 1.]
            differences = [np.diff(self.coefficients, axis=axis)*scales[axis] for axis in range(3)]
            matrix = np.stack([np.max(np.abs(d), axis=(0, 1, 2)) for d in differences], axis=-1)
            value = float(np.linalg.norm(matrix, 2))
        u, _, vh = np.linalg.svd(matrix)
        weights = u[:, 0, None]*vh[None, 0, :]
        gradient = np.zeros_like(self.coefficients)
        for axis, difference in enumerate(differences):
            for component in range(3):
                index = list(np.unravel_index(np.argmax(np.abs(difference[..., component])),
                                             difference.shape[:3]))
                sign = np.sign(difference[tuple(index)+(component,)])
                contribution = weights[component, axis]*scales[axis]*sign
                gradient[tuple(index)+(component,)] -= contribution
                index[axis] += 1
                gradient[tuple(index)+(component,)] += contribution
        if refined:
            rx, ry, rz = _certificate_restrictions(self.grid, CERTIFICATE_DEPTH)[cell]
            gradient = np.einsum('ia,jb,kc,ijkd->abcd', rx, ry, rz, gradient, optimize=True)
        vector_gradient = gradient[:, :, 1:, :].ravel()
        if self.anchor_mode == ORIGIN_ANCHOR:
            _, basis = _base_nullspace(*self.grid[:2])
            vector_gradient = np.r_[vector_gradient,
                (basis.T @ gradient[:, :, 0, :].reshape(-1, 3)).ravel()]
        return value, vector_gradient

    def validate(self):
        bound = self.derivative_bound
        if bound >= SAFETY_LIMIT:
            raise ValueError('Deformation too strong: derivative bound {:.3f} must be < {:.2f}. '
                             'Reduce displacements or smooth neighboring control differences.'.format(bound, SAFETY_LIMIT))
        return bound

    def evaluate(self, points, height, jacobian=False):
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or not np.isfinite(height) or height <= 0:
            raise ValueError('Use finite (N,3) native points and a positive leading height.')
        t = p / height
        t = (t + np.array([1., 1., 0.])) / np.array([2., 2., 1.])
        if np.any(t < -1e-8) or np.any(t > 1+1e-8):
            raise ValueError('Reference point is outside the certified deformation box.')
        t = np.clip(t, 0, 1)
        bases = [bernstein(n-1, t[:, axis]) for axis, n in enumerate(self.grid)]
        displacement = _contract_displacement(bases, self.coefficients)
        result = p + height*displacement
        if not jacobian:
            return result
        J = np.broadcast_to(np.eye(3), (len(p), 3, 3)).copy()
        for axis, extent in enumerate((2., 2., 1.)):
            b = list(bases)
            b[axis] = derivative_basis(self.grid[axis]-1, t[:, axis])/extent
            J[:, :, axis] += _contract_displacement(b, self.coefficients)
        return result, J

    def inverse(self, deformed, height, tolerance=1e-10, iterations=180):
        self.validate()
        target = np.asarray(deformed, dtype=float)
        if target.ndim != 2 or target.shape[1] != 3 or not np.isfinite(target).all():
            raise ValueError('Use finite (N,3) deformed points.')
        lo, hi = height*np.array([-1., -1., 0.]), height*np.ones(3)
        p = np.clip(target, lo, hi)
        for _ in range(iterations):
            mapped = self.evaluate(p, height)
            updated = np.clip(p + target-mapped, lo, hi)
            if np.max(np.abs(updated-p), initial=0.) < tolerance*height:
                p = updated
                break
            p = updated
        if np.max(np.abs(self.evaluate(p, height)-target), initial=0.) > 20*tolerance*height:
            raise ValueError('Point is outside the mapped box or inversion did not converge.')
        return p

    def to_dict(self):
        data = dict(format=FORMAT if self.anchor_mode == PLANE_ANCHOR else ORIGIN_FORMAT,
                    basis='tensor_Bernstein', grid=list(self.grid),
                    coefficients=self.coefficients.tolist(), coefficient_unit='fraction_of_reference_height',
                    derivative_bound=self.validate(), safety_limit=SAFETY_LIMIT,
                    derivative_certificate=dict(method=CERTIFICATE_METHOD,
                        subdivision_depth=CERTIFICATE_DEPTH, whole_box_bound=self.coarse_derivative_bound))
        if self.anchor_mode == PLANE_ANCHOR:
            data['anchored_layer'] = 'native z=0'
        else:
            data.update(anchor_mode=ORIGIN_ANCHOR, anchored_point=[0., 0., 0.])
        return data

    @classmethod
    def from_dict(cls, data):
        if data.get('format') not in (FORMAT, ORIGIN_FORMAT) or data.get('basis') != 'tensor_Bernstein':
            raise ValueError('Unsupported deformation format or basis.')
        if data['format'] == ORIGIN_FORMAT:
            if data.get('anchor_mode') != ORIGIN_ANCHOR or data.get('anchored_point') != [0., 0., 0.]:
                raise ValueError('Unsupported deformation anchor.')
            anchor = ORIGIN_ANCHOR
        else:
            anchor = PLANE_ANCHOR
        model = cls(data['coefficients'], anchor)
        if list(model.grid) != data.get('grid'):
            raise ValueError('Lattice dimensions do not match the coefficients.')
        model.validate()
        return model


def validate_reference(parameters):
    """Validate the explicitly selected GCS or cone reference volume."""
    if is_cone(parameters):
        cone_parameters(parameters)
    else:
        validate_gcs(parameters)


def validate_gcs(parameters):
    required = {'lat', 'lon', 'tilt', 'height', 'half_angle', 'kappa'}
    if set(parameters) != required or not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v) for v in parameters.values()):
        raise ValueError('Provide all six finite GCS parameters.')
    p = parameters
    if not (abs(p['lat']) <= 90 and p['height'] > 0 and 0 < p['half_angle'] < 90 and
            0 < p['kappa'] < np.sin(np.deg2rad(p['half_angle']))):
        raise ValueError('Simulation shape needs height>0, |lat|<=90 and 0<kappa<sin(half angle). '
                         'Overlapping reference sections cannot be repaired by an invertible deformation.')


def native_to_hgs(parameters):
    """Exactly the rotation/permutation of geometry.gcs_mesh_sunpy (unitless)."""
    p = parameters
    R = Rotation.from_euler('zyx', np.deg2rad([p['tilt'], p['lat'], p['lon']])).as_matrix()
    P = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0.]])
    return P @ R


def reference_mesh(parameters, straight=10, front=24, circle=48):
    if is_cone(parameters):
        return cone_mesh(parameters, straight, front, circle)
    from .geometry import gcs_mesh
    validate_reference(parameters)
    mesh, _, _ = gcs_mesh(np.deg2rad(parameters['half_angle']), parameters['height'],
                           straight, front, circle, parameters['kappa'])
    return mesh


def shape_mesh(parameters, deformation, straight=10, front=24, circle=48):
    deformation.validate()
    return deformation.evaluate(reference_mesh(parameters, straight, front, circle), reference_scale(parameters))


def shape_coordinates(parameters, deformation, date, straight=10, front=24, circle=48):
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    from sunpy.coordinates import frames
    points = shape_mesh(parameters, deformation, straight, front, circle) @ native_to_hgs(parameters).T
    return SkyCoord(*(points.T*SOLAR_RADIUS_CM*u.cm), frame=frames.HeliographicStonyhurst,
                    obstime=date, representation_type='cartesian')
