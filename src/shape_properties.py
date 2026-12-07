"""Volume-weighted geometric measurements of the saved continuous CME map.

Lengths use solar radii. Integration covers the mapped volume at heliocentric
radius >= 1, using the section metric and deformation determinant. The same
quadrature is used for original and deformed members. Surface height is a
numerical maximum refined from the sampled boundary.
"""

from .shape_models import is_cone, ConeSections, reference_scale, copy_parameters, model_kind
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize

from .deformation import Deformation, FIT_ANCHOR, native_to_hgs, validate_reference
from .magnetic_field import ReferenceTube

QUADRATURE = (32, 64, 12, 64)  # leg, front, radial-area, azimuth samples
TILT_GAP = .05
CHUNK_SIZE = 2048


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled.is_set():
        raise InterruptedError('Shape measurements cancelled.')


def _gauss(count, low=0., high=1.):
    points, weights = leggauss(count)
    return low+(high-low)*(points+1)/2, weights*(high-low)/2


def _section_points(tube, s, radius_fraction, theta):
    g = tube.geometry(s)
    r = g['radius']*radius_fraction
    radial = np.cos(theta)[:, None]*g['e']
    radial[:, 0] += np.sin(theta)
    return g['center']+r[:, None]*radial, g


@lru_cache(maxsize=8)
def _reference_samples(parameters, quadrature):
    tube = ConeSections(dict(parameters)) if is_cone(dict(parameters)) else ReferenceTube(dict(parameters))
    leg, front, radial, azimuth = quadrature
    sections = [(0., tube.join_length, leg),
                (tube.join_length, tube.length-tube.join_length, front),
                (tube.length-tube.join_length, tube.length, leg)]
    if is_cone(dict(parameters)):
        sections = [(0., tube.length, leg+front)]
    s, sw = zip(*[_gauss(count, low, high) for low, high, count in sections])
    s, sw = np.concatenate(s), np.concatenate(sw)
    area, aw = _gauss(radial)
    theta = (np.arange(azimuth)+.5)*2*np.pi/azimuth
    ss, aa, tt = np.meshgrid(s, area, theta, indexing='ij')
    points, g = _section_points(tube, ss.ravel(), np.sqrt(aa.ravel()), tt.ravel())
    h = g['normal']+g['radius']*np.sqrt(aa.ravel())*np.cos(tt.ravel())*g['rotation']
    weights = (sw[:, None, None]*aw[None, :, None]*
               np.ones((1, 1, azimuth))*2*np.pi/azimuth).ravel()
    weights *= h*g['radius']**2/2
    points.setflags(write=False)
    weights.setflags(write=False)
    return points, weights


def _mapped_samples(parameters, deformation, cancelled, quadrature):
    key = tuple(sorted(parameters.items()))
    reference, weights = _reference_samples(key, tuple(quadrature))
    if not np.any(deformation.coefficients):
        return reference @ native_to_hgs(parameters).T, weights.copy()
    mapped, physical_weights = [], []
    for start in range(0, len(reference), CHUNK_SIZE):
        _check_cancelled(cancelled)
        stop = start+CHUNK_SIZE
        points, gradient = deformation.evaluate(reference[start:stop], reference_scale(parameters), jacobian=True)
        determinant = np.linalg.det(gradient)
        if np.any(determinant <= 0):
            raise ValueError('Shape has a nonpositive volume Jacobian.')
        mapped.append(points)
        physical_weights.append(weights[start:stop]*determinant)
    return np.concatenate(mapped) @ native_to_hgs(parameters).T, np.concatenate(physical_weights)


def _direction(point):
    radius = float(np.linalg.norm(point))
    if radius <= 1e-12:
        raise ValueError('The volume centroid is too close to Sun center to define a direction.')
    horizontal = float(np.hypot(*point[:2]))
    longitude = float(np.rad2deg(np.arctan2(point[1], point[0])) % 360) if horizontal > 1e-8*radius else None
    latitude = float(np.rad2deg(np.arctan2(point[2], horizontal)))
    return latitude, longitude, radius


def _surface_measurements(parameters, deformation, normal, major, cancelled):
    """Refine maximum radius and full angular span in the principal tilt plane."""
    tube = ConeSections(parameters) if is_cone(parameters) else ReferenceTube(parameters)
    height = reference_scale(parameters)
    rotation = native_to_hgs(parameters)
    normal, major = rotation.T @ normal, rotation.T @ major
    identity = not np.any(deformation.coefficients)
    # The full classic GCS envelope has face-on width 2*(alpha+asin(kappa)).
    # This branch also checks that its envelope reaches above the inner cut.
    if (not is_cone(parameters) and identity and tube.join_length/np.sqrt(tube.denominator) >= 1 and
            abs(major[1]) > 1-1e-8):
        return float(height), float(2*np.rad2deg(tube.alpha+np.arcsin(tube.kappa)))
    intervals = [(0., tube.join_length),
                 (tube.join_length, tube.length-tube.join_length),
                 (tube.length-tube.join_length, tube.length)]
    if is_cone(parameters):
        intervals = [(0., tube.length)]
    best_height, low_angle, high_angle = 0., np.inf, -np.inf
    for low, high in intervals:
        _check_cancelled(cancelled)
        s = np.linspace(low, high, 65)
        theta = np.linspace(0, 2*np.pi, 96, endpoint=False)
        ss, tt = np.meshgrid(s, theta, indexing='ij')
        reference, _ = _section_points(tube, ss.ravel(), 1., tt.ravel())
        mapped = []
        for start in range(0, len(reference), CHUNK_SIZE):
            _check_cancelled(cancelled)
            mapped.append(deformation.evaluate(reference[start:start+CHUNK_SIZE], height))
        mapped = np.concatenate(mapped)
        radii = np.linalg.norm(mapped, axis=1)
        along, transverse = mapped @ normal, mapped @ major
        visible = (radii >= 1.) & (along**2+transverse**2 > height**2*1e-20)
        if not np.any(visible):
            continue
        indices = np.flatnonzero(visible)
        angles = np.arctan2(transverse, along)
        best_height = max(best_height, float(radii[visible].max()))
        low_angle = min(low_angle, float(angles[visible].min()))
        high_angle = max(high_angle, float(angles[visible].max()))

        def surface(value):
            _check_cancelled(cancelled)
            s = np.array([low+(high-low)*value[0]])
            theta = np.array([value[1]])
            reference, g = _section_points(tube, s, 1., theta)
            mapped, A = deformation.evaluate(reference, height, jacobian=True)
            r = g['radius'][0]
            co, si = np.cos(theta[0]), np.sin(theta[0])
            radial = co*g['e'][0]+si*np.array([1., 0., 0.])
            ds = g['tangent'][0]+r*co*g['rotation'][0]*g['f'][0]+g['radius_s'][0]*radial
            dt = r*(-si*g['e'][0]+co*np.array([1., 0., 0.]))
            derivatives = A[0] @ np.column_stack([ds*(high-low), dt])
            return mapped[0], derivatives

        def radius_objective(value):
            point, derivatives = surface(value)
            return -float(point @ point), -2*point @ derivatives

        def angle_objective(value, sign):
            point, derivatives = surface(value)
            x, y = point @ normal, point @ major
            denominator = max(x*x+y*y, height**2*1e-20)
            gradient = (x*(major @ derivatives)-y*(normal @ derivatives))/denominator
            return sign*float(np.arctan2(y, x)), sign*gradient

        def above_surface(value):
            point, derivatives = surface(value)
            return float(point @ point)-1., 2*point @ derivatives

        # Retain separated starts so local protrusions receive independent checks.
        for target, scores in [('height', radii), ('high', angles), ('low', -angles)]:
            starts = []
            for index in indices[np.argsort(scores[indices])[::-1]]:
                candidate = np.array([(ss.ravel()[index]-low)/(high-low), tt.ravel()[index]])
                if all(abs(candidate[0]-old[0]) > .08 or
                       abs((candidate[1]-old[1]+np.pi) % (2*np.pi)-np.pi) > .4 for old in starts):
                    starts.append(candidate)
                if len(starts) == 3:
                    break
            for start in starts:
                bounds = [(0., 1.), (start[1]-np.pi, start[1]+np.pi)]
                if target == 'height':
                    result = minimize(radius_objective, start, jac=True, method='L-BFGS-B', bounds=bounds,
                                      options=dict(maxiter=50, ftol=1e-11, gtol=1e-7))
                else:
                    sign = -1. if target == 'high' else 1.
                    result = minimize(angle_objective, start, args=(sign,), jac=True, method='SLSQP',
                        bounds=bounds, constraints=[dict(type='ineq', fun=lambda value: above_surface(value)[0],
                                                        jac=lambda value: above_surface(value)[1])],
                        options=dict(maxiter=50, ftol=1e-10))
                point, _ = surface(result.x)
                radius = float(np.linalg.norm(point))
                if not np.isfinite(point).all() or radius < 1-1e-7:
                    continue
                best_height = max(best_height, radius)
                angle = float(np.arctan2(point @ major, point @ normal))
                low_angle, high_angle = min(low_angle, angle), max(high_angle, angle)
    if not np.isfinite(low_angle) or best_height < 1:
        raise ValueError('The shape has no resolved surface above one solar radius.')
    return best_height, float(np.rad2deg(high_angle-low_angle))


def measure_shape(parameters, deformation=None, cancelled=None, quadrature=QUADRATURE):
    """Return reproducible bulk measurements and reasons for undefined angles.

    Angular width is the full surface span in the plane of the bulk
    direction and principal transverse axis. In a classic GCS with its angular
    envelope above the inner cut this equals 2*(alpha+asin(kappa)). The transverse
    eigenvalue gap controls whether the principal-axis direction is resolved.
    """
    validate_reference(parameters)
    parameters = copy_parameters(parameters)
    if deformation is None:
        deformation = Deformation.identity((2, 2, 2), FIT_ANCHOR)
    elif isinstance(deformation, dict):
        deformation = Deformation.from_dict(deformation)
    deformation.validate()
    _check_cancelled(cancelled)
    points, weights = _mapped_samples(parameters, deformation, cancelled, quadrature)
    radius = np.linalg.norm(points, axis=1)
    above = radius >= 1.
    points, weights = points[above], weights[above]
    if not len(points) or weights.sum() <= 0:
        raise ValueError('The shape has no resolved volume above one solar radius.')
    volume = float(weights.sum())
    weights = weights/volume
    centroid = np.sum(points*weights[:, None], axis=0)
    latitude, longitude, distance = _direction(centroid)
    centered = points-centroid
    covariance = (centered*weights[:, None]).T @ centered
    normal = centroid/distance
    longitude_axis = np.array([-normal[1], normal[0], 0.])
    polar = np.linalg.norm(longitude_axis) < 1e-8
    longitude_axis = np.array([1., 0., 0.]) if polar else longitude_axis/np.linalg.norm(longitude_axis)
    north = np.cross(normal, longitude_axis)
    basis = np.column_stack([longitude_axis, north])
    transverse_values, axes = np.linalg.eigh(basis.T @ covariance @ basis)
    major = basis @ axes[:, -1]
    gap = float((transverse_values[-1]-transverse_values[0])/max(transverse_values[-1], 1e-30))
    tilt = float((np.rad2deg(np.arctan2(major @ north, major @ longitude_axis))+90) % 180-90)
    undefined = {}
    if polar or gap < TILT_GAP:
        tilt = None
        undefined['tilt'] = ('The local longitude direction is undefined at a heliographic pole.' if polar else
                             'The transverse eigenvalue gap is below 5%.')
    if longitude is None:
        undefined['longitude'] = 'Longitude is undefined at a heliographic pole.'
    if gap < TILT_GAP and is_cone(parameters):
        # A nearly circular cross-section has no stable principal direction.
        # Use the documented longitude-plane convention, rather than a noisy
        # eigenvector that can rotate between otherwise similar members.
        major = longitude_axis
    leading_height, angular_width = _surface_measurements(parameters, deformation, normal, major, cancelled)
    if gap < TILT_GAP and not is_cone(parameters):
        angular_width = None
        undefined['angular_width'] = 'The transverse eigenvalue gap is below 5%.'
    return dict(latitude=latitude, longitude=longitude, leading_height=leading_height,
                tilt=tilt, angular_width=angular_width, centroid_hgs_rsun=centroid.tolist(),
                transverse_eigenvalue_gap=gap, undefined=undefined,
                quadrature=list(quadrature), inner_radius_rsun=1., model=model_kind(parameters),
                width_definition='bulk_direction_and_principal_axis_plane' if gap >= TILT_GAP else
                    ('bulk_direction_and_hgs_x_plane' if polar else 'bulk_direction_and_stonyhurst_longitude_plane') if is_cone(parameters) else 'undefined')
