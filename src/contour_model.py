"""Local outline derivatives from visible mesh segments.

The tensor Bernstein map is linear in its displacement coefficients. This
module differentiates that map, orientation and height directly; only the camera
mapping, half-angle and kappa need probes. Segment identities and nearest-point locations are frozen
for one local solve; the exact exterior and raster objective must be refreshed
and checked by the caller after every proposed move.
"""

from .shape_models import reference_scale
import numpy as np

from .deformation import (ORIGIN_ANCHOR, _base_nullspace, bernstein,
                          native_to_hgs, reference_mesh, SOLAR_RADIUS_CM,
                          validate_reference)
from .deform_fit import CancelledFit, validate_checks
from .outline_uncertainty import silhouette_boundary
from .contour_geometry import exterior_segments, nearest_segments

PARAMETERS = ('lat', 'lon', 'tilt', 'height', 'half_angle', 'kappa')
GCS_MESH_PROBES = 4


def _orientation_height_columns(parameters, world, scales):
    """Exact HGS derivatives for orientation and homogeneous height scaling."""
    latitude, longitude = np.deg2rad([parameters['lat'], parameters['lon']])
    # Extrinsic z-y-x native rotations, after the proper HGS permutation.
    axes = np.array([[np.sin(longitude), -np.cos(longitude), 0.],
                     [0., 0., 1.],
                     [np.cos(latitude)*np.cos(longitude),
                      np.cos(latitude)*np.sin(longitude), np.sin(latitude)]])
    rotation = np.cross(axes[None, :, :], world[:, None, :]).transpose(0, 2, 1)
    rotation *= np.deg2rad(np.asarray(scales[:3]))[None, None, :]
    height = world*(scales[3]/parameters['height'])
    return np.concatenate([rotation, height[:, :, None]], axis=2)


def coefficient_basis(points, height, deformation):
    """Return d(native position)/d(each vector control's native component).

    Columns are vector control modes, before their three interleaved xyz
    components. The free-base columns use the same Sun-center nullspace as
    Deformation.vector(), so the center remains fixed exactly.
    """
    points = np.asarray(points, dtype=float)
    t = (points / float(height) + [1., 1., 0.]) / [2., 2., 1.]
    if (points.ndim != 2 or points.shape[1] != 3 or
            not np.isfinite(t).all() or np.any(t < -1e-8) or np.any(t > 1+1e-8)):
        raise ValueError('Expected finite native points inside the deformation box.')
    t = np.clip(t, 0., 1.)
    bases = [bernstein(n-1, t[:, axis]) for axis, n in enumerate(deformation.grid)]
    weights = np.einsum('ni,nj,nk->nijk', *bases)
    columns = [weights[:, :, :, 1:].reshape(len(points), -1)]
    if deformation.anchor_mode == ORIGIN_ANCHOR:
        _, nullspace = _base_nullspace(*deformation.grid[:2])
        columns.append(weights[:, :, :, 0].reshape(len(points), -1) @ nullspace)
    return float(height) * np.column_stack(columns)


def project_vertices(world, image, date):
    """Project HGS Cartesian positions in solar radii through the real image WCS."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from sunpy.coordinates import frames
    world = np.asarray(world, dtype=float)
    coordinates = SkyCoord(*(world.T*SOLAR_RADIUS_CM*u.cm),
        frame=frames.HeliographicStonyhurst, obstime=date,
        representation_type='cartesian')
    from .wcs_projection import pixel_coordinates
    pixels = np.column_stack(pixel_coordinates(image, coordinates))
    if not np.isfinite(pixels).all():
        raise ValueError('Nonfinite projected mesh vertices.')
    return pixels


def _stopped(cancelled, probes=0):
    if cancelled is not None and cancelled.is_set():
        error = CancelledFit()
        error.gcs_mesh_probes = probes
        raise error


def _native(parameters, projector):
    return reference_mesh(parameters, projector.straight, projector.front, projector.circle)


def _world(parameters, deformation, projector, ids=None):
    points = _native(parameters, projector)
    if ids is not None:
        points = points[ids]
    return deformation.evaluate(points, reference_scale(parameters)) @ native_to_hgs(parameters).T


def _metric(metric, points):
    return points if metric is None else metric.transform(points)


def _metric_jacobian(metric, points):
    if metric is None:
        return np.broadcast_to(np.eye(2), (len(points), 2, 2)).copy()
    # One batch avoids repeating WCS setup for individual samples or axes.
    h = .01
    shifts = np.array([[h, 0.], [-h, 0.], [0., h], [0., -h]])
    values = metric.transform((points[None]+shifts[:, None]).reshape(-1, 2))
    values = values.reshape(4, len(points), 2)
    return np.stack([(values[0]-values[1])/(2*h),
                     (values[2]-values[3])/(2*h)], axis=-1)


def _gcs_world_probes(parameters, deformation, projector, ids, scales, step,
                      cancelled=None, probe_counter=None):
    """A valid pair or one-sided difference at GCS parameter boundaries."""
    worlds, sides, attempted = [], [], 0
    # Orientation is a rigid rotation and height is homogeneous scaling. Only
    # half-angle and kappa need new reference/deformation mesh evaluations.
    for key, scale in zip(PARAMETERS[4:], scales[4:]):
        pair = []
        for sign in [1., -1.]:
            _stopped(cancelled, attempted)
            attempted += 1
            if probe_counter is not None:
                probe_counter[0] = attempted
            proposed = dict(parameters)
            proposed[key] += sign * step * scale
            try:
                validate_reference(proposed)
                pair.append(_world(proposed, deformation, projector, ids))
            except (ValueError, FloatingPointError):
                pair.append(None)
        sides.append([value is not None for value in pair])
        # Keep batch slices stable even at the valid-domain boundary.
        for value in pair:
            worlds.append(value)
    return worlds, sides


def frozen_residual(parameters, deformation, checks, projector, matches, cancelled=None):
    """Evaluate the same fixed source points; used for derivative verification.

    This is a local model diagnostic, not the exterior/raster acceptance score.
    """
    blocks = []
    world = _world(parameters, deformation, projector)
    cache = {}
    for match in matches:
        _stopped(cancelled)
        view = match['view']
        if view not in cache:
            cache[view] = project_vertices(world, projector.images[view], projector.date)
        ids, alpha = match['ids'], match['alpha']
        pixels = ((1-alpha[:, None])*cache[view][ids[:, 0]] +
                  alpha[:, None]*cache[view][ids[:, 1]])
        check = checks[match['check_index']]
        model = _metric(check.get('metric'), pixels)
        points, weights = check['sample']
        factor = np.sqrt(weights/np.sum(weights)/len(checks))/check['allowance']
        blocks.append(((model-points)*factor[:, None]).ravel())
    return np.concatenate(blocks)


def linearize(parameters, deformation, checks, projector, boundaries=None,
              cancelled=None, scales=None, fit_gcs=True):
    """Build the local model, preserving probe accounting even on failure."""
    counter = [0]
    try:
        return _linearize(parameters, deformation, checks, projector, boundaries,
                          cancelled, scales, counter, fit_gcs=fit_gcs)
    except (ValueError, FloatingPointError, CancelledFit) as error:
        if not hasattr(error, 'gcs_mesh_probes'):
            error.gcs_mesh_probes = counter[0]
        raise


def _linearize(parameters, deformation, checks, projector, boundaries=None,
               cancelled=None, scales=None, probe_counter=None, fit_gcs=True):
    """Return a local joint residual/Jacobian without per-control raster probes.

    The returned ``matches`` carry frozen original mesh vertex IDs and source
    interpolation fractions. ``metadata`` contains scalar diagnostics suitable
    for a fit report. The caller accepts steps using its independent exact
    raster score and deformation certificate, not this smooth surrogate alone.
    """
    _stopped(cancelled)
    validate_reference(parameters)
    validate_checks(checks)
    if scales is None:
        scales = [10., 10., 15., parameters['height']*.2, 10., .1]
    scales = np.asarray(scales, dtype=float)
    if scales.shape != (6,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Use six finite positive GCS parameter scales.')
    native = _native(parameters, projector)
    rotation = native_to_hgs(parameters)
    world = deformation.evaluate(native, reference_scale(parameters)) @ rotation.T
    views = {}
    matches = []
    metadata = dict(projection_batches=0, projected_vertices=0, segment_count=0,
                    matched_samples=0, control_components=len(deformation.vector()),
                    derivative_method=('bernstein_controls_analytic_orientation_height_and_two_gcs' if fit_gcs
                                       else 'bernstein_controls_fixed_gcs'),
                    gcs_difference_step=.0001, world_difference_step_rsun=.00001,
                    gcs_mesh_probes=GCS_MESH_PROBES if fit_gcs else 0,
                    gcs_parameter_probes_attempted=GCS_MESH_PROBES if fit_gcs else 0,
                    gcs_parameter_probes_valid=0, gcs_analytic_columns=4 if fit_gcs else 0,
                    camera_coordinate_probe_vectors=0, normal_matches=0)

    for index, check in enumerate(checks):
        _stopped(cancelled)
        view = check['view']
        if view not in views:
            image = projector.images[view]
            pixels = project_vertices(world, image, projector.date)
            metadata['projection_batches'] += 1
            metadata['projected_vertices'] += len(world)
            boundary = None if boundaries is None else boundaries.get(view)
            if boundary is None:
                boundary = silhouette_boundary(pixels, projector.faces,
                                                image.data.shape, projector.resolution)
            segments = exterior_segments(pixels, projector.faces, boundary=boundary,
                        pixel_scale=max(image.data.shape)/float(projector.resolution))
            if not len(segments['ids']):
                raise ValueError('No visible source segments for the model silhouette.')
            views[view] = dict(pixels=pixels, segments=segments)
            metadata['segment_count'] += len(segments['ids'])
        entry = views[view]
        segments = entry['segments']
        metric = check.get('metric')
        physical = _metric(metric, segments['points'].reshape(-1, 2)).reshape(-1, 2, 2)
        points = np.asarray(check['sample'][0], dtype=float)
        chosen, local, _ = nearest_segments(points, physical)
        intervals = segments['intervals'][chosen]
        alpha = intervals[:, 0] + local*(intervals[:, 1]-intervals[:, 0])
        tangent = physical[chosen, 1]-physical[chosen, 0]
        lengths2 = np.sum(tangent*tangent, axis=1)
        interior = (local > 1e-7) & (local < 1-1e-7) & (lengths2 > 1e-20)
        normal = np.broadcast_to(np.eye(2), (len(points), 2, 2)).copy()
        normal[interior] -= (tangent[interior, :, None]*tangent[interior, None, :] /
                             lengths2[interior, None, None])
        metadata['normal_matches'] += int(np.sum(interior))
        match = dict(check_index=index, view=view, ids=segments['ids'][chosen].copy(),
                     alpha=alpha, normal_projector=normal)
        matches.append(match)
        metadata['matched_samples'] += len(points)

    all_ids = np.unique(np.concatenate([m['ids'].ravel() for m in matches]))
    gcs_worlds, sides = (_gcs_world_probes(parameters, deformation, projector, all_ids,
                                        scales, metadata['gcs_difference_step'], cancelled,
                                        probe_counter) if fit_gcs else ([], []))
    metadata['gcs_parameter_probes_valid'] = sum(sum(pair) for pair in sides)

    # Each camera receives one batched transform for its selected endpoint
    # derivatives and the four shape probes. No per-control raster probes.
    for view, entry in views.items():
        _stopped(cancelled, metadata['gcs_mesh_probes'])
        ids = np.unique(np.concatenate([m['ids'].ravel() for m in matches if m['view'] == view]))
        world_step = metadata['world_difference_step_rsun']
        shifts = np.vstack([np.eye(3)[i]*sign*world_step
                            for i in range(3) for sign in [1., -1.]])
        arrays = [world[ids]+shift for shift in shifts]
        global_positions = np.searchsorted(all_ids, ids)
        arrays.extend(world[ids] if value is None else value[global_positions] for value in gcs_worlds)
        metadata['camera_coordinate_probe_vectors'] += 6
        all_pixels = project_vertices(np.concatenate(arrays), projector.images[view], projector.date)
        metadata['projection_batches'] += 1
        metadata['projected_vertices'] += len(all_pixels)
        all_pixels = all_pixels.reshape(6+len(gcs_worlds), len(ids), 2)
        camera = np.stack([(all_pixels[2*i]-all_pixels[2*i+1])/(2*world_step)
                           for i in range(3)], axis=-1)
        camera_native = camera @ rotation
        basis = coefficient_basis(native[ids], reference_scale(parameters), deformation)
        controls = (camera_native[:, :, None, :] * basis[:, None, :, None]).reshape(len(ids), 2, -1)
        analytic = camera @ _orientation_height_columns(parameters, world[ids], scales)
        gcs_columns = [analytic[:, :, i] for i in range(4)]
        center = entry['pixels'][ids]
        h = metadata['gcs_difference_step']
        for i, (plus, minus) in enumerate(sides):
            a, b = all_pixels[6+2*i:8+2*i]
            if plus and minus:
                column = (a-b)/(2*h)
            elif plus:
                column = (a-center)/h
            elif minus:
                column = (center-b)/h
            else:
                column = np.zeros_like(center)
            gcs_columns.append(column)
        entry['ids'] = ids
        gcs_derivatives = np.stack(gcs_columns, axis=-1) if fit_gcs else np.zeros((len(ids), 2, 6))
        entry['derivatives'] = np.concatenate([controls, gcs_derivatives], axis=-1)

    residuals, jacobians = [], []
    for match in matches:
        _stopped(cancelled, metadata['gcs_mesh_probes'])
        check = checks[match['check_index']]
        entry = views[match['view']]
        ids, alpha = match['ids'], match['alpha']
        source_pixels = ((1-alpha[:, None])*entry['pixels'][ids[:, 0]] +
                         alpha[:, None]*entry['pixels'][ids[:, 1]])
        local_ids = np.searchsorted(entry['ids'], ids)
        derivatives = entry['derivatives'][local_ids]
        pixel_jacobian = ((1-alpha[:, None, None])*derivatives[:, 0] +
                          alpha[:, None, None]*derivatives[:, 1])
        metric = check.get('metric')
        model = _metric(metric, source_pixels)
        physical_jacobian = (match['normal_projector'] @
                             _metric_jacobian(metric, source_pixels) @ pixel_jacobian)
        points, weights = check['sample']
        weights = np.asarray(weights, dtype=float)
        factor = np.sqrt(weights/np.sum(weights)/len(checks))/check['allowance']
        residuals.append(((model-points)*factor[:, None]).ravel())
        jacobians.append((physical_jacobian*factor[:, None, None]).reshape(-1, physical_jacobian.shape[-1]))
    residual, jacobian = np.concatenate(residuals), np.concatenate(jacobians)
    if not np.isfinite(residual).all() or not np.isfinite(jacobian).all():
        raise ValueError('Nonfinite local contour derivative.')
    metadata.update(residual_components=len(residual), joint_variables=jacobian.shape[1])
    return dict(residual=residual, jacobian=jacobian, matches=matches, metadata=metadata)
