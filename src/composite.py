"""Merge an inner and an outer coronagraph of one spacecraft into a single panel.

C2+C3 (SOHO) and COR1+COR2 (STEREO) become one image on a shared, Sun-centred gnomonic
grid. Each camera is first shown through its own display normalization, so both look as
they do in their own panels; the merged pixels are those display values (0 to 1), not
calibrated brightness. Where both fields overlap, the chosen top camera is shown. Outside
both fields, and inside the inner occulter, pixels are masked.

Both cameras see from (almost) the same place, so pixels are resampled by sky angle
alone: the outer camera's observer and time define the merged image's WCS. The
cameras' exposures can differ by minutes, so a fast CME can be offset at the seam.
"""
from copy import deepcopy
from dataclasses import replace

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy.ndimage import binary_dilation, label, map_coordinates, maximum_filter, minimum_filter
from sunpy.map import Map
from sunpy.map.header_helper import make_fitswcs_header

from .utils.image_display import COMPOSITE_OFFSET

from .event_config import COMPOSITE_VERSION, component_views, composite_cameras, top_camera, utc_string

# Nominal fields of view in solar radii: inner occulter edge to outer field edge.
FIELD_RSUN = {'C2': (2.2, 6.0), 'C3': (3.7, 30.0), 'COR1': (1.5, 4.0), 'COR2': (2.5, 15.0)}
# The merged grid spans the outer field at the inner camera's scale, capped at this many pixels.
MAX_PIXELS = 2048
# As in science_enhancement_worker: constant 3x3 neighbourhoods forming at least this many
# connected pixels are fill, not data.
FLAT_REGION_PIXELS = 64
# Same wording as the titles of single STEREO COR panels.
SOURCE_TITLES = dict(enhanced_beacon='ENHANCED BEACON · MODEL ESTIMATE',
                     enhanced_science='ENHANCED SCIENCE · MODEL ESTIMATE',
                     beacon='Beacon observed · base difference')


def display_norm(image, observation, runndiff):
    """The norm the coronagraph panel would use for this camera on its own."""
    from .utils.image_display import difference_norm, fixed_norm
    data = np.ma.array(image.data, mask=image.mask if image.mask is not None else False)
    norm = fixed_norm(observation)
    if norm is None and (runndiff or observation.get('cor2_source') or observation.get('cor1_source')):
        norm = difference_norm(np.ma.masked_invalid(data), observation)
    if norm is None:
        norm = deepcopy(image.plot_settings['norm'])
        norm.autoscale(np.ma.masked_invalid(data))
    return norm


def solar_radius(image):
    """Distance of every native pixel from Sun centre, in solar radii."""
    rows, columns = np.indices(image.data.shape, dtype=float)
    lon, lat = _world_degrees(image.wcs, columns, rows)
    return np.hypot(lon, lat)*3600./image.rsun_obs.to_value(u.arcsec)


def fill_mask(data, valid, radius, inner):
    """Occulter and off-field fill: large flat regions reaching inside ``inner`` or touching the border.

    Science images (and Enhanced Science, which keeps their padding) fill the occulter with one
    constant. STEREO-B's COR2 occulter reaches about 3 Rsun, beyond its nominal 2.5, so a whole
    connected flat region is removed once any of it lies inside the nominal occulter radius.
    """
    high = maximum_filter(np.where(valid, data, -np.inf), size=3, mode='nearest')
    low = minimum_filter(np.where(valid, data, np.inf), size=3, mode='nearest')
    labels, count = label(valid & (high == low), structure=np.ones((3, 3)))
    if not count:
        return np.zeros(data.shape, dtype=bool)
    large = np.bincount(labels.ravel()) >= FLAT_REGION_PIXELS
    large[0] = False
    inside = np.zeros(count + 1, dtype=bool)
    inside[np.unique(labels[radius < inner])] = True
    border = np.zeros(count + 1, dtype=bool)
    border[np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))] = True
    fill = large & (inside | border)
    fill[0] = False
    # A fill region's edge pixels have non-fill neighbours, so their 3x3 window is not flat.
    return binary_dilation(fill[labels], structure=np.ones((3, 3))) & valid


def display_layer(image, observation, runndiff, camera=None):
    """Pixel values as displayed (0 to 1); NaN where the camera has no valid pixel or only fill."""
    norm = display_norm(image, observation, runndiff)
    data = np.ma.masked_invalid(np.ma.array(image.data, dtype=float,
                                            mask=image.mask if image.mask is not None else False))
    with np.errstate(invalid='ignore', divide='ignore'):
        shown = np.ma.masked_invalid(norm(data))
    layer = np.clip(shown.filled(np.nan), 0., 1.)
    if camera is not None:
        valid = ~np.ma.getmaskarray(data)
        layer[fill_mask(data.filled(0.), valid, solar_radius(image), FIELD_RSUN[camera][0])] = np.nan
    return layer


def _world_degrees(wcs, x, y):
    lon, lat = wcs.pixel_to_world_values(x, y)
    units = wcs.world_axis_units
    lon = lon*u.Unit(units[0]).to(u.deg)
    # WCSLIB returns longitudes in [0, 360); helioprojective angles are centred on the Sun.
    return (lon+180.) % 360.-180., lat*u.Unit(units[1]).to(u.deg)


def _pixels(wcs, lon, lat):
    units = wcs.world_axis_units
    return wcs.world_to_pixel_values(lon*u.deg.to(units[0]), lat*u.deg.to(units[1]))


def merged_grid(inner, outer, outer_camera):
    """Header of a Sun-centred grid covering the outer field at (at most) the inner camera's scale."""
    rsun = outer.rsun_obs.to_value(u.arcsec)
    half = FIELD_RSUN[outer_camera][1]*rsun*1.02
    inner_scale = abs(float(inner.scale.axis1.to_value(u.arcsec/u.pix)))
    scale = max(inner_scale, 2*half/MAX_PIXELS)
    size = int(np.ceil(2*half/scale))
    centre = SkyCoord(0*u.arcsec, 0*u.arcsec, frame=outer.coordinate_frame)
    header = make_fitswcs_header((size, size), centre, reference_pixel=[(size-1)/2, (size-1)/2]*u.pix,
                                 scale=[scale, scale]*u.arcsec/u.pix, projection_code='TAN')
    for key in ('telescop', 'obsrvtry', 'rsun_ref'):
        if key in outer.meta:
            header[key] = outer.meta[key]
    return header, size, scale


def build_composite(inner, inner_observation, outer, outer_observation, cameras, top, runndiff):
    """The merged map and how it was made. ``top`` names the camera shown where both fields overlap."""
    if top not in cameras:
        raise ValueError('The top camera must be one of ' + ' and '.join(cameras) + '.')
    header, size, scale = merged_grid(inner, outer, cameras[1])
    wcs = Map(np.zeros((1, 1), dtype=np.float32), header).wcs
    rsun = outer.rsun_obs.to_value(u.arcsec)
    sources = [(display_layer(image, observation, runndiff, camera), image.wcs, FIELD_RSUN[camera])
               for image, observation, camera in ((inner, inner_observation, cameras[0]),
                                                  (outer, outer_observation, cameras[1]))]
    values = [np.full((size, size), np.nan, dtype=np.float32) for _ in sources]
    valids = [np.zeros((size, size), dtype=bool) for _ in sources]
    columns = np.arange(size, dtype=float)
    for start in range(0, size, 256):
        # Row blocks keep the coordinate arrays small for a 2048-pixel grid.
        rows = np.arange(start, min(size, start+256), dtype=float)
        x_grid, y_grid = np.meshgrid(columns, rows)
        lon, lat = _world_degrees(wcs, x_grid, y_grid)
        radius = np.hypot(lon, lat)*3600./rsun
        block = slice(start, start+len(rows))
        for (layer, source_wcs, (low, high)), value, valid in zip(sources, values, valids):
            x, y = _pixels(source_wcs, lon, lat)
            sampled = map_coordinates(layer, [y, x], order=1, mode='constant', cval=np.nan, prefilter=False)
            value[block] = sampled
            valid[block] = np.isfinite(sampled) & (radius >= low) & (radius <= high)
    (inner_values, outer_values), (inner_valid, outer_valid) = values, valids
    data = np.zeros((size, size), dtype=np.float32)
    # The outer camera's levels are stored offset, so the panel can adjust each camera separately.
    first, second = ((outer_values + COMPOSITE_OFFSET, outer_valid), (inner_values, inner_valid))
    if top == cameras[1]:
        first, second = second, first
    for values, valid in (first, second):
        data[valid] = values[valid]
    mask = ~(inner_valid | outer_valid)
    details = dict(version=COMPOSITE_VERSION, cameras=list(cameras), top_camera=top,
                   scale_arcsec_per_pixel=scale, shape=[size, size],
                   field_rsun={camera: list(FIELD_RSUN[camera]) for camera in cameras},
                   overlap_pixels=int(np.count_nonzero(inner_valid & outer_valid)),
                   pixel_values='display levels: {} 0 to 1, {} {:g} to {:g} (each normalized by its own '
                                'display range)'.format(cameras[0], cameras[1], COMPOSITE_OFFSET, COMPOSITE_OFFSET+1))
    return Map(data, header, mask=mask), details


def title_lines(observation):
    """Short title lines for a merged panel: each camera's time, then the image source.

    The source and top-camera tabs already show those choices, so the lines stay short
    enough not to run into the neighbouring panels.
    """
    times, sources = [], []
    for part in observation.get('components') or ():
        camera = part['camera']
        if part.get('product_type') == 'generated_temporal_interpolation':
            # A prediction has no observation time; show the exposures it was made from.
            lower, upper = ((part.get(key) or {}).get('time') or '' for key in ('lower', 'upper'))
            times.append('{} {}→{}'.format(camera, lower[11:16], upper[11:16]) if lower and upper else camera)
            source = 'MODEL PREDICTION'
        else:
            times.append('{} {}'.format(camera, (part.get('observation_time') or part.get('image_time') or '')[11:19]).strip())
            kind = part.get('cor1_source') or part.get('cor2_source')
            if kind in SOURCE_TITLES:
                source = SOURCE_TITLES[kind]
            elif kind == 'science':
                source = 'Science observed' + (' · base difference' if part.get('background_time') else '')
            elif part.get('image_mode'):
                source = '{} observed'.format(part['image_mode'].capitalize())
            else:
                source = None
        if source and source not in sources:
            sources.append(source)
    return [line for line in (' · '.join(times), ' / '.join(sources)) if line]


def load_composite(event, frame, view, progress, cancelled, reusable=None, memory_cache=None):
    """Load both cameras as ordinary single views (sharing their caches), then merge them."""
    from .images import load_frame, observation_timing
    cameras = composite_cameras(view.spacecraft, view.coronagraph)
    parts = []
    for component in component_views(view):
        progress('Loading {} for the merged {} view'.format(component.label, view.label))
        result = load_frame(event, replace(frame, views=(component,)), progress, cancelled,
                            reusable=reusable, memory_cache=memory_cache, single_view=True)
        if result is None or cancelled.is_set():
            return None
        parts.append((result[0][0], result[1][0]))
    (inner, inner_observation), (outer, outer_observation) = parts
    top = top_camera(view)
    progress('Merging {} and {} ({} on top)'.format(cameras[0], cameras[1], top))
    image, details = build_composite(inner, inner_observation, outer, outer_observation, cameras, top,
                                     frame.background.mode != 'raw')
    components = [dict(deepcopy(observation), camera=camera, image_time=part.date.isot + 'Z')
                  for camera, (part, observation) in zip(cameras, parts)]
    observation = dict(view=view.manifest(), requested_time=utc_string(frame.time),
                       observation_time=image.date.isot + 'Z',
                       background_time=outer_observation.get('background_time'),
                       source='merged {} and {}'.format(*cameras),
                       background_source=outer_observation.get('background_source'),
                       composite=details, components=components, display_limits=[0., 1.])
    observation.update(observation_timing(frame, view, image, observation['background_time'],
                                          event.max_time_offset_minutes, observation))
    return image, observation
