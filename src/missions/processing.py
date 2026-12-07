"""Image preparation for the mission instruments, keeping each detector's native WCS.

* Reading: the science HDU only (Metis quality/error extensions are skipped). The map date is
  the exposure midpoint (DATE-AVG) when the header gives one: HI-2 sums span ~100 minutes.
* Resampling: tiles (SoloHI) and backgrounds are interpolated onto the target detector grid
  through world coordinates (helioprojective angles), so backgrounds taken at a different
  pointing or roll still register with the Sun.
* Display: a radial graded filter in elongation (NRGF-like; Morgan et al. 2006). Each
  elongation ring is centred on its median and divided by its robust spread. Distances,
  fitting and outlines use only the WCS; the filtered values are for viewing.
"""
import re

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from scipy.ndimage import map_coordinates
from sunpy.map import Map
import warnings

MAX_SIZE = 1100           # bin larger detectors 2x2 (ASPIICS 2048, SoloHI mosaics)
_SKIP_EXTENSIONS = re.compile(r'QUALITY|ERROR|UNCERT|MASK|WEIGHT', re.IGNORECASE)


def _science_hdu(hdus):
    for index, hdu in enumerate(hdus):
        if hdu.header.get('NAXIS') != 2 or hdu.data is None:
            continue
        if index and _SKIP_EXTENSIONS.search(str(hdu.header.get('EXTNAME', ''))):
            continue
        return index, hdu
    raise ValueError('No two-dimensional image in the FITS file.')


def read_map(path, hdu=None):
    """Return (Map, valid mask). Metis fills its off-field pixels with exact zeros."""
    with fits.open(path, memmap=False) as hdus:
        index, selected = (hdu, hdus[hdu]) if hdu is not None else _science_hdu(hdus)
        header = hdus[0].header.copy() if index else fits.Header()
        header.update(selected.header)
        data = np.array(selected.data, dtype=float)
    meta = {key: value for key, value in header.items() if key not in ('COMMENT', 'HISTORY', '')}
    for key, value in meta.items():
        if not isinstance(value, (str, int, float, bool, type(None))):
            meta[key] = str(value)
    if meta.get('DATE-AVG'):
        meta['DATE-OBS'] = meta['DATE-AVG']     # exposure midpoint
        meta['CMFTIME'] = 'DATE-OBS set to DATE-AVG (exposure midpoint)'
    # SunPy 5.1 reads projection parameters only from the alternate-WCS keys (PVi_mA). Mirror
    # the primary lens model there so the map's WCS always uses it (WISPR/SoloHI ZPN, HI AZP).
    for key in [k for k in meta if re.fullmatch(r'PV\d_\d+', k.upper())]:
        meta[key.upper() + 'A'] = meta[key]
    valid = np.isfinite(data)
    if np.mean(data[valid] == 0) > .01:
        valid &= data != 0
    return Map(np.where(valid, data, 0.), meta), valid


_WCS_KEY = re.compile(r'(CTYPE|CUNIT|CRPIX|CRVAL|CDELT|CROTA|PC\d_\d|CD\d_\d|PV\d_\d+|PS\d_\d+|LONPOLE|LATPOLE|'
                      r'NAXIS\d?|DATE-OBS|MJD-OBS)\d?[A-Z]?$')


def _set(meta, name, value):
    """Assign a keyword whatever its case (SunPy metadata keys are lowercase)."""
    for key in [key for key in meta if key.upper() == name and key != name]:
        del meta[key]
    meta[name] = value


def _wcs(meta):
    header = fits.Header()
    for key, value in meta.items():
        if _WCS_KEY.fullmatch(key.upper()) and isinstance(value, (str, int, float)) and not isinstance(value, bool):
            header[key.upper()] = value
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        return WCS(header, naxis=2)


def _world(wcs, x, y):
    lon, lat = wcs.pixel_to_world_values(x, y)
    return np.asarray(lon, float), np.asarray(lat, float)


def _shift_meta(meta, dx, dy, shape):
    """Same WCS on a grid whose pixel (0, 0) was pixel (dx, dy) of the original."""
    meta = dict(meta)
    for key in list(meta):
        upper = key.upper()
        if re.fullmatch(r'CRPIX1[A-Z]?', upper):
            meta[key] = float(meta[key]) - dx
        elif re.fullmatch(r'CRPIX2[A-Z]?', upper):
            meta[key] = float(meta[key]) - dy
    _set(meta, 'NAXIS1', shape[1])
    _set(meta, 'NAXIS2', shape[0])
    return meta


def mosaic_grid(maps):
    """Bounding grid, in the first tile's WCS, that contains every tile's footprint."""
    reference = _wcs(maps[0].meta)
    xs, ys = [], []
    for image in maps:
        h, w = image.data.shape
        cx = np.r_[np.linspace(-.5, w-.5, 33), np.full(33, w-.5), np.linspace(w-.5, -.5, 33), np.full(33, -.5)]
        cy = np.r_[np.full(33, -.5), np.linspace(-.5, h-.5, 33), np.full(33, h-.5), np.linspace(h-.5, -.5, 33)]
        x, y = reference.world_to_pixel_values(*_world(_wcs(image.meta), cx, cy))
        good = np.isfinite(x) & np.isfinite(y)
        xs.append(np.asarray(x)[good])
        ys.append(np.asarray(y)[good])
    x0, x1 = np.floor(np.min(np.concatenate(xs)) + .5), np.ceil(np.max(np.concatenate(xs)) - .5)
    y0, y1 = np.floor(np.min(np.concatenate(ys)) + .5), np.ceil(np.max(np.concatenate(ys)) - .5)
    shape = int(y1 - y0 + 1), int(x1 - x0 + 1)
    if max(shape) > 6000:
        raise ValueError('SoloHI tiles do not share a detector frame.')
    return _shift_meta(maps[0].meta, x0, y0, shape), shape


def resample(sources, meta, shape):
    """Interpolate (Map, valid) sources onto the grid; earlier sources take precedence."""
    target = _wcs(meta)
    y, x = np.indices(shape, dtype=float)
    world = _world(target, x.ravel(), y.ravel())
    data = np.zeros(shape)
    valid = np.zeros(shape, dtype=bool)
    for image, good in sources:
        sx, sy = _wcs(image.meta).world_to_pixel_values(*world)
        sx, sy = np.asarray(sx).reshape(shape), np.asarray(sy).reshape(shape)
        inside = np.isfinite(sx) & np.isfinite(sy)
        coordinates = np.array([np.where(inside, sy, -10.), np.where(inside, sx, -10.)])
        values = map_coordinates(np.where(good, image.data, 0.), coordinates, order=1, cval=0.)
        weight = map_coordinates(good.astype(float), coordinates, order=1, cval=0.)
        usable = inside & (weight > .999) & ~valid
        data[usable] = values[usable]
        valid |= usable
    return data, valid


def bin_meta(meta, factor):
    meta = dict(meta)
    for key in list(meta):
        upper = key.upper()
        if re.fullmatch(r'CRPIX[12][A-Z]?', upper):
            meta[key] = (float(meta[key]) - .5) / factor + .5
        elif re.fullmatch(r'(CDELT[12]|CD[12]_[12])[A-Z]?', upper):
            meta[key] = float(meta[key]) * factor
    return meta


def binned(data, valid, meta, factor):
    h, w = (np.array(data.shape) // factor) * factor
    blocks = lambda a: a[:h, :w].reshape(h // factor, factor, w // factor, factor)
    count = blocks(valid.astype(float)).sum(axis=(1, 3))
    total = blocks(np.where(valid, data, 0.)).sum(axis=(1, 3))
    good = count >= factor * factor / 2
    meta = bin_meta(meta, factor)
    _set(meta, 'NAXIS1', w // factor)
    _set(meta, 'NAXIS2', h // factor)
    return np.where(good, total / np.maximum(count, 1), 0.), good, meta


def elongation(meta, shape):
    """Angular distance of each pixel from Sun centre, in degrees (NaN outside the WCS)."""
    import astropy.units as u
    y, x = np.indices(shape, dtype=float)
    wcs = _wcs(meta)
    tx, ty = _world(wcs, x.ravel(), y.ravel())
    tx = tx * u.Unit(wcs.world_axis_units[0]).to(u.rad)
    ty = ty * u.Unit(wcs.world_axis_units[1]).to(u.rad)
    tx = (tx + np.pi) % (2*np.pi) - np.pi
    return np.degrees(np.arccos(np.clip(np.cos(tx) * np.cos(ty), -1, 1))).reshape(shape)


def graded_filter(data, valid, angle, bins=180):
    """(data - median) / robust spread within elongation rings, interpolated between rings."""
    good = valid & np.isfinite(angle)
    values, rings = data[good], angle[good]
    if values.size < 100:
        raise ValueError('Too few valid pixels to display this image.')
    edges = np.linspace(rings.min(), rings.max() + 1e-9, bins + 1)
    index = np.digitize(rings, edges) - 1
    order = np.argsort(index, kind='stable')
    groups = np.split(values[order], np.flatnonzero(np.diff(index[order])) + 1)
    labels = index[order][np.r_[0, np.flatnonzero(np.diff(index[order])) + 1]]
    centres, medians, spreads = [], [], []
    for label, group in zip(labels, groups):
        if group.size < 30:
            continue
        low, middle, high = np.percentile(group, [16, 50, 84])
        centres.append((edges[label] + edges[label + 1]) / 2)
        medians.append(middle)
        spreads.append((high - low) / 2)
    if len(centres) < 2:
        raise ValueError('Too few valid pixels to display this image.')
    spreads = np.maximum(spreads, max(np.median(spreads) * 1e-3, 1e-300))
    result = np.zeros_like(data)
    result[good] = (values - np.interp(rings, centres, medians)) / np.interp(rings, centres, spreads)
    return result, good


def display_limits(values, signed):
    if signed:
        # Values are in units of the ring spread; stars and cosmic rays dominate the tails.
        span = float(np.clip(np.percentile(np.abs(values), 99.), 3., 6.))
        return [-span, span]
    low, high = np.percentile(values, [1., 99.7])
    return [float(low), float(high)]
