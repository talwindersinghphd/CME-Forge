"""Full calibrated-field geometry for the STEREO COR1/COR2 enhancement models (no PyTorch).

The bundled full-field models (models/cor{1,2}_fullfov_fluxflow_4x) were fine-tuned on each
frame's whole calibrated field instead of the fixed COR1 1.5-4 / COR2 3-15 solar-radius annulus.
They keep the original models' Cartesian pixel scale and polar row spacing:

  COR2  polar 2.5-17.5 Rsun, 120 x 768; Cartesian half width 18.40625 Rsun (304 px per 256 native)
  COR1  polar 1.396-5.146 Rsun, 72 x 384; Cartesian half width 5.25 Rsun (160 px)

Contrast normalization still uses the original annulus (beacon-only 80th percentile |MSB|).
The outermost beacon footprint pixel is dropped before inference (edge pixels are outliers the
capped model residual cannot correct). Outside its polar radius range a model produces no pixels.
"""
import math

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

R_SUN_M = 695_700_000.0
SCALE = 4
CONFIG = {
    'COR2': dict(rmin=2.5, rmax=17.5, nr=120, na=768, field=15.5 * 304 / 256, core=(3.0, 15.0),
                 radius_centre=9.0, radius_half=6.0, support=1e-6, footprint_min=2.0, model='cor2_fullfov_fluxflow_4x'),
    'COR1': dict(rmin=1.5 - 2 * 2.5 / 48, rmax=4.0 + 22 * 2.5 / 48, nr=72, na=384, field=4.2 * 160 / 128,
                 core=(1.5, 4.0), radius_centre=2.75, radius_half=1.25, support=.01, footprint_min=1.0,
                 model='cor1_fullfov_fluxflow_4x'),
}
EDGE_EROSION = 1


def wide_grid(distance_m, size, camera):
    """North-up helioprojective TAN grid over the full-field half width; (wcs, world coords, footprint, r)."""
    field = CONFIG[camera]['field']
    radius_deg = math.degrees(math.asin(R_SUN_M / distance_m))
    spacing = 2 * field * math.degrees(math.tan(math.radians(radius_deg))) / size
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(size + 1) / 2, (size + 1) / 2]
    wcs.wcs.cdelt = [spacing, spacing]
    wcs.wcs.crval = [0, 0]
    wcs.wcs.ctype = ['HPLN-TAN', 'HPLT-TAN']
    wcs.wcs.cunit = ['deg', 'deg']
    wcs.wcs.set()
    j, i = np.indices((size, size), dtype=float)
    r = np.hypot(i - (size - 1) / 2, j - (size - 1) / 2) * (2 * field / size)
    footprint = (r >= CONFIG[camera]['footprint_min']) & (r <= field)
    return wcs, wcs.pixel_to_world_values(i, j), footprint, r


def core_mask(r, camera):
    lo, hi = CONFIG[camera]['core']
    return (r >= lo) & (r <= hi)


def erode(valid, iterations=EDGE_EROSION):
    return binary_erosion(valid, iterations=iterations, border_value=0) if iterations else valid


def coordinates(size, level, camera):
    c = CONFIG[camera]
    radii = c['rmin'] + (np.arange(c['nr'] * level) + .5) * (c['rmax'] - c['rmin']) / (c['nr'] * level)
    angles = np.arange(c['na'] * level) * (2 * np.pi / (c['na'] * level))
    pix, centre = size / (2 * c['field']), (size - 1) / 2
    return np.stack((centre + pix * radii[:, None] * np.cos(angles),
                     centre - pix * radii[:, None] * np.sin(angles)))


def project(image, valid, level, camera):
    coord = coordinates(image.shape[0], level, camera)
    support = map_coordinates(valid.astype(np.float32), coord, order=1, mode='constant')
    data = map_coordinates(np.where(valid, image, 0.), coord, order=1, mode='constant')
    good = (support >= .995) & np.isfinite(data)
    return np.divide(data, support, out=np.zeros_like(data), where=good), good


def inverse_polar(data, valid, size, camera):
    """Polar (north through east) to the full-field Cartesian grid; NaN where unsupported."""
    c = CONFIG[camera]
    axis = ((np.arange(size) + .5) / size - .5) * (2 * c['field'])
    west, north = np.meshgrid(axis, axis)
    r = np.hypot(west, north)
    angle = np.arctan2(-west, north) % (2 * np.pi)
    nr, na = data.shape
    radial = np.clip((r - c['rmin']) * nr / (c['rmax'] - c['rmin']) - .5, 0, nr - 1)
    coords = np.stack((radial, angle * (na / (2 * np.pi)) + 1))
    support = np.pad(valid.astype(np.float32), ((0, 0), (1, 1)), mode='wrap')
    source = np.pad(np.where(valid, data, 0), ((0, 0), (1, 1)), mode='wrap')
    signal = map_coordinates(source, coords, order=1, mode='nearest', prefilter=False)
    weight = map_coordinates(support, coords, order=1, mode='nearest', prefilter=False)
    good = (r >= c['rmin']) & (r < c['rmax']) & (weight >= .5) & np.isfinite(signal)
    return np.divide(signal, weight, out=np.full_like(signal, np.nan), where=good)


def masked_gaussian(image, mask, sigma, support):
    weight = gaussian_filter(mask.astype(np.float32), sigma, mode=('nearest', 'wrap'))
    blurred = gaussian_filter(np.where(mask, image, 0.), sigma, mode=('nearest', 'wrap'))
    return np.divide(blurred, weight, out=np.zeros_like(blurred), where=weight > support)


def features_for(image, valid, side, camera):
    """Model conditioning and packed bicubic anchor for a normalized polar image of any size."""
    c = CONFIG[camera]
    nr, na = image.shape
    smooth = masked_gaussian(image, valid, .7, c['support'])
    encoded, smooth_z = np.arcsinh(image), np.arcsinh(smooth)
    noise = masked_gaussian(abs(encoded - smooth_z), valid, (1.4, 2.2), c['support'])
    radii = c['rmin'] + (np.arange(nr) + .5) * (c['rmax'] - c['rmin']) / nr
    radius = np.broadcast_to((radii[:, None] - c['radius_centre']) / c['radius_half'], image.shape)
    features = np.stack((encoded.clip(-8, 8), smooth_z.clip(-8, 8), noise.clip(0, 4),
                         valid, radius, np.full_like(image, float(side == 'B')))).astype(np.float32)
    padded = np.pad(smooth, ((0, 0), (3, 3)), mode='wrap')
    radial = (np.arange(nr * SCALE) + .5) / SCALE - .5
    angular = (np.arange(na * SCALE) + .5) / SCALE - .5 + 3
    base = map_coordinates(padded, np.meshgrid(radial, angular, indexing='ij'), order=3, mode='nearest')
    anchor = np.arcsinh(base).clip(-8, 8).reshape(nr, SCALE, na, SCALE).transpose(1, 3, 0, 2)
    return features, anchor.reshape(SCALE**2, nr, na).astype(np.float32)


def area_reduce(image, factor=SCALE):
    n = image.shape[0] // factor
    good = np.isfinite(image)
    weight = good.reshape(n, factor, n, factor).mean((1, 3))
    signal = np.where(good, image, 0).reshape(n, factor, n, factor).mean((1, 3))
    return np.divide(signal, weight, out=np.full_like(signal, np.nan), where=weight >= .995)
