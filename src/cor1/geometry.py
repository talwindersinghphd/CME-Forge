"""Supported COR1 sampling onto the full-field grid (src/fullfov.py)."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

R_SUN_M = 695700000.


def sample(image, native_wcs, target):
    w, coordinates, annulus = target
    valid = np.isfinite(image) & (image != 0)
    values, weights = np.where(valid, image, 0), valid.astype(np.float32)
    native_step = math.sqrt(abs(np.linalg.det(native_wcs.pixel_scale_matrix)))
    ratio = abs(w.wcs.cdelt[0]) / native_step
    if ratio > 1.2:
        sigma = .5 * math.sqrt(ratio**2 - 1)
        values = gaussian_filter(values, sigma, mode="constant")
        weights = gaussian_filter(weights, sigma, mode="constant")
    x, y = native_wcs.world_to_pixel_values(*coordinates)
    support = map_coordinates(weights, (y, x), order=1, mode="constant")
    signal = map_coordinates(values, (y, x), order=1, mode="constant")
    good = annulus & (support >= .995) & np.isfinite(signal)
    return np.divide(signal, support, out=np.zeros_like(signal), where=good), good

