"""COR2 beacon sampling onto the full-field grid (src/fullfov.py) and exposure-mode matching."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from .archive import utc

R_SUN_M = 695_700_000.0


def sample(image, native, output, coordinates, annulus):
    valid = np.isfinite(image) & (image != 0)
    weights = valid.astype(np.float32)
    values = np.where(valid, image, 0.0)
    native_scale = np.sqrt(abs(np.linalg.det(native.pixel_scale_matrix)))
    output_scale = output.wcs.cdelt[0]
    ratio = float(output_scale / native_scale)
    if ratio > 1.2:
        sigma = 0.5 * math.sqrt(ratio ** 2 - 1)
        values = gaussian_filter(values, sigma, mode="constant", cval=0)
        weights = gaussian_filter(weights, sigma, mode="constant", cval=0)
    x, y = native.world_to_pixel_values(*coordinates)
    support = map_coordinates(weights, [y, x], order=1, mode="constant", cval=0)
    data = map_coordinates(values, [y, x], order=1, mode="constant", cval=0)
    good = annulus & np.isfinite(data) & (support >= 0.995)
    return np.divide(data, support, out=np.full(data.shape, np.nan, dtype=np.float32), where=good), good


def exposure_modes_match(current, reference):
    a, b = current["metadata"], reference["metadata"]
    return (all(a.get(key) == b.get(key) for key in
                ("OBSRVTRY", "NAXIS1", "NAXIS2", "SEB_PROG", "POLAR", "IPSUM", "SUMMED"))
            and utc(b["DATE-END"]) < utc(a["DATE-OBS"]))

