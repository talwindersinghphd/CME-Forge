"""Project 3D model coordinates into image pixels through the image's own WCS.

Wide-angle imagers use zenithal projections with a lens polynomial (WISPR and SoloHI ZPN,
STEREO HI AZP). Their WCS has no solution far from the boresight, so model vertices that
lie well outside the field, or behind the camera, come back as NaN. A NaN vertex would
invalidate the whole silhouette. For those vertices only, the same pointing is used with an
equidistant (ARC) projection, which is defined at every angle and places them outside the
field. Gnomonic (TAN) coronagraph images are left exactly as SunPy projects them.
"""
import threading
import weakref

import numpy as np
from astropy import units as u

_FALLBACKS = weakref.WeakKeyDictionary()
_LOCK = threading.Lock()


def _fallback_wcs(image):
    with _LOCK:
        try:
            return _FALLBACKS[image]
        except (KeyError, TypeError):
            pass
    wcs = image.wcs
    ctypes = list(wcs.wcs.ctype)
    if any(c.endswith('-TAN') for c in ctypes) or not all(len(c) >= 8 and c[4] == '-' for c in ctypes):
        result = None
    else:
        result = wcs.deepcopy()
        result.wcs.ctype = [c[:5] + 'ARC' for c in ctypes]
        result.wcs.set_pv([])
        result.wcs.set()
    with _LOCK:
        try:
            _FALLBACKS[image] = result
        except TypeError:
            pass
    return result


def pixel_coordinates(image, coordinates):
    """(x, y) pixel arrays of ``coordinates`` (any frame) in ``image``."""
    local = coordinates.transform_to(image.coordinate_frame)
    x, y = image.world_to_pixel(local)
    x, y = np.array(x.to_value(u.pix), dtype=float, ndmin=1), np.array(y.to_value(u.pix), dtype=float, ndmin=1)
    bad = ~(np.isfinite(x) & np.isfinite(y))
    if bad.any():
        fallback = _fallback_wcs(image)
        if fallback is not None:
            tx = np.ravel(local.Tx.to_value(u.deg))[np.ravel(bad)]
            ty = np.ravel(local.Ty.to_value(u.deg))[np.ravel(bad)]
            scale = [u.deg.to(fallback.world_axis_units[i]) for i in (0, 1)]
            fx, fy = fallback.world_to_pixel_values(tx * scale[0], ty * scale[1])
            x.ravel()[np.ravel(bad)] = fx
            y.ravel()[np.ravel(bad)] = fy
    return x, y
