"""Tie pointing: the line of sight through one image pixel, seen from other views.

A pixel in one coronagraph is a ray from that observer. Every 3D point on the ray
projects onto the same pixel there, but onto a curve in another view (a straight line
for gnomonic coronagraph images, a curve for wide-angle imagers). A feature seen in
both views lies where that curve crosses the feature in the second view.
"""
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

from .wcs_projection import pixel_coordinates

SAMPLES = 2000
# Points this far from a target's image centre are hidden: gnomonic pixels diverge at 90 degrees.
MAX_ANGLE_DEG = 85.
# A ray from the same observer collapses to (nearly) one pixel in the target view.
COLLAPSE_PIXELS = 2.


def _unit_vectors(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)


def _phi(samples):
    if int(samples) != samples or samples < 2:
        raise ValueError('Use at least two line-of-sight samples.')
    return np.linspace(0., np.pi/2, int(samples)+2)[1:-1]


def _ray(source, x, y, phi):
    direction = source.pixel_to_world(float(x)*u.pix, float(y)*u.pix)
    tx, ty = direction.Tx.to_value(u.deg), direction.Ty.to_value(u.deg)
    if not np.isfinite([tx, ty]).all():
        raise ValueError('This pixel has no sky direction in its image.')
    observer = source.observer_coordinate
    if observer is None:
        raise ValueError('This image has no observer position.')
    distance = observer.radius.to(u.m)*np.tan(phi)
    count = len(distance)
    return SkyCoord(np.full(count, tx)*u.deg, np.full(count, ty)*u.deg, distance=distance,
                    frame=source.coordinate_frame)


def line_of_sight(source, x, y, samples=SAMPLES):
    """3D points along the ray through native pixel (x, y) of ``source``, nearest first.

    Distances from the observer run from close to the spacecraft to hundreds of
    observer-Sun distances, spaced as tan(phi) for evenly spread directions in
    other views.
    """
    return _ray(source, x, y, _phi(samples))


def project_ray(ray, target, max_angle=MAX_ANGLE_DEG):
    """Native target pixels of ``ray`` (N x 2), NaN where hidden, and whether it is a point.

    Hidden points lie more than ``max_angle`` from the target's image centre, which
    includes everything behind the target observer.
    """
    local = ray.transform_to(target.coordinate_frame)
    height, width = target.data.shape
    centre = target.pixel_to_world(((width-1)/2)*u.pix, ((height-1)/2)*u.pix)
    axis = _unit_vectors(centre.Tx.to_value(u.deg), centre.Ty.to_value(u.deg))
    directions = _unit_vectors(local.Tx.to_value(u.deg), local.Ty.to_value(u.deg))
    visible = directions @ axis > np.cos(np.radians(max_angle))
    pixels = np.full((len(local), 2), np.nan)
    if visible.any():
        x, y = pixel_coordinates(target, local[visible])
        pixels[visible] = np.column_stack([x, y])
    finite = np.isfinite(pixels).all(axis=1)
    collapsed = bool(finite.any() and np.ptp(pixels[finite], axis=0).max() < COLLAPSE_PIXELS)
    return pixels, collapsed


def _inside(pixels, image):
    height, width = image.data.shape
    x, y = pixels[:, 0], pixels[:, 1]
    with np.errstate(invalid='ignore'):
        return (x >= -.5) & (x <= width-.5) & (y >= -.5) & (y <= height-.5)


def in_field(pixels, image):
    """Whether any finite pixel lies inside the image array."""
    return bool(np.any(_inside(pixels, image)))


def tie_line(source, x, y, target, samples=SAMPLES):
    """Target pixels of the line of sight through (x, y) of ``source``, and whether it is a point.

    A first pass finds where the ray crosses the target image; a second pass spends
    all samples on that stretch, so wide-angle curves stay smooth inside the field.
    """
    phi = _phi(samples)
    pixels, collapsed = project_ray(_ray(source, x, y, phi), target)
    inside = np.flatnonzero(_inside(pixels, target))
    if collapsed or not len(inside):
        return pixels, collapsed
    lo, hi = phi[max(inside[0]-1, 0)], phi[min(inside[-1]+1, len(phi)-1)]
    return project_ray(_ray(source, x, y, np.linspace(lo, hi, int(samples))), target)[0], False
