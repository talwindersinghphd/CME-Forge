"""Observer-specific ray intersections with the plane through the Sun.

Distances use one fixed solar radius (IAU nominal R_sun = 695700 km), rather
than instrument pixels or a deprojected three-dimensional CME distance.

Fields that reach beyond WIDE_FIELD_ELONGATION (WISPR-O, STEREO HI-2) cannot use the Sun
plane, whose coordinates diverge at 90 degrees elongation. Those images use azimuthal
equidistant coordinates instead: D/R_sun * elongation (radians) along the position angle,
which agree with the Sun-plane coordinates to first order near the Sun.
"""
import numpy as np
from astropy import units as u
from astropy.constants import R_sun

PHYSICAL_UNIT = 'projected_solar_radii'
PIXEL_UNIT = 'native_image_pixels'
_ARCSEC_TO_RAD = u.arcsec.to(u.rad)
WIDE_FIELD_ELONGATION = 60.   # degrees
SUN_PLANE, ELONGATION = 'sun_plane', 'elongation'


def max_elongation(metric, shape, samples=33):
    """Largest elongation (deg) on the image border, via the metric's WCS; NaN pixels are ignored."""
    h, w = shape
    edge = np.linspace(0., 1., samples)
    x = np.concatenate([edge*(w-1), np.full(samples, w-1.), edge[::-1]*(w-1), np.zeros(samples)])
    y = np.concatenate([np.zeros(samples), edge*(h-1), np.full(samples, h-1.), edge[::-1]*(h-1)])
    tx, ty = metric._angles(np.column_stack((x, y)))
    angle = np.degrees(np.arccos(np.clip(np.cos(tx)*np.cos(ty), -1, 1)))
    return float(np.nanmax(angle)) if np.isfinite(angle).any() else 0.


def score_unit(config):
    # Unversioned old search files were defined in native pixels.
    unit = config.get('score_unit', PIXEL_UNIT)
    if unit not in (PHYSICAL_UNIT, PIXEL_UNIT):
        raise ValueError('Unknown outline distance unit: ' + str(unit))
    return unit


class ProjectedDistance:
    """Map image pixels to transverse coordinates in the observer's sky plane."""
    def __init__(self, image):
        self.image = image
        try:
            self.distance_m = float(image.meta['dsun_obs'])
        except (KeyError, TypeError, ValueError):
            raise ValueError('Physical outline distances require DSUN_OBS in metres.')
        if not np.isfinite(self.distance_m) or self.distance_m <= R_sun.to_value(u.m):
            raise ValueError('DSUN_OBS must be finite and larger than one solar radius.')
        self.factor = self.distance_m / R_sun.to_value(u.m)
        # Fail early for unsupported coordinate frames; never guess a plate scale.
        frame = image.pixel_to_world(np.array([0.])*u.pix, np.array([0.])*u.pix)
        if frame.frame.name != 'helioprojective':
            raise ValueError('Physical outline distances require helioprojective image WCS.')
        self._direct_wcs = None
        try:
            wcs = image.wcs
            longitude, latitude = wcs.wcs.lng, wcs.wcs.lat
            if (wcs.pixel_n_dim == wcs.world_n_dim == 2 and longitude >= 0 and latitude >= 0
                    and wcs.wcs.ctype[longitude].startswith('HPLN')
                    and wcs.wcs.ctype[latitude].startswith('HPLT')):
                # Plotting and fitting can share a Map across threads. Keep this
                # low-level WCS state private to the prepared scoring metric.
                self._direct_wcs = (wcs.deepcopy(), longitude, latitude,
                    u.Unit(wcs.world_axis_units[longitude]).to(u.arcsec),
                    u.Unit(wcs.world_axis_units[latitude]).to(u.arcsec))
        except (AttributeError, u.UnitConversionError):
            pass
        wide = max_elongation(self, image.data.shape) > WIDE_FIELD_ELONGATION
        self.projection = ELONGATION if wide else SUN_PLANE
        self.transform(np.array([[0., 0.]]))

    def transform(self, pixels):
        xy = np.asarray(pixels, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError('Expected finite image coordinates with shape (N, 2).')
        tx, ty = self._angles(xy)
        return self._coordinates(tx, ty)

    def _angles(self, xy):
        """Helioprojective (Tx, Ty) in radians for pixel coordinates."""
        if self._direct_wcs is None:
            world = self.image.pixel_to_world(xy[:, 0] * u.pix, xy[:, 1] * u.pix)
            if world.frame.name != 'helioprojective':
                raise ValueError('Physical outline distances require helioprojective image WCS.')
            tx, ty = world.Tx.to_value(u.rad), world.Ty.to_value(u.rad)
        else:
            wcs, longitude, latitude, xunit, yunit = self._direct_wcs
            values = wcs.pixel_to_world_values(xy[:, 0], xy[:, 1])
            # Match SunPy's arcsecond representation and longitude wrap before
            # conversion to radians, including its floating-point operation order.
            tx = np.asarray(values[longitude])*xunit
            tx = tx-1296000.*np.floor((tx+648000.)/1296000.)
            ty = np.asarray(values[latitude])*yunit
            tx, ty = tx*_ARCSEC_TO_RAD, ty*_ARCSEC_TO_RAD
        return tx, ty

    def _coordinates(self, tx, ty):
        if self.projection == ELONGATION:
            # Ray (cos Ty cos Tx, cos Ty sin Tx, sin Ty); elongation from the Sun direction.
            east, north = np.cos(ty)*np.sin(tx), np.sin(ty)
            sideways = np.hypot(east, north)
            angle = np.arctan2(sideways, np.cos(ty)*np.cos(tx))
            ratio = np.where(sideways > 1e-15, angle/np.maximum(sideways, 1e-300), 1.)
            result = self.factor*np.column_stack((east*ratio, north*ratio))
            if not np.isfinite(result).all():
                raise ValueError('Image WCS produced nonfinite physical coordinates.')
            return result
        if np.any(np.cos(tx) * np.cos(ty) <= 0):
            raise ValueError('Image rays must face the Sun plane.')
        # HPC ray direction is (cos(Ty)cos(Tx), cos(Ty)sin(Tx), sin(Ty)).
        # Intersect that ray with the plane normal to Sun-observer at distance D.
        result = self.factor * np.column_stack((np.tan(tx), np.tan(ty) / np.cos(tx)))
        if not np.isfinite(result).all():
            raise ValueError('Image WCS produced nonfinite physical coordinates.')
        return result

    def pixels(self, physical):
        """Invert Sun-plane solar-radius coordinates through this image's WCS."""
        xy = np.asarray(physical, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError('Expected finite Sun-plane coordinates with shape (N, 2).')
        if self.projection == ELONGATION:
            angle = np.hypot(xy[:, 0], xy[:, 1])/self.factor
            scale = np.where(angle > 1e-15, np.sin(angle)/np.maximum(angle, 1e-300), 1.)/self.factor
            east, north = xy[:, 0]*scale, xy[:, 1]*scale
            tx = np.arctan2(east, np.cos(angle))
            ty = np.arcsin(np.clip(north, -1, 1))
        else:
            tx = np.arctan(xy[:, 0] / self.factor)
            ty = np.arctan(xy[:, 1] * np.cos(tx) / self.factor)
        if self._direct_wcs is not None:
            wcs, longitude, latitude, xunit, yunit = self._direct_wcs
            values = [None, None]
            values[longitude] = tx / _ARCSEC_TO_RAD / xunit
            values[latitude] = ty / _ARCSEC_TO_RAD / yunit
            result = np.column_stack(wcs.world_to_pixel_values(*values))
        else:
            from astropy.coordinates import SkyCoord
            world = SkyCoord(tx * u.rad, ty * u.rad, frame=self.image.coordinate_frame)
            result = np.column_stack([axis.to_value(u.pix) for axis in self.image.world_to_pixel(world)])
        if not np.isfinite(result).all():
            raise ValueError('Image WCS produced nonfinite pixel coordinates.')
        return result

    def provenance(self):
        if self.projection == ELONGATION:
            return dict(unit=PHYSICAL_UNIT, dsun_obs_m=self.distance_m,
                        solar_radius_m=float(R_sun.to_value(u.m)),
                        projection='Azimuthal equidistant about the Sun direction (wide field, > {:g} deg)'.format(
                            WIDE_FIELD_ELONGATION),
                        coordinates='D/R_sun * elongation[rad] * (cos Ty sin Tx, sin Ty)/sin(elongation); '
                                    'image helioprojective WCS')
        return dict(unit=PHYSICAL_UNIT, dsun_obs_m=self.distance_m,
                    solar_radius_m=float(R_sun.to_value(u.m)),
                    projection='Ray intersection with plane through Sun centre normal to observer Sun line',
                    coordinates='D/R_sun * (tan(Tx), tan(Ty)/cos(Tx)); image helioprojective WCS')

    def legacy_pixel_scale(self):
        """Exact scalar migration only for a similarity map, never average axes."""
        h, w = self.image.data.shape
        points = np.array([[0., 0.], [w-1., 0.], [0., h-1.], [w-1., h-1.],
                           [(w-1)/2, (h-1)/2], [(w-1)/4, (h-1)/3]])
        physical = self.transform(points)
        matrix = np.column_stack(((physical[1]-physical[0])/(w-1),
                                  (physical[2]-physical[0])/(h-1)))
        scale = np.linalg.svd(matrix, compute_uv=False)
        predicted = points @ matrix.T + physical[0]
        if (not np.allclose(scale[0], scale[1], rtol=1e-6, atol=0) or
                not np.allclose(physical, predicted, rtol=0, atol=max(scale)*1e-6)):
            raise ValueError('Saved pixel allowances cannot be converted exactly for this WCS. '
                             'Choose allowances in solar radii for a new physical-distance session.')
        return float(scale.mean())
