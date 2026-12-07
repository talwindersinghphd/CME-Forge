"""SECCHI COR2 total-brightness beacon calibration for full detector exposures.

The bundled tables and conventions are described in docs/cor2_calibration.md.
The reduction uses archive pointing when the header already includes the guide
telescope correction, and uses the guide table and spacecraft roll otherwise.

Full-resolution 2048-pixel science exposures (d4) are reduced to 1024 pixels after the
per-pixel onboard-processing reversal and bias removal: each 2x2 block is averaged, matching
the per-pixel normalization of onboard-summed beacons, and the 1024 tables then apply. A d4
exposure and the d7 beacon of the same minute (STEREO-A, 2024-01-15 11:23) agree to 0.5%
(median ratio 1.005 over 3-15 Rsun).
"""
from functools import lru_cache
import io
import math
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from scipy.ndimage import map_coordinates

from .archive import digest, utc

TABLES = Path(__file__).with_name('secchi_cor2_tables.npz')
TABLES_SHA256 = '6141ab0390527c9298a809239998194048446693110f2360917d40616f0d905d'
AU_M = 149_597_870_700.0
ORIGINS = {'A': (129, 51), 'B': (1, 79)}
PHOTOMETRIC_FACTOR = {'A': 1.35e-12, 'B': 1.4e-12}
DISTORTION = {'A': (1.04872e-05, -.00801293, -.243670),
              'B': (1.96029e-05, -.0201616, 4.68841)}
GUIDE_COEFFICIENTS = {
    'A': ((1., .715e-8, 1.341e-5, .329e-8), (1.2843, 1.883e-7, 2.203e-4, .625e-7),
          (1.1739, 1.759e-6, 1.718e-3, .511e-6)),
    'B': ((1., .176e-8, .641e-5, .162e-8), (.9505, .265e-7, .451e-4, .281e-7),
          (4.7232, .915e-6, 1.020e-3, .065e-6)),
}
GUIDE_EPOCH = utc('1979-01-01')
GUIDE_REFERENCE = {'A': ('2007-07-01T01:07:30.006', .95688249),
                   'B': ('2007-05-01T01:08:11.422', 1.0442248)}


def post_conjunction(header):
    return '2015-05-19' <= header.get('DATE-OBS', '') < '2023-08-12'


def is_supported(header, side):
    """Accept rectified, full-detector total-brightness exposures (D7 beacon, D4 science)."""
    width = header.get('NAXIS1', 0)
    origin = (header.get('R1COL'), header.get('R1ROW'))
    flip = post_conjunction(header)
    expected_origin = 'B' if flip else side
    return (not (side == 'B' and flip)
            and header.get('OBSRVTRY') == f'STEREO_{side}'
            and header.get('DETECTOR') == 'COR2'
            and header.get('SEB_PROG') == 'DOUBLE' and header.get('POLAR') == 1001
            and str(header.get('BUNIT', '')).strip().upper() == 'DN'
            and header.get('NMISSING') == 0 and not header.get('MISSLIST')
            and header.get('RECTIFY') is True
            and width in (128, 256, 512, 1024, 2048) and header.get('NAXIS2') == width
            and header.get('SUMMED') == math.log2(2048 / width) + 1
            and header.get('IPSUM', 0) >= 1 and header.get('EXPTIME', 0) > 0
            and origin == ORIGINS[expected_origin]
            and header.get('R2COL') == origin[0] + 2047 and header.get('R2ROW') == origin[1] + 2047
            and all(header.get(f'DSTART{axis}', 1) == 1 and header.get(f'DSTOP{axis}', width) == width
                    for axis in (1, 2)))


@lru_cache(maxsize=1)
def table_bytes():
    payload = TABLES.read_bytes()
    if digest(payload) != TABLES_SHA256:
        raise ValueError('The bundled SECCHI COR2 calibration tables failed their checksum.')
    return payload


@lru_cache(maxsize=16)
def table(name):
    with np.load(io.BytesIO(table_bytes()), allow_pickle=False) as source:
        return source[name]


def guide_vector(side, date, distance_au):
    seconds = (utc(date) - GUIDE_EPOCH).total_seconds()
    epochs = table(f'guide_time_{side}')
    gains = table(f'guide_gains_{side}')
    index = max(int(np.searchsorted(epochs, seconds, side='right')) - 1, 0)
    current = gains[index].astype(float)
    redundant = current[:4].sum() < 1800
    gain = (378 / 256) * (1.100 if side == 'A' else .920)
    if not redundant:
        gain *= 1.389 if side == 'A' else 1.381
    y, z = current[4:] * 512 * gain / current[:4].reshape(2, 2).sum(axis=1)
    delta = distance_au - 1
    c = np.asarray([1., delta, delta**2]) @ GUIDE_COEFFICIENTS[side]
    flip = np.array([1., 1., -1., 1.])
    y_coeff = c * flip if redundant else c
    z_coeff = c if redundant else c * flip
    return np.array([y_coeff @ [y, y**3, y*z, y*z*z],
                     z_coeff @ [z, z**3, z*y, z*y*y]]) * math.degrees(2e-7) * 3600


def pointing(header, side, binning):
    """Set the SECCHI_PREP helioprojective WCS, with no jitter telemetry."""
    corrected = str(header.get('ATT_FILE', ''))[-3:-2] in ('2', '+')
    if not corrected:
        flip = post_conjunction(header)
        sign = 1 if (side == 'B') != flip else -1
        reference = guide_vector(side, *GUIDE_REFERENCE[side])
        guide = guide_vector(side, header['DATE-OBS'], header['DSUN_OBS'] / AU_M)
        yaw, pitch = np.deg2rad(sign * (guide - reference)[::-1] / 3600)
        roll = header['SC_ROLL']
        sy, sp, sr = np.sin([yaw, pitch, math.radians(roll)])
        cy, cp, cr = np.cos([yaw, pitch, math.radians(roll)])
        matrix = np.array([[cp*cy, cp*sy, -sp],
                           [-cr*sy+sr*sp*cy, cr*cy+sr*sp*sy, sr*cp],
                           [sr*sy+cr*sp*cy, -sr*cy+cr*sp*sy, cr*cp]])
        if side == 'A':
            origin, centre, roll_offset = (1151., 1071.8), (67.4553, -55.5457), .45
        else:
            origin, centre = (1021.6, 1112.2), (-130.938087, 115.425487)
            roll_offset = -.2 if utc(header['DATE-OBS']) <= utc('2008-06-18T20:10') else -.3
        pixel = np.asarray(origin, dtype=np.float32)
        if flip:
            pixel = 2179 - pixel
        pixel -= [header['R1COL'], header['R1ROW']]
        pixel = (pixel - .5) / binning + .5
        angle = np.deg2rad(np.asarray(centre) * (-1 if flip else 1) / 3600)
        lon, lat = -angle[0], angle[1]
        vector = matrix @ [np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)]
        world = np.rad2deg([-np.arctan2(vector[1], vector[0]), np.arcsin(vector[2])]) * 3600
        cosine, sine = np.cos(np.deg2rad(roll + roll_offset)), np.sin(np.deg2rad(roll + roll_offset))
        header.update(dict(CRPIX1=float(pixel[0]), CRPIX2=float(pixel[1]),
                           CRVAL1=world[0], CRVAL2=world[1], CUNIT1='arcsec', CUNIT2='arcsec',
                           PC1_1=cosine, PC1_2=-sine, PC2_1=sine, PC2_2=cosine))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        original_wcs = WCS(header, naxis=2)
        header['CDELT1'] = header['CDELT2'] = 14.7 * binning
        wcs = WCS(header, naxis=2)
    if list(wcs.wcs.ctype) != ['HPLN-TAN', 'HPLT-TAN']:
        raise ValueError('Unsupported COR2 helioprojective geometry.')
    return wcs, original_wcs, 'archive_guide_corrected' if corrected else 'roll_and_guide_table'


def undo_onboard_processing(image, header):
    raw_codes = header.get('IP_00_19', '').rjust(60)
    codes = [int(raw_codes[i:i + 3].strip() or 0) for i in range(0, 60, 3)]
    if codes.count(117) == 1:
        codes = codes[codes.index(117):]
    div2 = max(0, codes.count(1) - int(header.get('DIV2CORR') is True))
    image *= np.float32(2**div2)
    if codes.count(2):
        np.power(image, np.float32(2**codes.count(2)), out=image)
    multipliers = (((16, 17), 64), ((50,), 4), ((53,), 4), ((82,), 2),
                   ((83,), 4), ((84,), 8), ((85,), 16), ((86,), 32),
                   ((87,), 64), ((88,), 128), ((118,), 3))
    for members, factor in multipliers:
        if members == (53,) and header['IPSUM'] <= 1:
            continue
        image *= np.float32(factor ** sum(codes.count(code) for code in members))
    if not ({37, 38, 103}.intersection(codes) or header.get('OFFSETCR', 0) > 0):
        image -= np.float32(header['BIASMEAN'] * 4**(header['IPSUM'] - 1))
    return image


def warp_coordinates(width, binning, sun, side):
    """Interpolate the SECCHI 32-pixel optical distortion lattice."""
    axis = np.arange(65, dtype=np.float32) * 32 / binning
    xc, yc = np.asarray(sun, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    offset_x, offset_y = x - xc, y - yc
    r = np.sqrt((binning*offset_x)**2 + (binning*offset_y)**2)
    a, b, c = DISTORTION[side]
    radius = (r + (c + b*r + a*(r*r))) / binning
    theta = np.arctan2(offset_y, offset_x)
    distorted = (radius*np.sin(theta) + yc, radius*np.cos(theta) + xc)
    j, i = np.indices((width, width), dtype=np.float32) * (binning / 32)
    ix, iy = i.astype(np.intp), j.astype(np.intp)
    u, v = i - ix, j - iy
    main = table('diagonal')[iy, ix]
    # Interpolate within the triangles on the two possible diagonals of each square.
    w11 = np.where(main, np.minimum(u, v), np.maximum(0, u+v-1))
    w10, w01 = u - w11, v - w11
    w00 = 1 - w10 - w01 - w11
    return [((grid[iy, ix]*w00 + grid[iy, ix+1]*w10
              + grid[iy+1, ix]*w01 + grid[iy+1, ix+1]*w11)).astype(np.float32)
            for grid in distorted]


FULL_WIDTH, SCIENCE_WIDTH = 2048, 1024


def saturation_support(pixels, header):
    """Unsaturated raw pixels, or None when the header flags none."""
    flagged = int(header.get('DATASAT', 0))
    if flagged <= 0:
        return None
    threshold = header.get('DSATVAL')
    if not threshold:
        raise ValueError('The COR2 FITS lacks a usable saturation threshold.')
    unsaturated = np.isfinite(pixels) & (pixels < threshold)
    if np.count_nonzero(~unsaturated) != flagged:
        raise ValueError('The COR2 saturation count disagrees with the FITS header.')
    return unsaturated


def mean_blocks(image):
    return image.reshape(SCIENCE_WIDTH, 2, SCIENCE_WIDTH, 2).mean(axis=(1, 3), dtype=np.float32)


def reduced_header(header):
    """The header of the same exposure on the 2x2-reduced 1024-pixel grid."""
    header = header.copy()
    header.update(NAXIS1=SCIENCE_WIDTH, NAXIS2=SCIENCE_WIDTH, SUMMED=2.,
                  DSTOP1=SCIENCE_WIDTH, DSTOP2=SCIENCE_WIDTH)
    for axis in (1, 2):
        header[f'CRPIX{axis}'] = (header[f'CRPIX{axis}'] - .5) / 2 + .5
        header[f'CDELT{axis}'] = header[f'CDELT{axis}'] * 2
    return header


def calibrate(payload, side):
    """Return native calibrated MSB pixels, WCS and processing provenance."""
    pixels, header = fits.getdata(io.BytesIO(payload), header=True)
    if not is_supported(header, side):
        raise ValueError('The COR2 FITS is outside the supported rectified total-brightness mode.')
    unsaturated = saturation_support(pixels, header)
    image = undo_onboard_processing(np.array(pixels, dtype=np.float32), header)
    reduction = None
    if pixels.shape[0] == FULL_WIDTH:
        image, header = mean_blocks(image), reduced_header(header)
        if unsaturated is not None:
            unsaturated = unsaturated.reshape(SCIENCE_WIDTH, 2, SCIENCE_WIDTH, 2).all(axis=(1, 3))
        reduction = '2x2 mean of 2048-pixel science after onboard-processing reversal and bias removal'
    width = image.shape[0]
    binning = 2048 // width
    image *= np.float32(PHOTOMETRIC_FACTOR[side] / 4**(header['IPSUM'] - 1))
    image /= np.float32(header['EXPTIME'])

    flip = post_conjunction(header)
    vignette = table(f'v{side}{width}')
    if flip:
        vignette = vignette[::-1, ::-1]
    image = np.divide(image, vignette, out=np.zeros_like(image), where=vignette != 0)
    wcs, warp_wcs, mode = pointing(header, side, binning)
    coordinates = warp_coordinates(width, binning, warp_wcs.world_to_pixel_values(0., 0.), side)
    image = map_coordinates(image, coordinates, order=1, mode='nearest', prefilter=False)
    valid = table(f'm{side}{width}' + ('_flip' if flip else ''))
    saturation = None
    if unsaturated is not None:
        support = map_coordinates(unsaturated.astype(np.float32), coordinates, order=1,
                                  mode='nearest', prefilter=False) >= .9999
        valid = valid & support
        saturation = dict(threshold_DN=header['DSATVAL'], raw_flagged_count=int(header['DATASAT']),
                          warped_invalid_count=int((~support).sum()))
    image[~valid] = np.nan
    lineage = dict(pointing=mode, saturation_mask=saturation, pixel_reduction=reduction,
                   calibration_tables_sha256=TABLES_SHA256,
                   native_data_sha256=digest(image.astype('<f4', copy=False).tobytes()))
    return image, wcs, lineage
