"""Native COR1 beacon calibration following the pinned SECCHI_PREP recipe.

No IDL/GDL runtime is required. Flat fields and detector masks were exported
from the official GET_CALIMG/GET_SMASK routines at each supported binning.
COR1 retains its archive pointing; the COR2 distortion warp does not apply.
A monthly-minimum background (src/cor1/background.py), when given, is subtracted in DN/s
after exposure normalization and before the flat field, as COR1_CALIBRATE does.
"""
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import FITSFixedWarning, WCS

from ..cor2.archive import digest, utc

TABLES = Path(__file__).with_name('secchi_cor1_tables.npz')
MANIFEST = Path(__file__).with_name('calibration_manifest.json')
ORIGINS = {'A': (1, 79), 'B': (129, 51)}
WIDTHS = (128, 256, 512)
CALIBRATION = {'A': (6.578e-11, '2007-12-01T03:41:48.174', .00648),
               'B': (7.080e-11, '2008-01-17T02:20:15.717', .00258)}


def post_conjunction(header):
    return '2015-05-19' <= header.get('DATE-OBS', '') < '2023-08-12'


def is_supported(header, side):
    if side not in ('A', 'B'):
        return False
    width = header.get('NAXIS1', 0)
    flip = post_conjunction(header)
    origin = ORIGINS['B' if flip else side]
    try:
        valid_clock = utc(header['DATE-END']) >= utc(header['DATE-OBS'])
    except (KeyError, TypeError, ValueError):
        return False
    return (side in ('A', 'B') and not (side == 'B' and flip)
            and header.get('OBSRVTRY') == f'STEREO_{side}'
            and header.get('DETECTOR') == 'COR1'
            and header.get('POLAR') in (0, 120, 240, 1001)
            and str(header.get('BUNIT', '')).strip().upper() == 'DN'
            and header.get('NMISSING') == 0 and not header.get('MISSLIST')
            and header.get('DATASAT', -1) == 0 and header.get('RECTIFY') is True and valid_clock
            and width in WIDTHS and header.get('NAXIS2') == width
            and header.get('SUMMED') == math.log2(2048 / width) + 1
            and header.get('IPSUM', 0) >= 1 and header.get('EXPTIME', 0) > 0
            and (header.get('R1COL'), header.get('R1ROW')) == origin
            and header.get('R2COL') == origin[0] + 2047
            and header.get('R2ROW') == origin[1] + 2047
            and all(header.get(k) is not None for k in ('DATE-OBS', 'DATE-END', 'OBS_ID', 'IMGSEQ', 'CCDSUM', 'SEB_PROG'))
            and all(header.get(f'DSTART{a}', 1) == 1 and header.get(f'DSTOP{a}', width) == width
                    for a in (1, 2)))


@lru_cache(maxsize=1)
def tables():
    manifest = json.loads(MANIFEST.read_text())
    payload = TABLES.read_bytes()
    if digest(payload) != manifest['table_sha256']:
        raise ValueError('The bundled COR1 calibration tables failed their checksum.')
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def undo_onboard_processing(image, header):
    # SCC_SEBIP, followed by GET_BIASMEAN; keep float32 operation order.
    raw_codes = header.get('IP_00_19', '').rjust(60)
    codes = [int(raw_codes[i:i + 3].strip() or 0) for i in range(0, 60, 3)]
    if codes.count(117) == 1:
        codes = codes[codes.index(117):]
    image *= np.float32(2**max(0, codes.count(1) - int(header.get('DIV2CORR') is True)))
    if codes.count(2):
        np.power(image, np.float32(2**codes.count(2)), out=image)
    for members, factor in (((16, 17), 64), ((50,), 4), ((53,), 4), ((82,), 2),
                            ((83,), 4), ((84,), 8), ((85,), 16), ((86,), 32),
                            ((87,), 64), ((88,), 128), ((118,), 3)):
        if members != (53,) or header['IPSUM'] > 1:
            image *= np.float32(factor**sum(codes.count(code) for code in members))
    if not ({37, 38, 103}.intersection(codes) or header.get('OFFSETCR', 0) > 0):
        image -= np.float32(header['BIASMEAN'] * 4**(header['IPSUM'] - 1))
    return image


def calibration_factor(header, side):
    factor, epoch, decline = CALIBRATION[side]
    midpoint = header.get('DATE-AVG') or (
        utc(header['DATE-OBS']) + (utc(header['DATE-END']) - utc(header['DATE-OBS'])) / 2).isoformat()
    years = (Time(utc(midpoint).replace(tzinfo=None), scale='utc').tai - Time(epoch, scale='utc').tai).sec / (3600 * 24 * 365.25)
    factor = np.float32(factor) / (1 - np.float32(decline) * years)
    factor /= 4**(header['IPSUM'] - 1)
    if header['POLAR'] == 1001 and header.get('SEB_PROG') != 'DOUBLE':
        factor *= 2
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Invalid COR1 radiometric calibration factor.')
    return np.float32(factor)


def calibrate(payload, side, background=None):
    """Calibrated MSB pixels, WCS and lineage. background(header) -> (DN/s array or None, lineage)."""
    pixels, header = fits.getdata(io.BytesIO(payload), header=True)
    if not is_supported(header, side):
        raise ValueError('Unsupported COR1 exposure: require complete, unsaturated, rectified full-detector DN exposures.')
    width = pixels.shape[0]
    missing = ~np.isfinite(pixels) | (pixels == header.get('BLANK', 0))
    image = undo_onboard_processing(np.array(pixels, dtype=np.float32), header)
    image /= np.float32(header['EXPTIME'])
    subtracted, background_lineage = (None, None) if background is None else background(header)
    if subtracted is not None:
        if subtracted.shape != image.shape:
            raise ValueError('The COR1 monthly background does not match the image grid.')
        image -= subtracted
    profile = side + ('_flip' if post_conjunction(header) else '')
    flat = tables()[f'flat_{profile}_{width}']
    image = np.divide(image, flat, out=np.full_like(image, np.nan), where=flat != 0)
    factor = calibration_factor(header, side)
    image *= factor
    valid = tables()[f'mask_{profile}_{width}'] & ~missing & np.isfinite(image)
    image[~valid] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        wcs = WCS(header, naxis=2)
    if list(wcs.wcs.ctype) != ['HPLN-TAN', 'HPLT-TAN']:
        raise ValueError('Unsupported COR1 helioprojective WCS.')
    manifest = json.loads(MANIFEST.read_text())
    lineage = dict(recipe='cor1-secchi-prep-observed-base-v1', pointing='archive_COR1_pointing',
                   distortion_warp=False, monthly_background=subtracted is not None,
                   calibration_factor_msb=float(factor),
                   calibration_tables_sha256=manifest['table_sha256'],
                   native_data_sha256=digest(image.astype('<f4', copy=False).tobytes()))
    if background_lineage is not None:
        lineage['background'] = background_lineage
    return image, wcs, lineage
