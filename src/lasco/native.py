"""Preserved source nominal-geometry arithmetic used during preparation."""
from datetime import date
import copy,math
import numpy as np

class QualificationError(ValueError):
    pass

def nominal_solar_radius(instant):
    """Original SOLAR_EPHEM /SOHO daily policy, including IDL float literals."""
    n = float((instant.date() - date(2000, 1, 1)).days)
    angle = (357.528 + .9856003 * n) / float(np.float32(180 / math.pi))
    distance = (1.00014 - .01672 * math.cos(angle) - .00014 * math.cos(2 * angle)) * float(np.float32(.99))
    return float(np.float32(.2666)) / distance * 3600

def control_exposure_replay(table, filename, correction):
    """Copy a table for an operator control; never alter current public inputs."""
    result = copy.deepcopy(table)
    matches = [row for row in result['effective_rows'] if row['filename'] == filename]
    if len(matches) != 1:
        raise ValueError('Archival correction replay lacks a unique original filename')
    matches[0].update({key: correction[key] for key in ['factor', 'bias_DN', 'nregion', 'sigma']})
    return result

def source_nominal_rectification(image, support, original_header, parameters=None):
    """The mandatory 180-degree branch in REDUCE_LEVEL_1, before its optional roll warp.

    Source lines 647–660 rotate the already calibrated/optically warped image
    about zero-based (511.5,511.5), transform the stellar center, and subtract
    180 degrees from the roll. A new derived header is explicit; the original
    FITS header and astrometric parameters remain unchanged.
    """
    raw_roll = float(original_header['CROTA1'])
    if not math.isfinite(raw_roll) or abs(raw_roll) > 180:
        raise QualificationError('Unsupported original camera roll')
    header = original_header.copy()
    derived = copy.deepcopy(parameters)
    applied = abs(raw_roll) > 170
    if applied:
        image, support = np.rot90(image, 2).copy(), np.rot90(support, 2).copy()
        header['CROTA1'] = ((raw_roll - 180 + 180) % 360) - 180
        header['CROTA2'] = header['CROTA1']
        header['RECTIFY'] = 180.0
        if derived is not None:
            p = derived['pointing']
            p['solar_center_x_native_pixel'] = 1023 - p['solar_center_x_native_pixel']
            p['solar_center_y_native_pixel'] = 1023 - p['solar_center_y_native_pixel']
            p['roll_degrees'] -= 180
    return image, support, header, derived, {
        'method': 'original_REDUCE_LEVEL1_mandatory_nominal_inverted_roll_branch',
        'applied_degrees': 180 if applied else 0, 'original_raw_roll_degrees': raw_roll,
        'source_center_zero_based': [511.5, 511.5], 'interpolation': False,
        'original_header_or_parameters_changed': False,
    }
