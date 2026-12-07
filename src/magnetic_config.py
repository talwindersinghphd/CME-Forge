"""Lightweight event magnetic settings; safe before loading the science stack."""
import math
from numbers import Real

LEGACY_INPUT_FORMAT = 'gcs-deformable-magnetic-inputs-v1'
INPUT_FORMAT = 'gcs-deformable-magnetic-inputs-v2'
INPUT_FORMATS = (LEGACY_INPUT_FORMAT, INPUT_FORMAT)
DEFAULT_WINDING_RATIO = 1.
MAX_WINDING_RATIO = 1000.
WINDING_RATIO_HELP = (
    'Reference winding rate in the curved front divided by the rate in either leg. '
    '1 gives uniform winding. 3 gives the front three times the leg winding rate per unit '
    'reference-axis length, with smooth transitions at the joins. The total turns '
    'remain set by poloidal flux divided by toroidal flux. Deformation also changes '
    'the final spacing of the turns.')
DEFAULT_MAGNETIC_INPUTS = dict(format=INPUT_FORMAT, poloidal_flux_mx=25e21,
    toroidal_flux_mx=7e21, helicity_sign=1, axial_polarity=1,
    front_winding_ratio=DEFAULT_WINDING_RATIO)


def validate_winding_ratio(value):
    if (isinstance(value, bool) or not isinstance(value, Real) or
            not math.isfinite(value) or not 1 <= value <= MAX_WINDING_RATIO):
        raise ValueError('Front/legs winding ratio must be between 1 and {:g}.'.format(MAX_WINDING_RATIO))
    return float(value)


def magnetic_configuration(data):
    """None disables fields; a configured field requires positive axial flux."""
    if data is None:
        return None
    if not isinstance(data, dict) or data.get('format', INPUT_FORMAT) not in INPUT_FORMATS:
        raise ValueError('Unsupported magnetic settings.')
    result = dict(format=INPUT_FORMAT)
    for key in ('poloidal_flux_mx', 'toroidal_flux_mx'):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1e27:
            raise ValueError('Magnetic fluxes must be finite, nonnegative and at most 10²⁷ Mx.')
        result[key] = float(value)
    if result['toroidal_flux_mx'] <= 0:
        raise ValueError('Enter a positive toroidal flux to configure the magnetic field.')
    for key in ('helicity_sign', 'axial_polarity'):
        value = data.get(key)
        if isinstance(value, bool) or value not in (-1, 1):
            raise ValueError('Magnetic handedness and axial polarity must be +1 or -1.')
        result[key] = int(value)
    result['front_winding_ratio'] = validate_winding_ratio(
        data.get('front_winding_ratio', DEFAULT_WINDING_RATIO))
    return result
