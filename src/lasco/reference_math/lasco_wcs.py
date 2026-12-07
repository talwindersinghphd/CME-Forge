"""LASCO NOROLL_CORRECTION geometry, without moving source image pixels."""
from datetime import datetime
import numpy as np
from astropy.io import fits
from .imagery import observation_time
from .lasco_calibration import LascoCalibrationError
from .lasco_spatial import warp_geometry


def corrected_header(raw_header, shape, parameters, *, precision_policy="parameter_precision"):
    """Build a new HPC header from accepted, source-matched astrometry.

    The photometry/warp product must be supplied separately. Zero stellar
    centers, raw rectification flips and subfields are never guessed here.
    """
    factor = warp_geometry(raw_header, shape)
    original = observation_time(raw_header)
    clock, pointing = parameters["clock"], parameters["pointing"]
    if (clock["original_time_utc"] != original.isoformat()
            or pointing["detector"] != raw_header["DETECTOR"]):
        raise LascoCalibrationError("Astrometry belongs to a different observation or detector")
    if (not parameters.get("pointing_parameters_usable_for_next_stage")
            or not pointing.get("source_center_nonzero_inside_detector")
            or pointing.get("extrapolation_or_default_used")):
        raise LascoCalibrationError("Unqualified source pointing; no corrected WCS produced")
    raw_roll = float(raw_header["CROTA1"])
    if not np.isfinite(raw_roll) or abs(raw_roll) > 170:
        raise LascoCalibrationError("Nominal 180-degree rectification needs a separately verified pixel branch")
    values = [pointing[k] for k in ("solar_center_x_native_pixel", "solar_center_y_native_pixel", "roll_degrees")]
    if not np.isfinite(values).all() or not all(0 < v < 1023 for v in values[:2]):
        raise LascoCalibrationError("Nonfinite or zero/outside stellar center")
    corrected = datetime.fromisoformat(clock["corrected_time_utc"])
    if corrected.tzinfo is None:
        raise LascoCalibrationError("Corrected time needs an explicit timezone")
    header = fits.Header()
    for key in ("INSTRUME", "DETECTOR", "TELESCOP", "FILENAME", "EXPTIME", "FILTER", "POLAR"):
        if key in raw_header:
            header[key] = raw_header[key]
    header["DATE-OBS"] = corrected.isoformat(timespec="milliseconds").replace("+00:00", "")
    header["TIME-OBS"] = ""
    header["DATEORIG"] = original.isoformat(timespec="milliseconds").replace("+00:00", "")
    header["TIMESYS"] = "UTC"
    header["CTYPE1"], header["CTYPE2"] = "HPLN-TAN", "HPLT-TAN"
    header["CUNIT1"], header["CUNIT2"] = "arcsec", "arcsec"
    header["CRVAL1"], header["CRVAL2"] = 0., 0.
    header["CRPIX1"] = (values[0]-int(raw_header["R1COL"])+20)/factor+1
    header["CRPIX2"] = (values[1]-int(raw_header["R1ROW"])+1)/factor+1
    # SUBTENSE -> GET_SEC_PIXEL: native scale times full-field binning.
    scale = (11.9 if raw_header["DETECTOR"] == "C2" else 56.)*factor
    header["CDELT1"], header["CDELT2"] = scale, scale
    roll = values[2]+360 if values[2] < -180 else values[2]
    header["CROTA1"], header["CROTA2"] = roll, roll
    header["RECTIFY"] = 0.
    header["DISTCORR"] = True
    header["BUNIT"] = "MSB"
    header["PRODTYPE"] = "LASCOWCS"
    header["CALSTAT"] = "UNVALID"
    header["ENGONLY"] = True
    header["NAXIS1"], header["NAXIS2"] = shape[1], shape[0]
    fields = ("CRPIX1", "CRPIX2", "CROTA1", "CROTA2", "CDELT1", "CDELT2", "CRVAL1", "CRVAL2", "RECTIFY")
    full_precision = {key: float(header[key]) for key in fields}
    if precision_policy == "source_header_structure":
        # FXADDPAR uses default STRING for float32 (six significant digits).
        # REDUCE_LEVEL_1 returns LASCO_FITSHDR2STRUCT, parsing those cards as
        # float32 again. Match that named numerical contract, retaining the
        # pre-serialization values separately rather than hiding the change.
        for key in fields:
            header[key] = float(np.float32(format(float(np.float32(header[key])), ".6g")))
    elif precision_policy != "parameter_precision":
        raise LascoCalibrationError("Unknown LASCO header precision policy")
    metadata = {"method": "source_reduce_level_1_NOROLL_CORRECTION_geometry",
                "corrected_time_utc": corrected.isoformat(), "original_time_utc": original.isoformat(),
                "native_solar_center_zero_based_xy": values[:2], "pixel_rotation_or_translation_applied": False,
                "header_precision_policy": precision_policy, "parameter_precision_WCS_values": full_precision,
                "header_precision_differences": {key: float(header[key])-full_precision[key] for key in fields},
                "roll_retained_in_WCS": True, "original_header_unchanged": True,
                "source_pointing_status": pointing, "clock": clock,
                "absolute_pointing_validated": False, "complete_level_1_pipeline_claimed": False,
                "quality_flags": ["SOURCE_STELLAR_POINTING", "ABSOLUTE_CALIBRATION_UNVALIDATED", "ENGINEERING_ONLY"]}
    return header, metadata
