"""Source-traced LASCO photometry, with spatial/pointing calibration still explicit."""
from datetime import date
import hashlib
import math
import numpy as np
from .imagery import observation_time


class LascoCalibrationError(ValueError):
    pass


def parse_exposure_table(body, expected_date):
    """Read original fixed-width daily records, retaining last-duplicate provenance."""
    day = date.fromisoformat(expected_date)
    mjd = (day-date(1858, 11, 17)).days
    rows, effective, replacements = [], {}, []
    for number, line in enumerate(body.decode("ascii").splitlines(), 1):
        if not line.strip():
            continue
        if len(line) != 101 or line[34:40] != day.strftime("%y%m%d"):
            raise LascoCalibrationError("Exposure table format or explicit observing date differs")
        try:
            factor, bias, seconds, sigma = map(float, (line[12:22], line[22:32], line[42:52], line[91:101]))
            nregion = int(line[87:91])
        except ValueError as error:
            raise LascoCalibrationError("Malformed fixed-width exposure correction") from error
        if not all(math.isfinite(v) for v in (factor, bias, seconds, sigma)) or factor <= 0 or not 0 <= seconds < 86401:
            raise LascoCalibrationError("Invalid exposure correction values")
        # READ_EXP_FACTOR reads TI as single precision then truncates TI*1000.
        milliseconds = int(np.float32(seconds)*np.float32(1000))
        row = {"filename": line[:12].strip(), "factor": factor, "bias_DN": bias, "mid_date_mjd": mjd,
               "mid_time_milliseconds": milliseconds, "filter": line[54:66].strip(), "polar": line[66:78].strip(),
               "wavelength_as_published": line[78:87].strip(), "nregion": nregion, "sigma": sigma,
               "source_line_number": number, "source_line_sha256": hashlib.sha256(line.encode()).hexdigest()}
        if milliseconds in effective:
            replacements.append({"replaced_line": effective[milliseconds]["source_line_number"], "replacement_line": number,
                                 "mid_time_milliseconds": milliseconds})
        effective[milliseconds] = row; rows.append(row)
    if not rows:
        raise LascoCalibrationError("Empty exposure table")
    return {"date_utc": expected_date, "source_sha256": hashlib.sha256(body).hexdigest(), "rows_as_published": rows,
            "effective_rows": list(effective.values()), "duplicate_replacements": replacements}


def match_exposure(header, table):
    """Original <100 ms mid-time rule plus filename/filter/polarizer identity guards."""
    mid_date, mid_time = int(header["MID_DATE"]), float(header["MID_TIME"])
    if not math.isfinite(mid_time):
        raise LascoCalibrationError("Nonfinite MID_TIME")
    milliseconds = int(1000.*mid_time)
    candidates = [r for r in table["effective_rows"] if r["mid_date_mjd"] == mid_date and abs(r["mid_time_milliseconds"]-milliseconds) < 100]
    if not candidates:
        raise LascoCalibrationError("EXPOSURE_FACTOR_NOT_FOUND: no daily-table mid-time match; no silent bias/exposure fallback")
    if len(candidates) != 1:
        raise LascoCalibrationError("Ambiguous daily exposure-table time match")
    row = candidates[0]
    if any(str(header.get(k, "")).strip().upper() != str(row[field]).upper()
           for k, field in (("FILENAME", "filename"), ("FILTER", "filter"), ("POLAR", "polar"))):
        raise LascoCalibrationError("Exposure time matches but observation filename/filter/polarizer differs")
    if row["nregion"] in (0, 97):
        raise LascoCalibrationError("EXPOSURE_CORRECTION_UNQUALIFIED: source reports no exposure correction")
    return {**row, "header_minus_table_mid_time_milliseconds": milliseconds-row["mid_time_milliseconds"]}


def native_geometry(header, shape):
    if header.get("INSTRUME") != "LASCO" or header.get("DETECTOR") not in ("C2", "C3"):
        raise LascoCalibrationError("Only original LASCO C2/C3 frames are supported")
    if str(header.get("BUNIT", "DN")).strip().upper() not in ("", "DN") or float(header.get("LEVEL", 0)) >= 1:
        raise LascoCalibrationError("Require original level-0.5 counts, not already calibrated radiance")
    detector = header["DETECTOR"]
    if (str(header.get("FILTER", "")).strip(), str(header.get("POLAR", "")).strip()) != ("Orange" if detector == "C2" else "Clear", "Clear"):
        raise LascoCalibrationError("This photometry version supports C2 Orange/Clear and C3 Clear/Clear only")
    if tuple(int(header[k]) for k in ("R1COL", "R2COL", "R1ROW", "R2ROW")) != (20, 1043, 1, 1024):
        raise LascoCalibrationError("Subfields require a separately verified adapter")
    if int(header["SUMCOL"]) != 0 or int(header["SUMROW"]) != 0:
        raise LascoCalibrationError("On-chip summing conventions require separate reference cases")
    factors = [max(int(header[k]), 1) for k in ("SUMCOL", "SUMROW", "LEBXSUM", "LEBYSUM")]
    sx, sy = factors[0]*factors[2], factors[1]*factors[3]
    if sx != sy or sx not in (1, 2) or tuple(shape) != (1024//sy, 1024//sx):
        raise LascoCalibrationError("Only full-field isotropic native or 2x2 summed frames are verified")
    if factors[0]*factors[1] > 1 and factors[2]*factors[3] > 1:
        raise LascoCalibrationError("Combined on-chip and LEB summing requires separate verification")
    return sx, math.prod(factors)


def radiometric_factor(header):
    """Original source daily-MJD formulas, returning MSB per DN/native-pixel/s."""
    expected_filter = "Orange" if header["DETECTOR"] == "C2" else "Clear"
    if header.get("FILTER") != expected_filter or header.get("POLAR") != "Clear":
        raise LascoCalibrationError("Unsupported radiometric filter/polarizer")
    day = observation_time(header).date()
    mjd = (day-date(1858, 11, 17)).days
    if header["DETECTOR"] == "C2":
        factor = (4.60403e-7*mjd+.0374116)*1e-10
    elif header["DETECTOR"] == "C3":
        factor = (7.43e-8*(mjd-50000)+5.96e-3)*1e-10
    else:
        raise LascoCalibrationError("Unsupported radiometric detector")
    summing = math.prod(max(int(header[k]), 1) for k in ("SUMCOL", "SUMROW", "LEBXSUM", "LEBYSUM"))
    return factor/summing


def _bin(array, factor):
    array = np.asarray(array)
    if array.shape != (1024, 1024) or not np.isfinite(array).all():
        raise LascoCalibrationError("Require a finite original 1024-square calibration map")
    if factor == 1:
        return array
    return array.reshape(512, 2, 512, 2).mean((1, 3))


def calibrate_photometry(image, header, exposure_table, inverse_vignetting, *, ramp=None, mask=None, apply_mask=True):
    """Photometric stage only; no distortion/time/pointing update or gap filling.

    A missing exposure-table correction raises an explicit abstention. Original
    library fallback output may be studied separately, never silently accepted.
    """
    image = np.asarray(image)
    factor, pixel_sum = native_geometry(header, image.shape)
    exposure = match_exposure(header, exposure_table)
    seconds = float(header["EXPTIME"])*exposure["factor"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise LascoCalibrationError("Corrected exposure must be finite and positive")
    vignette = np.asarray(inverse_vignetting)
    if header["DETECTOR"] == "C2":
        vignette = np.clip(vignette, 0, 100)
    vignette = _bin(vignette, factor)
    calfac = radiometric_factor(header)
    result = (image.astype(float)-exposure["bias_DN"])/seconds*calfac*vignette
    valid = np.isfinite(image) & (image > 0) & np.isfinite(result) & (vignette > 0)
    if header["DETECTOR"] == "C3":
        if ramp is None or mask is None:
            raise LascoCalibrationError("C3 requires the original ramp and mask assets")
        result -= _bin(ramp, factor)  # Source ramp is already MSB and is not vignetted.
        if apply_mask:
            actual_mask = _bin(mask, factor)
            result *= actual_mask
            valid &= actual_mask >= 1.  # Conservative footprint across native masked pixels.
    result = np.where(valid, result, np.nan).astype(np.float32)
    metadata = {"method": "lasco_source_photometry_v1", "product_kind": "observed_photometry_only", "units": "MSB",
        "calibration_status": "partial_unvalidated", "exposure_correction": exposure,
        "original_exposure_seconds": float(header["EXPTIME"]), "corrected_exposure_seconds": seconds,
        "radiometric_factor_msb_per_dn_native_pixel_s": calfac, "native_pixel_sum_factor": pixel_sum,
        "calibration_map_binning_factor": factor, "C3_ramp_subtracted_after_radiometry": header["DETECTOR"] == "C3",
        "C3_mask_applied": header["DETECTOR"] == "C3" and apply_mask, "valid_fraction": float(valid.mean()),
        "nonpositive_raw_pixels_excluded": int(np.sum(np.isfinite(image) & (image <= 0))),
        "gap_filling_applied": False, "distortion_applied": False, "time_or_pointing_updated": False,
        "quality_flags": ["PHOTOMETRY_ONLY", "SPATIAL_CALIBRATION_PENDING", "POINTING_TIME_CALIBRATION_PENDING", "CALIBRATION_UNVALIDATED"],
        "validity_scope": "Finite positive raw counts and calibration maps; C2 occulter/FOV mask remains pending; C3 mask conservative if requested"}
    return result, valid, metadata
