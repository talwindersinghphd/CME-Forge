"""Source-traced LASCO clock and median stellar pointing lookup.

Uses the post-2005 clock-file branch only. No extrapolated/default pointing is
accepted. This supplies parameters, without rotating pixels or certifying WCS.
"""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import numpy as np
from astropy.time import Time
from astropy.utils import iers
from scipy.io import readsav
from .imagery import observation_time
from .lasco_calibration import LascoCalibrationError
from .pointing import digest

_MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)
_TAI_EPOCH = Time("1958-01-01T00:00:00", scale="tai")


def _utc_from_parts(mjd, milliseconds):
    if not 49718 <= int(mjd) <= 66160 or not 0 <= int(milliseconds) < 86400000:
        raise LascoCalibrationError("Invalid or unsupported leap-second clock sample")
    return _MJD_EPOCH+timedelta(days=int(mjd), milliseconds=int(milliseconds))


def source_pointing_query_tai(instant):
    if instant.tzinfo is None:
        raise LascoCalibrationError("Require an explicit UTC instant")
    # ADJUST_HDR_TCR explicitly adds this single-precision literal to UTC2TAI.
    # Retain the source convention; do not infer a second time-scale conversion.
    with iers.conf.set_temp("auto_download", False):
        return float((Time(instant).tai-_TAI_EPOCH).to_value("s"))+float(np.float32(32.184))


@dataclass
class LascoClock:
    records: np.ndarray
    source_sha256: str
    modern_start_index: int = 320000

    def __post_init__(self):
        self.records = np.asarray(self.records)
        if (self.records.ndim != 2 or self.records.shape[1] != 4 or self.records.dtype.kind != "i"
                or not 1 <= self.modern_start_index < len(self.records)-2):
            raise LascoCalibrationError("Malformed clock records or source modern-branch range")
        self.modern_times = self.records[self.modern_start_index:, 2].astype(np.int64)*86400000+self.records[self.modern_start_index:, 3]
        self.global_backward_steps = int(np.sum(np.diff(self.modern_times) < 0))
        self.global_duplicate_steps = int(np.sum(np.diff(self.modern_times) == 0))

    @classmethod
    def from_file(cls, path, expected_sha256):
        if digest(path) != expected_sha256:
            raise LascoCalibrationError("Original TIME_DIFF.DAT changed")
        records = np.fromfile(path, dtype="<i4")
        if len(records) % 4:
            raise LascoCalibrationError("Truncated 16-byte clock record")
        records = records.reshape(-1, 4)
        if records[0, 0] != len(records)-1 or np.any(records[0, 1:] != 0):
            raise LascoCalibrationError("Clock record count/header differs")
        return cls(records, expected_sha256)

    def correct(self, instant):
        if instant.tzinfo is None:
            raise LascoCalibrationError("Clock input needs an explicit timezone")
        instant = instant.astimezone(timezone.utc)
        if instant.microsecond % 1000:
            raise LascoCalibrationError("Original source clock matching uses millisecond precision")
        delta = instant-_MJD_EPOCH
        target = delta.days*86400000+delta.seconds*1000+delta.microseconds//1000
        if target < self.modern_times[0] or target >= self.modern_times[-1]:
            raise LascoCalibrationError("Clock extrapolation/default zero offset not accepted")
        # Original MODIFIED_BINARY_SEARCH uses base/ground time, although its
        # input is the uncorrected onboard image clock. Preserve that rule.
        left, right, selected = self.modern_start_index, len(self.records)-1, None
        while right >= left:
            middle = (left+right)//2
            row = self.records[middle]
            value = int(row[2])*86400000+int(row[3])
            if value == target:
                selected = middle
                break
            if target > value:
                left = middle+1
            else:
                right = middle-1
        if selected is None:
            selected = right
        if selected <= self.modern_start_index or selected >= len(self.records)-1:
            raise LascoCalibrationError("Clock correction lacks three modern adjacent records")
        neighborhood = self.records[selected-1:selected+2]
        dates = [_utc_from_parts(r[2], r[3]) for r in neighborhood]
        if not dates[0] <= dates[1] <= instant <= dates[2] or dates[1] == dates[2]:
            raise LascoCalibrationError("Nonmonotonic/ambiguous clock neighborhood")
        offsets = []
        for row in neighborhood:
            onboard, ground = _utc_from_parts(row[0], row[1]), _utc_from_parts(row[2], row[3])
            with iers.conf.set_temp("auto_download", False):
                offsets.append(float((Time(onboard).tai-Time(ground).tai).to_value("s")))
        value = offsets[1]
        source_median_repair = value > 500 or value < -15
        if source_median_repair:
            raise LascoCalibrationError("Source clock outlier would trigger median repair; review required")
        value, error = float(np.float32(value)), float(np.float32(np.std(offsets, ddof=1)))
        if abs(value) > 500:
            raise LascoCalibrationError("Source would substitute zero clock correction; abstaining")
        corrected = datetime.fromtimestamp(round((instant.timestamp()-value)*1000)/1000, tz=timezone.utc)
        return corrected, {"clock_source_sha256": self.source_sha256, "original_time_utc": instant.isoformat(),
            "corrected_time_utc": corrected.isoformat(), "clock_offset_seconds_subtracted": value,
            "time_correction_error_seconds": error, "source_record_index": selected,
            "adjacent_offset_seconds": offsets, "adjacent_ground_times_utc": [t.isoformat() for t in dates],
            "selected_record_age_seconds": (instant-dates[1]).total_seconds(),
            "source_lookup_rule": "original binary search on ground/base time, then subtract selected onboard-minus-ground offset",
            "clock_global_backward_steps": self.global_backward_steps, "clock_global_duplicate_steps": self.global_duplicate_steps,
            "local_neighborhood_order_checked": True, "median_outlier_repair_applied": False,
            "zero_offset_fallback_used": False, "timestamp_resolution_seconds": .001,
            "error_interpretation": "Source sample standard deviation of three adjacent offsets, not a calibrated confidence interval"}


@dataclass
class LascoPointing:
    detector: str
    tai: np.ndarray
    x: np.ndarray
    y: np.ndarray
    roll: np.ndarray
    available_through: date
    source_sha256: str

    def __post_init__(self):
        if self.detector not in ("C2", "C3"):
            raise LascoCalibrationError("Require explicit LASCO detector")
        for field in ("tai", "x", "y", "roll"):
            value = np.asarray(getattr(self, field), dtype=float)
            if value.ndim != 1 or len(value) < 2 or not np.isfinite(value).all():
                raise LascoCalibrationError("Incomplete/nonfinite pointing series")
            setattr(self, field, value)
        if len({len(v) for v in (self.tai, self.x, self.y, self.roll)}) != 1:
            raise LascoCalibrationError("Pointing arrays differ in length")

    @classmethod
    def from_sav(cls, path, expected_sha256, detector, available_through):
        if digest(path) != expected_sha256:
            raise LascoCalibrationError("Original median stellar pointing table changed")
        data = readsav(path, python_dict=True)
        return cls(detector, data["c_tai"], data["c_xmed"], data["c_ymed"], data["c_rmed"],
                   available_through, expected_sha256)

    def at(self, corrected_instant, *, original_instant, max_gap_seconds=7200.):
        if corrected_instant.tzinfo is None or original_instant.tzinfo is None:
            raise LascoCalibrationError("Pointing dates need timezones")
        # ADJUST_HDR_TCR applies LAST_DAY to the original header's day.
        if original_instant.date() > self.available_through:
            raise LascoCalibrationError("Source LAST_DAY exceeded; interim/default pointing not accepted")
        query = source_pointing_query_tai(corrected_instant)
        if query < self.tai[0] or query > self.tai[-1]:
            raise LascoCalibrationError("Pointing extrapolation not accepted, including subsecond end-of-table matches")
        selected = self.tai <= query
        count = int(selected.sum())
        if count == 0 or not np.all(selected[:count]) or np.any(selected[count:]):
            raise LascoCalibrationError("Pointing extrapolation or noncontiguous source selection")
        before = count-1
        after = before if int(self.tai[before]) == int(query) else before+1
        if after == len(self.tai):
            raise LascoCalibrationError("Pointing extrapolation/last-row clamp not accepted")
        gap = float(self.tai[after]-self.tai[before])
        if gap < 0 or gap > max_gap_seconds or not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise LascoCalibrationError("Pointing interpolation gap exceeds the explicit bound")
        if before != after and (gap == 0 or abs(self.roll[after]-self.roll[before]) > 90):
            raise LascoCalibrationError("Ambiguous pointing interval/roll discontinuity")
        fraction = 0. if before == after else (query-self.tai[before])/gap
        values = [float(a[before]+fraction*(a[after]-a[before])) for a in (self.x, self.y, self.roll)]
        # The original adjusted structure stores XPOS, YPOS and ROLL as float32.
        values = [float(np.float32(v)) for v in values]
        center_valid = all(0 < v < 1023 for v in values[:2])
        return {"detector": self.detector, "solar_center_x_native_pixel": values[0], "solar_center_y_native_pixel": values[1],
                "roll_degrees": values[2], "source_pointing_query_tai_seconds": query,
                "source_query_additive_seconds": float(np.float32(32.184)), "pointing_source_sha256": self.source_sha256,
                "available_through_original_day": self.available_through.isoformat(), "source_indices": [before, after],
                "bracket_tai_seconds": [float(self.tai[before]), float(self.tai[after])], "bracket_seconds": gap,
                "interpolation_fraction": fraction, "source_integer_second_match_used": before == after,
                "source_lookup_rule": "original count-based bracket and integer-second match, otherwise linear median stellar values",
                "source_center_nonzero_inside_detector": center_valid,
                "quality_flags": [] if center_valid else ["ZERO_OR_OUTSIDE_MEDIAN_STELLAR_CENTER"],
                "extrapolation_or_default_used": False, "absolute_pointing_validated": False,
                "pixel_rotation_applied": False, "image_WCS_updated": False}


def corrected_parameters(header, clock, pointing):
    if header.get("INSTRUME") != "LASCO" or header.get("DETECTOR") != pointing.detector:
        raise LascoCalibrationError("Pointing detector must match the original LASCO header")
    if str(header.get("TIME-OBS", "")).strip() == "":
        raise LascoCalibrationError("Require original separate LASCO date/time; already corrected input refused")
    original = observation_time(header)
    corrected, clock_meta = clock.correct(original)
    parameters = pointing.at(corrected, original_instant=original)
    return {"method": "lasco_source_post_recovery_clock_and_median_stellar_pointing_v1",
            "clock": clock_meta, "pointing": parameters,
            "pointing_parameters_usable_for_next_stage": parameters["source_center_nonzero_inside_detector"],
            "quality_flags": ["MEDIAN_STELLAR_POINTING", "ABSOLUTE_POINTING_UNVALIDATED", "IMAGE_WCS_NOT_UPDATED"]+parameters["quality_flags"],
            "complete_level_1_calibration": False}
