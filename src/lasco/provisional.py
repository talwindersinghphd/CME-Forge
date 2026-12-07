"""Provisional LASCO calibration for exposures newer than NRL's published corrections.

The definitive recipe needs four NRL products. Each has a publication lag, and this
module substitutes the measured best estimate for whichever one is missing. Every
substitution is recorded, so a product says exactly what was provisional.

* Raw data. Definitive Level-0.5 files (names 22*/32*) appear 2-3 weeks after observation.
  The quicklook Level-0.5 stream (23*/33*, sohoftp.nascom.nasa.gov/qkl) is available within
  hours. Its pixels are identical to the definitive file. Its times are exactly 2.000 s later
  (664 of 664 matched exposures in 2024-2025), so 2 s is removed from TIME-OBS/MID_TIME.
* Exposure factor and bias. Daily tables appear about one month later. A quicklook exposure
  in a published table uses its definitive row, matched by corrected mid-time, filter and
  polarizer. Without a table, the latest table from the previous 60 days supplies the median
  factor and bias of that camera's filter and polarizer. Daily medians varied by at most
  0.001 in factor, and about 1 DN (C2) or 0.1 DN (C3) in bias, in 2025.
* Clock. TIME_DIFF.DAT ends 2025-04-07. Later exposures subtract the 2023-2025 median
  correction, 72.4 s. Measured against the table, the remaining error had a median of 42 s,
  95th percentile 146 s and maximum 401 s.
* Pointing. Past the median stellar tables, or where a table row is implausible for the camera
  (see pointing_policy), the Level-0.5 header's Sun centre (CRPIX - 1) and roll (CROTA1) are used.
  Against valid star-fitted rows over 2024, header centres were within 0.72 px for C2 and a median
  of 0.31 px for C3, and header rolls within 0.034 degrees.
"""
from datetime import date, datetime, timedelta, timezone
import re

from .reference_math.imagery import observation_time
from .reference_math.lasco_astrometry import LascoCalibrationError, corrected_parameters as reference_parameters
from .reference_math.lasco_calibration import match_exposure

VERSION = 'lasco-provisional-v1'
QUICKLOOK_TIME_OFFSET_SECONDS = 2.0
CLOCK_MEDIAN_OFFSET_SECONDS = 72.4
CLOCK_RESIDUAL_SECONDS = dict(median=42., p95=146., maximum=401.,
                              basis='hourly TIME_DIFF corrections 2023-01-01..2025-04-07 minus their median')
TABLE_SEARCH_DAYS = 60
_MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)
_tables = {}


def is_quicklook(header):
    """Quicklook Level-0.5 files are numbered 23*/33*; definitive (LZ) files 22*/32*."""
    return bool(re.fullmatch(r'[23]3\d{6}\.fts', str(header.get('FILENAME', '')).strip()))


def definitive_times(header):
    """Header copy whose times follow the definitive stream (quicklook is stamped 2 s later)."""
    if not is_quicklook(header):
        return header, None
    shifted = header.copy()
    instant = observation_time(header) - timedelta(seconds=QUICKLOOK_TIME_OFFSET_SECONDS)
    shifted['DATE-OBS'] = instant.strftime('%Y/%m/%d')
    shifted['TIME-OBS'] = instant.strftime('%H:%M:%S.') + '{:03d}'.format(instant.microsecond // 1000)
    mid_date, mid_time = int(header['MID_DATE']), float(header['MID_TIME']) - QUICKLOOK_TIME_OFFSET_SECONDS
    if mid_time < 0:
        mid_date, mid_time = mid_date - 1, mid_time + 86400.
    shifted['MID_DATE'], shifted['MID_TIME'] = mid_date, mid_time
    return shifted, dict(item='quicklook_time', seconds_subtracted=QUICKLOOK_TIME_OFFSET_SECONDS,
                         reason='quicklook stream stamps exposures 2.000 s after the definitive stream')


def _table(provider, camera, day):
    key = camera, day
    if key not in _tables:
        try:
            _tables[key] = provider(camera, day)
        except LascoCalibrationError as error:
            if 'Empty exposure table' not in str(error):
                raise
            _tables[key] = None
        except Exception as error:
            # Only "not published" selects the provisional path; network failures stay errors.
            if getattr(getattr(error, 'response', None), 'status_code', None) != 404:
                raise
            _tables[key] = None
    return _tables[key]


def _single_row(header, row, table, source, note):
    row = dict(row, filename=str(header['FILENAME']).strip(), mid_date_mjd=int(header['MID_DATE']),
               mid_time_milliseconds=int(1000. * float(header['MID_TIME'])), provisional=note)
    return dict(date_utc=table['date_utc'], source_sha256=table['source_sha256'], rows_as_published=[row],
                effective_rows=[row], duplicate_replacements=[]), dict(source or {}, provisional=note)


def exposure_table(header, provider):
    """(table, source, provisional record or None) usable by the reference photometry."""
    camera = header['DETECTOR']
    day = observation_time(header).date()
    published = _table(provider, camera, day.isoformat())
    if published is not None:
        table, source = published
        try:
            match_exposure(header, table)
            return table, source, None
        except LascoCalibrationError as error:
            message = str(error)
            if is_quicklook(header) and 'filename/filter/polarizer differs' in message:
                identity = (str(header['FILTER']).strip().upper(), str(header['POLAR']).strip().upper())
                rows = [r for r in table['effective_rows'] if r['mid_date_mjd'] == int(header['MID_DATE'])
                        and abs(r['mid_time_milliseconds'] - int(1000. * float(header['MID_TIME']))) < 100
                        and (str(r['filter']).upper(), str(r['polar']).upper()) == identity]
                if len(rows) != 1 or rows[0]['nregion'] in (0, 97):
                    raise
                note = dict(item='exposure_row', definitive_filename=rows[0]['filename'],
                            reason='quicklook exposure matched to its definitive row by mid-time, filter and polarizer')
                table, source = _single_row(header, rows[0], table, source, note)
                return table, source, note
            if 'EXPOSURE_FACTOR_NOT_FOUND' not in message:
                raise
    for back in range(1, TABLE_SEARCH_DAYS + 1):
        earlier = _table(provider, camera, (day - timedelta(days=back)).isoformat())
        if earlier is None:
            continue
        table, source = earlier
        rows = [r for r in table['effective_rows'] if r['nregion'] not in (0, 97)
                and (r['filter'], r['polar']) == (str(header['FILTER']).strip(), str(header['POLAR']).strip())]
        if not rows:
            continue
        median = lambda key: sorted(r[key] for r in rows)[len(rows) // 2]
        template = next(r for r in rows if r['factor'] == median('factor'))
        note = dict(item='exposure_factor_and_bias', reason='no published daily exposure table for this exposure',
                    source_day=table['date_utc'], days_earlier=back, factor=median('factor'),
                    bias_DN=median('bias_DN'), rows_in_median=len(rows))
        row = dict(template, factor=median('factor'), bias_DN=median('bias_DN'))
        table, source = _single_row(header, row, table, source, note)
        return table, source, note
    raise LascoCalibrationError('EXPOSURE_FACTOR_NOT_FOUND: no published table within {} days'.format(TABLE_SEARCH_DAYS))


def _clock_end(clock):
    return _MJD_EPOCH + timedelta(milliseconds=int(clock.modern_times[-1]))


def _provisional_clock(original, clock):
    corrected = original - timedelta(seconds=CLOCK_MEDIAN_OFFSET_SECONDS)
    corrected = datetime.fromtimestamp(round(corrected.timestamp() * 1000) / 1000, tz=timezone.utc)
    note = dict(item='clock', reason='after the published TIME_DIFF table ({})'.format(_clock_end(clock).date()),
                seconds_subtracted=CLOCK_MEDIAN_OFFSET_SECONDS, residual_seconds=CLOCK_RESIDUAL_SECONDS)
    meta = {'original_time_utc': original.isoformat(), 'corrected_time_utc': corrected.isoformat(),
            'clock_offset_seconds_subtracted': CLOCK_MEDIAN_OFFSET_SECONDS,
            'time_correction_error_seconds': CLOCK_RESIDUAL_SECONDS['p95'],
            'error_interpretation': '95th percentile of |correction - median| over 2023-2025, not a confidence interval',
            'source_lookup_rule': 'provisional median correction; TIME_DIFF.DAT does not cover this time',
            'zero_offset_fallback_used': False, 'median_outlier_repair_applied': False, 'provisional': note}
    return corrected, meta, note


def _header_pointing(header, pointing, query_note):
    x, y = float(header['CRPIX1']) - 1, float(header['CRPIX2']) - 1
    roll = float(header.get('CROTA1', header.get('CROTA', 0.)))
    inside = 0 < x < 1023 and 0 < y < 1023
    note = dict(item='pointing', reason=query_note, solar_center_native_pixel=[x, y], roll_degrees=roll)
    return {'detector': pointing.detector, 'solar_center_x_native_pixel': x, 'solar_center_y_native_pixel': y,
            'roll_degrees': roll, 'source_center_nonzero_inside_detector': inside,
            'quality_flags': ['HEADER_POINTING'] + ([] if inside else ['ZERO_OR_OUTSIDE_MEDIAN_STELLAR_CENTER']),
            'source_lookup_rule': 'provisional: Level-0.5 header CRPIX-1 and CROTA1',
            'extrapolation_or_default_used': False, 'absolute_pointing_validated': False,
            'pixel_rotation_applied': False, 'image_WCS_updated': False,
            'available_through_original_day': pointing.available_through.isoformat(),
            'beyond_nrl_last_day': None, 'long_gap_interpolation': None, 'provisional': note}, note


def corrected_parameters(header, clock, pointing):
    """Reference clock/pointing when published; otherwise the documented provisional estimate.

    Returns (parameters, provisional notes). Gaps inside the published tables are not
    replaced; only times after their last record are."""
    try:
        return reference_parameters(header, clock, pointing), []
    except LascoCalibrationError:
        pass
    if header.get('INSTRUME') != 'LASCO' or header.get('DETECTOR') != pointing.detector:
        raise LascoCalibrationError('Pointing detector must match the original LASCO header')
    if not str(header.get('TIME-OBS', '')).strip():
        raise LascoCalibrationError('Require original separate LASCO date/time; already corrected input refused')
    original = observation_time(header)
    notes = []
    if original >= _clock_end(clock) - timedelta(hours=6):
        corrected, clock_meta, note = _provisional_clock(original, clock)
        notes.append(note)
    else:
        corrected, clock_meta = clock.correct(original)
    try:
        parameters = pointing.at(corrected, original_instant=original)
    except LascoCalibrationError as error:
        message = str(error)
        if 'inconsistent with this camera' in message:
            reason = 'published table row is implausible for this camera: ' + message
        elif original.date() > pointing.available_through or 'extrapolation' in message.lower():
            reason = 'after the published median stellar pointing table ({})'.format(pointing.available_through)
        else:
            raise
        parameters, note = _header_pointing(header, pointing, reason)
        notes.append(note)
    flags = ['MEDIAN_STELLAR_POINTING' if 'HEADER_POINTING' not in parameters['quality_flags'] else 'HEADER_POINTING',
             'ABSOLUTE_POINTING_UNVALIDATED', 'IMAGE_WCS_NOT_UPDATED', 'PROVISIONAL_CALIBRATION']
    return {'method': 'lasco_provisional_clock_and_pointing_v1', 'clock': clock_meta, 'pointing': parameters,
            'pointing_parameters_usable_for_next_stage': parameters['source_center_nonzero_inside_detector'],
            'quality_flags': flags + [f for f in parameters['quality_flags'] if f not in flags],
            'complete_level_1_calibration': False}, notes
