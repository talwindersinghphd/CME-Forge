"""Acceptance policy for the published LASCO median stellar pointing tables.

The reference lookup (``reference_math.lasco_astrometry.LascoPointing``) is kept byte-identical
to the trained recipe. This adapter widens two of its gates, records every use in the
pointing provenance, and leaves all other checks to the reference code:

* End date. NRL's LAST_DAY file (c2_c3_last_post_recovery_day.sav, SolarSoft, 2025-06-13)
  gives C2 2024-05-15 and C3 2024-11-20. The June 2025 C2 table already holds rows through
  2024-12-31: they are NRL's c2_240516_241231_adjusted_xyr_med.sav supplement, identical in
  time, centre and roll (modulo 360 degrees). C2 is accepted through that last row, and such
  images carry BEYOND_NRL_LAST_DAY.
* Long brackets. The reference refuses rows more than 2 h apart. SolarSoft's ADJUST_HDR_TCR
  interpolates across any gap. Here, a bracket of up to 24 h is accepted only when both rows
  agree within 0.5 native pixels in each centre coordinate and 0.1 degrees in roll, so a
  maneuver or pointing change inside the gap is not hidden. Such images carry
  LONG_POINTING_GAP_ENDS_AGREE.
* Implausible rows. Over 1998-2024, nonzero C3 rows stay within 0.6 px of (518.1, 532.5) and C2
  rows within about 2 px of (510.4, 506.5). The June 2025 tables nonetheless hold 8,834 C3
  rows with C2's geometry (2024-04-09..08-02, mostly 2024-05-10..06-17) and 20 C2 rows with
  C3's (2024-01-27): about 27 px and 0.7 degrees from the camera's own pointing. A bracket
  row more than 3 px from its camera's mission median is refused; lasco.provisional then uses
  the image header's pointing.
"""
from datetime import date

import numpy as np

from .reference_math.lasco_astrometry import LascoCalibrationError, LascoPointing, source_pointing_query_tai

NRL_LAST_DAY = {'C2': date(2024, 5, 15), 'C3': date(2024, 11, 20)}
ACCEPTED_THROUGH = {'C2': date(2024, 12, 31), 'C3': date(2024, 11, 20)}
REFERENCE_GAP_SECONDS = 7200.
LONG_GAP_SECONDS = 86400.
LONG_GAP_CENTER_PIXELS = .5
LONG_GAP_ROLL_DEGREES = .1
MISSION_CENTER = {'C2': (510.4, 506.5), 'C3': (518.1, 532.5)}
MISSION_CENTER_TOLERANCE_PIXELS = 3.


class PolicyPointing(LascoPointing):
    """The reference lookup with the documented end-date and long-bracket extensions."""

    @classmethod
    def from_sav(cls, path, expected_sha256, detector, available_through):
        """Reference loading, with the four used columns cached by the original table's SHA-256.

        IDL restore of a 60 MB table takes ~8 s per process; the cached arrays load in milliseconds.
        The original is always verified, and a cache is only used for that exact original."""
        from pathlib import Path
        from .reference_math.lasco_astrometry import digest
        path = Path(path)
        if digest(path) != expected_sha256:
            raise LascoCalibrationError("Original median stellar pointing table changed")
        cache = path.with_name(path.name + '.' + expected_sha256[:16] + '.columns.npz')
        columns = ('c_tai', 'c_xmed', 'c_ymed', 'c_rmed')
        if cache.is_file():
            try:
                with np.load(cache, allow_pickle=False) as data:
                    if str(data['source_sha256']) == expected_sha256:
                        values = [np.asarray(data[c], dtype=float) for c in columns]
                        return cls(detector, *values, available_through, expected_sha256)
            except (OSError, KeyError, ValueError):
                pass
        from scipy.io import readsav
        data = readsav(str(path), python_dict=True)
        values = [np.asarray(data[c], dtype=float) for c in columns]
        pending = cache.with_name(cache.name + '.pending.npz')
        np.savez(pending, source_sha256=np.array(expected_sha256), **dict(zip(columns, values)))
        pending.replace(cache)
        return cls(detector, *values, available_through, expected_sha256)

    def long_bracket(self, corrected_instant):
        """(gap seconds, centre change, roll change) of the bracket around this instant, or None."""
        query = source_pointing_query_tai(corrected_instant)
        after = int(np.searchsorted(self.tai, query, side='right'))
        if after == 0 or after >= len(self.tai):
            return None
        before = after - 1
        gap = float(self.tai[after] - self.tai[before])
        shift = float(max(abs(self.x[after] - self.x[before]), abs(self.y[after] - self.y[before])))
        roll = float(abs((self.roll[after] - self.roll[before] + 180.) % 360. - 180.))
        return gap, shift, roll

    def implausible_rows(self, corrected_instant):
        """Bracket rows whose nonzero centre is far from this camera's 1998-2024 pointing."""
        query = source_pointing_query_tai(corrected_instant)
        after = int(np.searchsorted(self.tai, query, side='right'))
        cx, cy = MISSION_CENTER[self.detector]
        rows = []
        for index in {max(after - 1, 0), min(after, len(self.tai) - 1)}:
            x, y = float(self.x[index]), float(self.y[index])
            if x > 0 and y > 0 and np.hypot(x - cx, y - cy) > MISSION_CENTER_TOLERANCE_PIXELS:
                rows.append(dict(index=index, center=[x, y], roll=float(self.roll[index])))
        return rows

    def at(self, corrected_instant, *, original_instant, max_gap_seconds=REFERENCE_GAP_SECONDS):
        implausible = self.implausible_rows(corrected_instant)
        if implausible:
            raise LascoCalibrationError(
                'Pointing table row inconsistent with this camera: centre {} is more than {:g} px from its 1998-2024 '
                'pointing {}'.format([round(v, 1) for v in implausible[0]['center']], MISSION_CENTER_TOLERANCE_PIXELS,
                                     MISSION_CENTER[self.detector]))
        long_gap = None
        try:
            result = super().at(corrected_instant, original_instant=original_instant, max_gap_seconds=max_gap_seconds)
        except LascoCalibrationError as error:
            if 'gap exceeds' not in str(error):
                raise
            bracket = self.long_bracket(corrected_instant)
            if bracket is None:
                raise
            gap, shift, roll = bracket
            if gap > LONG_GAP_SECONDS or shift > LONG_GAP_CENTER_PIXELS or roll > LONG_GAP_ROLL_DEGREES:
                raise LascoCalibrationError(
                    'Pointing interpolation gap of {:.1f} h exceeds the explicit bound; its ends differ by {:.2f} px '
                    'and {:.3f} deg (accepted up to {:g} h, {:g} px, {:g} deg)'.format(
                        gap / 3600, shift, roll, LONG_GAP_SECONDS / 3600, LONG_GAP_CENTER_PIXELS,
                        LONG_GAP_ROLL_DEGREES)) from error
            result = super().at(corrected_instant, original_instant=original_instant, max_gap_seconds=gap)
            long_gap = dict(seconds=gap, center_change_native_pixels=shift, roll_change_degrees=roll,
                            accepted_up_to_seconds=LONG_GAP_SECONDS,
                            accepted_center_change_native_pixels=LONG_GAP_CENTER_PIXELS,
                            accepted_roll_change_degrees=LONG_GAP_ROLL_DEGREES)
            result['quality_flags'] = list(result['quality_flags']) + ['LONG_POINTING_GAP_ENDS_AGREE']
        nrl_last = NRL_LAST_DAY[self.detector]
        beyond = original_instant.date() > nrl_last
        if beyond:
            result['quality_flags'] = list(result['quality_flags']) + ['BEYOND_NRL_LAST_DAY']
        result.update(nrl_last_day=nrl_last.isoformat(), beyond_nrl_last_day=beyond,
                      long_gap_interpolation=long_gap, pointing_policy='cme_forge_pointing_policy_v1')
        return result
