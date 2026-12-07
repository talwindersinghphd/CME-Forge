"""Instruments beyond SOHO/LASCO and STEREO COR: PSP/WISPR, Solar Orbiter Metis and SoloHI,
Proba-3/ASPIICS and STEREO HI.

This module is a dependency-free registry, imported by event configuration. Archive access
lives in ``archives``, image preparation in ``processing`` and the loading entry point in
``loader``.
"""
from dataclasses import dataclass

# Bump when selection, mosaicking or display processing changes, so saved images are rebuilt.
PROCESSING_VERSION = 'missions-v1'


@dataclass(frozen=True)
class Instrument:
    label: str
    archive: str            # wispr | soar | p3sc | stereo_hi
    product: str            # archive product identifier
    header_code: str        # canonical detector code read from FITS headers (local_fits)
    spacecraft_code: str    # canonical spacecraft code read from FITS headers
    description: str


INSTRUMENTS = {
    ('PSP', 'WISPR-I'): Instrument(
        'PSP / WISPR-I', 'wispr', '1', 'WISPRI', 'PSP',
        'Parker Solar Probe WISPR inner telescope, ~13.5-53 deg elongation. NRL L3 (background '
        'subtracted) when released, otherwise L2.'),
    ('PSP', 'WISPR-O'): Instrument(
        'PSP / WISPR-O', 'wispr', '2', 'WISPRO', 'PSP',
        'Parker Solar Probe WISPR outer telescope, ~50-108 deg elongation. NRL L3 when released, '
        'otherwise L2.'),
    ('SOLO', 'METIS'): Instrument(
        'SolO / Metis', 'soar', 'metis-vl-tb', 'METIS', 'SOLO',
        'Solar Orbiter Metis visible-light total brightness (L2, ESA SOAR).'),
    ('SOLO', 'SOLOHI'): Instrument(
        'SolO / SoloHI', 'soar', 'solohi-{tile}ft', 'SOLOHI', 'SOLO',
        'Solar Orbiter SoloHI L2 (ESA SOAR). Tiles exposed within 30 min of the nearest tile are '
        'mosaicked on one detector grid.'),
    ('PROBA3', 'ASPIICS'): Instrument(
        'Proba-3 / ASPIICS', 'p3sc', 'bt', 'ASPIICS', 'PROBA3',
        'Proba-3 ASPIICS merged wideband total brightness (L3, ROB P3SC archive).'),
    ('STA', 'HI1'): Instrument('STA / HI1', 'stereo_hi', 'hi_1', 'HI1', 'STA',
                               'STEREO-A SECCHI HI-1, ~4-24 deg elongation.'),
    ('STA', 'HI2'): Instrument('STA / HI2', 'stereo_hi', 'hi_2', 'HI2', 'STA',
                               'STEREO-A SECCHI HI-2, ~19-89 deg elongation.'),
    ('STB', 'HI1'): Instrument('STB / HI1', 'stereo_hi', 'hi_1', 'HI1', 'STB',
                               'STEREO-B SECCHI HI-1 (until 2014).'),
    ('STB', 'HI2'): Instrument('STB / HI2', 'stereo_hi', 'hi_2', 'HI2', 'STB',
                               'STEREO-B SECCHI HI-2 (until 2014).'),
}

# Sessions from before HI1/HI2 were listed under STA/STB name HI-1 as HISTA/HISTB "HI".
LEGACY_ALIASES = {('HISTA', 'HI'): ('STA', 'HI1'), ('HISTB', 'HI'): ('STB', 'HI1')}


def instrument(spacecraft, detector):
    key = (str(spacecraft).upper(), str(detector).upper())
    return INSTRUMENTS.get(LEGACY_ALIASES.get(key, key))


def is_mission_view(spacecraft, detector):
    return instrument(spacecraft, detector) is not None


def is_legacy_alias(spacecraft, detector):
    return (str(spacecraft).upper(), str(detector).upper()) in LEGACY_ALIASES
