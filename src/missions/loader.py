"""Load one mission view (WISPR, Metis, SoloHI, ASPIICS, STEREO HI) for an event time.

Selection uses exposure midpoints. Archive listings give exposure starts, so the nominal half
exposure is added there; local FITS use DATE-AVG when present. Images are prepared on the
target detector grid:

* raw:         the target image;
* difference:  target minus a background registered to it through the WCS. The background is
               the exposure nearest the requested background UTC and earlier than the target.

Both are shown with an elongation-graded filter (see ``processing``). SoloHI tiles exposed
within ``TILE_WINDOW`` of the selected tile are mosaicked on that tile's detector grid.
"""
from concurrent.futures import CancelledError
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from astropy.time import Time
from sunpy.map import Map

from . import PROCESSING_VERSION, instrument
from . import archives, processing
from ..local_fits import FITS_SUFFIXES, header_exposures, normalized

SEARCH_WINDOW = timedelta(hours=12)
TILE_WINDOW = timedelta(minutes=30)
HALF_EXPOSURE = {'WISPRI': timedelta(seconds=20), 'WISPRO': timedelta(seconds=25), 'METIS': timedelta(seconds=10),
                 'SOLOHI': timedelta(seconds=10), 'ASPIICS': timedelta(seconds=6),
                 'HI1': timedelta(minutes=14, seconds=50), 'HI2': timedelta(minutes=49, seconds=25)}


@dataclass(frozen=True)
class Pick:
    path: str           # local path, or None until downloaded
    hdu: object         # HDU index for local files, else None
    time: datetime      # exposure midpoint estimate, naive UTC
    tile: str
    name: str
    source: str
    candidate: object = None   # archives.Candidate for downloads


def _naive(value):
    return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value


def _check(cancelled):
    if cancelled is not None and cancelled.is_set():
        raise CancelledError()


# ----------------------------------------------------------------------------- candidate lists
def _archive_candidates(spec, view, start, end, cancelled, level=None):
    """{tile: [Pick]} from the instrument's public archive."""
    if spec.archive == 'wispr':
        found = {None: archives.wispr(spec.product, start, end, cancelled, level=level)}
    elif spec.archive == 'soar' and '{tile}' in spec.product:
        found = {tile: archives.soar(spec.product.format(tile=tile), start, end, cancelled, tile=tile)
                 for tile in '1234'}
    elif spec.archive == 'soar':
        found = {None: archives.soar(spec.product, start, end, cancelled)}
    elif spec.archive == 'p3sc':
        found = {None: archives.p3sc(spec.product, start, end, cancelled)}
    elif spec.archive == 'stereo_hi':
        side = 'a' if view.spacecraft.upper() in ('STA', 'HISTA') else 'b'
        found = {None: archives.stereo_hi(side, spec.product, start, end, cancelled)}
    else:
        raise ValueError('Unknown archive for ' + spec.label)
    half = HALF_EXPOSURE.get(spec.header_code, timedelta(0))
    return {tile: [Pick(None, None, c.time + half, tile, c.name, c.url, c) for c in items]
            for tile, items in found.items() if items}


def _local_candidates(spec, folder, cancelled, progress):
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError('FITS folder does not exist: ' + str(folder))
    result, scanned = {}, 0
    for path in sorted(folder.rglob('*')):
        _check(cancelled)
        if not path.is_file() or not path.name.lower().endswith(FITS_SUFFIXES):
            continue
        scanned += 1
        if progress is not None and (scanned == 1 or scanned % 100 == 0):
            progress('Scanning local FITS for {}: {} files'.format(spec.label, scanned))
        stat = path.stat()
        for exposure in header_exposures(str(path), stat.st_mtime_ns, stat.st_size):
            if exposure.detector != spec.header_code:
                continue
            if exposure.spacecraft is not None and exposure.spacecraft != spec.spacecraft_code:
                continue
            stamp = exposure.midpoint if exposure.midpoint is not None else exposure.timestamp
            clock = datetime.fromtimestamp(stamp, timezone.utc).replace(tzinfo=None)
            tile = exposure.tile if spec.header_code == 'SOLOHI' else None
            result.setdefault(tile, []).append(Pick(str(path), exposure.hdu, clock, tile, path.name,
                                                    str(path) + (f' [HDU {exposure.hdu}]' if exposure.hdu else '')))
    if not result:
        raise ValueError('No {} FITS images in {}. Check the instrument headers.'.format(spec.label, folder))
    return result


def _single_file(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Image file does not exist: ' + str(path))
    image, _ = processing.read_map(str(path))
    clock = _naive(image.date.to_datetime())
    return {None: [Pick(str(path), None, clock, None, path.name, str(path))]}


# ----------------------------------------------------------------------------- selection
def _nearest(picks, time, before=None):
    usable = [p for p in picks if before is None or p.time < before]
    return min(usable, key=lambda p: (abs((p.time - time).total_seconds()), p.time, p.name)) if usable else None


def select_target(candidates, time):
    """Nearest exposure, plus other tiles exposed within TILE_WINDOW of it (SoloHI)."""
    nearest = {tile: _nearest(picks, time) for tile, picks in candidates.items()}
    nearest = {tile: pick for tile, pick in nearest.items() if pick is not None}
    if not nearest:
        return []
    reference = min(nearest.values(), key=lambda p: (abs((p.time - time).total_seconds()), p.tile or ''))
    chosen = [reference]
    for tile in sorted(t for t in nearest if t != reference.tile):
        pick = _nearest(candidates[tile], reference.time)
        if pick is not None and abs(pick.time - reference.time) <= TILE_WINDOW:
            chosen.append(pick)
    return chosen


def select_backgrounds(candidates, targets, time):
    """For each target tile, the exposure nearest ``time`` that precedes that tile's target."""
    result = []
    for target in targets:
        pick = _nearest(candidates.get(target.tile, []), time, before=target.time)
        if pick is not None:
            result.append(pick)
    return result


# ----------------------------------------------------------------------------- loading
def _materialize(pick, spec, cancelled, progress):
    if pick.path is not None:
        return pick
    path = archives.download(pick.candidate, spec.archive, cancelled, progress)
    return Pick(str(path), None, pick.time, pick.tile, pick.name, pick.source, pick.candidate)


def _read(pick, spec):
    """Read a selected exposure and confirm its headers describe the requested instrument."""
    from ..local_fits import header_detector
    image, valid = processing.read_map(pick.path, pick.hdu)
    detector = header_detector({key.upper(): value for key, value in image.meta.items()})
    if detector is not None and detector != spec.header_code:
        raise ValueError('{} is not a {} image (headers say {}).'.format(pick.name, spec.label, detector))
    return image, valid


def _candidates(view, spec, background, when, start, end, cancelled, progress, level=None):
    """Local file/template, local folder, or archive, as configured for target or background.

    ``when`` formats {time:...} templates, as for the other instruments."""
    from ..images import local_path
    if background and (view.background_image or view.background_folder):
        pattern, folder = view.background_image, view.background_folder
    else:
        pattern, folder = view.image, view.image_folder
    if folder:
        return _local_candidates(spec, local_path(folder, when), cancelled, progress), 'local'
    if pattern:
        path = local_path(pattern, when)
        if path.is_dir():
            return _local_candidates(spec, path, cancelled, progress), 'local'
        return _single_file(path), 'local'
    if progress is not None:
        progress('Searching the {} archive for {}'.format(spec.archive.upper().replace('_', ' '), spec.label))
    return _archive_candidates(spec, view, start, end, cancelled, level=level), 'archive'


def load_mission(view, frame, progress=None, cancelled=None):
    spec = instrument(view.spacecraft, view.coronagraph)
    if spec is None:
        raise ValueError('Not a mission instrument: ' + view.label)
    progress = progress or (lambda message: None)
    target_time = frame.time
    candidates, kind = _candidates(view, spec, False, target_time, target_time - SEARCH_WINDOW,
                                   target_time + SEARCH_WINDOW, cancelled, progress)
    targets = select_target(candidates, target_time)
    if not targets:
        raise ValueError('No {} image within {:g} h of {} UTC.'.format(
            spec.label, SEARCH_WINDOW.total_seconds() / 3600, target_time.isoformat(timespec='seconds')))
    level = targets[0].candidate.level if targets[0].candidate is not None else None
    if spec.archive == 'wispr' and level:
        level = level.split()[0]
    requested_background = frame.background.date_for(frame.time, view)
    backgrounds = []
    if requested_background is not None:
        latest = max(t.time for t in targets)
        background_candidates, _ = _candidates(view, spec, True, requested_background,
                                               requested_background - SEARCH_WINDOW, latest,
                                               cancelled, progress, level=level)
        backgrounds = select_backgrounds(background_candidates, targets, requested_background)
        if not any(b.tile == targets[0].tile for b in backgrounds):
            raise ValueError('No {} background image before the target near {} UTC.'.format(
                spec.label, requested_background.isoformat(timespec='seconds')))
        targets = [t for t in targets if any(b.tile == t.tile for b in backgrounds)]
    _check(cancelled)
    targets = [_materialize(p, spec, cancelled, progress) for p in targets]
    backgrounds = [_materialize(p, spec, cancelled, progress) for p in backgrounds]
    progress('Preparing ' + spec.label)
    image, provenance = prepare(spec, targets, backgrounds)
    provenance.update(requested_background_time=(requested_background.isoformat() + 'Z'
                                                  if requested_background is not None else None),
                      source_kind=kind)
    return image, provenance


def prepare(spec, targets, backgrounds):
    """Build the display map on the first target's (or the tiles' joint) grid."""
    loaded = [_read(p, spec) for p in targets]
    reference = loaded[0][0]
    if len(loaded) > 1:
        meta, shape = processing.mosaic_grid([image for image, _ in loaded])
        data, valid = processing.resample(loaded, meta, shape)
    else:
        meta, shape = dict(reference.meta), reference.data.shape
        data, valid = reference.data.copy(), loaded[0][1].copy()
    signed = bool(backgrounds)
    if backgrounds:
        base, base_valid = processing.resample([_read(p, spec) for p in backgrounds], meta, shape)
        data, valid = data - base, valid & base_valid
    factor = 2 if max(shape) > processing.MAX_SIZE else 1
    if factor > 1:
        data, valid, meta = processing.binned(data, valid, meta, factor)
    angle = processing.elongation(meta, data.shape)
    filtered, valid = processing.graded_filter(data, valid, angle)
    limits = processing.display_limits(filtered[valid], signed)
    image = Map(np.where(valid, filtered, 0.).astype(np.float32), meta, mask=~valid)
    level = targets[0].candidate.level if targets[0].candidate is not None else meta.get('level', '')
    title = '{}{} · {}'.format(
        spec.label.split(' / ')[-1], ' ' + str(level) if level else '',
        'base difference' if signed else 'observed')
    if len(targets) > 1:
        title += ' · tiles ' + '+'.join(t.tile for t in targets)
    provenance = dict(
        source='; '.join(t.source for t in targets),
        background_source='; '.join(b.source for b in backgrounds) if backgrounds else None,
        background_time=(min(b.time for b in backgrounds).isoformat() + 'Z') if backgrounds else None,
        mission_instrument=spec.label, mission_processing=PROCESSING_VERSION, mission_title=title,
        display_limits=limits, is_observation=True,
        display_processing=('Elongation-graded filter: per-elongation median removed and divided by the '
                            'robust spread (16th-84th percentile). Display only; fitting uses the WCS.'),
        exposures=[dict(name=t.name, tile=t.tile, midpoint_utc=t.time.isoformat() + 'Z') for t in targets],
        background_exposures=[dict(name=b.name, tile=b.tile, midpoint_utc=b.time.isoformat() + 'Z')
                              for b in backgrounds],
        binning=factor)
    return image, provenance
