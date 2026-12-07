"""Prepare COR1 beacon and science observations, and enhance beacon ones.

Beacon (x7c1) and Science (x4c1) differences cover each frame's full calibrated field on the
full-field grid (src/fullfov.py: 160 px over +/-5.25 Rsun per 128 native px, at the native pixel
scale). Science components have the SECCHI monthly-minimum background removed, as
COR1_CALIBRATE does; Science without a reference is that background-subtracted total
brightness. Enhanced Beacon uses the bundled full-field model."""
from collections import defaultdict
from datetime import timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from filelock import FileLock
import numpy as np

from .cor1 import archive
from .cor1 import background as monthly
from .cor1.calibration import calibrate, is_supported
from . import fullfov
from .cor1.geometry import sample, R_SUN_M
from .cor2_beacon_worker import write_product

ARCHIVE_WINDOW = timedelta(minutes=90)
PRODUCTS = {'beacon': '7', 'science': '4'}


def say(message):
    print('PROGRESS ' + message, flush=True)


def candidates(side, time, cache, kind='beacon'):
    day, last = (time - ARCHIVE_WINDOW).date(), (time + ARCHIVE_WINDOW).date()
    entries = defaultdict(list)
    while day <= last:
        for tree in ('seq', 'img'):
            # Merge both routes: L0 can retain only a subset of beacon copies. Science is L0 only.
            for beacon_only in (False, True) if kind == 'beacon' else (False,):
                index = archive.index(side, day.strftime('%Y%m%d'), cache, tree=tree, beacon_only=beacon_only)
                if index['url']:
                    for name in index['names']:
                        if (name[-5].upper() == side and name[17] == PRODUCTS[kind] and
                                abs(archive.clock_from_name(name) - time) <= ARCHIVE_WINDOW + timedelta(minutes=3)):
                            entries[name].append(index['url'] + name)
        day += timedelta(days=1)
    return sorted(((name, list(dict.fromkeys(urls))) for name, urls in entries.items()),
                  key=lambda item: (abs(archive.clock_from_name(item[0]) - time), item[0]))


def one_sequence(headers):
    """One onboard polarizer sequence, or (science from about 2015) three consecutive single exposures.

    SERIES triplets share an OBS_ID with IMGSEQ 0, 1, 2. NORMAL science triplets are three
    observations with increasing OBS_IDs, each IMGSEQ 0, taken 18 s apart; they are accepted only
    with matching exposure times (0.5%), and the 45 s gap and 90 s span limits still apply."""
    if len({h['OBS_ID'] for h in headers}) == 1 and [h['IMGSEQ'] for h in headers] == [0, 1, 2]:
        return True
    ids = [h['OBS_ID'] for h in headers]
    return (all(h['SEB_PROG'] == 'NORMAL' and h['IMGSEQ'] == 0 for h in headers) and ids == sorted(set(ids))
            and max(h['EXPTIME'] for h in headers) <= 1.005 * min(h['EXPTIME'] for h in headers))


def products(frames):
    """Require a complete observed polarizer sequence or onboard total frame."""
    groups, result = [], []
    for frame in sorted(frames, key=lambda f: f['mid_utc']):
        h = frame['metadata']
        if h['POLAR'] == 1001:
            result.append(dict(mode='onboard_total', components=[frame],
                               start=h['DATE-OBS'], end=h['DATE-END'], mid=frame['mid_utc']))
            continue
        if (not groups or len(groups[-1]) == 3
                or (archive.utc(h['DATE-OBS']) - archive.utc(groups[-1][-1]['metadata']['DATE-END'])).total_seconds() > 45
                or h['POLAR'] in {r['metadata']['POLAR'] for r in groups[-1]}):
            groups.append([])
        groups[-1].append(frame)
    for group in groups:
        headers = [r['metadata'] for r in group]
        if len(group) != 3 or {h['POLAR'] for h in headers} != {0, 120, 240}:
            continue
        if not one_sequence(headers):
            continue
        if any(len({h[k] for h in headers}) != 1 for k in ('NAXIS1', 'NAXIS2', 'CCDSUM', 'SEB_PROG', 'IPSUM', 'SUMMED')):
            continue
        start, end = min(h['DATE-OBS'] for h in headers), max(h['DATE-END'] for h in headers)
        if (archive.utc(end) - archive.utc(start)).total_seconds() > 90:
            continue
        midpoint = archive.utc(start) + (archive.utc(end) - archive.utc(start)) / 2
        result.append(dict(mode='polarizer_triplet_total', components=sorted(group, key=lambda r: r['metadata']['POLAR']),
                           start=start, end=end, mid=midpoint.isoformat()))
    return sorted(result, key=lambda r: r['mid'])


def compatible(current, reference):
    if current['mode'] != reference['mode'] or len(current['components']) != len(reference['components']):
        return False
    for p, q in zip(current['components'], reference['components']):
        a, b = p['metadata'], q['metadata']
        if any(a.get(k) != b.get(k) for k in ('OBSRVTRY', 'POLAR', 'SEB_PROG', 'NAXIS1', 'NAXIS2', 'CCDSUM', 'IPSUM', 'SUMMED')):
            return False
        if not math.isclose(a['EXPTIME'], b['EXPTIME'], rel_tol=.005):
            return False
    return archive.utc(reference['end']) < archive.utc(current['start'])


def choose(side, time, cache, current=None, kind='beacon'):
    frames, selected = [], []
    for name, urls in candidates(side, time, cache, kind):
        if selected and abs(archive.clock_from_name(name) - time) > selected[0][0] + timedelta(minutes=3):
            break
        info = archive.read_header(name, urls, cache)
        if info is None or not is_supported(info['metadata'], side):
            continue
        frames.append(info)
        selected = sorted((
            (abs(archive.utc(p['mid']) - time), p['mid'], p) for p in products(frames)
            if abs(archive.utc(p['mid']) - time) <= ARCHIVE_WINDOW and (current is None or compatible(current, p))
        ), key=lambda choice: choice[:2])
    if not selected:
        which = 'earlier matching reference sequence' if current else f'complete qualified {kind} sequence'
        raise ValueError(f'No COR1 {which} for STEREO-{side} within 90 minutes of {time.isoformat()}.')
    return selected[0][2]


def prepare_beacon(request, output, cache):
    kind = 'science' if request['mode'] == 'science' else 'beacon'
    side = request['side']
    say(f'Finding STEREO-{side} COR1 {kind} polarizer sequences…')
    current = choose(side, archive.utc(request['time']), cache, kind=kind)
    reference = (choose(side, archive.utc(request['background_time']), cache, current, kind=kind)
                 if request.get('background_time') else None)
    return prepare_sequences(request, current, reference, output, cache, kind)


def prepare_sequences(request, current, reference, output, cache, kind='beacon'):
    """Calibrate each observed component, reproject, combine, then subtract (without a reference, keep)."""
    if reference is not None and not compatible(current, reference):
        raise ValueError('COR1 current/reference sequences must be compatible and strictly ordered.')
    side = request['side']
    original = current['components'][0]['metadata']
    distance = float(original['DSUN_OBS'])
    native = int(original['NAXIS1'])
    wcs, world, footprint, radius = fullfov.wide_grid(distance, native * 160 // 128, 'COR1')
    target, core = (wcs, world, footprint), fullfov.core_mask(radius, 'COR1')
    measurements, records, calibrations = [], [], []
    for sequence in (current, reference) if reference is not None else (current,):
        planes, masks, lineage, sources = [], [], [], []
        for info in sequence['components']:
            say(f'Calibrating COR1 {info["name"]}…')
            payload, record = archive.original(info, cache)
            # Science follows COR1_CALIBRATE and removes the monthly minimum; the beacon recipe
            # (and the models trained on it) keeps the observed brightness.
            subtract = (lambda header: monthly.matched(header, side, cache)) if kind == 'science' else None
            pixels, native_wcs, receipt = calibrate(payload, side, subtract)
            signal, valid = sample(pixels, native_wcs, target)
            planes.append(signal); masks.append(valid); lineage.append(receipt); sources.append(record)
        weight = 2 / 3 if len(planes) == 3 else 1.
        measurements.append((np.sum(np.asarray(planes, np.float64), axis=0) * weight).astype(np.float32))
        records.append(sources); calibrations.append(lineage)
        measurements.append(np.logical_and.reduce(masks))
    if reference is not None:
        a, am, b, bm = measurements
        valid = am & bm
        data = np.where(valid, a - b, 0.).astype(np.float32)
    else:
        a, valid = measurements
        data = np.where(valid, a, 0.).astype(np.float32)
        records.append([{}]); calibrations.append(None)
    if (valid & core).sum() < .7 * core.sum():
        raise ValueError('Less than 70% common valid COR1 support in the 1.5–4 solar-radius annulus.')
    identities = [r['sha256'] for sequence in records for r in sequence if r]
    if len(set(identities)) != len(identities):
        raise ValueError(f'COR1 current and reference {kind} exposures must be distinct.')
    # Contrast normalization and display limits keep the trained 1.5-4 Rsun annulus.
    measured = data[valid & core]
    scale = float(np.percentile(abs(measured), 80))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'Invalid COR1 {kind} brightness normalization.')
    observer = {key: float(original[key]) for key in ('DSUN_OBS', 'HGLN_OBS', 'HGLT_OBS')}
    if not np.isfinite(list(observer.values())).all():
        raise ValueError('COR1 FITS lacks a valid STEREO observer position.')
    header = dict(wcs.to_header())
    header.update(observer, BUNIT='MSB', RSUN_REF=R_SUN_M,
                  RSUN_OBS=math.degrees(math.asin(R_SUN_M / observer['DSUN_OBS'])) * 3600,
                  INSTRUME='SECCHI', DETECTOR='COR1', OBSRVTRY=original['OBSRVTRY'],
                  TELESCOP=original['OBSRVTRY'], FILENAME=records[0][0]['name'])
    header['DATE-OBS'] = header['DATE-AVG'] = archive.utc(current['mid']).replace(tzinfo=None).isoformat()
    reference = reference or {}
    provenance = dict(product_type=f'observed_calibrated_cor1_{kind}_' + ('difference' if reference else 'brightness'),
                      cor1_source=kind, is_observation=True, independent_physical_constraint=True,
                      source=records[0][0]['url'], background_source=records[1][0].get('url'),
                      background_time=reference.get('mid'), requested_background_time=request.get('background_time'),
                      target_time=current['mid'], target_start=current['start'], target_end=current['end'],
                      reference_start=reference.get('start'), reference_end=reference.get('end'),
                      beacon_source_ids=identities, current_sources=records[0], reference_sources=records[1],
                      target_calibration=calibrations[0], reference_calibration=calibrations[1],
                      mode=current['mode'], calibration=request['version'], annulus_rsun=[1.5, 4.],
                      contrast_annulus_rsun=[1.5, 4.], field='full calibrated field',
                      field_half_width_rsun=fullfov.CONFIG['COR1']['field'], native_width=native)
    if reference:
        provenance.update(beacon_scale_msb=scale, beacon_display_limits_msb=[
            float(measured.mean() - 4 * measured.std()), float(measured.mean() + 4 * measured.std())])
    else:
        provenance.update(display_limits=[float(np.percentile(measured, 1)), float(np.percentile(measured, 99.7))])
    write_product(output, data, valid, header, provenance)


def enhance(request, beacon, output):
    from .fullfov_model import is_fullfov
    checkpoint = Path(request['checkpoint'])
    stat = checkpoint.stat()
    if [stat.st_size, stat.st_mtime_ns] != request['checkpoint_version']:
        raise ValueError('The COR1 checkpoint changed. Select Enhanced Beacon again.')
    if not is_fullfov(checkpoint):
        raise ValueError('Choose a full-field COR1 FluxFlow 4x checkpoint (models/cor1_fullfov_fluxflow_4x).')
    return enhance_fullfov(request, beacon, output)


def enhance_fullfov(request, beacon, output):
    from .cor1.network import seed_for
    from .fullfov_model import enhance_beacon, load
    with np.load(beacon, allow_pickle=False) as product:
        data, valid = product['data'], product['valid']
        header, provenance = (json.loads(str(product[key])) for key in ('header', 'provenance'))
    model, meta = load(request['checkpoint'], 'COR1')
    seed = seed_for({'beacon_source_ids': provenance['beacon_source_ids']})
    enhanced = enhance_beacon(data, valid, provenance['beacon_scale_msb'], request['side'], 'COR1',
                              model, seed, meta['device'])
    size = enhanced.shape[0]
    for axis in (1, 2):
        header[f'CRPIX{axis}'] = (size + 1) / 2
        header[f'CDELT{axis}'] /= fullfov.SCALE
    provenance.update(product_type='model_enhanced_cor1_beacon_difference', cor1_source='enhanced_beacon',
                      is_observation=False, independent_physical_constraint=False, sampling_seed=seed,
                      sampling_steps=8, sampling_draws=3, measurement_correction=False,
                      model_radius_rsun=[fullfov.CONFIG['COR1']['rmin'], fullfov.CONFIG['COR1']['rmax']],
                      beacon_edge_erosion_px=fullfov.EDGE_EROSION, **meta)
    write_product(output, enhanced, np.isfinite(enhanced), header, provenance)


def run(config):
    request = json.loads(Path(config).read_text())
    output, beacon = (Path(request[key]) for key in ('output', 'beacon'))
    cache = output.parent.parent
    with FileLock(str(cache / 'prepare.lock')):
        if output.is_file():
            return
        if not beacon.is_file():
            prepare_beacon(request, beacon, cache)
        if request['mode'] == 'enhanced_beacon':
            say('Enhancing the calibrated COR1 beacon image…')
            enhance(request, beacon, output)


if __name__ == '__main__':
    try:
        run(sys.argv[1])
    except Exception as error:
        print(f'ERROR {error}', flush=True)
        raise
