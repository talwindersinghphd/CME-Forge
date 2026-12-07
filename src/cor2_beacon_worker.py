"""Build calibrated observed and enhanced COR2 base differences from beacon and science FITS.

Beacon (d7) and Science (d4) differences cover each frame's full calibrated field on the
full-field grid (src/fullfov.py: 19 px per 16 native px over +/-18.4 Rsun, at the native pixel
scale; 2048-pixel science is calibrated at 1024 pixels). Science without a background is the
calibrated brightness itself. Enhanced Beacon uses the bundled full-field model."""
from collections import defaultdict
from datetime import timedelta
import json
import math
from pathlib import Path
import sys
import tempfile

from filelock import FileLock
import numpy as np

from .cor2 import archive
from .cor2.calibration import calibrate, is_supported
from . import fullfov
from .cor2.geometry import R_SUN_M, exposure_modes_match, sample

ARCHIVE_WINDOW = timedelta(minutes=90)
PRODUCTS = {'beacon': 'd7', 'science': 'd4'}


def say(message):
    print('PROGRESS ' + message, flush=True)


def candidates(side, time, cache, kind='beacon'):
    day, last = (time - ARCHIVE_WINDOW).date(), (time + ARCHIVE_WINDOW).date()
    entries = defaultdict(list)
    while day <= last:
        date = day.strftime('%Y%m%d')
        l0 = archive.index(side, date, cache)
        indexes = [l0]
        if not l0['names']:
            indexes.append(archive.index(side, date, cache, beacon_only=True))
        for index in indexes:
            for name in index['names']:
                if name.lower().endswith(f'_{PRODUCTS[kind]}c2{side.lower()}.fts'):
                    stamp = archive.clock_from_name(name)
                    if abs(stamp - time) <= ARCHIVE_WINDOW:
                        entries[name].append(index['url'] + name)
        day += timedelta(days=1)
    return sorted(entries.items(), key=lambda item: (
        abs(archive.clock_from_name(item[0]) - time), item[0]))


def choose(side, time, cache, current=None, kind='beacon'):
    matches = []
    for name, urls in candidates(side, time, cache, kind):
        # FITS exposure midpoints can differ slightly from filename clocks.
        if matches and abs(archive.clock_from_name(name) - time) > matches[0][0] + timedelta(minutes=3):
            break
        if current and archive.clock_from_name(name) >= archive.utc(current['mid_utc']):
            continue
        info = archive.read_header(name, urls, cache)
        if info is None or not is_supported(info['metadata'], side):
            continue
        offset = abs(archive.utc(info['mid_utc']) - time)
        if offset <= ARCHIVE_WINDOW and (current is None or exposure_modes_match(current, info)):
            matches.append((offset, info['mid_utc'], name, info))
            matches.sort(key=lambda choice: choice[:3])
    if not matches:
        which = 'earlier matching reference' if current else f'qualified {kind} exposure'
        raise ValueError(f'No {which} for STEREO-{side} within 90 minutes of {time.isoformat()}.')
    return matches[0][3]


def write_product(path, data, valid, header, provenance):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        np.savez_compressed(pending, data=np.where(valid, data, 0).astype(np.float32),
                            valid=valid, header=json.dumps(header), provenance=json.dumps(provenance))
        pending.replace(path)


def prepare_beacon(request, output, cache):
    kind = 'science' if request['mode'] == 'science' else 'beacon'
    side = request['side']
    target_time = archive.utc(request['time'])
    reference_time = archive.utc(request['background_time']) if request.get('background_time') else None
    say(f'Finding STEREO-{side} COR2 {kind} exposures…')
    target = choose(side, target_time, cache, kind=kind)
    base = choose(side, reference_time, cache, target, kind=kind) if reference_time else None
    width = min(int(target['metadata']['NAXIS1']), 1024)   # 2048-pixel science is calibrated at 1024
    size = width * 19 // 16                      # full-field grid at the native pixel scale
    distance = float(target['metadata']['DSUN_OBS'])
    wcs, world, footprint, radius = fullfov.wide_grid(distance, size, 'COR2')
    core = fullfov.core_mask(radius, 'COR2')
    recorded = []
    measurements = []
    say(f'Calibrating {target["name"]}' + (' and its reference…' if base else '…'))
    for info in (target, base) if base else (target,):
        payload, record = archive.original(info, cache)
        pixels, native_wcs, lineage = calibrate(payload, side)
        measurements.append(sample(pixels, native_wcs, wcs, world, footprint))
        recorded.append((record, lineage))
    if base:
        (current, current_valid), (reference, reference_valid) = measurements
        valid = current_valid & reference_valid
        data = current - reference
    else:
        (data, valid), = measurements
    if np.count_nonzero(valid & core) < 0.7 * np.count_nonzero(core):
        raise ValueError('Less than 70% valid support in the 3–15 solar-radius annulus.')
    # Contrast normalization and display limits keep the trained 3-15 Rsun annulus.
    measured = data[valid & core]
    scale = float(np.percentile(abs(measured), 80))
    centre, span = float(measured.mean()), float(4 * measured.std())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'The calibrated {kind} image has an invalid brightness scale.')
    original_header = target['metadata']
    observer = {key: float(original_header[key]) for key in ('DSUN_OBS', 'HGLN_OBS', 'HGLT_OBS')}
    if not np.isfinite(list(observer.values())).all():
        raise ValueError('The COR2 FITS lacks a valid STEREO observer position.')
    header = dict(wcs.to_header())
    header.update(observer, RSUN_REF=R_SUN_M, RSUN_OBS=math.degrees(math.asin(R_SUN_M / distance)) * 3600, BUNIT='MSB',
                  INSTRUME='SECCHI', DETECTOR='COR2', OBSRVTRY=original_header['OBSRVTRY'],
                  TELESCOP=original_header['OBSRVTRY'], FILENAME=target['name'])
    header['DATE-OBS'] = archive.utc(target['mid_utc']).replace(tzinfo=None).isoformat()
    header['DATE-AVG'] = header['DATE-OBS']
    (target, target_calibration) = recorded[0]
    (base, base_calibration) = recorded[1] if base else ({}, None)
    provenance = dict(
        product_type=f'observed_calibrated_cor2_{kind}_' + ('difference' if base else 'brightness'),
        cor2_source=kind, is_observation=True, independent_physical_constraint=True,
        source=target['url'], background_source=base.get('url'),
        background_time=base.get('mid_utc'), requested_background_time=request.get('background_time'),
        target_sha256=target['sha256'], reference_sha256=base.get('sha256'),
        target_name=target['name'], reference_name=base.get('name'),
        target_time=target['mid_utc'], target_start=original_header['DATE-OBS'],
        reference_start=base.get('metadata', {}).get('DATE-OBS'),
        calibrated_sha256=[record['native_data_sha256'] for _, record in recorded],
        saturation_masks=[record['saturation_mask'] for _, record in recorded],
        target_calibration=target_calibration, reference_calibration=base_calibration,
        calibration=request['version'],
        annulus_rsun=[3, 15], contrast_annulus_rsun=[3, 15], field='full calibrated field',
        field_half_width_rsun=fullfov.CONFIG['COR2']['field'], native_width=int(original_header['NAXIS1']),
        calibrated_width=width,
    )
    if base:
        provenance.update(beacon_scale_msb=scale, beacon_display_limits_msb=[centre - span, centre + span])
    else:
        positive = data[valid & core]
        provenance.update(display_limits=[float(np.percentile(positive, 1)), float(np.percentile(positive, 99.7))])
    write_product(output, data, valid, header, provenance)


def enhance(request, beacon, output):
    from .fullfov_model import is_fullfov
    checkpoint = Path(request['checkpoint'])
    stat = checkpoint.stat()
    if [stat.st_size, stat.st_mtime_ns] != request['checkpoint_version']:
        raise ValueError('The checkpoint changed. Select Enhanced Beacon again to use the new weights.')
    if not is_fullfov(checkpoint):
        raise ValueError('Choose a full-field COR2 FluxFlow 4x checkpoint (models/cor2_fullfov_fluxflow_4x).')
    return enhance_fullfov(request, beacon, output)


def enhance_fullfov(request, beacon, output):
    from hashlib import sha256
    from .fullfov_model import enhance_beacon, load
    with np.load(beacon, allow_pickle=False) as product:
        data, valid = product['data'], product['valid']
        header, provenance = (json.loads(str(product[key])) for key in ('header', 'provenance'))
    model, meta = load(request['checkpoint'], 'COR2')
    exposures = '|'.join(provenance[key] for key in ('target_sha256', 'reference_sha256'))
    seed = int(sha256(exposures.encode('ascii')).hexdigest()[:8], 16)
    enhanced = enhance_beacon(data, valid, provenance['beacon_scale_msb'], request['side'], 'COR2',
                              model, seed, meta['device'])
    size = enhanced.shape[0]
    for axis in (1, 2):
        header[f'CRPIX{axis}'] = (size + 1) / 2
        header[f'CDELT{axis}'] /= fullfov.SCALE
    provenance.update(product_type='model_enhanced_cor2_beacon_difference', cor2_source='enhanced_beacon',
                      is_observation=False, independent_physical_constraint=False, sampling_seed=seed,
                      sampling_steps=8, sampling_draws=3, measurement_correction=False,
                      model_radius_rsun=[fullfov.CONFIG['COR2']['rmin'], fullfov.CONFIG['COR2']['rmax']],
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
            say('Enhancing the calibrated COR2 beacon image…')
            enhance(request, beacon, output)


if __name__ == '__main__':
    try:
        run(sys.argv[1])
    except Exception as error:
        print(f'ERROR {error}', flush=True)
        raise
