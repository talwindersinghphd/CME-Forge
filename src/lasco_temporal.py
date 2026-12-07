"""Run bundled LASCO calibration and checkpoints in the CME-Forge environment."""
from concurrent.futures import CancelledError
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from sunpy.map import Map

from .event_config import utc_string, LASCO_TIME_CONVENTION
from .paths import PROJECT_ROOT, MODEL_ROOT, lasco_checkpoint


def model_settings(view):
    return PROJECT_ROOT, lasco_checkpoint(view.coronagraph, view.interpolation_model), Path(sys.executable)


def runtime_available(view):
    root, _, python = model_settings(view)
    return python.is_file() and (MODEL_ROOT / 'lasco_calibration/manifest.json').is_file()


def load_lasco(view, frame, progress, cancelled):
    root, checkpoint, python = model_settings(view)
    if not runtime_available(view):
        raise ValueError('Bundled LASCO calibration assets are missing. Restore the models directory from the CME-Forge repository.')
    if view.image_mode == 'interpolated' and not checkpoint.is_file():
        raise ValueError('Interpolation checkpoint does not exist: ' + str(checkpoint))
    reference_time = view.background_time or frame.background.date_for(frame.time, view)
    request = dict(version=3, checkpoint=str(checkpoint),
                   camera=view.coronagraph, mode=view.image_mode, time=utc_string(frame.time),
                   background_time=utc_string(reference_time) if reference_time else None,
                   background_mode=frame.background.mode,
                   image=view.image, image_folder=view.image_folder,
                   background_image=view.background_image, background_folder=view.background_folder)
    # Products depend on the calibration recipe and its end-date/provisional policies.
    request['recipe'] = hashlib.sha256(b''.join((PROJECT_ROOT / 'src/lasco' / name).read_bytes() for name in
                                                ('calibration.py', 'pointing_policy.py', 'provisional.py'))).hexdigest()
    # A replacement checkpoint must not reuse an earlier prediction.
    if view.image_mode == 'interpolated':
        stat = checkpoint.stat()
        request['checkpoint_version'] = [stat.st_size, stat.st_mtime_ns]
    cache = PROJECT_ROOT / 'data/cache/lasco_temporal'
    cache.mkdir(parents=True, exist_ok=True)
    request['cache'] = str(cache)
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    product = cache / (key + '.npz')
    if not product.exists():
        with tempfile.TemporaryDirectory(prefix='request-', dir=cache) as temporary:
            folder = Path(temporary)
            request.update(output=str(product))
            config = folder / 'request.json'
            config.write_text(json.dumps(request))
            log = folder / 'worker.log'
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4')
            progress('Finding calibrated {} exposures around {} UTC…'.format(view.coronagraph, frame.time))
            with log.open('w') as output:
                process = subprocess.Popen([str(python), '-B', '-m', 'src.lasco_temporal_worker', str(config)],
                                           cwd=PROJECT_ROOT, env=env, stdout=output, stderr=output)
                try:
                    previous = ''
                    while process.poll() is None:
                        if cancelled.is_set():
                            raise CancelledError()
                        lines = log.read_text(errors='replace').splitlines()
                        latest = next((line[9:] for line in reversed(lines) if line.startswith('PROGRESS ')), '')
                        if latest and latest != previous:
                            progress(latest)
                            previous = latest
                        time.sleep(.1)
                    if process.returncode:
                        lines = log.read_text(errors='replace').splitlines()
                        detail = next((line[6:] for line in reversed(lines) if line.startswith('ERROR ')),
                                      '\n'.join(lines[-8:]))
                        raise ValueError('Cannot load {} {} data: {}'.format(view.coronagraph, view.image_mode, detail))
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
    if cancelled.is_set():
        raise CancelledError()
    with np.load(product, allow_pickle=False) as data:
        header = json.loads(str(data['header']))
        provenance = json.loads(str(data['provenance']))
        pixels = data['data'].copy()
        valid = data['valid'].copy()
    # Use SOHO, rather than an Earth observer, for physical projection. Cache the
    # small ephemeris separately from the network-free model product.
    observer_path = cache / (hashlib.sha256(header['DATE-OBS'].encode()).hexdigest() + '.observer.json')
    if observer_path.exists():
        observer = json.loads(observer_path.read_text())
    else:
        from sunpy.coordinates import get_horizons_coord
        coordinate = get_horizons_coord('SOHO', header['DATE-OBS'])
        import astropy.units as u
        observer = dict(HGLN_OBS=float(coordinate.lon.to_value(u.deg)),
                        HGLT_OBS=float(coordinate.lat.to_value(u.deg)),
                        DSUN_OBS=float(coordinate.radius.to_value(u.m)))
        observer_path.write_text(json.dumps(observer))
    header.update(observer)
    header['DGCSTIME'] = LASCO_TIME_CONVENTION
    provenance['time_convention'] = LASCO_TIME_CONVENTION
    header['DGCSSUP'] = hashlib.sha256(valid.tobytes()).hexdigest()
    return Map(pixels, header, mask=~valid), provenance
