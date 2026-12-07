"""Load COR2 beacon variants prepared by the calibrated local runtime."""
from concurrent.futures import CancelledError
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile

import numpy as np
from sunpy.map import Map

from .event_config import COR2_BEACON_VERSION, COR2_SCIENCE_VERSION, utc_string
from .paths import CACHE_ROOT, PROJECT_ROOT, cor2_checkpoint


def load_cor2(view, frame, progress, cancelled, *, science=False):
    """Beacon (d7) or, with science=True, full-resolution Science (d4) exposures from the STEREO archives.

    Science follows the frame's background setting (none for a raw frame); Beacon always differences."""
    reference = view.background_time or frame.background.date_for(frame.time, view)
    if science:
        request = dict(version=COR2_SCIENCE_VERSION, side=view.spacecraft[-1], time=utc_string(frame.time),
                       background_time=utc_string(reference) if reference else None, mode='science')
    else:
        request = dict(version=COR2_BEACON_VERSION, side=view.spacecraft[-1], time=utc_string(frame.time),
                       background_time=utc_string(reference or frame.time - timedelta(hours=1)), mode='beacon')
    cache = CACHE_ROOT / 'cor2_beacon'
    products = cache / 'products'
    products.mkdir(parents=True, exist_ok=True)

    def product_path():
        key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        return products / (key + '.npz')

    beacon = product_path()
    if view.image_mode == 'enhanced_beacon':
        checkpoint = cor2_checkpoint(view.enhancement_model)
        if not checkpoint.is_file():
            raise ValueError('Cannot find the COR2 enhancement checkpoint at ' + str(checkpoint))
        stat = checkpoint.stat()
        request.update(mode='enhanced_beacon', checkpoint=str(checkpoint),
                       checkpoint_version=[stat.st_size, stat.st_mtime_ns])
    product = product_path()
    if not product.is_file():
        progress('Preparing the calibrated STEREO-{} COR2 {} image…'.format(request['side'], request['mode']))
        with tempfile.TemporaryDirectory(prefix='request-', dir=cache) as temporary:
            config = Path(temporary) / 'request.json'
            config.write_text(json.dumps(dict(request, beacon=str(beacon), output=str(product))))
            log = config.with_suffix('.log')
            env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='2',
                       VECLIB_MAXIMUM_THREADS='2', TMPDIR=temporary,
                       TEMP=temporary, TMP=temporary)
            with log.open('w') as stream:
                worker = subprocess.Popen([sys.executable, '-B', '-m', 'src.cor2_beacon_worker', str(config)],
                                          cwd=PROJECT_ROOT, env=env, stdout=stream, stderr=stream)
                try:
                    previous = None
                    while worker.poll() is None:
                        if cancelled.wait(.1):
                            raise CancelledError()
                        latest = next((line[9:] for line in reversed(log.read_text(errors='replace').splitlines())
                                       if line.startswith('PROGRESS ')), None)
                        if latest and latest != previous:
                            progress(latest)
                            previous = latest
                    if worker.returncode:
                        lines = log.read_text(errors='replace').splitlines()
                        message = next((line[6:] for line in reversed(lines) if line.startswith('ERROR ')),
                                       '\n'.join(lines[-6:]))
                        raise ValueError('Cannot load STEREO-{} COR2 {}: {}'.format(
                            request['side'], 'science' if science else 'beacon', message))
                finally:
                    if worker.poll() is None:
                        try:
                            worker.terminate()
                            worker.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            worker.kill()
                            worker.wait()
                        except ProcessLookupError:
                            worker.wait()
    if cancelled.is_set():
        raise CancelledError()
    with np.load(product, allow_pickle=False) as data:
        header = json.loads(str(data['header']))
        provenance = json.loads(str(data['provenance']))
        pixels, valid = data['data'], data['valid']
    return Map(pixels, header, mask=~valid), provenance
