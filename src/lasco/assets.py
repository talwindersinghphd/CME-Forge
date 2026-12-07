"""Verified repository assets, losslessly expanded into the application cache."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from astropy.io import fits

from ..paths import MODEL_ROOT, CACHE_ROOT
from .reference_math.lasco_astrometry import LascoClock
from .pointing_policy import ACCEPTED_THROUGH, PolicyPointing


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def expand_asset(record, destination):
    """Retain the original bytes/hash; compression changes storage only."""
    original = destination / record['filename']
    if original.is_file() and digest(original) == record['sha256']:
        return original
    packed = MODEL_ROOT / 'lasco_calibration' / record['path']
    if not packed.is_file() or digest(packed) != record['compressed_sha256']:
        raise ValueError('Bundled LASCO calibration asset is missing or changed: ' + str(packed))
    destination.mkdir(parents=True, exist_ok=True)
    temporary = original.with_suffix(original.suffix + '.pending')
    try:
        with gzip.open(packed, 'rb') as source, temporary.open('wb') as target:
            shutil.copyfileobj(source, target)
        if temporary.stat().st_size != record['bytes'] or digest(temporary) != record['sha256']:
            raise ValueError('LASCO calibration asset failed its original checksum: ' + record['filename'])
        temporary.replace(original)
    finally:
        temporary.unlink(missing_ok=True)
    return original


@lru_cache(maxsize=1)
def calibration_assets():
    manifest = json.loads((MODEL_ROOT / 'lasco_calibration/manifest.json').read_text())
    records = manifest['assets']
    files = {key: expand_asset(record, CACHE_ROOT / 'lasco_calibration') for key, record in records.items()}
    maps = {}
    for key in ('C2_inverse_vignetting', 'C3_vignette', 'C3_pre_vignette', 'C3_ramp', 'C3_mask'):
        with fits.open(files[key], memmap=False) as hdus:
            maps[key] = hdus[0].data.copy()
    clock = LascoClock.from_file(files['TIME_DIFF'], records['TIME_DIFF']['sha256'])
    pointings = {}
    # End dates and long-bracket handling: see pointing_policy.
    for camera, key in [('C2', 'C2_median_stellar_pointing'), ('C3', 'C3_pointing')]:
        pointings[camera] = PolicyPointing.from_sav(files[key], records[key]['sha256'], camera,
                                                    ACCEPTED_THROUGH[camera])
    return dict(maps=maps, clock=clock, pointings=pointings,
                occulter_c2=files['occulter_center'].read_bytes(),
                occulter_c3=files['C3_occulter_center'].read_bytes())


def verify_checkpoint(path, camera):
    """Validate bundled checkpoints; explicitly selected custom files stay supported."""
    record = json.loads((MODEL_ROOT / 'manifest.json').read_text())['checkpoints'][camera]
    bundled = MODEL_ROOT.parent / record['path']
    actual = digest(path)
    if Path(path).resolve() == bundled.resolve() and actual != record['sha256']:
        raise ValueError('Bundled {} model failed its checksum: {}'.format(camera, path))
    return actual
