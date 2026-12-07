"""Enhance the selected Science map with the full-field model, without importing PyTorch into the GUI.

The selected Science image (Helioviewer JPEG2000 or a local FITS override, as displayed) is
resampled onto the model's training science grid, enhanced in one model pass (src/fullfov_model.py)
and registered back onto the original Science pixels. Pixels outside the model's radius range
(COR1 1.40-5.15, COR2 2.5-17.5 Rsun) or the Science image's own support are left empty rather
than filled with unprocessed Science pixels, so the result never mixes model and raw pixels.
"""
from concurrent.futures import CancelledError
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from matplotlib import colors
from sunpy.map import Map

from .event_config import SCIENCE_ENHANCEMENT_VERSION
from .paths import CACHE_ROOT, PROJECT_ROOT, cor1_checkpoint, cor2_checkpoint


def display_profile(image, observation):
    """Snapshot the Science default stretch; appearance sliders are applied later."""
    pixels = np.ma.array(image.data, mask=image.mask if image.mask is not None else False)
    if observation.get('background_time') is not None:
        values = pixels.compressed()
        centre, span = float(values.mean()), float(4 * values.std())
        return dict(kind='linear', vmin=centre - span, vmax=centre + span)
    norm = deepcopy(image.plot_settings.get('norm') or colors.Normalize())
    norm.autoscale_None(pixels)
    profile = dict(kind='log' if isinstance(norm, colors.LogNorm) else 'linear',
                   vmin=float(norm.vmin), vmax=float(norm.vmax), clip=bool(norm.clip))
    stretch = getattr(norm, 'stretch', None)
    if stretch is not None:
        supported = {'LinearStretch', 'SqrtStretch', 'AsinhStretch', 'LogStretch', 'PowerStretch'}
        if type(stretch).__name__ not in supported:
            raise ValueError('Enhanced Science does not support this custom image stretch.')
        profile.update(kind='image', stretch=type(stretch).__name__)
        if hasattr(stretch, 'a'):
            profile['a'] = float(stretch.a)
    if not np.isfinite([profile['vmin'], profile['vmax']]).all():
        raise ValueError('The Science image does not have finite display limits.')
    return profile


def restore_display_norm(profile):
    limits = dict(vmin=profile['vmin'], vmax=profile['vmax'], clip=profile.get('clip', False))
    if profile['kind'] == 'image':
        from astropy.visualization import (ImageNormalize, LinearStretch, SqrtStretch,
                                            AsinhStretch, LogStretch, PowerStretch)
        registry = {cls.__name__: cls for cls in (LinearStretch, SqrtStretch, AsinhStretch, LogStretch, PowerStretch)}
        parameters = {'a': profile['a']} if 'a' in profile else {}
        return ImageNormalize(stretch=registry[profile['stretch']](**parameters), **limits)
    return (colors.LogNorm if profile['kind'] == 'log' else colors.Normalize)(**limits)


def input_identity(image, observation):
    data = np.asarray(image.data, dtype=np.float32)
    valid = np.isfinite(data)
    if image.mask is not None:
        valid &= ~np.asarray(image.mask, dtype=bool)
    header = json.dumps(dict(image.meta), sort_keys=True, default=str)
    identity = sha256()
    identity.update(str(data.shape).encode())
    identity.update(np.where(valid, data, 0).tobytes())
    identity.update(valid.tobytes())
    identity.update(header.encode())
    lineage = {key: observation.get(key) for key in ('source', 'background_source', 'background_time')}
    identity.update(json.dumps(lineage, sort_keys=True, default=str).encode())
    return identity.hexdigest(), data, valid, header


def load_enhanced_science(science, observation, view, progress, cancelled):
    """Return the model estimate on exactly the selected Science pixel grid."""
    if cancelled.is_set():
        raise CancelledError()
    identity, pixels, valid, header = input_identity(science, observation)
    checkpoint = (cor1_checkpoint if view.coronagraph == 'COR1' else cor2_checkpoint)(view.enhancement_model)
    if not checkpoint.is_file():
        raise ValueError('Cannot find the {} enhancement checkpoint at {}'.format(view.coronagraph, checkpoint))
    checkpoint_sha256 = sha256(checkpoint.read_bytes()).hexdigest()
    stat = checkpoint.stat()
    request = dict(version=SCIENCE_ENHANCEMENT_VERSION, camera=view.coronagraph, side=view.spacecraft[-1],
                   input_identity=identity, checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha256,
                   checkpoint_version=[stat.st_size, stat.st_mtime_ns],
                   science_wcs_header=dict(science.wcs.to_header(relax=True)))
    cache = CACHE_ROOT / 'science_enhancement'
    products = cache / 'products'
    products.mkdir(parents=True, exist_ok=True)
    key = sha256(json.dumps(request, sort_keys=True, default=str).encode()).hexdigest()
    output = products / (key + '.npz')
    if not output.is_file():
        progress('Enhancing the selected STEREO-{} {} Science image…'.format(request['side'], request['camera']))
        with tempfile.TemporaryDirectory(prefix='request-', dir=cache) as name:
            temporary = Path(name)
            source = temporary / 'science.npz'
            np.savez_compressed(source, data=pixels, valid=valid, header=header,
                                provenance=json.dumps(observation, default=str))
            config = temporary / 'request.json'
            config.write_text(json.dumps(dict(request, input=str(source),
                                              input_file_sha256=sha256(source.read_bytes()).hexdigest(),
                                              output=str(output)), default=str))
            log = temporary / 'worker.log'
            env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='2',
                       VECLIB_MAXIMUM_THREADS='2', TMPDIR=name, TEMP=name, TMP=name)
            with log.open('w') as stream:
                worker = subprocess.Popen([sys.executable, '-B', '-m', 'src.science_enhancement_worker', str(config)],
                                          cwd=PROJECT_ROOT, env=env, stdout=stream, stderr=stream)
                try:
                    while worker.poll() is None:
                        if cancelled.wait(.1):
                            raise CancelledError()
                    if worker.returncode:
                        lines = log.read_text(errors='replace').splitlines()
                        message = next((line[6:] for line in reversed(lines) if line.startswith('ERROR ')),
                                       '\n'.join(lines[-6:]))
                        raise ValueError('Cannot enhance {} Science: {}'.format(request['camera'], message))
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
    with np.load(output, allow_pickle=False) as stored:
        result = Map(stored['data'], json.loads(str(stored['header'])), mask=~stored['valid'])
        inference = json.loads(str(stored['provenance']))
    if inference['science_input_identity'] != identity or inference['checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('The cached science estimate does not match the selected Science image or model.')
    provenance = deepcopy(observation)
    provenance.update(inference)
    provenance.update(view=view.manifest(), science_source_observation=deepcopy(observation),
                      source='Enhanced Science from ' + str(observation.get('source', 'selected Science image')),
                      science_display_profile=display_profile(science, observation))
    return result, provenance
