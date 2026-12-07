"""Offline checks of bundled COR1 calibration, full-field preparation, and full-field enhancement.

Run: python -m src.cor1.selftest
The fixtures (src/cor1/fixtures) contain raw beacon FITS, their SECCHI_PREP calibration, the
original 1.5-4 Rsun training preparation, and the bundled full-field model's CPU output.
No science frames, research directories, or network access are used.
`--regenerate` rewrites the full-field reference outputs (only after an intended model change).
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np
import torch
from astropy.wcs import WCS

from ..event_config import COR1_BEACON_VERSION
from ..paths import cor1_checkpoint
from .. import cor1_beacon_worker as worker
from ..cor2 import archive as transport
from . import archive
from .calibration import calibrate
from .network import seed_for

FIXTURES = Path(__file__).with_name('fixtures')


def check_calibration(f, side, identities, names, raw):
    headers = json.loads(str(f['wcs_headers_json']))
    errors = []
    for i, name in enumerate(names):
        assert sha256(raw[name]).hexdigest() == identities[i]
        image, wcs, _ = calibrate(raw[name], side)
        expected = f[f'expected_native_{i}']
        valid = np.isfinite(expected)
        assert np.array_equal(np.isfinite(image), valid), 'Calibrated detector support differs'
        error = float(np.sqrt(np.mean((image[valid] - expected[valid])**2)) / np.median(abs(expected[valid])))
        assert error < 2e-6, 'Native radiometry differs from SECCHI_PREP'
        errors.append(error)
        points = np.asarray([[32, 64], [64, 32], [64, 64], [96, 64], [64, 96]])
        difference = (wcs.all_pix2world(points, 0) - WCS(headers[i]).all_pix2world(points, 0) + 180) % 360 - 180
        assert np.abs(difference).max() * 3600 < .001, 'Native pointing differs'
    return max(errors)


def prepare(f, side, names, raw, cache):
    """Run the app's archive selection and full-field preparation against the fixture FITS only."""
    fallback_checks = dict(headers=0, downloads=0)

    def fetch(url, limit, *, prefix=False):
        parts = urlsplit(url)
        if parts.scheme != 'https' or parts.hostname not in ('secchi.nrl.navy.mil', 'stereo-ssc.nascom.nasa.gov', 'stereodata.nascom.nasa.gov'):
            raise AssertionError('Unexpected archive route')
        name = parts.path.rsplit('/', 1)[-1]
        if name:
            assert name in raw, 'Only fixture beacon observations may be downloaded'
            if parts.hostname == 'secchi.nrl.navy.mil':
                fallback_checks['headers'] += 1
                raise OSError('Simulated unavailable NRL FITS response')
            if not prefix and parts.hostname == 'stereo-ssc.nascom.nasa.gov':
                fallback_checks['downloads'] += 1
                raise OSError('Simulated unavailable primary full-file response')
            assert prefix or len(raw[name]) <= limit
            return raw[name][:limit]
        return ('<html>' + ''.join(f'<a href="{n}">{n}</a>' for n in names) + '</html>').encode()

    request = dict(version=COR1_BEACON_VERSION, side=side, time=str(f['current_mid']),
                   background_time=str(f['reference_mid']), mode='beacon')
    (cache / 'products').mkdir()
    beacon = cache / 'products/beacon.npz'
    with patch.object(archive, 'fetch', fetch), patch.object(transport, 'fetch', fetch):
        worker.prepare_beacon(request, beacon, cache)
    assert all(fallback_checks.values()), 'Official archive mirror fallback was not exercised'
    return request, beacon, fallback_checks


def check_core(beacon, f, identities):
    """The full-field product's central 128 px crop inside 1.5-4 Rsun is the original preparation."""
    with np.load(beacon, allow_pickle=False) as product:
        data, valid = product['data'], product['valid']
        lineage = json.loads(str(product['provenance']))
    offset = (data.shape[0] - 128) // 2
    crop, support = (v[offset:offset + 128, offset:offset + 128] for v in (data, valid))
    axis = (np.arange(128) - 63.5) * (8.4 / 128)
    radius = np.hypot(axis[:, None], axis[None, :])
    support = support & (radius >= 1.5) & (radius <= 4.)
    assert np.array_equal(support, f['beacon_valid']), 'Prepared base-difference support differs'
    scale = float(f['scale_msb'])
    error = float(np.sqrt(np.mean((crop[support] - f['beacon_msb'][support])**2)) / scale)
    assert error < 5e-4, 'Observed base difference differs from training preparation'
    assert np.isclose(lineage['beacon_scale_msb'], scale, rtol=1e-6), 'Contrast normalization differs'
    assert lineage['beacon_source_ids'] == identities
    assert lineage['is_observation'] and lineage['independent_physical_constraint']
    return data, valid, lineage, error


def run(regenerate=False):
    from ..fullfov_model import enhance_beacon, load
    torch.set_num_threads(4)
    checkpoint = cor1_checkpoint()
    model, meta = load(checkpoint, 'COR1', device='cpu')
    assert meta['bundled_checkpoint'], 'COR1 weights differ from the bundled full-field model card'
    manifest = json.loads((FIXTURES / 'manifest.json').read_text())
    results = []
    for case in manifest['cases']:
        path = FIXTURES / case['path']
        assert sha256(path.read_bytes()).hexdigest() == case['sha256'], 'Fixture checksum'
        with np.load(path, allow_pickle=False) as source:
            f = {k: source[k] for k in source.files}
        side, identities = str(f['spacecraft']), f['beacon_source_ids'].tolist()
        names = f['names'].tolist()
        raw = {name: f[f'raw_{i}'].tobytes() for i, name in enumerate(names)}
        native_error = check_calibration(f, side, identities, names, raw)
        with tempfile.TemporaryDirectory(prefix='cme-forge-cor1-check-') as tmp:
            cache = Path(tmp)
            request, beacon, fallback_checks = prepare(f, side, names, raw, cache)
            data, valid, lineage, preparation_error = check_core(beacon, f, identities)
            scale = lineage['beacon_scale_msb']
            seed = seed_for({'beacon_source_ids': identities})
            cpu = enhance_beacon(data, valid, scale, side, 'COR1', model, seed, 'cpu')
            if regenerate:
                # Drop the retired 1.5-4 Rsun model's arrays; keep raw FITS, calibration and preparation.
                f = {k: v for k, v in f.items()
                     if k not in ('expected_features', 'expected_anchor', 'expected_polar')}
                f.update(expected_enhanced=np.where(np.isfinite(cpu), cpu, 0).astype(np.float32),
                         expected_enhanced_valid=np.isfinite(cpu))
                with path.open('wb') as stream:
                    np.savez_compressed(stream, **f)
                case.update(sha256=sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
            expected, expected_valid = f['expected_enhanced'], f['expected_enhanced_valid']
            assert np.array_equal(np.isfinite(cpu), expected_valid), 'Enhanced support differs'
            cpu_error = float(np.sqrt(np.mean((cpu[expected_valid] - expected[expected_valid])**2)) / scale)
            assert cpu_error < 2e-4, 'CPU enhancement differs from the bundled full-field reference'
            # The app's worker path (device chosen automatically) on the same prepared beacon.
            enhanced = cache / 'products/enhanced.npz'
            stat = checkpoint.stat()
            request.update(mode='enhanced_beacon', checkpoint=str(checkpoint),
                           checkpoint_version=[stat.st_size, stat.st_mtime_ns])
            worker.enhance(request, beacon, enhanced)
            with np.load(enhanced, allow_pickle=False) as product:
                output, support = product['data'], product['valid']
                h, provenance = (json.loads(str(product[k])) for k in ('header', 'provenance'))
            assert output.shape == (640, 640) and support.any()
            assert provenance['cor1_source'] == 'enhanced_beacon' and not provenance['is_observation']
            assert not provenance['independent_physical_constraint']
            assert provenance['checkpoint_sha256'] == meta['checkpoint_sha256']
            assert h['CRPIX1'] == h['CRPIX2'] == 320.5 and h['DETECTOR'] == 'COR1'
            assert np.array_equal(support, expected_valid), 'Worker enhanced support differs'
            worker_error = float(np.sqrt(np.mean((output[support] - expected[support])**2)) / scale)
            assert worker_error < 5e-3, 'Worker enhancement differs from the bundled full-field reference'
        results.append(dict(case=case['name'], native_exposures=len(names), max_native_rms_fraction=native_error,
                            core_base_difference_rms_in_beacon_units=preparation_error,
                            cpu_enhancement_rms_in_beacon_units=cpu_error,
                            worker_enhancement_rms_in_beacon_units=worker_error, worker_device=provenance['device'],
                            archive_mirror_fallback_exercised=fallback_checks))
    if regenerate:
        manifest['purpose'] = ('Offline COR1 beacon calibration, full-field preparation and bundled full-field '
                               'model reference outputs')
        (FIXTURES / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dict(passed=True, checkpoint_sha256=meta['checkpoint_sha256'], regenerated=regenerate,
                network_required=False, science_inputs_required=False, cases=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--regenerate', action='store_true')
    args = parser.parse_args()
    result = run(args.regenerate)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
