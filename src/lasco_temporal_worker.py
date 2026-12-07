"""Source-only LASCO inference from repository-owned code and model assets.

This file deliberately imports no CME-Forge or Qt modules. It never invokes training,
evaluation, or a study manifest; all acquisition and products stay in CME-Forge.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from time import time as now_seconds

import numpy as np


def utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc)


def stamp(value):
    return value.isoformat().replace('+00:00', 'Z')


def progress(message):
    print('PROGRESS ' + message, flush=True)


class MissingTable(Exception):
    """A daily exposure table that is not published (yet); treated like HTTP 404."""
    class response:
        status_code = 404


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def bracket(records, requested):
    """Inclusive anchors, using corrected exposure midpoints, earlier tie wins."""
    lower = [r for r in records if utc(r['time']) <= requested]
    upper = [r for r in records if utc(r['time']) >= requested]
    return (max(lower, key=lambda r: utc(r['time'])) if lower else None,
            min(upper, key=lambda r: utc(r['time'])) if upper else None)


def choose(records, requested, mode):
    lower, upper = bracket(records, requested)
    if mode == 'interpolated':
        if lower is None or upper is None:
            raise ValueError('Interpolation requires qualified exposures both before and after the requested UTC. No extrapolation was made.')
        return lower, upper
    candidates = [r for r in (lower, upper) if r is not None]
    selected = (lower if mode == 'lower' else upper if mode == 'upper' else
                min(candidates, key=lambda r: (abs((utc(r['time']) - requested).total_seconds()), utc(r['time'])))
                if candidates else None)
    if selected is None:
        raise ValueError('No qualified {} exposure within the six-hour search window.'.format(mode))
    return selected, selected


class Sources:
    def __init__(self, request):
        self.request = request
        self.cache = Path(request['cache'])
        self.unreachable = set()   # hosts that timed out are not retried in this run
        self.months = {}
        self.camera = request['camera']
        self.rejected = []
        from .lasco import calibration, normalization
        self.prep = calibration
        # Prepared exposures depend on the recipe and on the end-date/provisional policies.
        lasco = Path(self.prep.__file__).parent
        self.preparation_sha256 = hashlib.sha256(''.join(
            digest(lasco / name) for name in ('calibration.py', 'pointing_policy.py', 'provisional.py')).encode()).hexdigest()
        self.dataset = normalization
        # Daily corrections are observations retrieved into this app's cache;
        # no training database or external project's download cache is consulted.
        def table(camera, day):
            from .lasco.reference_math.lasco_calibration import parse_exposure_table
            date = datetime.fromisoformat(day)
            folder = 'https://soho.nascom.nasa.gov/solarsoft/soho/lasco/lasco/expfac/data/' + date.strftime('%y%m/')
            name = camera.lower() + '_expfactor_' + date.strftime('%y%m%d') + '.dat'
            # One cached month listing answers "not published yet" without probing each day.
            if folder not in self.months:
                try:
                    recent = (datetime.now() - date).days < 62
                    listing = self.fetch(folder, max_age=3600 if recent else None).read_text(errors='replace')
                    self.months[folder] = set(re.findall(r'c[23]_expfactor_\d{6}\.dat', listing))
                except Exception as error:
                    if getattr(getattr(error, 'response', None), 'status_code', None) != 404:
                        raise
                    self.months[folder] = set()
            if name not in self.months[folder]:
                raise MissingTable(folder + name)
            url = folder + name
            path = self.fetch(url, fits=False)
            return parse_exposure_table(path.read_bytes(), day), dict(path=str(path), sha256=digest(path), url=url)
        self.prep.table = table

    def fetch(self, url, fits=False, max_age=None):
        key = hashlib.sha256(url.encode()).hexdigest()
        path = self.cache / 'originals' / (key + ('.fts' if fits else '.txt'))
        if path.is_file() and (max_age is None or now_seconds() - path.stat().st_mtime < max_age):
            return path
        import requests
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.part')
        try:
            # Index pages are small: a server that cannot start one within 15 s is skipped.
            with requests.get(url, timeout=(8, 35) if fits else (8, 15), stream=True) as response:
                response.raise_for_status()
                size = 0
                with temporary.open('wb') as output:
                    for chunk in response.iter_content(256 * 1024):
                        size += len(chunk)
                        if size > (24 * 1024 * 1024 if fits else 4 * 1024 * 1024):
                            raise ValueError('Archive response exceeds the bounded single-file size.')
                        output.write(chunk)
            temporary.replace(path)
            return path
        finally:
            temporary.unlink(missing_ok=True)

    def prefetch(self, url):
        try:
            self.fetch(url, fits=True)
        except Exception:
            pass   # the sequential qualification reports any failure

    def candidates(self, when, pattern=None, folder=None):
        if pattern or folder:
            from astropy.io import fits
            path = Path((folder or pattern).format(time=when.replace(tzinfo=None))).expanduser()
            paths = sorted(path.rglob('*')) if path.is_dir() else [path]
            result = []
            for source in paths:
                if not source.is_file() or not source.name.lower().endswith(('.fits', '.fts', '.fit', '.fits.gz', '.fts.gz', '.fit.gz', '.fits.fz')):
                    continue
                try:
                    with fits.open(source, memmap=False) as hdus:
                        h = hdus[0].header
                        if h.get('DETECTOR') != self.camera:
                            continue
                        from .lasco.reference_math.imagery import observation_time
                        time = observation_time(h) + timedelta(seconds=float(h.get('EXPTIME', 0)) / 2)
                    result.append(dict(path=str(source.resolve()), time=stamp(time)))
                except Exception:
                    continue
            return result
        result = []
        errors = []
        dates = sorted({(when + timedelta(hours=offset)).strftime('%y%m%d') for offset in (-6, 0, 6)})
        # NRL answers in under a second; the NASA mirror of the same files can stall for minutes.
        routes = (('1', 'https://lasco-www.nrl.navy.mil/lz/level_1/'),
                  ('0.5', 'https://lasco-www.nrl.navy.mil/lz/level_05/'),
                  ('0.5', 'https://umbra.nascom.nasa.gov/pub/lasco_level05/'),
                  # Quicklook raw data, within hours of observation; see lasco.provisional.
                  ('quicklook', 'https://sohoftp.nascom.nasa.gov/qkl/lasco/quicklook/level_05/'))
        for date in dates:
            # Prefer published calibrated originals, with raw observations as
            # a separately qualified fallback through the pinned source recipe.
            # Raw definitive files come from either mirror; quicklook only when neither has the day.
            found, nrl_down = set(), False
            for level, root in routes:
                if level != '1' and ('0.5' in found or (level == 'quicklook' and found)):
                    continue
                host = root.split('/')[2]
                if host in self.unreachable:
                    continue
                # The NASA mirror holds NRL's files: ask it only when NRL itself cannot be reached.
                if host == 'umbra.nascom.nasa.gov' and not nrl_down:
                    continue
                base = root + date + '/' + self.camera.lower() + '/'
                try:
                    progress('Reading {} archive index for {} (level {})…'.format(self.camera, date, level))
                    # Indexes of recent days still grow; refresh them after 15 minutes.
                    recent = (datetime.now(timezone.utc) - datetime.strptime(date, '%y%m%d').replace(tzinfo=timezone.utc)).days < 30
                    body = self.fetch(base + 'img_hdr.txt', max_age=900 if recent else None).read_text(errors='replace')
                except Exception as error:
                    errors.append('{}: {}'.format(base, error))
                    self.rejected.append(dict(source=base + 'img_hdr.txt', reason=str(error)))
                    if getattr(error, 'response', None) is None:   # timeout/connection failure, not an HTTP status
                        self.unreachable.add(host)
                        nrl_down = nrl_down or (host == 'lasco-www.nrl.navy.mil' and level == '0.5')
                    continue
                found.add(level)
                for line in body.splitlines():
                    f = line.split()
                    if len(f) < 11 or f[3] != self.camera or not re.fullmatch(r'\d{8}\.fts', f[0]):
                        continue
                    if (f[9], f[10]) != (('Orange' if self.camera == 'C2' else 'Clear'), 'Clear'):
                        continue
                    try:
                        time = datetime.strptime(f[1] + 'T' + f[2], '%Y/%m/%dT%H:%M:%S').replace(tzinfo=timezone.utc)
                        time += timedelta(seconds=float(f[4]) / 2)
                    except ValueError:
                        continue
                    if abs((time - when).total_seconds()) <= 6 * 3600:
                        result.append(dict(url=base + f[0], time=stamp(time), level=level))
        if not result:
            raise ValueError('No archive candidates for {}. {}'.format(self.camera, '; '.join(errors[-2:])))
        return result

    def prepare(self, record):
        path = Path(record['path']) if record.get('path') else self.fetch(record['url'], fits=True)
        version = '{}:{}:{}'.format(path, path.stat().st_size, path.stat().st_mtime_ns)
        key = hashlib.sha256((version + ':polar-v1:' + self.preparation_sha256).encode()).hexdigest()
        product = self.cache / 'prepared' / (key + '.npz')
        if product.exists():
            with np.load(product, allow_pickle=False) as z:
                return dict(array=z['array'].copy(), valid=z['valid'].copy(), **json.loads(str(z['metadata'])))
        raw, header = self.prep.read_image(path)
        # Retain the trained recipe's detector, telemetry and calibration gates.
        kind = self.prep.gate(dict(camera=self.camera), header)
        value, valid, h, calibration = (self.prep.archive_native(raw, header) if kind == 'archive_Level1'
                                        else self.prep.calibrate_raw(raw, header))
        array, valid, geometry = self.prep.register(value, valid, h, self.camera)
        from .lasco.reference_math.imagery import observation_time
        time = observation_time(h) + timedelta(seconds=float(h['EXPTIME']) / 2)
        metadata = dict(time=stamp(time), path=str(path), url=record.get('url'),
                        sha256=digest(path), filename=str(header.get('FILENAME', path.name)),
                        calibration_kind=kind, calibration=calibration, geometry=geometry,
                        rsun_arcsec=float(h['RSUN']), exposure_seconds=float(h['EXPTIME']),
                        preparation_sha256=self.preparation_sha256)
        product.parent.mkdir(parents=True, exist_ok=True)
        temporary = product.with_suffix('.pending.npz')
        np.savez_compressed(temporary, array=array, valid=valid, metadata=np.array(json.dumps(metadata)))
        temporary.replace(product)
        return dict(array=array, valid=valid, **metadata)

    def around(self, when, pattern=None, folder=None, before=None):
        candidates = [r for r in self.candidates(when, pattern, folder)
                      if abs((utc(r['time']) - when).total_seconds()) <= 6 * 3600 + 600]
        # Archive and raw names can identify the same exposure at different
        # nominal clock times. Prefer its published calibration before trying
        # the raw fallback, regardless of which nominal time is closer.
        alternatives = {}
        for candidate in candidates:
            name = Path(candidate.get('url', candidate.get('path', str(candidate)))).name
            identity = name[2:] if re.fullmatch(r'\d{8}\.fts', name) else name
            alternatives.setdefault(identity, []).append(candidate)
        # Inspect the closest candidates on each side. Published clock corrections
        # can change which side an exposure belongs to; decide after calibration.
        nearby = sorted(alternatives.values(), key=lambda group: min(abs((utc(r['time']) - when).total_seconds()) for r in group))
        # Archive servers deliver one file at a time slowly but several in parallel quickly.
        # Download the likely candidates together; qualification below then reads the cache.
        first = [sorted(group, key=lambda r: r.get('level') != '1')[0] for group in nearby[:8]]
        urls = [r['url'] for r in first if r.get('url')]
        if len(urls) > 1:
            from concurrent.futures import ThreadPoolExecutor
            progress('Downloading {} {} exposures near {}…'.format(len(urls), self.camera, stamp(when)))
            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(lambda url: self.prefetch(url), urls))
        result, identities = [], set()
        for group in nearby[:20]:
            value = None
            for record in sorted(group, key=lambda r: r.get('level') != '1'):
                try:
                    progress('Qualifying {} exposure near {}…'.format(self.camera, record['time']))
                    value = self.prepare(record)
                    break
                except Exception as error:
                    self.rejected.append(dict(source=record.get('url', record.get('path')), reason=str(error)))
            if value is None:
                continue
            try:
                filename = value['filename']
                identity = filename[2:] if re.fullmatch(r'\d{8}\.fts', filename) else filename
                if identity in identities or (before and utc(value['time']) >= before):
                    continue
                identities.add(identity)
                result.append(value)
            except Exception as error:
                self.rejected.append(dict(source=record.get('url', record.get('path')), reason=str(error)))
                continue
            lo, hi = bracket(result, when)
            # At least two on each side handles raw/archive clock differences and
            # permits optional observed context strictly outside the input gap.
            if (sum(utc(r['time']) <= when for r in result) >= 2 and
                    sum(utc(r['time']) >= when for r in result) >= 2):
                # All uninspected nominal timestamps must be farther away than
                # the selected corrected bracket, allowing a ten-minute clock margin.
                if abs((utc(record['time']) - when).total_seconds()) > max(
                        abs((utc(lo['time']) - when).total_seconds()),
                        abs((utc(hi['time']) - when).total_seconds())) + 600:
                    break
        if not result:
            detail = '; '.join(r['reason'] for r in self.rejected[-3:])
            raise ValueError('No qualified calibrated {} exposures. {}'.format(self.camera, detail))
        return sorted(result, key=lambda r: utc(r['time']))


def lineage(frame):
    return {k: v for k, v in frame.items() if k not in ('array', 'valid')}


def predict(request, sources, left, right, reference, previous=None, following=None):
    import torch
    camera = request['camera']
    from .lasco.context_model import ContextTransport, source_safe_prediction
    from .lasco.assets import verify_checkpoint
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    base, base_valid = reference['array'], reference['valid']
    profile = sources.dataset.reference_profiles(base, base_valid)['scale_msb']
    gap = (utc(right['time']) - utc(left['time'])).total_seconds()
    alpha = (utc(request['time']) - utc(left['time'])).total_seconds() / gap
    if not 0 < alpha < 1:
        raise ValueError('Requested time must be strictly between actual corrected midpoints.')
    def normalized(frame):
        valid = frame['valid'] & base_valid
        data = np.where(valid, np.arcsinh((frame['array'] - base) / profile[:, None]) / np.arcsinh(10), 0)
        return torch.as_tensor(data[None, None].astype(np.float32), device=device), torch.as_tensor(valid[None, None].astype(np.float32), device=device)
    l, lm = normalized(left)
    r, rm = normalized(right)
    p, pm = normalized(previous or left)
    n, nm = normalized(following or right)
    if previous is None:
        pm = torch.zeros_like(pm)
    if following is None:
        nm = torch.zeros_like(nm)
    pd = (utc(left['time']) - utc(previous['time'])).total_seconds() / gap if previous else 0
    nd = (utc(following['time']) - utc(right['time'])).total_seconds() / gap if following else 0
    inputs = dict(left=l, right=r, left_valid=lm, right_valid=rm, previous=p, following=n,
                  previous_valid=pm, following_valid=nm, profile=profile,
                  alpha=torch.tensor([alpha], device=device, dtype=torch.float32),
                  context_time=torch.tensor([[np.log1p(gap / 720), pd, nd, previous is not None, following is not None]], device=device, dtype=torch.float32))
    progress('Running {} interpolation on {} (fraction {:.4f})…'.format(camera, device.upper(), alpha))
    net = ContextTransport(False)
    path = Path(request['checkpoint'])
    stat = path.stat()
    expected = request.get('checkpoint_version')
    if expected is not None and expected != [stat.st_size, stat.st_mtime_ns]:
        raise ValueError('Checkpoint changed while loading. Select Interpolated again to use the new weights.')
    checkpoint_hash = verify_checkpoint(path, camera)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    after = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Checkpoint changed during loading. Retry once training has saved the new file.')
    net.load_state_dict(checkpoint['model_state'], strict=True)
    net.to(device).eval()
    with torch.inference_mode():
        out = source_safe_prediction(net, inputs, symmetric=True)
    prediction = out['physical_msb'][0, 0].cpu().numpy()
    support = out['support'][0, 0].cpu().numpy() >= .99
    support &= np.isfinite(prediction)
    return prediction, support, dict(alpha=alpha, endpoint_gap_seconds=gap, device=device,
                                    checkpoint=request['checkpoint'], checkpoint_sha256=checkpoint_hash,
                                    architecture_source='src/lasco/context_model.py', architecture_sha256=digest(Path(__file__).parent / 'lasco/context_model.py'),
                                    normalization='reference_only_radial_asinh_v1', symmetric_inference=True)


def cartesian(array, valid, camera, size=512):
    """Sample the cylinder without wrapping radius or breaking the PA seam."""
    from scipy.ndimage import map_coordinates
    lo, hi = (2.2, 6.) if camera == 'C2' else (4.2, 30.)
    coordinates = (np.arange(size) + .5 - size / 2) * (2 * hi / size)
    x, y = np.meshgrid(coordinates, coordinates)
    radius = np.hypot(x, y)
    angle = np.mod(np.arctan2(-x, y), 2 * np.pi) * array.shape[1] / (2 * np.pi)
    radial = (radius - lo) * array.shape[0] / (hi - lo) - .5
    padded = np.pad(array, ((0, 0), (1, 1)), mode='wrap')
    mask = np.pad(valid.astype(float), ((0, 0), (1, 1)), mode='wrap')
    sampled = map_coordinates(padded, [radial, angle + 1], order=1, mode='constant', cval=0, prefilter=False)
    support = map_coordinates(mask, [radial, angle + 1], order=1, mode='constant', cval=0, prefilter=False) >= .999
    # The same fixed analysis field is used for observed and generated displays.
    inner, outer = (2.4, 5.8) if camera == 'C2' else (5., 28.)
    support &= (radius >= inner) & (radius <= outer) & np.isfinite(sampled)
    return np.where(support, sampled, 0).astype(np.float32), support


def run(request):
    sources = Sources(request)
    requested = utc(request['time'])
    records = sources.around(requested, request.get('image'), request.get('image_folder'))
    try:
        left, right = choose(records, requested, request['mode'])
    except ValueError as error:
        reasons = '; '.join(r['reason'] for r in sources.rejected[-3:])
        raise ValueError(str(error) + (' Recent source failures: ' + reasons if reasons else '')) from error
    exact = left is right or left['time'] == right['time']
    generated = request['mode'] == 'interpolated' and not exact
    previous = next((r for r in reversed(records) if utc(r['time']) < utc(left['time'])), None)
    following = next((r for r in records if utc(r['time']) > utc(right['time'])), None)
    reference = None
    if generated or request['background_mode'] != 'raw':
        background = utc(request['background_time']) if request.get('background_time') else requested - timedelta(minutes=60)
        # A single shared observed reference must precede both endpoints and
        # optional outside-gap context. Keep it outside the interpolation gap.
        first_source = utc((previous or left)['time'])
        background = min(background, first_source - timedelta(microseconds=1))
        progress('Loading shared {} background before {}…'.format(request['camera'], stamp(background)))
        references = sources.around(background, request.get('background_image'),
                                    request.get('background_folder') or request.get('image_folder'), before=first_source)
        reference = choose(references, background, 'lower')[0]
    details = {}
    if generated:
        physical, valid, details = predict(request, sources, left, right, reference, previous, following)
        if request['background_mode'] == 'raw':
            physical = physical + reference['array']
            valid &= reference['valid']
        display_time = request['time']
        alpha = details['alpha']
        rsun = (1 - alpha) * left['rsun_arcsec'] + alpha * right['rsun_arcsec']
    else:
        physical, valid = left['array'].copy(), left['valid'].copy()
        if reference is not None:
            physical -= reference['array']
            valid &= reference['valid']
        display_time, rsun = left['time'], left['rsun_arcsec']
    data, valid = cartesian(physical, valid, request['camera'])
    if not valid.any():
        raise ValueError('No supported pixels in the displayed LASCO field.')
    hi = 6. if request['camera'] == 'C2' else 30.
    # TAN pixel scale follows the same tangent-plane convention as training.
    scale = math.degrees(math.tan(math.radians(rsun / 3600))) * 3600 * (2 * hi / data.shape[0])
    header = dict(TELESCOP='SOHO', OBSRVTRY='SOHO', INSTRUME='LASCO', DETECTOR=request['camera'],
                  CTYPE1='HPLN-TAN', CTYPE2='HPLT-TAN', CUNIT1='arcsec', CUNIT2='arcsec',
                  CRPIX1=(data.shape[1] + 1) / 2, CRPIX2=(data.shape[0] + 1) / 2,
                  CRVAL1=0., CRVAL2=0., CDELT1=scale, CDELT2=scale, CROTA2=0.,
                  RSUN_OBS=rsun, BUNIT='MSB', **{'DATE-OBS': display_time},
                  EXPTIME=0. if generated else left['exposure_seconds'],
                  DGCSGEN=generated, DGCSMODE=request['mode'])
    provenance = dict(product_type='generated_temporal_interpolation' if generated else 'observed_calibrated_exposure',
                      is_observation=not generated, independent_physical_constraint=not generated,
                      image_mode=request['mode'], requested_time=request['time'],
                      observation_time=None if generated else display_time, display_time=display_time,
                      representation='radiance' if request['background_mode'] == 'raw' else 'base_difference',
                      source='LASCO calibrated FITS; ' + ('MODEL PREDICTION' if generated else 'observed exposure'),
                      lower=lineage(left), upper=lineage(right),
                      reference=lineage(reference) if reference else None,
                      reference_quiet_pre_eruption_verified=False,
                      reference_selection='latest qualified exposure at or before the requested reference, strictly before all model sources' if reference else None,
                      outside_gap_context=[lineage(r) for r in (previous, following) if r is not None] if generated else [],
                      background_time=reference['time'] if reference else None,
                      background_source=reference['path'] if reference else None,
                      supported_pixels=int(valid.sum()), support_pixels_total=int(valid.size),
                      support_rule='model donor support >=0.99; strict Cartesian donors; fixed camera analysis annulus',
                      source_rejections=sources.rejected, scientific_acceptance=False, **details)
    output = Path(request['output'])
    temporary = output.with_suffix('.pending.npz')
    np.savez_compressed(temporary, data=data, valid=valid, header=np.array(json.dumps(header)),
                        provenance=np.array(json.dumps(provenance)))
    temporary.replace(output)


if __name__ == '__main__':
    try:
        run(json.loads(Path(sys.argv[1]).read_text()))
    except Exception as error:
        print('ERROR ' + str(error), flush=True)
        sys.exit(1)
