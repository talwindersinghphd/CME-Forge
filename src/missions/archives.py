"""Public-archive catalogues and cached downloads for the mission instruments.

Sources (all HTTPS, no login):
  WISPR       NRL release tree      https://wispr.nrl.navy.mil/data/rel/fits/{L3/orbitNN|L2}/YYYYMMDD/
  Metis/SoloHI ESA SOAR TAP + data  https://soar.esac.esa.int/soar-sl-tap/
  ASPIICS     ROB P3SC PostgREST    https://p3sc.oma.be/api/L3 and /datarepfiles/L3/<version>/<name>
  STEREO HI   STEREO Science Center https://stereo-ssc.nascom.nasa.gov/data/ins_data/secchi/secchi_hi/L2/

Day listings are cached under data/cache/missions. Listings for days more than three days old
are kept; recent ones are refreshed after 15 minutes. Downloaded FITS files are kept by name.
"""
from concurrent.futures import CancelledError
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlencode, urljoin, urlsplit

import requests

from ..paths import CACHE_ROOT

CACHE = CACHE_ROOT / 'missions'
USER_AGENT = {'User-Agent': 'CME-Forge archive client'}
INDEX_LIMIT = 8_000_000
FILE_LIMIT = 120_000_000

WISPR = 'https://wispr.nrl.navy.mil/data/rel/fits/'
SOAR_TAP = 'https://soar.esac.esa.int/soar-sl-tap/tap/sync'
SOAR_DATA = 'https://soar.esac.esa.int/soar-sl-tap/data?retrieval_type=PRODUCT&data_item_id={}&product_type=SCIENCE'
P3SC_API = 'https://p3sc.oma.be/api/'
P3SC_FILES = 'https://p3sc.oma.be/datarepfiles/'
SSC_HI = 'https://stereo-ssc.nascom.nasa.gov/data/ins_data/secchi/secchi_hi/L2/'


@dataclass(frozen=True)
class Candidate:
    """One archived exposure. ``time`` is naive UTC from the archive listing."""
    name: str
    url: str
    time: datetime
    level: str = ''
    tile: str = None

    def record(self):
        return dict(name=self.name, url=self.url, time=self.time.isoformat() + 'Z', level=self.level,
                    **({'tile': self.tile} if self.tile else {}))


def _check(cancelled):
    if cancelled is not None and cancelled.is_set():
        raise CancelledError()


def fetch(url, limit, cancelled=None, timeout=(10, 90), params=None):
    """GET a bounded HTTPS response, following redirects only to HTTPS."""
    for _ in range(5):
        if urlsplit(url).scheme != 'https':
            raise OSError('Archive downloads require HTTPS: ' + url)
        with requests.get(url, params=params, headers=USER_AGENT, stream=True, timeout=timeout,
                          allow_redirects=False) as response:
            if response.is_redirect:
                url, params = urljoin(url, response.headers['Location']), None
                continue
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(65536):
                _check(cancelled)
                data.extend(chunk)
                if len(data) > limit:
                    raise ValueError(f'Archive response exceeds {limit} bytes: {url}')
            return bytes(data)
    raise OSError('Too many archive redirects: ' + url)


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_bytes(data)
        pending.replace(path)


def _fresh(path, day):
    """A cached listing stays valid forever for settled days, 15 min for recent ones."""
    if not path.is_file():
        return False
    age = time.time() - path.stat().st_mtime
    settled = (datetime.now(timezone.utc).replace(tzinfo=None) - day).days > 3
    return settled or age < 900


def cached_listing(key, day, build, cancelled=None):
    path = CACHE / 'index' / (key + '.json')
    if _fresh(path, day):
        return json.loads(path.read_text())
    _check(cancelled)
    result = build()
    store(path, json.dumps(result).encode())
    return result


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.extend(value for key, value in attrs if key == 'href' and value)


def directory(url, cancelled=None):
    """Names in an Apache-style directory listing; an absent directory is empty."""
    try:
        data = fetch(url, INDEX_LIMIT, cancelled)
    except requests.HTTPError as error:
        if error.response is not None and error.response.status_code == 404:
            return []
        raise
    parser = _Links()
    parser.feed(data.decode(errors='replace'))
    return [urlsplit(link).path.rstrip('/').rsplit('/', 1)[-1] for link in parser.links
            if not link.startswith('?')]


def days_between(start, end):
    day = datetime(start.year, start.month, start.day)
    while day <= end:
        yield day
        day += timedelta(days=1)


# --------------------------------------------------------------------------------- WISPR
# The four-digit suffix is an image-type code whose first digit is the camera (1 inner, 2 outer),
# e.g. _1211/_2222 in 2024 and _1221/_2302 in 2026.
_WISPR_NAME = re.compile(r'psp_(L[23])_wispr_(\d{8}T\d{6})_V(\d+)_([12])\d{3}\.fits$')


def _wispr_orbits(cancelled):
    def build():
        names = directory(WISPR + 'L3/', cancelled)
        return sorted(n for n in names if re.fullmatch(r'orbit\d+', n))
    return cached_listing('wispr/L3_orbits', datetime.now(timezone.utc).replace(tzinfo=None), build, cancelled)


def _wispr_orbit_days(orbit, latest, cancelled):
    # Recent orbits gain days while data are released; older ones are settled.
    day = datetime.now(timezone.utc).replace(tzinfo=None) if latest else datetime(2000, 1, 1)
    return cached_listing(f'wispr/L3_{orbit}', day, lambda: sorted(
        n for n in directory(WISPR + f'L3/{orbit}/', cancelled) if re.fullmatch(r'\d{8}', n)), cancelled)


def wispr_l3_orbit(day, cancelled=None):
    """Binary-search the L3 orbit folders for the one holding this date (orbits are chronological)."""
    orbits = sorted(_wispr_orbits(cancelled), key=lambda n: int(n[5:]))
    stamp = day.strftime('%Y%m%d')
    low, high = 0, len(orbits) - 1
    while low <= high:
        middle = (low + high) // 2
        days = _wispr_orbit_days(orbits[middle], middle >= len(orbits) - 2, cancelled)
        if not days:
            # An empty (e.g. ratio) folder gives no ordering information; scan linearly.
            for orbit in orbits:
                if stamp in _wispr_orbit_days(orbit, orbit in orbits[-2:], cancelled):
                    return orbit
            return None
        if stamp < days[0]:
            high = middle - 1
        elif stamp > days[-1]:
            low = middle + 1
        else:
            return orbits[middle] if stamp in days else None
    return None


def _wispr_day(level, day, camera, cancelled):
    if level == 'L3':
        orbit = wispr_l3_orbit(day, cancelled)
        if orbit is None:
            return []
        base = WISPR + f'L3/{orbit}/{day:%Y%m%d}/'
    else:
        base = WISPR + f'L2/{day:%Y%m%d}/'
    # Listings are cached unfiltered so a changed name pattern never hides cached files.
    names = cached_listing(f'wispr/{level}_{day:%Y%m%d}', day,
                           lambda: sorted(n for n in directory(base, cancelled) if n.endswith('.fits')), cancelled)
    best = {}
    for name in names:
        match = _WISPR_NAME.match(name)
        if match is None or match.group(4) != camera:
            continue
        clock = datetime.strptime(match.group(2), '%Y%m%dT%H%M%S')
        version = int(match.group(3))
        if clock not in best or version > best[clock][0]:
            best[clock] = version, Candidate(name, base + name, clock, level)
    return [item for _, item in best.values()]


def wispr(camera, start, end, cancelled=None, level=None):
    """L3 when released for the target date, otherwise L2. ``level`` pins the level."""
    levels = (level,) if level else ('L3', 'L2')
    for choice in levels:
        found = [c for day in days_between(start, end) for c in _wispr_day(choice, day, camera, cancelled)
                 if start <= c.time <= end]
        if found:
            return sorted(found, key=lambda c: c.time)
    return []


# --------------------------------------------------------------------------------- SOAR
_SOAR_VERSION = re.compile(r'_V(\d+)', re.IGNORECASE)


def _soar_day(descriptor, day, cancelled):
    def build():
        query = ("SELECT data_item_id, filename, begin_time FROM v_sc_data_item WHERE level='L2' AND "
                 f"descriptor='{descriptor}' AND begin_time >= '{day:%Y-%m-%d} 00:00:00' AND "
                 f"begin_time < '{day + timedelta(days=1):%Y-%m-%d} 00:00:00' ORDER BY begin_time")
        text = fetch(SOAR_TAP, INDEX_LIMIT, cancelled, params=dict(
            REQUEST='doQuery', LANG='ADQL', FORMAT='json', QUERY=query)).decode()
        table = json.loads(text)
        columns = [c['name'] for c in table['metadata']]
        return [dict(zip(columns, row)) for row in table['data']]
    return cached_listing(f'soar/{descriptor}_{day:%Y%m%d}', day, build, cancelled)


def soar(descriptor, start, end, cancelled=None, tile=None):
    if not re.fullmatch(r'[a-z0-9-]+', descriptor):
        raise ValueError('Unexpected SOAR descriptor: ' + descriptor)
    best = {}
    for day in days_between(start, end):
        for row in _soar_day(descriptor, day, cancelled):
            clock = datetime.fromisoformat(str(row['begin_time'])[:19])
            if not start <= clock <= end:
                continue
            version = _SOAR_VERSION.search(row['filename'])
            version = int(version.group(1)) if version else 0
            if clock not in best or version > best[clock][0]:
                best[clock] = version, Candidate(row['filename'], SOAR_DATA.format(row['data_item_id']),
                                                 clock, 'L2', tile)
    return sorted((item for _, item in best.values()), key=lambda c: c.time)


# --------------------------------------------------------------------------------- Proba-3
def _version_number(text):
    digits = re.sub(r'\D', '', str(text))
    return int(digits) if digits else 0


def _p3sc_day(product, day, cancelled):
    def build():
        query = [('select', 'name,version,subdir,DATE-OBS'), ('name', f'like.aspiics_{product}_l3*'),
                 ('DATE-OBS', f'gte.{day:%Y-%m-%d}T00:00:00'),
                 ('DATE-OBS', f'lt.{day + timedelta(days=1):%Y-%m-%d}T00:00:00'),
                 ('order', 'DATE-OBS.asc'), ('limit', '10000')]
        return json.loads(fetch(P3SC_API + 'L3?' + urlencode(query), INDEX_LIMIT, cancelled).decode())
    return cached_listing(f'p3sc/{product}_{day:%Y%m%d}', day, build, cancelled)


def p3sc(product, start, end, cancelled=None):
    best = {}
    for day in days_between(start, end):
        for row in _p3sc_day(product, day, cancelled):
            clock = datetime.fromisoformat(row['DATE-OBS'][:19])
            if not start <= clock <= end:
                continue
            version = _version_number(row['version'])
            path = '/'.join(part for part in ('L3', row['version'], row.get('subdir'), row['name']) if part)
            if clock not in best or version > best[clock][0]:
                best[clock] = version, Candidate(row['name'], P3SC_FILES + path, clock, 'L3')
    return sorted((item for _, item in best.values()), key=lambda c: c.time)


# --------------------------------------------------------------------------------- STEREO HI
# Background-subtracted (Buffinton/RAL "br") products in mean solar brightness ("2b..."),
# preferring the shortest running window, i.e. the least smoothed background.
_HI_NAME = re.compile(r'(\d{8}_\d{6})_2b(h[12])([AB])_br(\d\d)\.fts$')


def stereo_hi(side, camera, start, end, cancelled=None):
    folder = {'hi_1': 'h1', 'hi_2': 'h2'}[camera]
    best = {}
    for day in days_between(start, end):
        base = SSC_HI + f'{side.lower()}/img/{camera}/{day:%Y%m%d}/'
        names = cached_listing(f'stereo_hi/{side}_{camera}_{day:%Y%m%d}', day,
                               lambda: sorted(n for n in directory(base, cancelled) if n.endswith('.fts')), cancelled)
        for name in names:
            match = _HI_NAME.match(name)
            if match is None or match.group(2) != folder or match.group(3) != side.upper():
                continue
            clock = datetime.strptime(match.group(1), '%Y%m%d_%H%M%S')
            window = int(match.group(4))
            if start <= clock <= end and (clock not in best or window < best[clock][0]):
                best[clock] = window, Candidate(name, base + name, clock, 'L2 br%02d' % window)
    return sorted((item for _, item in best.values()), key=lambda c: c.time)


# --------------------------------------------------------------------------------- download
def download(candidate, source, cancelled=None, progress=None):
    """Return the cached local copy, downloading it once. Files are checked as FITS."""
    path = CACHE / 'files' / source / candidate.time.strftime('%Y%m%d') / candidate.name
    if path.is_file() and path.stat().st_size > 2880:
        return path
    if progress is not None:
        progress(f'Downloading {candidate.name}')
    data = fetch(candidate.url, FILE_LIMIT, cancelled, timeout=(10, 180))
    if not complete_fits(data):
        raise ValueError(f'The archive returned an incomplete or non-FITS file for {candidate.name}. Try again.')
    store(path, data)
    return path


def complete_fits(data):
    """True when every HDU's data is present, so an interrupted transfer is never cached."""
    import io
    from astropy.io import fits
    if not data.startswith(b'SIMPLE  =') and not data.startswith(b'\x1f\x8b'):
        return False
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with fits.open(io.BytesIO(data), memmap=False) as hdus:
                for hdu in hdus:
                    if hdu.header.get('NAXIS', 0) and hdu.data is None:
                        return False
    except (OSError, ValueError, TypeError, EOFError):
        return False
    return True
