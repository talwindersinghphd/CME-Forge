"""Bounded retrieval of STEREO COR2 total-brightness exposures (d7 beacon, d4 science) and their provenance."""
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urljoin, urlsplit

from astropy.io import fits
import requests

NRL = 'https://secchi.nrl.navy.mil/postflight/cor2/L0'
SSC = 'https://stereo-ssc.nascom.nasa.gov'
SDAC = 'https://stereodata.nascom.nasa.gov'
PRODUCT = re.compile(r'\d{8}_\d{6}_d[47]c2[AB]\.fts', re.IGNORECASE)
FILE_LIMIT = 20_000_000
INDEX_LIMIT = 1_000_000
HEADER_LIMIT = 65_536


def utc(value):
    stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def digest(data):
    return sha256(data).hexdigest()


def clock_from_name(name):
    return datetime.strptime(name[:15], '%Y%m%d_%H%M%S').replace(tzinfo=timezone.utc)


def midpoint(header):
    if header.get('DATE-AVG'):
        return utc(header['DATE-AVG'])
    start, end = utc(header['DATE-OBS']), utc(header['DATE-END'])
    return start + (end - start) / 2


class BeaconLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            for key, value in attrs:
                if key == 'href' and value:
                    name = urlsplit(value).path.rsplit('/', 1)[-1]
                    if PRODUCT.fullmatch(name):
                        self.names.add(name)


def fetch(url, limit, *, prefix=False):
    headers = {'Range': f'bytes=0-{limit - 1}'} if prefix else {}
    deadline = monotonic() + (90 if limit == FILE_LIMIT else 22)
    for _ in range(5):
        if urlsplit(url).scheme != 'https':
            raise OSError('COR2 archives require HTTPS.')
        with requests.get(url, headers=headers, stream=True, timeout=(4, 12),
                          allow_redirects=False) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers['Location'])
                continue
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(16384):
                if monotonic() > deadline:
                    raise OSError('The COR2 archive download timed out.')
                data.extend(chunk)
                if len(data) >= limit and prefix:
                    return bytes(data[:limit])
                if len(data) > limit:
                    raise ValueError(f'COR2 archive response exceeds {limit} bytes.')
            return bytes(data)
    raise OSError('Too many COR2 archive redirects.')


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_bytes(data)
        pending.replace(path)


def index(side, date, cache, *, beacon_only=False):
    direction = {'A': 'ahead', 'B': 'behind'}[side]
    stem = f'ins_data/secchi/L0/{side.lower()}/img/cor2/{date}/'
    beacon_stem = f'beacon/{direction}/secchi/img/cor2/{date}/'
    routes = (f'{SSC}/data/{beacon_stem}', f'{SDAC}/pub/{beacon_stem}') if beacon_only else (
        f'{NRL}/{side.lower()}/img/{date}/', f'{SSC}/pub/{stem}', f'{SDAC}/data/{stem}')
    key = 'beacon' if beacon_only else 'l0-d4d7'   # listings cached before d4 science was indexed lack it
    path = cache / 'index' / side / date / f'{key}.json'
    if path.is_file():
        record = json.loads(path.read_text())
        # Current-day and recently updated archive listings can gain exposures.
        if (datetime.now(timezone.utc).timestamp() - path.stat().st_mtime < 900
                or (datetime.now(timezone.utc) - clock_from_name(date + '_000000')).days > 3):
            return record
    for url in routes:
        try:
            data = fetch(url, INDEX_LIMIT)
            parser = BeaconLinks()
            parser.feed(data.decode(errors='replace'))
            if not parser.names:
                continue
        except (requests.RequestException, OSError, ValueError):
            continue
        record = dict(url=url, names=sorted(parser.names), sha256=digest(data))
        store(path, json.dumps(record).encode())
        return record
    return dict(url=None, names=[])


def read_header(name, urls, cache):
    key = digest('\n'.join(urls).encode())[:20]
    path = cache / 'headers' / f'{name}.{key}.json'
    if path.is_file():
        return json.loads(path.read_text())
    for url in urls:
        try:
            header = fits.Header.fromfile(io.BytesIO(fetch(url, HEADER_LIMIT, prefix=True)))
            timestamp = midpoint(header).isoformat()
        except (requests.RequestException, OSError, ValueError, KeyError, fits.verify.VerifyError):
            continue
        metadata = {card.keyword: card.value for card in header.cards
                    if card.keyword not in ('HISTORY', 'COMMENT', '')
                    and isinstance(card.value, (str, int, float))}
        record = dict(name=name, url=url, metadata=metadata, mid_utc=timestamp,
                      header_sha256=digest(header.tostring().encode('ascii')))
        store(path, json.dumps(record).encode())
        return record
    return None


def original(record, cache):
    name = record['name']
    path = cache / 'raw' / name[-5] / name[:8] / f'{name}.{record["header_sha256"][:16]}.gz'
    receipt = path.with_suffix('.json')
    if receipt.is_file() and path.is_file():
        try:
            audit = json.loads(receipt.read_text())
            with gzip.open(path, 'rb') as stream:
                data = stream.read(FILE_LIMIT + 1)
            if len(data) <= FILE_LIMIT and digest(data) == audit.get('sha256'):
                return data, {**record, **audit}
        except (OSError, EOFError, ValueError):
            pass  # Recover a damaged local copy from the archive.
    if shutil.disk_usage(cache).free < 2 * FILE_LIMIT:
        raise OSError('Insufficient local space for the COR2 download and calibration.')
    data = fetch(record['url'], FILE_LIMIT)
    with fits.open(io.BytesIO(data), memmap=False) as hdus:
        hdus.verify('exception')
        hdu = hdus[0]
        header_sha = digest(hdu.header.tostring().encode('ascii'))
        if header_sha != record['header_sha256']:
            raise ValueError(f'COR2 FITS differs from the archived header for {name}.')
        if hdu.data is None or hdu.data.shape != (hdu.header['NAXIS2'], hdu.header['NAXIS1']):
            raise ValueError(f'Unexpected FITS image shape for {name}.')
        for key, verify in (('CHECKSUM', hdu.verify_checksum), ('DATASUM', hdu.verify_datasum)):
            if key in hdu.header and verify() != 1:
                raise ValueError(f'COR2 FITS {key} check failed for {name}.')
    if len(data) % 2880:
        raise ValueError(f'Incomplete COR2 FITS download for {name}.')
    audit = dict(sha256=digest(data), path=str(path), bytes=len(data))
    store(path, gzip.compress(data, compresslevel=4, mtime=0))
    store(receipt, json.dumps(audit).encode())
    return data, {**record, **audit}
