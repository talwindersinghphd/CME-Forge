"""COR1 beacon (x7c1) and science (x4c1) catalogues using CME-Forge's bounded SECCHI transport."""
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
import re
from urllib.parse import unquote, urlsplit

import requests

from ..cor2.archive import (clock_from_name, digest, fetch, original as _original, read_header as _read_header,
                            store, utc, INDEX_LIMIT)

PRODUCT = re.compile(r'\d{8}_\d{6}_[a-z][47]c1[AB]\.fts', re.IGNORECASE)
SSC = 'https://stereo-ssc.nascom.nasa.gov'
SDAC = 'https://stereodata.nascom.nasa.gov'
NRL = 'https://secchi.nrl.navy.mil/postflight/cor1/L0'


def mirror_urls(name, urls):
    """Preserve filename identity across official header/download mirrors."""
    if not PRODUCT.fullmatch(name):
        raise ValueError('Expected a COR1 beacon or science FITS filename.')
    side, date = name[-5].upper(), name[:8]
    direction = {'A': 'ahead', 'B': 'behind'}[side]
    alternatives = list(urls)
    for tree in ('seq', 'img'):
        path = f'ins_data/secchi/L0/{side.lower()}/{tree}/cor1/{date}/{name}'
        alternatives.extend((f'{SSC}/pub/{path}', f'{SDAC}/data/{path}'))
        path = f'beacon/{direction}/secchi/{tree}/cor1/{date}/{name}'
        alternatives.extend((f'{SSC}/pub/{path}', f'{SSC}/data/{path}', f'{SDAC}/pub/{path}'))
    return list(dict.fromkeys(alternatives))


def read_header(name, urls, cache):
    return _read_header(name, mirror_urls(name, urls), cache)


def original(record, cache):
    failures = []
    for url in mirror_urls(record['name'], [record['url']]):
        try:
            return _original(dict(record, url=url), cache)
        except (requests.RequestException, OSError, ValueError) as error:
            failures.append(str(error))
    raise OSError('Cannot retrieve the verified COR1 FITS: ' + ' | '.join(failures[-3:]))


class BeaconLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            for key, value in attrs:
                if key == 'href' and value:
                    name = unquote(urlsplit(value).path.rsplit('/', 1)[-1])
                    if PRODUCT.fullmatch(name):
                        self.names.add(name)


def index(side, date, cache, *, tree='seq', beacon_only=False):
    direction = {'A': 'ahead', 'B': 'behind'}[side]
    stem = f'ins_data/secchi/L0/{side.lower()}/{tree}/cor1/{date}/'
    beacon = f'beacon/{direction}/secchi/{tree}/cor1/{date}/'
    routes = (f'{SSC}/pub/{beacon}', f'{SSC}/data/{beacon}', f'{SDAC}/pub/{beacon}') if beacon_only else (
        f'{NRL}/{side.lower()}/{tree}/{date}/', f'{SSC}/pub/{stem}', f'{SDAC}/data/{stem}')
    key = tree + ('_beacon' if beacon_only else '_l0_x4x7')   # earlier listings omitted x4c1 science
    path = cache / 'index' / side / date / f'{key}.json'
    if path.is_file() and (datetime.now(timezone.utc).timestamp() - path.stat().st_mtime < 900
                          or (datetime.now(timezone.utc) - clock_from_name(date + '_000000')).days > 3):
        return json.loads(path.read_text())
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
