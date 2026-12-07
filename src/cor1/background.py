"""SECCHI COR1 monthly-minimum background selection, as COR1_CALIBRATE applies it.

COR1_CALIBRATE (cor1_calibrate.pro, pinned in calibration_manifest.json) calls
SCC_GETBKGIMG(hdr, match=0) without /INTERPOLATE or /ROLL, then subtracts the background in
DN/s after exposure normalization and before the flat field and calibration factor:

* Polarizer images use mc1{A,B}_p000/p120/p240_YYMMDD.fts; onboard total brightness
  (POLAR 1001, not DOUBLE) uses _pTBr_.
* The file named for the image's DATE-AVG day is used when it exists. Otherwise days 1..30
  before and after are searched together, skipping days on or across a listed instrument
  event (repoint, dust event, exposure change). On the first offset with any file, the
  closer one by DATE-AVG is taken.
* A larger background is averaged down to the image size, scaled by 4^(IPSUM difference),
  and not subtracted when CCDSUM differs.

The event list follows scc_getbkgimg.pro revision 1.109 (2026-10-29). The background files are
from the SECCHI background archive at the STEREO Science Center.
"""
from datetime import date, datetime, timedelta, timezone
import io
import json
import re

import numpy as np
import requests
from astropy.io import fits

from ..cor2.archive import INDEX_LIMIT, digest, fetch, store, utc

SOURCE = 'scc_getbkgimg.pro,v 1.109 2026/10/29'
ROUTES = ('https://stereo-ssc.nascom.nasa.gov/data/ins_data/secchi_backgrounds',
          'https://stereo-ssc.nascom.nasa.gov/pub/ins_data/secchi_backgrounds')
FILE_LIMIT = 8_000_000
SEARCH_DAYS = 30
NAME = re.compile(r'mc1[AB]_p(?:000|120|240|TBr)_\d{6}\.fts')
_COMMON = {'A': ['2006-12-21T13:15', '2007-02-03T13:15', '2015-05-19', '2023-08-12'],
           'B': ['2007-02-03T18:20', '2007-02-21T20:00']}
_COR1 = {'A': ['2010-01-27T16:49', '2010-11-19T16:00', '2011-01-12T12:23', '2011-02-11T04:23', '2011-03-08T17',
               '2011-12-05T12:03', '2012-02-19T02:33', '2012-03-16', '2014-07-08', '2014-08-23T17', '2015-11-16',
               '2016-03-15', '2016-04-13T01:08', '2016-05-25T05:40:05', '2016-06-01T12', '2016-06-08',
               '2016-09-02T16:19', '2018-09-27T16:44', '2019-02-05T21:07', '2019-02-17T05:57', '2020-01-14T23:52',
               '2021-05-07T23:53', '2023-05-15T23', '2023-08-31T19:59', '2024-11-29T09:55', '2026-08-29T14:23',
               '2026-09-11T14:48', '2026-10-14T01:01'],
         'B': ['2009-01-30T16:20', '2010-03-24T01:17', '2011-03-11']}


def _instant(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


EVENTS = {side: sorted(_instant(t) for t in _COMMON[side] + _COR1[side] + ['2009-04-18T23:59:59'])
          for side in 'AB'}


def polarization(header):
    polar = float(header['POLAR'])
    if 0 <= polar < 361 and header.get('SEB_PROG') != 'DOUBLE':
        return 'p{:03d}'.format(int(round(polar)))
    if polar > 361 and header.get('SEB_PROG') != 'DOUBLE':
        return 'pTBr'
    raise ValueError('No COR1 monthly background for double-exposure total brightness.')


def bounds(side, instant):
    """Days strictly between the instrument events around this instant are searchable."""
    before = [e.date() for e in EVENTS[side] if e < instant]
    after = [e.date() for e in EVENTS[side] if e > instant]
    return (before[-1] if before else date.min), (after[0] if after else date.max)


def listing(side, month, cache):
    """Background file names for one month, cached (refreshed daily while the month may still change)."""
    path = cache / 'backgrounds' / side / f'{month}.json'
    if path.is_file():
        settled = (datetime.now(timezone.utc).date() - date(int(month[:4]), int(month[4:]), 1)).days > 120
        if settled or datetime.now(timezone.utc).timestamp() - path.stat().st_mtime < 86400:
            return json.loads(path.read_text())
    failures = []
    for route in ROUTES:
        url = f'{route}/{side.lower()}/monthly_min/{month}/'
        try:
            data = fetch(url, INDEX_LIMIT)
        except requests.HTTPError as error:
            if getattr(error.response, 'status_code', None) == 404:
                record = dict(url=url, names=[])
                store(path, json.dumps(record).encode())
                return record
            failures.append(str(error))
            continue
        except (requests.RequestException, OSError, ValueError) as error:
            failures.append(str(error))
            continue
        record = dict(url=url, names=sorted(set(NAME.findall(data.decode(errors='replace')))))
        store(path, json.dumps(record).encode())
        return record
    raise OSError('Cannot list COR1 monthly backgrounds for {}: {}'.format(month, ' | '.join(failures)))


def candidate(side, kind, day, cache):
    name = f'mc1{side}_{kind}_{day:%y%m%d}.fts'
    record = listing(side, f'{day:%Y%m}', cache)
    return dict(name=name, url=record['url'] + name) if name in record['names'] else None


def download(record, cache):
    path = cache / 'backgrounds' / 'files' / record['name']
    receipt = path.with_suffix('.json')
    if path.is_file() and receipt.is_file():
        audit = json.loads(receipt.read_text())
        payload = path.read_bytes()
        if digest(payload) == audit['sha256']:
            return payload, audit
    payload = fetch(record['url'], FILE_LIMIT)
    if len(payload) % 2880:
        raise ValueError('Incomplete COR1 background download: ' + record['name'])
    with fits.open(io.BytesIO(payload), memmap=False) as hdus:
        hdus.verify('exception')
        if hdus[0].data is None or hdus[0].data.ndim != 2:
            raise ValueError('Unexpected COR1 background image: ' + record['name'])
    audit = dict(record, sha256=digest(payload), bytes=len(payload))
    store(path, payload)
    store(receipt, json.dumps(audit).encode())
    return payload, audit


def midpoint(header):
    value = header.get('DATE-AVG') or header.get('DATE-OBS')
    return utc(value)


def select(header, side, cache):
    """The background file SCC_GETBKGIMG chooses for this image (without /INTERPOLATE)."""
    kind = polarization(header)
    instant = midpoint(header)
    today = instant.date()
    exact = candidate(side, kind, today, cache)
    if exact:
        return exact
    low, high = bounds(side, instant)
    for offset in range(1, SEARCH_DAYS + 1):
        found = []
        for day in (today - timedelta(days=offset), today + timedelta(days=offset)):
            if low < day < high:
                record = candidate(side, kind, day, cache)
                if record:
                    found.append(record)
        if len(found) == 2:
            times = []
            for record in found:
                payload, _ = download(record, cache)
                times.append(midpoint(fits.getheader(io.BytesIO(payload))))
            before, after = instant - times[0], times[1] - instant
            return found[1] if after < before else found[0]
        if found:
            return found[0]
    raise ValueError('No COR1 {} monthly background within {} days of {} (without crossing an instrument '
                     'event).'.format(kind, SEARCH_DAYS, instant.date().isoformat()))


def matched(header, side, cache):
    """(background in DN/s on the image grid, or None, and its lineage)."""
    record = select(header, side, cache)
    payload, audit = download(record, cache)
    data, bkg = fits.getdata(io.BytesIO(payload), header=True)
    lineage = dict(source=SOURCE, name=record['name'], url=record['url'], sha256=audit['sha256'],
                   date_avg=bkg.get('DATE-AVG') or bkg.get('DATE-OBS'))
    if bkg.get('CCDSUM') != header.get('CCDSUM'):
        return None, dict(lineage, subtracted=False, reason="CCDSUM values don't agree")
    if (bkg.get('R1COL'), bkg.get('R1ROW')) != (header.get('R1COL'), header.get('R1ROW')):
        raise ValueError('COR1 background {} has a different detector readout region.'.format(record['name']))
    width, size = int(header['NAXIS1']), data.shape[0]
    data = np.asarray(data, dtype=np.float32)
    if data.shape != (size, size) or size % width:
        raise ValueError('COR1 background {} cannot be reduced to {} pixels.'.format(record['name'], width))
    if size != width:
        k = size // width
        data = data.reshape(width, k, width, k).mean(axis=(1, 3), dtype=np.float32)
    scale = 4.**(header['IPSUM'] - bkg['IPSUM'])
    return data * np.float32(scale), dict(lineage, subtracted=True, reduction=size // width, ipsum_scale=scale)
