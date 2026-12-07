"""Observation loading and per-frame caches for arbitrary view lists."""
import json
from copy import deepcopy
from pathlib import Path
import threading
from contextlib import ExitStack
from dataclasses import replace
from concurrent.futures import CancelledError
from hashlib import sha256
from zipfile import BadZipFile

import numpy as np
from PyQt5 import QtCore
from sunpy.map import Map

from . import gui
from .distance_metric import ProjectedDistance
from .event_config import (LASCO_TIME_CONVENTION, frame_fingerprint, frame_folder, is_composite, is_lasco_family,
                           is_stereo_cor, is_stereo_cor1, is_stereo_cor2,
                           legacy_frame_folder, parse_views, utc_datetime, utc_string)
from .example import bundled_background_times, bundled_maps, matches_bundled
from .paths import PROJECT_ROOT
from .local_fits import closest_exposure, exposure_map
from .missions import is_mission_view


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError('Unsupported image metadata type: ' + type(value).__name__)


def local_path(pattern, date):
    path = Path(pattern.format(time=date)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def raw_image(view, date, background=False):
    return _raw_image_and_source(view, date, background=background)[0]


HELIOVIEWER_MAX_HOURS = 6.


def _raw_image_and_source(view, date, background=False, before=None, progress=None, cancelled=None):
    if background and (view.background_image or view.background_folder):
        pattern, folder = view.background_image, view.background_folder
    else:
        pattern, folder = view.image, view.image_folder
    path = local_path(folder or pattern, date) if folder or pattern else None
    if folder or (path is not None and path.is_dir()):
        exposure = closest_exposure(path, view, date, before=before, progress=progress, cancelled=cancelled)
        if progress is not None:
            progress('Selected {}: {} at {} UTC'.format(view.label, Path(exposure.path).name, exposure.utc))
        source = exposure.path + (' [HDU {}]'.format(exposure.hdu) if exposure.hdu else '')
        return exposure_map(exposure), source
    if path is not None:
        if not path.is_file():
            raise ValueError('Image file does not exist: ' + str(path))
        if path.suffix.lower() in ('.jp2', '.j2k', '.jpx'):
            from .image_runtime import prepare_jpeg2000
            prepare_jpeg2000()
        return Map(str(path)), str(path)
    observatory = 'STEREO_A' if view.spacecraft in ('STA', 'HISTA') else 'STEREO_B'
    if view.coronagraph == 'HI':
        return Map(gui.download_HI(date, observatory, include_background=False)), 'downloaded observation'
    if view.coronagraph == 'COR2beacon':
        return Map(gui.download_Cor2_beacon(date, observatory, include_background=False)), 'downloaded observation'
    instrument = 'LASCO' if view.spacecraft == 'SOHO' else 'SECCHI'
    image = gui.download_helioviewer(date, 'SOHO' if view.spacecraft == 'SOHO' else observatory,
                                     instrument, view.coronagraph)
    hours = abs((image.date.to_datetime().replace(tzinfo=None) - date.replace(tzinfo=None)).total_seconds()) / 3600
    if hours > HELIOVIEWER_MAX_HOURS:
        raise ValueError('Helioviewer has no {} image near {} UTC; its closest is {} UTC, {:.1f} h away'.format(
            view.label, date.strftime('%Y-%m-%d %H:%M'), image.date.isot[:16], hours))
    return image, 'downloaded observation'


def direct_cor_science(view):
    """STEREO COR1/COR2 Science without local files comes from the STEREO archives, not Helioviewer."""
    return (is_stereo_cor(view.spacecraft, view.coronagraph) and view.image_mode == 'nearest'
            and not (view.image or view.image_folder or view.background_image or view.background_folder))


def observation_timing(frame, view, image, background_time, maximum, provenance=None):
    """Record signed time offsets; the selected limit warns without rejecting images.

    A merged view reports its worst camera: the largest offsets, and a warning if either warns.
    """
    components = (provenance or {}).get('components')
    if components:
        parts = [_timing(frame, replace(view, coronagraph=part['camera'], top_camera=None),
                         utc_datetime(part.get('image_time') or part['observation_time']),
                         part.get('background_time'), maximum, part)
                 for part in components]
        return _worst_timing(parts)
    return _timing(frame, view, image.date.to_datetime(), background_time, maximum, provenance)


def _worst_timing(parts):
    def largest(key):
        values = [part[key] for part in parts if part[key] is not None]
        return max(values, key=abs) if values else None
    result = dict(parts[0])
    for key in ('time_offset_minutes', 'interpolation_max_endpoint_offset_minutes', 'background_time_offset_minutes'):
        result[key] = largest(key)
    for key in ('outside_time_limit', 'interpolation_outside_time_limit', 'background_outside_time_limit'):
        result[key] = any(part[key] for part in parts)
    result['interpolation_endpoint_offsets_minutes'] = [value for part in parts
                                                         for value in part['interpolation_endpoint_offsets_minutes']]
    result['requested_background_time'] = next((part['requested_background_time'] for part in parts
                                                 if part['requested_background_time']), None)
    return result


def _timing(frame, view, date, background_time, maximum, provenance=None):
    offset = (date - frame.time).total_seconds() / 60.
    requested_background = frame.background.date_for(frame.time, view)
    if (requested_background is None and provenance and provenance.get('requested_background_time')
            and (provenance.get('cor2_source') or provenance.get('cor1_source'))):
        requested_background = utc_datetime(provenance['requested_background_time'])
    background_offset = ((utc_datetime(background_time) - requested_background).total_seconds() / 60.
                         if background_time is not None and requested_background is not None else None)
    generated_interpolation = (view.spacecraft == 'SOHO' and view.coronagraph in ('C2', 'C3')
                               and provenance and provenance.get('is_observation') is False)
    endpoints = [(utc_datetime(provenance[key]['time']) - frame.time).total_seconds() / 60.
                 for key in ('lower', 'upper')] if generated_interpolation else []
    endpoint_offset = max(map(abs, endpoints)) if endpoints else None
    return dict(time_offset_minutes=offset, time_limit_minutes=maximum,
                outside_time_limit=maximum is not None and abs(offset) > maximum,
                interpolation_endpoint_offsets_minutes=endpoints,
                interpolation_max_endpoint_offset_minutes=endpoint_offset,
                interpolation_outside_time_limit=endpoint_offset is not None and maximum is not None and endpoint_offset > maximum,
                requested_background_time=utc_string(requested_background) if requested_background is not None else None,
                background_time_offset_minutes=background_offset,
                background_outside_time_limit=background_offset is not None and maximum is not None and abs(background_offset) > maximum)


def _cache_path(event, frame, single_view):
    folder = frame_folder(event, frame)
    if single_view:
        if len(frame.views) != 1:
            raise ValueError('A single-view image request must contain one observation view.')
        root = event.output_directory / 'frames' / frame.key
        version = folder.relative_to(root)
        key = sha256(f'{version}:{frame_fingerprint(frame)}'.encode()).hexdigest()
        folder = root / 'view_cache' / key
    return folder / 'images.npz'


def _cached_map(cache, index):
    suffix = str(index)
    key = 'mask_' + suffix
    return Map(cache['data_' + suffix], json.loads(str(cache['metadata_' + suffix])),
               mask=cache[key] if key in cache else None)


def _saved_stereo_science(event, frame, view):
    """Find the same Science view in a saved snapshot of this time and background."""
    root = event.output_directory / 'frames' / frame.key
    candidates = [frame_folder(event, saved) / 'images.npz'
                  for saved in event.frames if saved.time == frame.time]
    candidates.append(root / 'images.npz')
    candidates.extend(sorted(root.glob('image_variants/*/images.npz')))
    candidates.extend(sorted(root.glob('view_cache/*/images.npz')))
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as cache:
                observations = json.loads(str(cache['observations']))
                views = parse_views([item['view'] for item in observations])
                if str(cache['fingerprint']) != frame_fingerprint(replace(frame, views=views)):
                    continue
                sources = [replace(saved, enhancement_model=None) for saved in views]
                science = replace(view, enhancement_model=None)
                if science not in sources:
                    continue
                index = sources.index(science)
                return _cached_map(cache, index), observations[index]
        except (OSError, BadZipFile, KeyError, TypeError, ValueError):
            continue
    return None


def load_frame(event, frame, progress=lambda message: None, cancelled=None, reusable=None, memory_cache=None,
               *, single_view=False):
    cancelled = cancelled or threading.Event()
    cache_path = _cache_path(event, frame, single_view)
    if memory_cache is None:
        return _load_frame(event, frame, progress, cancelled, reusable, cache_path, single_view)
    try:
        with ExitStack() as locks:
            cached = []
            for view in frame.views:
                result = memory_cache.get(event, frame, view)
                if result is None:
                    locks.enter_context(memory_cache.loading(event, frame, view, cancelled))
                    result = memory_cache.get(event, frame, view)
                cached.append(result)
            if cancelled.is_set():
                return None
            if all(item is not None for item in cached):
                images, observations = map(list, zip(*cached))
                for view, image, observation in zip(frame.views, images, observations):
                    observation.update(observation_timing(frame, view, image, observation.get('background_time'),
                                                          event.max_time_offset_minutes, observation))
                if not cache_path.exists():
                    save_image_cache(cache_path, frame, images, observations)
                return images, observations
            previous_views, previous_images, previous_observations = [], [], []
            if reusable is not None and reusable[0].time == frame.time and reusable[0].background == frame.background:
                previous_views.extend(reusable[0].views)
                previous_images.extend(reusable[1])
                previous_observations.extend(reusable[2])
            for view, item in zip(frame.views, cached):
                if item is not None:
                    previous_views.append(view)
                    previous_images.append(item[0])
                    previous_observations.append(item[1])
                if is_stereo_cor(view.spacecraft, view.coronagraph) and view.image_mode == 'enhanced_science':
                    # Enhanced Science starts from the same Science map; reuse it if already open.
                    science_view = replace(view, image_mode='nearest')
                    science = memory_cache.get(event, frame, science_view)
                    if science is not None:
                        previous_views.append(science_view)
                        previous_images.append(science[0])
                        previous_observations.append(science[1])
            reuse = ((replace(frame, views=tuple(previous_views)), previous_images, previous_observations)
                     if previous_views else reusable)
            result = _load_frame(event, frame, progress, cancelled, reuse, cache_path, single_view, memory_cache)
            if result is not None and not cancelled.is_set():
                for view, image, observation in zip(frame.views, *result):
                    memory_cache.put(event, frame, view, image, observation)
            return result
    except CancelledError:
        return None


def _load_frame(event, frame, progress, cancelled, reusable, cache_path, single_view, memory_cache=None):
    fingerprint = frame_fingerprint(frame)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache['fingerprint']) != fingerprint:
                raise ValueError('This saved time uses different views or backgrounds. Choose a different event/output folder to keep both versions.')
            observations = json.loads(str(cache['observations']))
            if any(view.spacecraft == 'SOHO' and view.coronagraph in ('C2', 'C3') and
                   observation.get('time_convention') != LASCO_TIME_CONVENTION
                   for view, observation in zip(frame.views, observations)):
                raise ValueError('Saved LASCO images do not use the corrected exposure-midpoint convention.')
            images = [_cached_map(cache, i) for i in range(len(frame.views))]
        for view, image, observation in zip(frame.views, images, observations):
            # Recompute warnings when reopening with a different selected limit,
            # including caches written before timing information was recorded.
            observation.update(observation_timing(frame, view, image, observation.get('background_time'),
                                                  event.max_time_offset_minutes, observation))
        return images, observations
    images, observations = [], []
    previous = {}
    if reusable is None:
        legacy_paths = (frame_folder(event, frame), legacy_frame_folder(event, frame))
        for folder in dict.fromkeys(legacy_paths):
            old_path = folder / 'images.npz'
            if old_path == cache_path or not old_path.is_file():
                continue
            with np.load(old_path, allow_pickle=False) as cache:
                if str(cache['fingerprint']) == fingerprint:
                    old_observations = json.loads(str(cache['observations']))
                    old_images = [_cached_map(cache, i) for i in range(len(frame.views))]
                    reusable = frame, old_images, old_observations
                    break
    if reusable is not None:
        old_frame, old_images, old_observations = reusable
        if old_frame.time == frame.time and old_frame.background == frame.background:
            previous = {view: (image, observation) for view, image, observation in
                        zip(old_frame.views, old_images, old_observations)
                        if view.spacecraft != 'SOHO' or view.coronagraph not in ('C2', 'C3') or
                        observation.get('time_convention') == LASCO_TIME_CONVENTION}
    bundled_views = {view for view in frame.views if matches_bundled(replace(frame, views=(view,)))}
    bundled = bundled_maps() if bundled_views else None
    bundled_backgrounds = bundled_background_times() if bundled is not None else None
    for index, view in enumerate(frame.views):
        if cancelled.is_set():
            return None
        progress('Loading view {}/{}: {}'.format(index + 1, len(frame.views), view.label))
        saved = previous.get(view)
        if saved is None and single_view and is_stereo_cor(view.spacecraft, view.coronagraph) and view.image_mode == 'nearest':
            saved = _saved_stereo_science(event, frame, view)
        if saved is not None:
            original, observation = saved
            image = Map(original.data.copy(), dict(original.meta),
                        mask=original.mask.copy() if original.mask is not None else None)
            observation = deepcopy(observation)
            observation.update(observation_timing(frame, view, image, observation.get('background_time'),
                                                  event.max_time_offset_minutes, observation))
            images.append(image)
            observations.append(observation)
            progress('Reusing a saved or open {} image for this time.'.format(view.label))
            continue
        if is_composite(view):
            from .composite import load_composite
            merged = load_composite(event, frame, view, progress, cancelled, reusable, memory_cache)
            if merged is None:
                return None
            images.append(merged[0])
            observations.append(merged[1])
            continue
        provenance = None
        archive_failure = None
        lasco = view.spacecraft == 'SOHO' and view.coronagraph in ('C2', 'C3')
        try:
            if lasco:
                from .lasco_temporal import load_lasco
                image, provenance = load_lasco(view, frame, progress, cancelled)
            elif is_stereo_cor(view.spacecraft, view.coronagraph) and view.image_mode == 'enhanced_science':
                from .science_enhancement import load_enhanced_science
                science_view = replace(view, image_mode='nearest')
                science = load_frame(event, replace(frame, views=(science_view,)), progress, cancelled,
                                     reusable=reusable, single_view=True)
                if science is None:
                    return None
                image, provenance = load_enhanced_science(
                    science[0][0], science[1][0], view, progress, cancelled)
            elif is_stereo_cor1(view.spacecraft, view.coronagraph) and view.image_mode != 'nearest':
                from .cor1_beacon import load_cor1
                image, provenance = load_cor1(view, frame, progress, cancelled)
            elif is_stereo_cor2(view.spacecraft, view.coronagraph) and view.image_mode != 'nearest':
                from .cor2_beacon import load_cor2
                image, provenance = load_cor2(view, frame, progress, cancelled)
            elif direct_cor_science(view) and view not in bundled_views:
                # Calibrated science from the STEREO archives; Helioviewer only if they have none.
                if view.coronagraph == 'COR1':
                    from .cor1_beacon import load_cor1 as load_science
                else:
                    from .cor2_beacon import load_cor2 as load_science
                try:
                    image, provenance = load_science(view, frame, progress, cancelled, science=True)
                except ValueError as error:
                    archive_failure = str(error)
                    progress('{}; trying Helioviewer.'.format(archive_failure))
            elif is_mission_view(view.spacecraft, view.coronagraph):
                # WISPR, Metis, SoloHI, ASPIICS and STEREO HI: archive or local FITS.
                from .missions.loader import load_mission
                image, provenance = load_mission(view, frame, progress, cancelled)
        except CancelledError:
            return None
        if provenance is not None:
            background_time = provenance['background_time']
            source = provenance['source']
            background_source = provenance['background_source']
        elif view in bundled_views:
            image = bundled[view.spacecraft]
            background_time = utc_string(bundled_backgrounds[view.spacecraft])
            source = 'bundled July 12 observations'
            background_source = source
        else:
            try:
                target, source = _raw_image_and_source(view, frame.time, progress=progress, cancelled=cancelled)
            except CancelledError:
                return None
            except ValueError as error:
                if archive_failure:
                    raise ValueError('{}. Helioviewer: {}'.format(archive_failure, error)) from error
                raise
            requested_background = frame.background.date_for(frame.time, view)
            if requested_background is None:
                image, background_time, background_source = target, None, None
            else:
                try:
                    base, background_source = _raw_image_and_source(
                        view, requested_background, background=True,
                        before=target.date, progress=progress, cancelled=cancelled)
                except CancelledError:
                    return None
                if base.date >= target.date:
                    raise ValueError('The background image must precede the target for ' + view.label)
                if base.data.shape != target.data.shape:
                    raise ValueError('Target and background must have matching, registered pixel grids for ' + view.label)
                a, b = base.data.astype(float), target.data.astype(float)
                if not np.isfinite(a).all() or not np.isfinite(b).all() or a.std() <= 0 or b.std() <= 0:
                    raise ValueError('Invalid image intensities for ' + view.label)
                image = Map((b - b.mean()) / b.std() - (a - a.mean()) / a.std(), target.meta)
                background_time = base.date.isot + 'Z'
        if image.data.ndim != 2 or not np.isfinite(image.data).all():
            raise ValueError('Expected a finite, two-dimensional coronagraph image for ' + view.label)
        ProjectedDistance(image)
        images.append(image)
        observations.append(dict(view=view.manifest(), requested_time=utc_string(frame.time),
                                 observation_time=image.date.isot + 'Z', background_time=background_time,
                                 source=source, background_source=background_source,
                                 **observation_timing(frame, view, image, background_time,
                                                      event.max_time_offset_minutes, provenance)))
        if provenance is not None:
            observations[-1].update(provenance)
        if archive_failure:
            observations[-1]['archive_failure'] = archive_failure
        if lasco:
            observations[-1]['time_convention'] = LASCO_TIME_CONVENTION
    if cancelled.is_set():
        return None
    save_image_cache(cache_path, frame, images, observations)
    return images, observations


def save_image_cache(cache_path, frame, images, observations):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    contents = dict(fingerprint=np.array(frame_fingerprint(frame)), observations=np.array(json.dumps(observations)))
    for index, image in enumerate(images):
        contents['data_' + str(index)] = image.data
        contents['metadata_' + str(index)] = np.array(json.dumps(dict(image.meta), default=json_scalar))
        if image.mask is not None:
            contents['mask_' + str(index)] = image.mask
    temporary = cache_path.with_name('images.pending.npz')
    np.savez_compressed(temporary, **contents)
    temporary.replace(cache_path)


class ImageLoader(QtCore.QThread):
    loaded = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str)

    def __init__(self, event, frame, parent=None, reusable=None, memory_cache=None, *, single_view=False):
        super().__init__(parent)
        self.event, self.frame = event, frame
        self.reusable = reusable
        self.memory_cache = memory_cache
        self.single_view = single_view
        self.cancelled = threading.Event()

    def run(self):
        try:
            result = load_frame(self.event, self.frame, self.progress.emit, self.cancelled,
                                reusable=self.reusable, memory_cache=self.memory_cache, single_view=self.single_view)
            if result is not None and not self.cancelled.is_set():
                self.loaded.emit(result)
        except Exception as error:
            if not self.cancelled.is_set():
                self.failed.emit(str(error))


class LascoPrefetcher(QtCore.QThread):
    """Prepare the current time's alternatives without changing its selections."""
    ready = QtCore.pyqtSignal()
    def __init__(self, event, frame, memory_cache, parent=None):
        super().__init__(parent)
        self.event, self.frame, self.memory_cache = event, frame, memory_cache
        self.cancelled = threading.Event()

    def run(self):
        for view in self.frame.views:
            if not is_lasco_family(view.spacecraft, view.coronagraph):
                continue
            for mode in ('nearest', 'lower', 'upper', 'interpolated'):
                if self.cancelled.is_set():
                    return
                variant = replace(view, image_mode=mode)
                if self.memory_cache.get(self.event, self.frame, variant) is not None:
                    self.ready.emit()
                    continue
                try:
                    load_frame(self.event, replace(self.frame, views=(variant,)),
                               cancelled=self.cancelled, memory_cache=self.memory_cache, single_view=True)
                    if not self.cancelled.is_set():
                        self.ready.emit()
                except Exception:
                    # A missing endpoint/model must not interrupt the open view.
                    # Explicit selection still reports the normal loading error.
                    continue
