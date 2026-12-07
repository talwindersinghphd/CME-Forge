"""Validated event schedules with an arbitrary number of observation views."""

from .shape_models import MODEL_KINDS, cone_parameters
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re

from .paths import PROJECT_ROOT, SESSION_ROOT, cor1_checkpoint, cor2_checkpoint, lasco_checkpoint
from .missions import PROCESSING_VERSION as MISSION_PROCESSING_VERSION, is_legacy_alias, is_mission_view

DEFAULT_PARAMETERS = dict(lat=0., lon=0., tilt=0., height=10., half_angle=25., kappa=.25)
DETECTORS = {'STA': ('COR1', 'COR2', 'COR1+COR2', 'HI1', 'HI2'), 'STB': ('COR1', 'COR2', 'COR1+COR2', 'HI1', 'HI2'),
             'SOHO': ('C2', 'C3', 'C2+C3'), 'PSP': ('WISPR-I', 'WISPR-O'), 'SOLO': ('METIS', 'SOLOHI'),
             'PROBA3': ('ASPIICS',),
             # Earlier sessions: STEREO HI-1 under its own spacecraft codes. Not offered in setup.
             'HISTA': ('HI',), 'HISTB': ('HI',)}
SETUP_SPACECRAFT = ('STA', 'STB', 'SOHO', 'PSP', 'SOLO', 'PROBA3')
SPACECRAFT_NAMES = dict(STA='STEREO-A', STB='STEREO-B', SOHO='SOHO', PSP='Parker Solar Probe',
                        SOLO='Solar Orbiter', PROBA3='Proba-3')

LASCO_IMAGE_MODES = dict(nearest='Nearest', lower='Lower', upper='Upper', interpolated='Interpolated')
COR2_IMAGE_MODES = dict(nearest='Science', enhanced_science='Enhanced Science',
                        beacon='Beacon', enhanced_beacon='Enhanced Beacon')
COR1_IMAGE_MODES = dict(COR2_IMAGE_MODES)
COR1_BEACON_VERSION = 'packaged-cor1-secchi-fluxflow-fullfov-v2'
COR2_BEACON_VERSION = 'packaged-secchi-fullfov-v2'
COR2_SCIENCE_VERSION = 'secchi-cor2-science-d4-v1'
COR1_SCIENCE_VERSION = 'secchi-cor1-science-x4-monthly-background-v2'
SCIENCE_ENHANCEMENT_VERSION = 'science-fullfov-v4'
# One panel merging an inner and an outer camera of the same spacecraft on a shared grid.
COMPOSITE_CAMERAS = {'C2+C3': ('C2', 'C3'), 'COR1+COR2': ('COR1', 'COR2')}
COMPOSITE_SPACECRAFT = {'C2+C3': ('SOHO',), 'COR1+COR2': ('STA', 'STB')}
# Part of a merged view's session folder: change it whenever the merged pixels change. The new
# folder then recovers the outlines and shape saved for the old images (image_transfer).
# v2: occulter fill (large flat regions) is removed from each camera before merging.
# v3: the outer camera's levels are stored offset, for separate brightness/contrast per camera.
COMPOSITE_VERSION = 'composite-shared-grid-v3'


def composite_cameras(spacecraft, detector):
    """(inner, outer) cameras of a merged view, or None for a single camera."""
    if spacecraft in COMPOSITE_SPACECRAFT.get(detector, ()):
        return COMPOSITE_CAMERAS[detector]
    return None


def is_composite(view):
    return composite_cameras(view.spacecraft, view.coronagraph) is not None


def component_views(view):
    """The single-camera views a merged view is built from (the view itself otherwise)."""
    cameras = composite_cameras(view.spacecraft, view.coronagraph)
    if cameras is None:
        return (view,)
    return tuple(replace(view, coronagraph=camera, top_camera=None) for camera in cameras)


def top_camera(view):
    """The camera drawn where a merged view's fields overlap; the inner one by default."""
    cameras = composite_cameras(view.spacecraft, view.coronagraph)
    return None if cameras is None else (view.top_camera or cameras[0])


def is_stereo_cor2(spacecraft, detector):
    return spacecraft in ('STA', 'STB') and detector == 'COR2'


def is_stereo_cor1(spacecraft, detector):
    return spacecraft in ('STA', 'STB') and detector == 'COR1'


def is_stereo_cor(spacecraft, detector):
    return is_stereo_cor1(spacecraft, detector) or is_stereo_cor2(spacecraft, detector)


def is_stereo_cor_family(spacecraft, detector):
    """STEREO COR1, COR2 or their merged view: Science/Beacon sources, chosen per time."""
    return is_stereo_cor(spacecraft, detector) or (composite_cameras(spacecraft, detector) or (None,))[0] == 'COR1'


def is_lasco_family(spacecraft, detector):
    return spacecraft == 'SOHO' and detector in ('C2', 'C3', 'C2+C3')


def image_modes(spacecraft, detector):
    cameras = composite_cameras(spacecraft, detector)
    if cameras is not None:
        return image_modes(spacecraft, cameras[0])
    if spacecraft == 'SOHO' and detector in ('C2', 'C3'):
        return LASCO_IMAGE_MODES
    if is_stereo_cor2(spacecraft, detector):
        return COR2_IMAGE_MODES
    if is_stereo_cor1(spacecraft, detector):
        return COR1_IMAGE_MODES
    return {}


def utc_datetime(value):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
        except ValueError:
            raise ValueError('Use UTC dates such as "2012-07-12 17:54" or "2012-07-12T17:54:00Z".')
    if not isinstance(value, datetime):
        raise ValueError('An observation time must be a UTC date/time string.')
    return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value


def utc_string(value):
    return value.isoformat() + 'Z'


@dataclass(frozen=True)
class View:
    spacecraft: str
    coronagraph: str
    image: str = None
    background_image: str = None
    background_time: datetime = None
    image_folder: str = None
    background_folder: str = None
    image_mode: str = 'nearest'
    interpolation_model: str = None
    enhancement_model: str = None
    top_camera: str = None

    @property
    def label(self):
        return '{} / {}'.format(self.spacecraft, self.coronagraph)

    def manifest(self):
        result = dict(spacecraft=self.spacecraft, coronagraph=self.coronagraph)
        for key in ('image', 'background_image', 'image_folder', 'background_folder'):
            if getattr(self, key) is not None:
                result[key] = getattr(self, key)
        if self.background_time is not None:
            result['background_time'] = utc_string(self.background_time)
        if self.image_mode != 'nearest':
            result['image_mode'] = self.image_mode
        for key in ('interpolation_model', 'enhancement_model', 'top_camera'):
            if getattr(self, key):
                result[key] = getattr(self, key)
        return result


@dataclass(frozen=True)
class Background:
    mode: str
    time: datetime = None
    minutes: float = 60

    def date_for(self, date, view):
        if self.mode == 'raw':
            return None
        return view.background_time or (self.time if self.mode == 'fixed' else date - timedelta(minutes=self.minutes))

    def manifest(self):
        return dict(mode=self.mode, **({'time': utc_string(self.time)} if self.mode == 'fixed' else
                                     {'minutes': self.minutes} if self.mode == 'running' else {}))


@dataclass(frozen=True)
class Frame:
    time: datetime
    views: tuple
    background: Background

    @property
    def key(self):
        return self.time.strftime('%Y%m%dT%H%M%S') + ('.{:06d}'.format(self.time.microsecond) if self.time.microsecond else '') + 'Z'

    def manifest(self):
        return dict(time=utc_string(self.time), views=[view.manifest() for view in self.views],
                    background=self.background.manifest())


def frame_fingerprint(frame):
    manifest = frame.manifest()
    for view in manifest['views']:
        if view.get('image_mode') not in ('enhanced_beacon', 'enhanced_science'):
            view.pop('enhancement_model', None)
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


LASCO_TIME_CONVENTION = 'corrected_exposure_midpoint_utc_v1'


def legacy_frame_folder(event, frame):
    """Keep fits against alternate LASCO images separate from the original fit."""
    folder = event.output_directory / 'frames' / frame.key
    mission = any(is_mission_view(view.spacecraft, view.coronagraph) and not is_legacy_alias(view.spacecraft, view.coronagraph)
                  for view in frame.views)
    composite = any(is_composite(view) for view in frame.views)
    if composite or any(view.image_mode != 'nearest' or view.interpolation_model for view in frame.views):
        identities = [frame_fingerprint(frame)] + ([MISSION_PROCESSING_VERSION] if mission else [])
        if composite:
            identities.append(COMPOSITE_VERSION)
        for view in (part for item in frame.views for part in component_views(item)):
            if view.image_mode == 'interpolated':
                model = lasco_checkpoint(view.coronagraph, view.interpolation_model)
                stat = model.stat() if model.is_file() else None
                identities.append([str(model), stat.st_size if stat else None, stat.st_mtime_ns if stat else None])
            elif is_stereo_cor(view.spacecraft, view.coronagraph) and view.image_mode != 'nearest':
                cor1 = view.coronagraph == 'COR1'
                identities.append(SCIENCE_ENHANCEMENT_VERSION if view.image_mode == 'enhanced_science'
                                  else COR1_BEACON_VERSION if cor1 else COR2_BEACON_VERSION)
                if view.image_mode in ('enhanced_beacon', 'enhanced_science'):
                    model = (cor1_checkpoint if cor1 else cor2_checkpoint)(view.enhancement_model)
                    stat = model.stat() if model.is_file() else None
                    identities.append([str(model), stat.st_size if stat else None, stat.st_mtime_ns if stat else None])
        key = hashlib.sha256(json.dumps(identities).encode()).hexdigest()[:16]
        folder = folder / 'image_variants' / key
    elif mission:
        # Selection and display processing are versioned; a change rebuilds the saved images.
        key = hashlib.sha256(json.dumps([frame_fingerprint(frame), MISSION_PROCESSING_VERSION]).encode()).hexdigest()[:16]
        folder = folder / 'image_variants' / key
    return folder


def frame_folder(event, frame):
    """Version LASCO sessions so legacy clock labels never enter new selection."""
    if any(is_lasco_family(view.spacecraft, view.coronagraph) for view in frame.views):
        legacy = legacy_frame_folder(event, frame)
        key = hashlib.sha256((str(legacy.relative_to(event.output_directory)) + frame_fingerprint(frame) + LASCO_TIME_CONVENTION + ':bundled-v1').encode()).hexdigest()[:16]
        return event.output_directory / 'frames' / frame.key / 'image_variants' / key
    return legacy_frame_folder(event, frame)


@dataclass(frozen=True)
class Event:
    name: str
    frames: tuple
    output_directory: Path
    max_time_offset_minutes: float
    initial_parameters: dict = None
    magnetic_inputs: dict = None
    magnetic_settings_provided: bool = False
    model: str = 'gcs'

    def manifest(self):
        result = dict(name=self.name, times=[frame.manifest() for frame in self.frames],
                    output_directory=str(self.output_directory),
                    max_time_offset_minutes=self.max_time_offset_minutes,
                    initial_parameters=self.initial_parameters)
        if self.magnetic_settings_provided or self.magnetic_inputs is not None:
            result['magnetic_inputs'] = dict(self.magnetic_inputs) if self.magnetic_inputs is not None else None
        if self.model != 'gcs':
            result['model'] = self.model
        return result


def parse_views(items):
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError('views must contain at least one spacecraft/coronagraph entry.')
    views = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Each view must be a dictionary with spacecraft and coronagraph.')
        spacecraft = str(item.get('spacecraft', '')).strip().upper()
        detector = str(item.get('coronagraph', '')).strip()
        detector = 'COR2beacon' if detector.upper() == 'COR2BEACON' else detector.upper()
        if not spacecraft or not detector:
            raise ValueError('Each view needs a spacecraft name and coronagraph.')
        for key in ('image', 'background_image', 'image_folder', 'background_folder'):
            if key in item and item[key] is not None and not str(item[key]).strip():
                raise ValueError(key + ' must be a nonempty path.')
        if item.get('image') and item.get('image_folder'):
            raise ValueError('Choose image or image_folder for a view, rather than both.')
        if item.get('background_image') and item.get('background_folder'):
            raise ValueError('Choose background_image or background_folder for a view, rather than both.')
        legacy_beacon = spacecraft in ('STA', 'STB') and detector == 'COR2beacon'
        if not (item.get('image') or item.get('image_folder') or legacy_beacon) and detector not in DETECTORS.get(spacecraft, ()):
            raise ValueError('Unsupported download view {} / {}. Supply an image file or folder for another instrument.'.format(spacecraft, detector))
        cameras = composite_cameras(spacecraft, detector)
        top = item.get('top_camera')
        if top is not None:
            top = str(top).strip().upper()
            if cameras is None or top not in cameras:
                raise ValueError('top_camera applies to C2+C3 and COR1+COR2 views and must name one of their cameras.')
            top = None if top == cameras[0] else top
        if cameras is not None:
            if item.get('image') or item.get('background_image'):
                raise ValueError('{} / {} merges two cameras: use automatic download or local folders, '
                                 'not a single image file.'.format(spacecraft, detector))
            if item.get('interpolation_model') or item.get('enhancement_model'):
                raise ValueError('{} / {} uses the bundled model for each camera. Add the cameras as '
                                 'separate views to choose your own checkpoint.'.format(spacecraft, detector))
        mode = item.get('image_mode', 'nearest')
        if not isinstance(mode, str) or (mode != 'nearest' and mode not in image_modes(spacecraft, detector)):
            if isinstance(mode, str) and mode in LASCO_IMAGE_MODES:
                raise ValueError('Temporal image selection is available for SOHO C2 and C3.')
            raise ValueError('Unsupported image mode for {} / {}: {}'.format(spacecraft, detector, mode))
        if item.get('interpolation_model') and (spacecraft != 'SOHO' or detector not in ('C2', 'C3')):
            raise ValueError('Temporal image selection is available for SOHO C2 and C3.')
        enhancement = item.get('enhancement_model')
        if enhancement is not None and not isinstance(enhancement, str):
            raise ValueError('enhancement_model must be a checkpoint path.')
        enhancement = enhancement.strip() if enhancement else None
        if enhancement and not is_stereo_cor(spacecraft, detector):
            raise ValueError('Image enhancement checkpoints are available for STEREO COR1 and COR2.')
        view = View(spacecraft, detector,
                    image=str(item['image']) if item.get('image') else None,
                    background_image=str(item['background_image']) if item.get('background_image') else None,
                    background_time=utc_datetime(item['background_time']) if item.get('background_time') else None,
                    image_folder=str(item['image_folder']) if item.get('image_folder') else None,
                    background_folder=str(item['background_folder']) if item.get('background_folder') else None,
                    image_mode=mode,
                    interpolation_model=str(item['interpolation_model']) if item.get('interpolation_model') else None,
                    enhancement_model=enhancement or None,
                    top_camera=top)
        if view in views:
            raise ValueError('Duplicate observation view: ' + view.label)
        views.append(view)
    return tuple(views)


def parse_background(value):
    if value is None:
        value = {'mode': 'raw'}
    if not isinstance(value, dict):
        raise ValueError('background must be a dictionary with mode fixed, running, or raw.')
    mode = value.get('mode', 'raw')
    if mode not in ('raw', 'fixed', 'running'):
        raise ValueError('background.mode must be fixed, running, or raw.')
    if mode == 'fixed':
        if not value.get('time'):
            raise ValueError('A fixed background needs its UTC time.')
        return Background(mode, utc_datetime(value['time']))
    minutes = float(value.get('minutes', 60))
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError('The running background interval must be positive.')
    return Background(mode, minutes=minutes)


def parse_event(settings):
    if not isinstance(settings, dict):
        raise ValueError('Event settings must be a dictionary.')
    kind = settings.get('model', 'gcs')
    if kind not in MODEL_KINDS:
        raise ValueError('Choose GCS or cone mode.')
    name = str(settings.get('name', '')).strip()
    if not name:
        raise ValueError('Give the CME event a name.')
    entries = settings.get('times')
    if not isinstance(entries, (list, tuple)) or not entries:
        raise ValueError('times must contain at least one UTC observation time.')
    frames = []
    for entry in entries:
        spec = entry if isinstance(entry, dict) else {'time': entry}
        date = utc_datetime(spec.get('time'))
        views = parse_views(spec.get('views', settings.get('views')))
        background = parse_background(spec.get('background', settings.get('background')))
        if any(background.date_for(date, view) is not None and background.date_for(date, view) >= date for view in views):
            raise ValueError('The background must be earlier than its target observation.')
        frames.append(Frame(date, views, background))
    if any(a.time >= b.time for a, b in zip(frames, frames[1:])):
        raise ValueError('List the observation times in chronological order without duplicates.')
    maximum = settings.get('max_time_offset_minutes', 10)
    if maximum is not None:
        maximum = float(maximum)
        if not math.isfinite(maximum) or maximum < 0:
            raise ValueError('max_time_offset_minutes must be nonnegative, or None to disable time warnings.')
    output = settings.get('output_directory')
    if output is None:
        slug = re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('._')
        if not slug:
            raise ValueError('Choose an event name containing letters or numbers.')
        output = SESSION_ROOT / (slug+'_cone' if kind == 'cone' else slug)
    else:
        output = Path(output).expanduser()
        if not output.is_absolute():
            output = PROJECT_ROOT / output
    parameters = settings.get('initial_parameters')
    if parameters is not None and kind == 'cone':
        parameters = cone_parameters(parameters)
        if parameters['height'] > 70:
            raise ValueError('Starting cone axial height must not exceed 70 solar radii.')
    elif parameters is not None:
        if set(parameters) != set(DEFAULT_PARAMETERS):
            raise ValueError('initial_parameters must specify lat, lon, tilt, height, half_angle and kappa.')
        parameters = {key: float(value) for key, value in parameters.items()}
        if not all(math.isfinite(value) for value in parameters.values()):
            raise ValueError('Initial parameters must be finite.')
        if not (-90 <= parameters['lat'] <= 90 and 0 <= parameters['lon'] <= 360 and
                -90 <= parameters['tilt'] <= 90 and 0 < parameters['height'] <= 70 and
                0 < parameters['half_angle'] < 90 and 0 < parameters['kappa'] < 1):
            raise ValueError('Initial parameters are outside the GUI parameter ranges.')
        if parameters['kappa'] >= math.sin(math.radians(parameters['half_angle'])):
            raise ValueError('Initial GCS parameters require kappa < sin(half-angle); the reference legs must not overlap.')
    from .magnetic_config import magnetic_configuration
    magnetic = None if kind == 'cone' else magnetic_configuration(settings.get('magnetic_inputs'))
    return Event(name, tuple(frames), output.resolve(), maximum, parameters, magnetic, 'magnetic_inputs' in settings, kind)
