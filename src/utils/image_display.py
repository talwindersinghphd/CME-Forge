"""Independent image display adjustments without changing observation data."""
from copy import deepcopy

import numpy as np
from matplotlib import colormaps, colors
from PyQt5 import QtWidgets

from ..event_config import COR2_IMAGE_MODES
from .widgets import SliderAndTextbox


DEFAULT_SETTINGS = dict(brightness=0, contrast=100)
IMAGE_CMAP = colormaps['Greys_r']
BEACON_CMAP = IMAGE_CMAP.with_extremes(bad='#a6a6a6')


MISSION_CMAP = IMAGE_CMAP.with_extremes(bad='black')


def image_colormap(observation):
    if (observation.get('cor2_source') or observation.get('cor1_source')) in ('beacon', 'enhanced_beacon', 'enhanced_science', 'science'):
        return BEACON_CMAP
    if observation.get('display_limits') is not None:
        return MISSION_CMAP
    return IMAGE_CMAP


# Merged C2+C3 / COR1+COR2 images store the inner camera's display levels as 0 to 1 and the
# outer camera's as COMPOSITE_OFFSET to COMPOSITE_OFFSET + 1, so each keeps its own range.
COMPOSITE_OFFSET = 2.


class CompositeNorm(colors.Normalize):
    """Display a merged two-camera image with a separate (low, high) range for each camera."""
    def __init__(self):
        super().__init__(vmin=0., vmax=1.)
        self.limits = [(0., 1.), (0., 1.)]

    def __call__(self, value, clip=None):
        data, scalar = self.process_value(value)
        values = np.ma.getdata(data).astype(float)
        outer = values >= COMPOSITE_OFFSET - .5
        (inner_low, inner_high), (outer_low, outer_high) = self.limits
        low = np.where(outer, outer_low, inner_low)
        width = np.where(outer, outer_high - outer_low, inner_high - inner_low)
        with np.errstate(invalid='ignore'):
            result = np.ma.array((np.where(outer, values - COMPOSITE_OFFSET, values) - low) / width,
                                 mask=np.ma.getmaskarray(data) | ~np.isfinite(values))
        return result[0] if scalar else result

    def inverse(self, value):
        # Only used for cursor read-outs: report values on the inner camera's scale.
        low, high = self.limits[0]
        return low + np.asarray(value, dtype=float) * (high - low)

    def autoscale(self, A):
        self.vmin, self.vmax = 0., 1.

    def autoscale_None(self, A):
        self.autoscale(A)


def fixed_norm(observation):
    """Prepared images (WISPR, Metis, SoloHI, ASPIICS, HI) carry their own display range."""
    observation = observation or {}
    if observation.get('composite') is not None:
        return CompositeNorm()
    limits = observation.get('display_limits')
    return colors.Normalize(*limits) if limits is not None else None


def use_norm(artist, norm):
    """Set an image's norm. A merged image is colored before smoothing, so cameras never blend at the seam."""
    artist.set_norm(norm)
    artist.set_interpolation_stage('rgba' if isinstance(norm, CompositeNorm) else 'data')


def display_limits(original, settings, logarithmic=False):
    """Brightness/contrast percentages applied to an original (low, high) display range."""
    brightness, contrast = settings['brightness'] / 100., settings['contrast'] / 100.
    if brightness == 0 and contrast == 1:
        return tuple(original)
    # Preserve each image's original stretch. LogNorm needs positive
    # limits, so shift and scale its range in logarithmic coordinates.
    low, high = np.log(original) if logarithmic else original
    width = high - low
    if width == 0:
        width = max(abs(low) * .01, 1.)
    half_width = width / (2 * contrast)
    centre = low + width / 2 - brightness * width / contrast
    limits = centre - half_width, centre + half_width
    return tuple(np.exp(limits)) if logarithmic else limits


def home_limits(image, observation=None):
    """Pixel limits of the unzoomed view.

    STEREO Beacon, Enhanced Beacon and archive COR2 Science arrays are padded to the enhancement model's full-field grid
    (COR1 +/-5.25, COR2 +/-18.4 Rsun), well beyond the observed footprint (~4 and ~17 Rsun). Their
    unzoomed view is the smallest square around the observed pixels, so the field appears at the
    same scale as Science. Other images show their whole array.
    """
    height, width = image.data.shape
    whole = dict(xlim=[-.5, width-.5], ylim=[-.5, height-.5])
    observation = observation or {}
    if (observation.get('cor1_source') or observation.get('cor2_source')) not in ('beacon', 'enhanced_beacon', 'science'):
        return whole
    valid = ~np.ma.getmaskarray(np.ma.masked_invalid(
        np.ma.array(image.data, mask=image.mask if image.mask is not None else False)))
    if not valid.any():
        return whole
    rows, columns = np.flatnonzero(valid.any(axis=1)), np.flatnonzero(valid.any(axis=0))
    spans = [(columns[0]-.5, columns[-1]+.5, width), (rows[0]-.5, rows[-1]+.5, height)]
    side = max(high-low for low, high, _ in spans)
    limits = []
    for low, high, size in spans:
        if side >= size:
            limits.append([-.5, size-.5])
            continue
        centre = min(max((low+high)/2, side/2-.5), size-.5-side/2)
        limits.append([centre-side/2, centre+side/2])
    return dict(xlim=limits[0], ylim=limits[1])


def shows_home(axes, image, observation=None, atol=1e-6):
    """True when the axes show the unzoomed view, or the whole array as older sessions saved it."""
    height, width = image.data.shape
    for limits in (home_limits(image, observation), dict(xlim=[-.5, width-.5], ylim=[-.5, height-.5])):
        if (np.allclose(sorted(axes.get_xlim()), limits['xlim'], rtol=0, atol=atol) and
                np.allclose(sorted(axes.get_ylim()), limits['ylim'], rtol=0, atol=atol)):
            return True
    return False


def difference_norm(pixels, observation, width=4):
    if observation.get('science_display_profile'):
        from ..science_enhancement import restore_display_norm
        return restore_display_norm(observation['science_display_profile'])
    limits = observation.get('beacon_display_limits_msb')
    if limits is None:
        values = pixels.compressed()
        centre, span = np.mean(values), width * np.std(values)
        limits = (centre - span, centre + span)
    return colors.Normalize(*limits)


class ImageDisplayControl(QtWidgets.QGroupBox):
    """Brightness and contrast for one panel; a merged panel has a pair for each camera."""
    def __init__(self, title, artist, canvas, *, mode=None, cameras=None):
        super().__init__(title)
        self._heading = title
        self._mode = mode
        self._cameras = tuple(cameras) if cameras else None
        self._source_settings = {source: dict(DEFAULT_SETTINGS) for source in ('science', 'beacon')}
        self._setting_values = False
        if mode is not None:
            self.setTitle(f'{title} · {COR2_IMAGE_MODES[mode]}')
        self.artist = artist
        self.canvas = canvas
        self.original_limits = artist.get_clim()
        layout = QtWidgets.QVBoxLayout(self)
        self.camera_sliders = {}
        for camera in self._cameras or (None,):
            brightness = SliderAndTextbox('Brightness [%]', -100, 100, 0, resolution=1)
            contrast = SliderAndTextbox('Contrast [%]', 10, 500, 100, resolution=1)
            which = 'this image' if camera is None else 'the {} part of this image'.format(camera)
            brightness.setToolTip('Positive values brighten {}; zero keeps its original brightness.'.format(which))
            contrast.setToolTip('100% keeps the original contrast of {}; larger values emphasize intensity '
                                'differences.'.format(which))
            if camera is None:
                layout.addWidget(brightness)
                layout.addWidget(contrast)
            else:
                group = QtWidgets.QGroupBox(camera)
                group.setFlat(True)
                group_layout = QtWidgets.QVBoxLayout(group)
                group_layout.setContentsMargins(0, 4, 0, 0)
                group_layout.addWidget(brightness)
                group_layout.addWidget(contrast)
                layout.addWidget(group)
            brightness.valueChanged.connect(self.update_display)
            contrast.valueChanged.connect(self.update_display)
            self.camera_sliders[camera] = brightness, contrast
        # The single pair, or the inner camera's pair of a merged panel.
        self.brightness, self.contrast = next(iter(self.camera_sliders.values()))
        self.reset_button = QtWidgets.QPushButton('Reset this image')
        self.reset_button.clicked.connect(self.reset)
        if mode is not None:
            self.reset_button.setToolTip('Reset brightness and contrast for the displayed source.')
        layout.addWidget(self.reset_button)

    @staticmethod
    def source_group(mode):
        return 'science' if mode in ('nearest', 'enhanced_science') else 'beacon'

    def settings(self, mode=None):
        if self._mode is not None and mode is not None:
            source = self.source_group(mode)
            if source != self.source_group(self._mode):
                return deepcopy(self._source_settings[source])
        values = dict(brightness=self.brightness.val, contrast=self.contrast.val)
        if self._cameras is not None:
            values['by_camera'] = {camera: dict(brightness=brightness.val, contrast=contrast.val)
                                   for camera, (brightness, contrast) in self.camera_sliders.items()}
        return values

    def camera_settings(self, settings):
        """Each camera's brightness/contrast; older merged settings applied one pair to both."""
        by_camera = settings.get('by_camera') or {}
        return {camera: {key: by_camera.get(camera, settings)[key] for key in DEFAULT_SETTINGS}
                for camera in self._cameras}

    def saved_settings(self):
        values = self.settings()
        if self._mode is not None:
            values['by_source'] = dict(science=self.settings('nearest'), beacon=self.settings('beacon'))
        return values

    def select_mode(self, mode):
        if self._mode is None or self._mode == mode:
            return
        self._source_settings[self.source_group(self._mode)] = self.settings()
        self._mode = mode
        self.setTitle(f'{self._heading} · {COR2_IMAGE_MODES[mode]}')
        self.set_settings(self._source_settings[self.source_group(mode)], redraw=False)

    @classmethod
    def validate_settings(cls, settings, *, nested=False):
        if not isinstance(settings, dict):
            raise ValueError('Image display settings must contain brightness and contrast.')
        for key, minimum, maximum in (('brightness', -100, 100), ('contrast', 10, 500)):
            value = settings.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not np.isfinite(value) or not minimum <= value <= maximum):
                raise ValueError('Image {} must be between {} and {} percent.'.format(key, minimum, maximum))
        if 'by_camera' in settings:
            cameras = settings['by_camera']
            if nested or not isinstance(cameras, dict) or not cameras:
                raise ValueError('Merged image settings must give brightness and contrast for each camera.')
            for values in cameras.values():
                cls.validate_settings(values, nested=True)

    @classmethod
    def validate_saved_settings(cls, settings):
        cls.validate_settings(settings)
        if 'by_source' in settings:
            profiles = settings['by_source']
            if not isinstance(profiles, dict) or set(profiles) != {'science', 'beacon'}:
                raise ValueError('Saved COR2 appearance must include Science and Beacon settings.')
            for values in profiles.values():
                cls.validate_settings(values)

    def restore_settings(self, settings):
        if self._mode is not None:
            # Earlier sessions used one setting for both sources.
            profiles = settings.get('by_source', dict(science=settings, beacon=settings))
            self._source_settings = {
                source: {key: deepcopy(values[key]) for key in (*DEFAULT_SETTINGS, 'by_camera') if key in values}
                for source, values in profiles.items()
            }
            settings = self._source_settings[self.source_group(self._mode)]
        self.set_settings(settings)

    def set_settings(self, settings, *, redraw=True):
        self.validate_settings(settings)
        self._setting_values = True
        try:
            if self._cameras is None:
                pairs = {None: settings}
            else:
                pairs = self.camera_settings(settings)
            for camera, values in pairs.items():
                brightness, contrast = self.camera_sliders[camera]
                brightness.numbox.setValue(values['brightness'])
                contrast.numbox.setValue(values['contrast'])
        finally:
            self._setting_values = False
        self.update_display(redraw=redraw)

    def reset(self):
        self.set_settings(DEFAULT_SETTINGS)

    def update_display(self, *args, redraw=True, settings=None):
        if self._setting_values:
            return
        settings = self.settings() if settings is None else settings
        norm = self.artist.norm
        if self._cameras is not None and isinstance(norm, CompositeNorm):
            # Every camera's merged levels start from 0 to 1.
            cameras = self.camera_settings(settings)
            norm.limits = [display_limits((0., 1.), cameras[camera]) for camera in self._cameras]
            self.artist.changed()
        else:
            self.artist.set_clim(*display_limits(self.original_limits, settings,
                                                 isinstance(norm, colors.LogNorm)))
        if redraw:
            self.canvas.draw_idle()
