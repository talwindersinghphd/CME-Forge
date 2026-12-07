"""Lightweight, validated event entry before importing the science workspace."""

import math
from . import APP_NAME
from .shape_models import default_parameters
from .utils.info_label import InfoLabel
from copy import deepcopy
import json
from pathlib import Path
import re

from PyQt5 import QtCore, QtWidgets

from .event_config import (DEFAULT_PARAMETERS, COR2_IMAGE_MODES, DETECTORS, SETUP_SPACECRAFT, SPACECRAFT_NAMES, Event,
                           composite_cameras, is_lasco_family, is_stereo_cor_family,
                           is_stereo_cor, parse_event, utc_string)
from .missions import instrument as mission_instrument
from .utils.widgets import PanelWheelFilter


def _select_text(combo, text):
    index = combo.findText(str(text))
    if index < 0:
        combo.addItem(str(text))
        index = combo.count()-1
    combo.setCurrentIndex(index)


class _ViewRow(QtWidgets.QFrame):
    removed = QtCore.pyqtSignal(object)

    def __init__(self, settings=None, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(10, 8, 10, 8)
        self.spacecraft = QtWidgets.QComboBox()
        self.spacecraft.setObjectName('view_spacecraft')
        self.spacecraft.setEditable(True)
        for index, code in enumerate(SETUP_SPACECRAFT):
            self.spacecraft.addItem(code)
            self.spacecraft.setItemData(index, SPACECRAFT_NAMES[code], QtCore.Qt.ToolTipRole)
        self.instrument = QtWidgets.QComboBox()
        self.instrument.setObjectName('view_instrument')
        self.instrument.setEditable(True)
        self._spacecraft_changed(self.spacecraft.currentText())
        remove = QtWidgets.QPushButton('Remove')
        remove.setObjectName('remove_view')
        remove.clicked.connect(lambda: self.removed.emit(self))
        heading = QtWidgets.QHBoxLayout()
        heading.addWidget(QtWidgets.QLabel('Spacecraft'))
        heading.addWidget(self.spacecraft)
        heading.addWidget(QtWidgets.QLabel('Instrument'))
        heading.addWidget(self.instrument)
        heading.addStretch()
        heading.addWidget(remove)
        grid.addLayout(heading, 0, 0, 1, 4)
        self.mission_note = QtWidgets.QLabel()
        self.mission_note.setObjectName('view_mission_note')
        self.mission_note.setWordWrap(True)
        self.mission_note.setStyleSheet('color: palette(mid);')
        grid.addWidget(self.mission_note, 1, 0, 1, 4)
        self.details_button = QtWidgets.QToolButton()
        self.details_button.setObjectName('view_image_options')
        self.details_button.setText('Image sources and background override')
        self.details_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self._set_details_visible)
        grid.addWidget(self.details_button, 2, 0, 1, 4)
        self.details = QtWidgets.QWidget()
        details_grid = QtWidgets.QGridLayout(self.details)
        details_grid.setContentsMargins(0, 0, 0, 0)
        self.image_source, self.image_path, image_browse = self._source_controls(False)
        self.background_source, self.background_path, background_browse = self._source_controls(True)
        details_grid.addWidget(QtWidgets.QLabel('Images'), 0, 0)
        details_grid.addWidget(self.image_source, 0, 1)
        details_grid.addWidget(self.image_path, 0, 2)
        details_grid.addWidget(image_browse, 0, 3)
        details_grid.addWidget(QtWidgets.QLabel('Background'), 1, 0)
        details_grid.addWidget(self.background_source, 1, 1)
        details_grid.addWidget(self.background_path, 1, 2)
        details_grid.addWidget(background_browse, 1, 3)
        self.background_time = QtWidgets.QLineEdit()
        self.background_time.setObjectName('view_background_time')
        self.background_time.setPlaceholderText('Optional UTC override; otherwise use the difference settings')
        self.background_time.setToolTip('For LASCO interpolation, choose a pre-CME reference time. Both endpoints use this same calibrated background. Raw mode defaults to one hour before the event when no override is given.')
        details_grid.addWidget(QtWidgets.QLabel('Background UTC'), 2, 0)
        details_grid.addWidget(self.background_time, 2, 1, 1, 3)
        self.image_mode = QtWidgets.QComboBox()
        self.image_mode.setObjectName('view_image_mode')
        for mode in ('nearest', 'lower', 'upper', 'interpolated'):
            self.image_mode.addItem(mode.capitalize(), mode)
        self.image_mode_label = InfoLabel('LASCO time selection',
            'Nearest: closest observed exposure to the event UTC.\n'
            'Lower: latest exposure at or before it.\n'
            'Upper: earliest exposure at or after it.\n'
            'Interpolated: model prediction at the event UTC using the two bracketing exposures.\n\n'
            'All times use corrected exposure midpoints in UTC. Interpolation requires both '
            'bracketing images; it does not extrapolate.')
        details_grid.addWidget(self.image_mode_label, 3, 0)
        details_grid.addWidget(self.image_mode, 3, 1, 1, 3)
        self.interpolation_model = QtWidgets.QLineEdit()
        self.interpolation_model.setObjectName('view_interpolation_model')
        model_browse = QtWidgets.QPushButton('Browse…')
        model_browse.clicked.connect(lambda: self._browse_model(self.interpolation_model, 'LASCO temporal'))
        self.interpolation_model_label = InfoLabel('LASCO model', '')
        details_grid.addWidget(self.interpolation_model_label, 4, 0)
        details_grid.addWidget(self.interpolation_model, 4, 1, 1, 2)
        details_grid.addWidget(model_browse, 4, 3)
        self.enhancement_model = QtWidgets.QLineEdit()
        self.enhancement_model.setObjectName('view_enhancement_model')
        self.enhancement_model.setPlaceholderText('Use bundled FluxFlow 4× model (leave blank)')
        enhancement_label = InfoLabel('Image enhancement model',
            'Used for Enhanced Science and Enhanced Beacon. Leave blank for the bundled full-field FluxFlow 4× '
            'model. The model must match the COR1 or COR2 instrument selected for this view; Enhanced Science '
            'requires a full-field checkpoint.')
        enhancement_browse = QtWidgets.QPushButton('Browse…')
        enhancement_browse.clicked.connect(lambda: self._browse_model(self.enhancement_model, 'beacon enhancement'))
        details_grid.addWidget(enhancement_label, 5, 0)
        details_grid.addWidget(self.enhancement_model, 5, 1, 1, 2)
        details_grid.addWidget(enhancement_browse, 5, 3)
        self.cor2_widgets = (enhancement_label, self.enhancement_model, enhancement_browse)
        details_grid.setColumnStretch(2, 1)
        grid.addWidget(self.details, 3, 0, 1, 4)
        self.lasco_widgets = (self.image_mode_label, self.image_mode,
                              self.interpolation_model_label, self.interpolation_model, model_browse)
        self.spacecraft.currentTextChanged.connect(self._spacecraft_changed)
        self.spacecraft.currentTextChanged.connect(self._update_instrument_options)
        self.instrument.currentTextChanged.connect(self._update_instrument_options)
        self.load_settings(settings or dict(spacecraft='STA', coronagraph='COR2'))

    def _update_instrument_options(self, *args):
        camera = self.instrument.currentText().strip().upper()
        spacecraft = self.spacecraft.currentText().strip().upper()
        lasco = is_lasco_family(spacecraft, camera)
        cameras = composite_cameras(spacecraft, camera)
        for widget in self.cor2_widgets:
            widget.setVisible(is_stereo_cor(spacecraft, camera))
        for widget in self.lasco_widgets:
            # A merged view uses each camera's bundled interpolation model.
            widget.setVisible(lasco and (cameras is None or widget in (self.image_mode_label, self.image_mode)))
        mission = mission_instrument(spacecraft, camera)
        if cameras is not None:
            self.mission_note.setText(
                '{0} and {1} are merged into one panel on a shared grid. Below the panel, choose which camera '
                'is drawn where their fields overlap ({0} by default). Each camera uses its bundled model; '
                'add them as separate views to choose your own checkpoint or single image files.'.format(*cameras))
        else:
            self.mission_note.setText(mission.description + ' Automatic download needs no login; '
                                      'local FITS folders also work.' if mission else '')
        self.mission_note.setVisible(mission is not None or cameras is not None)
        if lasco:
            self.interpolation_model.setPlaceholderText('Use bundled {} model (leave blank)'.format(camera))
            self.interpolation_model_label.info.set_explanation(
                'Used only for Interpolated. Predicts the image at the event UTC from the '
                'observed exposures bracketing it.\n\n'
                'Leave blank to use the bundled {0} model. Browse to choose a compatible '
                '{0} .pt checkpoint.\n\n'
                'The bundled models were developed for CMEs faster than 800 km/s. '
                'Generated images are predictions, not additional observations.'.format(camera))

    def _browse_model(self, field, instrument):
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(self, f'Choose {instrument} checkpoint',
            field.text(), 'PyTorch checkpoint (*.pt *.pth);;All files (*)')
        if selected:
            field.setText(selected)

    def _set_details_visible(self, visible):
        self.details.setVisible(visible)
        self.details_button.setArrowType(QtCore.Qt.DownArrow if visible else QtCore.Qt.RightArrow)

    def _spacecraft_changed(self, spacecraft):
        previous = self.instrument.currentText()
        choices = DETECTORS.get(spacecraft.strip().upper(), ())
        self.instrument.blockSignals(True)
        self.instrument.clear()
        self.instrument.addItems(list(choices))
        if previous in choices or (not choices and previous):
            _select_text(self.instrument, previous)
        self.instrument.blockSignals(False)

    def _source_controls(self, background):
        combo = QtWidgets.QComboBox()
        prefix = 'background_' if background else 'image_'
        combo.setObjectName('view_'+prefix+'source')
        combo.addItem('Automatic / same image folder' if background else 'Automatic download', None)
        combo.addItem('Local file / template', 'background_image' if background else 'image')
        combo.addItem('Local folder', 'background_folder' if background else 'image_folder')
        path = QtWidgets.QLineEdit()
        path.setObjectName('view_'+prefix+'path')
        path.setPlaceholderText('FITS path; {time:%Y%m%d_%H%M%S} templates also work')
        browse = QtWidgets.QPushButton('Browse…')
        browse.setObjectName('view_'+prefix+'browse')
        combo.currentIndexChanged.connect(lambda: (path.setEnabled(combo.currentData() is not None),
                                                   browse.setEnabled(combo.currentData() is not None)))
        browse.clicked.connect(lambda: self._browse_source(combo, path))
        path.setEnabled(False)
        browse.setEnabled(False)
        return combo, path, browse

    def _browse_source(self, combo, path):
        if combo.currentData().endswith('folder'):
            selected = QtWidgets.QFileDialog.getExistingDirectory(self, 'Choose FITS folder', path.text())
        else:
            selected, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, 'Choose FITS image', path.text(), 'FITS images (*.fits *.fit *.fts *.fits.gz);;All files (*)')
        if selected:
            path.setText(selected)

    def load_settings(self, settings):
        _select_text(self.spacecraft, settings['spacecraft'])
        detector = settings['coronagraph']
        if detector.upper() == 'COR2BEACON' and settings['spacecraft'].upper() in ('STA', 'STB'):
            detector = 'COR2'
        _select_text(self.instrument, detector)
        self.saved_cor2_mode = (settings.get('image_mode', 'nearest') if is_stereo_cor_family(
            settings['spacecraft'].upper(), detector.upper()) else 'nearest')
        self.saved_top_camera = settings.get('top_camera')
        for combo, path, keys in ((self.image_source, self.image_path, ('image', 'image_folder')),
                                  (self.background_source, self.background_path,
                                   ('background_image', 'background_folder'))):
            key = next((key for key in keys if settings.get(key)), None)
            combo.setCurrentIndex(combo.findData(key) if key is not None else 0)
            path.setText(str(settings[key]) if key else '')
        self.background_time.setText(str(settings.get('background_time') or ''))
        lasco_mode = self.image_mode.findData(settings.get('image_mode', 'nearest'))
        self.image_mode.setCurrentIndex(max(0, lasco_mode))
        self.interpolation_model.setText(settings.get('interpolation_model') or '')
        self.enhancement_model.setText(settings.get('enhancement_model') or '')
        expanded = any(settings.get(key) for key in ('image', 'image_folder', 'background_image',
                                                    'background_folder', 'background_time', 'interpolation_model',
                                                    'enhancement_model')) or lasco_mode > 0
        self.details_button.setChecked(expanded)
        self._set_details_visible(expanded)
        self._update_instrument_options()

    def settings(self):
        result = dict(spacecraft=self.spacecraft.currentText().strip(),
                      coronagraph=self.instrument.currentText().strip())
        if result['spacecraft'].upper() in ('STA', 'STB') and result['coronagraph'].upper() == 'COR2BEACON':
            result['coronagraph'] = 'COR2'
        spacecraft, camera = result['spacecraft'].upper(), result['coronagraph'].upper()
        if is_stereo_cor_family(spacecraft, camera):
            if self.saved_cor2_mode in COR2_IMAGE_MODES and self.saved_cor2_mode != 'nearest':
                result['image_mode'] = self.saved_cor2_mode
            if is_stereo_cor(spacecraft, camera) and self.enhancement_model.text().strip():
                result['enhancement_model'] = self.enhancement_model.text().strip()
        cameras = composite_cameras(spacecraft, camera)
        if cameras is not None and self.saved_top_camera in cameras[1:]:
            result['top_camera'] = self.saved_top_camera
        for combo, path in ((self.image_source, self.image_path),
                            (self.background_source, self.background_path)):
            key = combo.currentData()
            if key is not None:
                value = path.text().strip()
                if not value:
                    raise ValueError('Choose a local {} path, or select automatic images/background.'.format(
                        'background' if key.startswith('background') else 'image'))
                result[key] = value
        if self.background_time.text().strip():
            result['background_time'] = self.background_time.text().strip()
        if is_lasco_family(spacecraft, camera):
            if self.image_mode.currentData() != 'nearest':
                result['image_mode'] = self.image_mode.currentData()
            if cameras is None and self.interpolation_model.text().strip():
                result['interpolation_model'] = self.interpolation_model.text().strip()
        return result


class EventSetupWindow(QtWidgets.QMainWindow):
    """Collect event settings and emit a validated Event without loading images.

    ``settings()`` returns a JSON-ready configuration and raises ValueError for
    invalid form entries. ``load_settings``/``load_json``/``save_json`` report
    errors inline and return success as a bool. The controller owns loading and
    decides when to hide this window after ``open_requested`` is emitted.
    """
    open_requested = QtCore.pyqtSignal(object)
    magnetic_changed = QtCore.pyqtSignal(object)
    closed = QtCore.pyqtSignal()

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self._panel_wheel_filter = PanelWheelFilter(self)
        self.setWindowTitle(APP_NAME + ' — Event setup')
        font = self.font()
        font.setKerning(False)
        self.setFont(font)
        self.resize(920, 820)
        self._preserved_frames = None
        self._loading = False
        self._populating = False
        self._magnetic_settings_provided = False
        self._loaded_parameters = None
        self._parameter_edits = set()
        self._loaded_warning = None
        self._warning_edited = False
        self._loaded_interval = 60.
        self._interval_edited = False
        self.view_rows = []
        central = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        scroll = QtWidgets.QScrollArea()
        self.form_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.form = QtWidgets.QWidget()
        body = QtWidgets.QVBoxLayout(self.form)
        body.setContentsMargins(0, 0, 8, 0)
        body.setSpacing(12)
        scroll.setWidget(self.form)
        root.addWidget(scroll)

        event_group = QtWidgets.QGroupBox('Event')
        event_form = QtWidgets.QFormLayout(event_group)
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setMinimumWidth(240)
        self.name_edit.setObjectName('event_name')
        event_form.addRow('Name', self.name_edit)
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.setObjectName('event_shape_model')
        self.model_combo.addItem('GCS', 'gcs')
        self.model_combo.addItem('Cone', 'cone')
        event_form.addRow(InfoLabel('CME model', 'GCS is a flux-rope-shaped reference with optional magnetic fields. Cone is an axisymmetric shape controlled by direction, axial height and half opening angle. Both support outline ensembles and volume deformation. Cone is shape-only. Each mode uses its own default session folder.'), self.model_combo)
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        self.times_edit = QtWidgets.QPlainTextEdit()
        self.times_edit.setObjectName('event_times')
        self.times_edit.setPlaceholderText('2012-07-12 17:54\n2012-07-12 18:24')
        self.times_edit.setMaximumHeight(92)
        event_form.addRow('Observation times (UTC)', self.times_edit)
        hint = QtWidgets.QLabel('One time per line or comma separated, in chronological order: YYYY-MM-DD HH:MM')
        hint.setWordWrap(True)
        event_form.addRow('', hint)
        output_row = QtWidgets.QHBoxLayout()
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setMinimumWidth(300)
        self.output_edit.setObjectName('event_output_directory')
        self.output_edit.setPlaceholderText('Default: sessions/<event name>/')
        self.output_edit.setToolTip('Leave blank to use sessions/<event name>. Changing the name then chooses a new folder.')
        self.output_browse = QtWidgets.QPushButton('Browse…')
        self.output_browse.clicked.connect(self._browse_output)
        output_row.addWidget(self.output_edit, 1)
        output_row.addWidget(self.output_browse)
        event_form.addRow('Output folder (optional)', output_row)
        self.warning_check = QtWidgets.QCheckBox('Warn when image time differs by more than')
        self.warning_check.setObjectName('event_time_warning_enabled')
        self.warning_minutes = QtWidgets.QDoubleSpinBox()
        self.warning_minutes.setObjectName('event_time_warning_minutes')
        self.warning_minutes.setRange(0, 525600)
        self.warning_minutes.setDecimals(2)
        self.warning_minutes.setSuffix(' min')
        self.warning_minutes.valueChanged.connect(self._warning_changed)
        self.warning_check.toggled.connect(self.warning_minutes.setEnabled)
        warning_row = QtWidgets.QHBoxLayout()
        warning_row.addWidget(self.warning_check)
        warning_row.addWidget(self.warning_minutes)
        warning_row.addStretch()
        event_form.addRow(warning_row)
        body.addWidget(event_group)

        self.override_group = QtWidgets.QGroupBox('Frame-specific settings')
        override_layout = QtWidgets.QVBoxLayout(self.override_group)
        self.override_note = QtWidgets.QLabel(
            'This event has different views or difference settings at different times. '
            'Those settings and times are preserved; the shared controls below are locked.')
        self.override_note.setWordWrap(True)
        override_layout.addWidget(self.override_note)
        self.replace_overrides_button = QtWidgets.QPushButton('Use shared settings instead')
        self.replace_overrides_button.setObjectName('replace_frame_overrides')
        self.replace_overrides_button.setToolTip(
            'Replace frame-specific views and differences with the first frame’s settings for every listed time.')
        self.replace_overrides_button.clicked.connect(self.use_shared_settings)
        override_layout.addWidget(self.replace_overrides_button, alignment=QtCore.Qt.AlignLeft)
        body.addWidget(self.override_group)
        self.override_group.hide()

        self.views_group = QtWidgets.QGroupBox('Observing views')
        views_outer = QtWidgets.QVBoxLayout(self.views_group)
        view_hint = QtWidgets.QLabel('Images download automatically. Expand a view to select local FITS files or folders.')
        view_hint.setWordWrap(True)
        views_outer.addWidget(view_hint)
        self.views_layout = QtWidgets.QVBoxLayout()
        self.views_layout.setContentsMargins(0, 0, 0, 0)
        views_outer.addLayout(self.views_layout)
        self.add_view_button = QtWidgets.QPushButton('Add view')
        self.add_view_button.setObjectName('add_view')
        self.add_view_button.clicked.connect(lambda: self.add_view())
        views_outer.addWidget(self.add_view_button, alignment=QtCore.Qt.AlignLeft)
        body.addWidget(self.views_group)

        self.difference_group = QtWidgets.QGroupBox('Image difference')
        difference_form = QtWidgets.QFormLayout(self.difference_group)
        self.difference_combo = QtWidgets.QComboBox()
        self.difference_combo.setObjectName('event_difference_mode')
        self.difference_combo.addItem('Base difference', 'fixed')
        self.difference_combo.addItem('Running difference', 'running')
        self.difference_combo.addItem('Raw images', 'raw')
        self.difference_combo.currentIndexChanged.connect(self._difference_changed)
        difference_form.addRow('Display', self.difference_combo)
        self.fixed_time_edit = QtWidgets.QLineEdit()
        self.fixed_time_edit.setMinimumWidth(250)
        self.fixed_time_edit.setObjectName('event_base_time')
        self.fixed_time_edit.setPlaceholderText('YYYY-MM-DD HH:MM (UTC, before all observations)')
        self.fixed_time_label = QtWidgets.QLabel('Base image time (UTC)')
        difference_form.addRow(self.fixed_time_label, self.fixed_time_edit)
        self.running_minutes = QtWidgets.QDoubleSpinBox()
        self.running_minutes.setObjectName('event_running_minutes')
        self.running_minutes.setRange(.01, 525600)
        self.running_minutes.setDecimals(2)
        self.running_minutes.setSuffix(' min earlier')
        self.running_minutes.valueChanged.connect(self._interval_changed)
        self.running_label = QtWidgets.QLabel('Background interval')
        difference_form.addRow(self.running_label, self.running_minutes)
        body.addWidget(self.difference_group)

        initial_group = self.initial_group = QtWidgets.QGroupBox('Starting GCS (optional)')
        initial_layout = QtWidgets.QVBoxLayout(initial_group)
        self.custom_parameters_check = QtWidgets.QCheckBox('Use custom starting parameters')
        self.custom_parameters_check.setObjectName('event_custom_gcs')
        initial_layout.addWidget(self.custom_parameters_check)
        self.parameters_widget = QtWidgets.QWidget()
        parameters_layout = QtWidgets.QGridLayout(self.parameters_widget)
        parameters_layout.setContentsMargins(0, 0, 0, 0)
        specs = (('lat', 'Latitude', -90, 90, 4, '°'),
                 ('lon', 'Longitude', 0, 360, 4, '°'),
                 ('tilt', 'Tilt', -90, 90, 4, '°'),
                 ('height', 'Apex height', .0001, 70, 4, ' R_sun'),
                 ('half_angle', 'Half angle', .0001, 89.9999, 4, '°'),
                 ('kappa', 'κ', .000001, .999999, 6, ''))
        self.parameter_spins = {}
        self.parameter_labels = {}
        for index, (key, label, low, high, decimals, suffix) in enumerate(specs):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setObjectName('event_initial_'+key)
            spin.setDecimals(decimals)
            spin.setRange(low, high)
            spin.setSuffix(suffix)
            spin.setMinimumWidth(120)
            spin.valueChanged.connect(lambda value, key=key: self._parameter_changed(key))
            self.parameter_spins[key] = spin
            row, col = divmod(index, 3)
            caption = self.parameter_labels[key] = QtWidgets.QLabel(label)
            parameters_layout.addWidget(caption, 2*row, col)
            parameters_layout.addWidget(spin, 2*row+1, col)
        initial_layout.addWidget(self.parameters_widget)
        initial_hint = self.initial_hint = QtWidgets.QLabel('Require κ < sin(half-angle). Leave custom parameters off to use the usual saved/example fit.')
        initial_hint.setWordWrap(True)
        initial_layout.addWidget(initial_hint)
        self.custom_parameters_check.toggled.connect(self.parameters_widget.setEnabled)
        self.custom_parameters_check.toggled.connect(self.parameters_widget.setVisible)
        body.addWidget(initial_group)
        from .magnetic_settings import MagneticSettings
        self.magnetic_settings = MagneticSettings()
        self.magnetic_settings.configuration_changed.connect(self._magnetic_changed)
        body.addWidget(self.magnetic_settings)
        body.addStretch()

        self.error_label = QtWidgets.QLabel()
        self.error_label.setObjectName('event_setup_status')
        self.error_label.setWordWrap(True)
        root.addWidget(self.error_label)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumHeight(8)
        self.progress.hide()
        root.addWidget(self.progress)
        actions = QtWidgets.QHBoxLayout()
        self.load_button = QtWidgets.QPushButton('Load event…')
        self.load_button.setObjectName('load_event_json')
        self.load_button.clicked.connect(self._choose_load)
        self.save_button = QtWidgets.QPushButton('Save event…')
        self.save_button.setObjectName('save_event_json')
        self.save_button.clicked.connect(self._choose_save)
        self.open_button = QtWidgets.QPushButton('Open event')
        self.open_button.setObjectName('open_event')
        self.open_button.setDefault(True)
        self.open_button.clicked.connect(self._open_event)
        actions.addWidget(self.load_button)
        actions.addWidget(self.save_button)
        actions.addStretch()
        actions.addWidget(self.open_button)
        root.addLayout(actions)
        self.setCentralWidget(central)
        self.load_settings(settings)

    def add_view(self, settings=None):
        row = _ViewRow(settings, self.views_group)
        row.removed.connect(self.remove_view)
        self.views_layout.addWidget(row)
        self.view_rows.append(row)
        return row

    def remove_view(self, row):
        if row in self.view_rows:
            self.view_rows.remove(row)
            self.views_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()

    def _difference_changed(self):
        mode = self.difference_combo.currentData()
        self.fixed_time_edit.setVisible(mode == 'fixed')
        self.fixed_time_label.setVisible(mode == 'fixed')
        self.running_minutes.setVisible(mode == 'running')
        self.running_label.setVisible(mode == 'running')

    def _parameter_changed(self, key):
        if not self._populating:
            self._parameter_edits.add(key)

    def _warning_changed(self):
        if not self._populating:
            self._warning_edited = True

    def _interval_changed(self):
        if not self._populating:
            self._interval_edited = True

    def _apply_preservation_lock(self):
        preserved = self._preserved_frames is not None
        self.override_group.setVisible(preserved)
        self.times_edit.setReadOnly(preserved)
        self.views_group.setEnabled(not preserved)
        self.difference_group.setEnabled(not preserved)

    def use_shared_settings(self):
        """Explicitly replace frame overrides with the displayed first-frame settings."""
        self._preserved_frames = None
        self._apply_preservation_lock()
        self.set_error('')

    def load_settings(self, settings):
        """Validate before replacing the form; retain heterogeneous frame settings."""
        try:
            if isinstance(settings, Event):
                settings = settings.manifest()
            event = parse_event(settings)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.set_error(str(error))
            return False
        frames = [frame.manifest() for frame in event.frames]
        first = frames[0]
        self._populating = True
        self._preserved_frames = deepcopy(frames) if any(
            frame['views'] != first['views'] or frame['background'] != first['background']
            for frame in frames[1:]) else None
        self.model_combo.setCurrentIndex(self.model_combo.findData(event.model))
        self.name_edit.setText(event.name)
        self.times_edit.setPlainText('\n'.join(utc_string(frame.time) for frame in event.frames))
        output = settings.get('output_directory')
        default_output = parse_event(dict(settings, output_directory=None)).output_directory
        self.output_edit.setText(str(output) if output is not None and event.output_directory != default_output else '')
        self.warning_check.setChecked(event.max_time_offset_minutes is not None)
        self.warning_minutes.setValue(event.max_time_offset_minutes if event.max_time_offset_minutes is not None else 10.)
        self.warning_minutes.setEnabled(self.warning_check.isChecked())
        self._loaded_warning = event.max_time_offset_minutes
        self._warning_edited = False
        for row in list(self.view_rows):
            self.remove_view(row)
        for view in first['views']:
            self.add_view(view)
        background = first['background']
        self.difference_combo.setCurrentIndex(self.difference_combo.findData(background['mode']))
        self.fixed_time_edit.setText(background.get('time', ''))
        self.running_minutes.setValue(background.get('minutes', 60.))
        self._loaded_interval = background.get('minutes', 60.)
        self._interval_edited = False
        self._difference_changed()
        parameters = event.initial_parameters or default_parameters(event.model)
        for key, spin in self.parameter_spins.items():
            spin.setValue(parameters[key])
        self._loaded_parameters = deepcopy(event.initial_parameters)
        self._parameter_edits.clear()
        self.custom_parameters_check.setChecked(event.initial_parameters is not None)
        self.parameters_widget.setEnabled(self.custom_parameters_check.isChecked())
        self.parameters_widget.setVisible(self.custom_parameters_check.isChecked())
        self._magnetic_settings_provided = event.magnetic_settings_provided
        magnetic = event.magnetic_inputs
        if not event.magnetic_settings_provided:
            try:
                saved = parse_event(json.loads((event.output_directory/'event.json').read_text()))
                current_identity, saved_identity = event.manifest(), saved.manifest()
                current_identity.pop('magnetic_inputs', None)
                saved_identity.pop('magnetic_inputs', None)
                if current_identity == saved_identity:
                    magnetic = saved.magnetic_inputs
            except (OSError, ValueError, TypeError, KeyError):
                pass
        self.magnetic_settings.set_configuration(magnetic)
        self._model_changed()
        self._apply_preservation_lock()
        self._populating = False
        self.set_error('')
        return True

    def settings(self):
        if self._preserved_frames is not None:
            times = deepcopy(self._preserved_frames)
            shared = {}
        else:
            times = [part.strip() for part in re.split(r'[,\r\n]+', self.times_edit.toPlainText()) if part.strip()]
            background = dict(mode=self.difference_combo.currentData())
            if background['mode'] == 'fixed':
                background['time'] = self.fixed_time_edit.text().strip()
            elif background['mode'] == 'running':
                background['minutes'] = (self.running_minutes.value() if self._interval_edited else
                                         self._loaded_interval)
            shared = dict(views=[row.settings() for row in self.view_rows], background=background)
        parameters = None
        if self.custom_parameters_check.isChecked():
            parameters = {key: (self._loaded_parameters[key] if self._loaded_parameters is not None and
                                key not in self._parameter_edits else spin.value())
                          for key, spin in self.parameter_spins.items()}
        warning = None
        if self.warning_check.isChecked():
            warning = (self._loaded_warning if self._loaded_warning is not None and not self._warning_edited else
                       self.warning_minutes.value())
        result = dict(name=self.name_edit.text().strip(), times=times,
                      output_directory=self.output_edit.text().strip() or None,
                      max_time_offset_minutes=warning, initial_parameters=parameters, **shared)
        if self.model_combo.currentData() == 'cone':
            result['model'] = 'cone'
            if parameters is not None:
                result['initial_parameters'] = dict(parameters, model='cone', tilt=0., kappa=0.)
        magnetic = None if self.model_combo.currentData() == 'cone' else self.magnetic_settings.configuration()
        if magnetic is not None or self._magnetic_settings_provided:
            result['magnetic_inputs'] = magnetic
        parse_event(result)
        return result

    def _model_changed(self, *unused):
        cone = self.model_combo.currentData() == 'cone'
        if not hasattr(self, 'magnetic_settings'):
            return
        self.initial_group.setTitle('Starting cone (optional)' if cone else 'Starting GCS (optional)')
        self.output_edit.setPlaceholderText('Default: sessions/<event name>_cone/' if cone else 'Default: sessions/<event name>/')
        self.output_edit.setToolTip('Cone sessions default to a separate <event name>_cone folder.' if cone else 'Leave blank to use sessions/<event name>. Changing the name chooses a new folder.')
        self.initial_hint.setText('Cone half opening angle is half the full opening. Axial height measures the tip along the propagation axis. Cone mode has no magnetic field.' if cone else 'Require κ < sin(half-angle). Leave custom parameters off to use the usual saved/example fit.')
        self.parameter_labels['half_angle'].setText('Half opening angle ψ' if cone else 'Half angle α')
        self.parameter_labels['height'].setText('Axial height' if cone else 'Apex height')
        for key in ('tilt', 'kappa'):
            self.parameter_spins[key].setVisible(not cone)
            self.parameter_labels[key].setVisible(not cone)
        self.magnetic_settings.setVisible(not cone)
        if not self._populating:
            self._loaded_parameters = None
            self._parameter_edits.update(self.parameter_spins)
            self.parameter_spins['kappa'].setMinimum(0. if cone else .000001)
            self.parameter_spins['kappa'].setValue(0. if cone else min(.25, .5*math.sin(math.radians(self.parameter_spins['half_angle'].value()))))
            self.parameter_spins['tilt'].setValue(0.)

    def _magnetic_changed(self, values):
        if not self._populating and not self._loading:
            self._magnetic_settings_provided = True
            self.magnetic_changed.emit(values)

    def focus_magnetic(self):
        QtCore.QTimer.singleShot(0, lambda: self.form_scroll.ensureWidgetVisible(self.magnetic_settings.hint, 12, 12))
        self.magnetic_settings.setFocus()

    def set_existing_event(self, active):
        self.open_button.setText('Apply changes' if active else 'Open event')

    def parsed_event(self):
        return parse_event(self.settings())

    def _open_event(self):
        if self._loading:
            return
        try:
            event = self.parsed_event()
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.set_error(str(error))
            return
        self.set_error('')
        self.open_requested.emit(event)

    def set_loading(self, loading, message=None):
        self._loading = bool(loading)
        self.form.setEnabled(not self._loading)
        for button in (self.open_button, self.load_button, self.save_button):
            button.setEnabled(not self._loading)
        self.progress.setVisible(self._loading)
        self.error_label.setStyleSheet('')
        self.error_label.setText(message if message is not None else ('Opening event…' if loading else ''))

    def set_error(self, message):
        self.error_label.setStyleSheet('color: #b33b2e;' if message else '')
        self.error_label.setText(str(message))

    def confirm_overwrite(self, folder):
        dialog = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning,
            'Replace saved session?',
            'This folder has a saved session with a different CME model, views or image backgrounds.',
            parent=self)
        dialog.setInformativeText(
            'Overwrite removes the previous saved fits, outlines, members and image caches '
            'and starts a new session in the same folder:\n\n{}\n\n'
            'Choose Edit settings to change the event name, times or output folder instead.'.format(folder))
        edit = dialog.addButton('Edit settings', QtWidgets.QMessageBox.RejectRole)
        overwrite = dialog.addButton('Overwrite previous session', QtWidgets.QMessageBox.DestructiveRole)
        dialog.setDefaultButton(edit)
        dialog.setEscapeButton(edit)
        dialog.exec_()
        return dialog.clickedButton() is overwrite

    def _browse_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Choose event output folder', self.output_edit.text())
        if path:
            self.output_edit.setText(path)

    def load_json(self, path):
        try:
            settings = json.loads(Path(path).read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError) as error:
            self.set_error(str(error))
            return False
        return self.load_settings(settings)

    def save_json(self, path):
        try:
            settings = self.settings()
            Path(path).write_text(json.dumps(settings, indent=2)+'\n', encoding='utf-8')
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            self.set_error(str(error))
            return False
        self.set_error('')
        return True

    def _choose_load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load event settings', '', 'Event JSON (*.json);;All files (*)')
        if path:
            self.load_json(path)

    def _choose_save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save event settings', '', 'Event JSON (*.json)')
        if path:
            self.save_json(path)

    def closeEvent(self, event):
        if self._loading:
            event.ignore()
            return
        event.accept()
        self.closed.emit()
