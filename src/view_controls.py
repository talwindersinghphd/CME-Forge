"""One View menu for display layers; scientific inputs stay in their panels."""

from .shape_models import is_cone
import numpy as np
from PyQt5 import QtCore, QtWidgets

FORMAT = 'gcs-display-settings-v1'
DEFAULT_SHELL_OPACITY = .20
DEFAULTS = dict(traced_outlines=True, gcs_fit=True, deformed_outline=True,
                projected_shell=True, projected_field_lines=False, gcs_shell=True,
                ensemble_original=True, ensemble_deformed=False,
                shell=True, field_lines=False, shell_opacity=DEFAULT_SHELL_OPACITY,
                gcs_style='grid', histogram_source='original')


def references_differ(first, second):
    """Compare shell geometry with periodic longitude and unlabelled-axis tilt."""
    if first.get('model', 'gcs') != second.get('model', 'gcs'):
        return True
    for key in first:
        if key == 'model':
            if first[key] != second.get(key, 'gcs'):
                return True
            continue
        delta = first[key]-second[key]
        period = {'lon': 360., 'tilt': 180.}.get(key)
        if period is not None:
            delta = (delta+period/2) % period-period/2
        if not np.isclose(delta, 0., rtol=0., atol=1e-10):
            return True
    return False


class ViewControls(QtCore.QObject):
    changed = QtCore.pyqtSignal()

    def __init__(self, gui):
        super().__init__(gui)
        self.gui, self.restoring = gui, False
        self.menu = gui.menuBar().addMenu('View')
        self.menu.setToolTipsVisible(True)
        self.actions = {}
        self._contexts = {}
        self.menu.addSection('Coronagraph overlays')
        for key, label in [('traced_outlines', 'Traced outlines'),
                           ('gcs_fit', 'GCS (green)'),
                           ('deformed_outline', 'Deformed CME outline (orange)'),
                           ('projected_shell', 'Deformed CME shell on images'),
                           ('projected_field_lines', 'Field lines on images')]:
            self.add_toggle(key, label)
        self.actions['projected_field_lines'].setEnabled(False)
        self.actions['projected_shell'].setToolTip('The deformed surface and its orange wire grid on each image. Shell opacity controls both.')
        self.actions['gcs_fit'].setToolTip('The selected member’s GCS reference before deformation. GCS parameters stay fixed during deformation fitting.')
        ensembles = self.menu.addMenu('Ensemble outlines')
        ensembles.setToolTipsVisible(True)
        for name, label, help_text in (
                ('original', 'GCS ensemble (green)', 'All uncertainty-search GCS members, before deformation fitting.'),
                ('deformed', 'Deformed ensemble (orange)', 'All final checked member shapes with deformation applied.')):
            self.add_toggle('ensemble_'+name, label, menu=ensembles)
            self.actions['ensemble_'+name].setToolTip(help_text+' The manual Seed is excluded. Pending and failed members have no final deformed outline.')
            self.actions['ensemble_'+name].setEnabled(False)
        self.mark_context(0, {0})
        start = len(self.menu.actions())
        self.menu.addSection('3D CME layers')
        self.add_toggle('gcs_shell', 'GCS shell (green)')
        self.actions['gcs_shell'].setToolTip('The selected member’s GCS shell before deformation, matching the green GCS on the images.')
        self.mark_context(start, {2})
        start = len(self.menu.actions())
        self.reference_dialog = None
        self.gcs_reference_action = self.menu.addAction('GCS reference and parameters…')
        self.gcs_reference_action.setToolTip('Inspect the GCS reference and its six parameters for the current shape or selected ensemble member.')
        self.gcs_reference_action.triggered.connect(self.show_gcs_reference)
        self.mark_context(start, {0, 2})
        start = len(self.menu.actions())
        self.add_toggle('shell', 'Deformed CME shell (orange)')
        self.actions['shell'].setToolTip('The deformed surface and its orange wire grid. Shell opacity controls both.')
        self.add_toggle('field_lines', 'Magnetic field lines')
        self.actions['field_lines'].setEnabled(False)
        self.mark_context(start, {2})
        start = len(self.menu.actions())
        opacity_action = QtWidgets.QWidgetAction(gui)
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(14, 6, 14, 8)
        layout.addWidget(QtWidgets.QLabel('Shell opacity'))
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(round(100*DEFAULT_SHELL_OPACITY))
        self.opacity.setMinimumWidth(130)
        self.opacity.setToolTip('0% hides the shell; 100% makes it opaque. Changes are immediate.')
        self.opacity_label = QtWidgets.QLabel('20%')
        self.opacity_label.setMinimumWidth(self.opacity_label.fontMetrics().horizontalAdvance('100%'))
        layout.addWidget(self.opacity, 1)
        layout.addWidget(self.opacity_label)
        opacity_action.setDefaultWidget(row)
        self.menu.addAction(opacity_action)
        self.opacity.valueChanged.connect(self.opacity_changed)
        self.mark_context(start, {0, 2})
        self.image_action = QtWidgets.QWidgetAction(gui)
        self.image_action.setText('Image appearance')
        self.image_action.setToolTip('Adjust brightness and contrast for the displayed coronagraph images.')
        self.image_button = QtWidgets.QPushButton(self.image_action.text())
        self.image_button.setFont(gui._image_zoom_button.font())
        self.image_button.setToolTip(self.image_action.toolTip())
        self.image_button.clicked.connect(self.image_action.trigger)
        self.image_action.setDefaultWidget(self.image_button)
        self.image_action.triggered.connect(self.show_images)
        self.image_dialog = QtWidgets.QDialog(gui)
        self.image_dialog.setWindowTitle('Image appearance')
        self.image_dialog.resize(440, 620)
        dialog_layout = QtWidgets.QVBoxLayout(self.image_dialog)
        dialog_layout.addWidget(gui._image_tab)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(self.image_dialog.hide)
        dialog_layout.addWidget(close)
        self.button = QtWidgets.QPushButton()
        self.button.setText('View')
        self.button.setMinimumWidth(90)
        self.button.setToolTip('Display layers for the current figure tab.')
        self.button.setMenu(self.menu)
        self.button_action = QtWidgets.QWidgetAction(gui)
        self.button_action.setDefaultWidget(self.button)
        self.toolbar = QtWidgets.QToolBar('View', gui)
        self.toolbar.setMovable(False)
        self.toolbar.addAction(self.button_action)
        self.zoom_action = QtWidgets.QWidgetAction(gui)
        self.zoom_action.setDefaultWidget(gui._zoom_controls)
        self.toolbar.addAction(self.zoom_action)
        self.toolbar.addAction(self.image_action)
        from .tie_point_gui import TiePointTool
        self.tie_point = TiePointTool(gui)
        self.tie_point.button.setFont(gui._image_zoom_button.font())
        self.toolbar.addAction(self.tie_point.action)
        gui.addToolBar(self.toolbar)
        gui._figure_tabs.currentChanged.connect(self.sync_context)
        self.menu.aboutToShow.connect(self.sync_context)
        self.sync_context()

    def attach_to_toolbar(self, toolbar):
        previous = self.toolbar
        for action in (self.button_action, self.zoom_action, self.image_action, self.tie_point.action):
            previous.removeAction(action)
            toolbar.addAction(action)
        self.toolbar = toolbar
        self.button.setFont(self.gui.font())
        self.gui.removeToolBar(previous)
        previous.deleteLater()

    def mark_context(self, start, contexts):
        for action in self.menu.actions()[start:]:
            self._contexts[action] = contexts

    def sync_context(self, index=None):
        index = self.gui._figure_tabs.currentIndex() if index is None else index
        context = 0 if index == 0 else 2
        self.image_action.setVisible(context == 0)
        self.tie_point.action.setVisible(context == 0)
        self.button.setEnabled(True)
        self.menu.menuAction().setEnabled(True)
        for action, contexts in self._contexts.items():
            action.setVisible(context in contexts)
        if is_cone(self.gui.get_params_dict()):
            for key in ('projected_field_lines', 'field_lines'):
                self.actions[key].setEnabled(False)
                self.actions[key].setToolTip('Cone mode is shape-only; no magnetic field is prescribed.')
        names = {0: 'Coronagraphs', 2: '3D CME'}
        self.button.setToolTip('Display options for '+names[context])

    def add_toggle(self, key, label, menu=None):
        action = (self.menu if menu is None else menu).addAction(label)
        action.setCheckable(True)
        action.setChecked(DEFAULTS[key])
        action.toggled.connect(self.update)
        self.actions[key] = action

    def enabled(self, key):
        if key in ('field_lines', 'projected_field_lines') and is_cone(self.gui.get_params_dict()):
            return False
        return self.actions[key].isChecked()

    def opacity_changed(self, value):
        self.opacity_label.setText('{}%'.format(value))
        self.update()

    def update(self, *args):
        if self.restoring:
            return
        if not self.enabled('traced_outlines'):
            self.gui._uncertainty.stop_editing()
        self.apply_overlays()
        self.changed.emit()

    def apply_overlays(self):
        fitted = self.is_fitted_reference()
        for artist in self.gui._mesh_plots:
            artist.set_visible(self.enabled('gcs_fit'))
            artist.set_color('forestgreen')
            artist.set_linestyle('-')
        for artist in self.gui._uncertainty.lines.values():
            artist.set_visible(self.enabled('traced_outlines'))
        for artist in self.gui._uncertainty._manual_overlay_artists.values():
            artist.set_visible(not fitted and self.enabled('gcs_fit'))
        ensemble = getattr(self.gui, '_ensemble', None)
        if ensemble is not None:
            ensemble.outlines.paint()
        shape = getattr(self.gui, '_deformation', None)
        if shape is not None:
            for artist in shape.overlay:
                artist.set_visible(self.enabled('deformed_outline'))
            shape.coronagraphs.apply_view()
        self.gui._figure.canvas.draw_idle()

    def is_fitted_reference(self):
        # A retained fit must not redisplay the separate manual-search overlay.
        shape = getattr(self.gui, '_deformation', None)
        if shape is None:
            return False
        fit = shape.result or {}
        return bool(fit.get('status') not in (None, 'failed') or fit.get('workflow_stages') or
                    np.any(shape.model.coefficients != 0) or references_differ(shape.baseline, shape.starting_gcs))

    def show_images(self):
        self.image_dialog.show()
        self.image_dialog.raise_()
        self.image_dialog.activateWindow()

    def show_gcs_reference(self):
        if self.reference_dialog is None:
            from .gcs_reference_gui import GCSReferenceDialog
            self.reference_dialog = GCSReferenceDialog(self.gui)
        self.reference_dialog.refresh()
        self.reference_dialog.show()
        self.reference_dialog.raise_()
        self.reference_dialog.activateWindow()

    def state(self):
        return dict(format=FORMAT, shell_opacity=self.opacity.value()/100,
                    gcs_style='grid',
                    histogram_source=self.gui.histogram_source.currentData(),
                    **{key: action.isChecked() for key, action in self.actions.items()})

    @staticmethod
    def validate_state(data):
        if data is None:
            return None
        if not isinstance(data, dict) or data.get('format') != FORMAT:
            raise ValueError('Unsupported saved display settings.')
        result = dict(DEFAULTS, **{key: data[key] for key in DEFAULTS if key in data})
        for key in ['traced_outlines', 'gcs_fit', 'deformed_outline', 'projected_shell',
                    'projected_field_lines', 'gcs_shell',
                    'shell', 'field_lines',
                    'ensemble_original', 'ensemble_deformed']:
            if not isinstance(result[key], bool):
                raise ValueError('Saved layer visibility must be true or false.')
        # Collapse legacy duplicate GCS switches, retaining an enabled green layer.
        for old, key in (('starting_gcs_fit', 'gcs_fit'), ('starting_gcs_shell', 'gcs_shell'),
                         ('ensemble_adjusted', 'ensemble_original')):
            if old in data:
                if not isinstance(data[old], bool):
                    raise ValueError('Saved layer visibility must be true or false.')
                result[key] = result[key] or data[old]
        opacity = result['shell_opacity']
        if isinstance(opacity, bool) or not isinstance(opacity, (int, float)) or not np.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError('Saved shell opacity must be between 0 and 1.')
        if result['gcs_style'] not in ['grid', 'point cloud']:
            raise ValueError('Unsupported GCS display style.')
        # Older sessions may request points; the app now always uses wireframes.
        result['gcs_style'] = 'grid'
        if result['histogram_source'] not in ('original', 'joint', 'compare_overlay', 'compare_side_by_side'):
            raise ValueError('Unsupported histogram source.')
        # Legacy joint-fit comparison selections reopen on the unchanged GCS seeds.
        result['histogram_source'] = 'original'
        return dict(result, format=FORMAT)

    def restore(self, data):
        values = self.validate_state(data)
        if values is None:
            return
        self.restoring = True
        try:
            for key, action in self.actions.items():
                action.setChecked(values[key])
            self.opacity.setValue(round(100*values['shell_opacity']))
            self.gui.histogram_source.setCurrentIndex(self.gui.histogram_source.findData(values['histogram_source']))
        finally:
            self.restoring = False
        self.update()
