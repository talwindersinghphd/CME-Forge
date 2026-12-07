"""A separate, small magnetic-input panel and a 3D field-line preview."""

from .shape_models import is_cone, reference_scale
import numpy as np
from PyQt5 import QtCore, QtWidgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from .magnetic_config import (magnetic_configuration, INPUT_FORMATS, DEFAULT_WINDING_RATIO,
                              MAX_WINDING_RATIO, WINDING_RATIO_HELP, validate_winding_ratio)
from .deformation import Deformation, native_to_hgs, reference_mesh
from .field_rendering import colored_paths, FieldInteraction
from .magnetic_field import MagneticField, MagneticInputs, INPUT_FORMAT, export_magnetic
from .outline_uncertainty import surface_faces
from .shape_io import signature
from .utils.axes3d import set_equal_3d_scale
from .utils.figure_page import FigurePage
from .utils.qt_canvas import FigureCanvas
from .utils.widgets import CompactDoubleSpinBox
from .view_controls import DEFAULT_SHELL_OPACITY


class MagneticPanel:
    def __init__(self, shape_panel):
        self.shape = shape_panel
        self.gui = gui = shape_panel.gui
        self.result = None
        self.member_label = 'Seed'
        self.rendering = None
        self.view = gui._view_controls
        self.opacity, self.opacity_label = self.view.opacity, self.view.opacity_label
        self.shell, self.colorbar = None, None
        self.shape_wire = None
        self.gcs_shell, self.legend, self._legend_layers = None, None, None
        self.field_artists = []
        self._geometry_key = None
        self._reveal_result = True
        self._active = False
        self._configured = False
        self._configured_inputs = None
        self._failed_key = None
        self._requested_key = None
        self.timer = QtCore.QTimer(gui)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.start(reveal=False))
        self.body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.body)
        note = QtWidgets.QLabel('Prescribe a magnetic field inside the fitted shape. '
            'The outlines determine geometry; these inputs determine the field.')
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.poloidal, self.toroidal = CompactDoubleSpinBox(), CompactDoubleSpinBox()
        for control in [self.poloidal, self.toroidal]:
            control.setDecimals(5)
            control.setRange(0, 1e6)
            control.setSingleStep(.1)
            control.setKeyboardTracking(False)
        self.poloidal.setSpecialValueText('0 (untwisted)')
        self.toroidal.setSpecialValueText('Enter flux')
        self.poloidal.setToolTip('Unsigned poloidal flux through a full-length material ribbon. 1 here means 10^21 Mx.')
        self.toroidal.setToolTip('Unsigned toroidal/axial flux through a complete cross-section. 1 here means 10^21 Mx.')
        self.winding = CompactDoubleSpinBox()
        self.winding.setDecimals(2)
        self.winding.setRange(1, MAX_WINDING_RATIO)
        self.winding.setSingleStep(.5)
        self.winding.setValue(DEFAULT_WINDING_RATIO)
        self.winding.setKeyboardTracking(False)
        self.winding.setToolTip(WINDING_RATIO_HELP)
        self.helicity, self.polarity = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.helicity.addItem('+1: right-handed', 1)
        self.helicity.addItem('-1: left-handed', -1)
        self.polarity.addItem('+1: along axis', 1)
        self.polarity.addItem('-1: opposite axis', -1)
        self.polarity.setToolTip('The positive reference axis runs from the native negative-Y leg, over the apex, to the positive-Y leg. Arrows show the actual field direction.')
        form.addRow('Poloidal flux [10²¹ Mx]', self.poloidal)
        form.addRow('Toroidal flux [10²¹ Mx]', self.toroidal)
        form.addRow('Front/legs winding ratio', self.winding)
        form.addRow('Helicity sign / handedness', self.helicity)
        form.addRow('Axial polarity', self.polarity)
        layout.addLayout(form)
        explanation = QtWidgets.QLabel('Fluxes refer to the full model rope. Lines are shown above '
            'the solar surface. Handedness sets the twist sense; polarity sets arrow direction.')
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        row = QtWidgets.QHBoxLayout()
        self.show = QtWidgets.QPushButton('Generate field')
        self.cancel = QtWidgets.QPushButton('Cancel')
        self.cancel.setEnabled(False)
        self.show.clicked.connect(lambda: self.start(reveal=True))
        self.cancel.clicked.connect(self.stop)
        row.addWidget(self.show)
        row.addWidget(self.cancel)
        layout.addLayout(row)
        self.status = QtWidgets.QLabel('Enter magnetic fluxes, then Generate field. Use View for layer visibility and shell opacity.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        note = QtWidgets.QLabel('This is a flux-preserving initial field. Local twist can vary '
            'after deformation; force-free equilibrium is not imposed. Helicity sign is not a total helicity in Mx².')
        note.setWordWrap(True)
        layout.addWidget(note)
        actions = QtWidgets.QHBoxLayout()
        self.save = QtWidgets.QPushButton('Save Session')
        self.save.clicked.connect(gui.save)
        self.export = QtWidgets.QPushButton('Export field')
        self.export.clicked.connect(self.export_dialog)
        self.export.setEnabled(False)
        actions.addWidget(self.save)
        actions.addWidget(self.export)
        layout.addLayout(actions)
        layout.addStretch(1)
        for label in self.body.findChildren(QtWidgets.QLabel):
            if label.wordWrap():
                label.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Minimum)
        layout.setSizeConstraint(QtWidgets.QLayout.SetMinAndMaxSize)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.body)
        self.control_index = gui._control_tabs.addTab(scroll, 'Magnetic field')
        self.figure = Figure(figsize=(8, 7))
        canvas = FigureCanvas(self.figure)
        page = FigurePage(canvas)
        toolbar = NavigationToolbar2QT(canvas, gui, coordinates=False)
        gui._figure_pages.insert(1, page)
        gui._figure_toolbars.insert(1, toolbar)
        toolbar.hide()
        self.figure_index = gui._figure_tabs.insertTab(1, page, '3D CME')
        self.view.sync_context()
        self.editable = [self.poloidal, self.toroidal, self.winding, self.helicity, self.polarity,
                         self.show, self.save, self.export]
        shape_panel.editable.extend(self.editable)
        for control in [self.poloidal, self.toroidal, self.winding]:
            control.valueChanged.connect(self.invalidate)
        for control in [self.helicity, self.polarity]:
            control.currentIndexChanged.connect(self.invalidate)
        self.view.changed.connect(self.apply_view)
        for key in ('field_lines', 'projected_field_lines'):
            self.view.actions[key].toggled.connect(self.visibility_changed)
        self.clear_figure()

    def set_scene_title(self, text, fontsize=12, redraw=True):
        # A figure title stays inside the canvas when the 3D axes change aspect.
        self.title_artist = self.figure.suptitle(text, y=.98, va='top', fontsize=fontsize)
        if redraw:
            self.figure.canvas.draw_idle()

    def set_member_label(self, label):
        self.member_label = str(label)
        self.set_scene_title('CME '+self.member_label)

    def state(self):
        if self._configured_inputs is not None:
            return dict(self._configured_inputs, preview_requested=self.result is not None)
        return dict(format=INPUT_FORMAT, poloidal_flux_mx=self.poloidal.value()*1e21,
            toroidal_flux_mx=self.toroidal.value()*1e21,
            helicity_sign=self.helicity.currentData(), axial_polarity=self.polarity.currentData(),
            front_winding_ratio=self.winding.value(),
            preview_requested=self.result is not None)

    def notify(self, text):
        self.gui.statusBar().showMessage(text)

    def configure(self, data):
        """Use the event prescription and coalesce changes to an active trace."""
        data = None if is_cone(self.gui.get_params_dict()) else magnetic_configuration(data)
        if data is None:
            self.timer.stop()
            for key in ('field_lines', 'projected_field_lines'):
                action = self.view.actions[key]
                blocker = QtCore.QSignalBlocker(action)
                action.setChecked(False)
                del blocker
        if self._configured == (data is not None) and data == self._configured_inputs:
            self.refresh_availability()
            self.ensure_field()
            return
        self.timer.stop()
        self._configured, self._configured_inputs = data is not None, data
        if data is not None:
            controls = (self.poloidal, self.toroidal, self.winding, self.helicity, self.polarity)
            blockers = [QtCore.QSignalBlocker(control) for control in controls]
            self.poloidal.setValue(data['poloidal_flux_mx']/1e21)
            self.toroidal.setValue(data['toroidal_flux_mx']/1e21)
            self.winding.setValue(data['front_winding_ratio'])
            self.helicity.setCurrentIndex(self.helicity.findData(data['helicity_sign']))
            self.polarity.setCurrentIndex(self.polarity.findData(data['axial_polarity']))
            del blockers
        if self._active and self.shape.worker is not None:
            self.shape.worker.cancelled.set()
        self.invalidate(preserve_config=True)
        self.refresh_availability()
        self.ensure_field()

    def refresh_availability(self):
        if is_cone(self.gui.get_params_dict()):
            for key in ('field_lines', 'projected_field_lines'):
                self.view.actions[key].setEnabled(False)
                self.view.actions[key].setToolTip('Cone mode is shape-only; no magnetic field is prescribed.')
            return
        message = ('Calculate field lines using the magnetic values in Event setup.' if self._configured else
                   'Set magnetic values in Event setup first.')
        for key in ('field_lines', 'projected_field_lines'):
            self.view.actions[key].setEnabled(self._configured)
            self.view.actions[key].setToolTip(message)

    def wants_field(self):
        return self.view.enabled('field_lines') or self.view.enabled('projected_field_lines')

    def visibility_changed(self, checked):
        if checked:
            self._failed_key = None
        if not self.wants_field():
            self.timer.stop()
            if self._active:
                self.stop()
        else:
            self.ensure_field()

    def ensure_field(self):
        if not self._configured or not self.wants_field() or getattr(self.gui, 'loading', False):
            return
        key = self.key()
        if self.result is not None and self.result['key'] == key or self._failed_key == key:
            return
        if self._active:
            if self._requested_key != key and self.shape.worker is not None:
                self.shape.worker.cancelled.set()
            return
        if self.gui._uncertainty.is_running():
            return
        if not self.timer.isActive():
            self.timer.start(180)

    @staticmethod
    def validate_state(data):
        if data is None:
            return None
        if not isinstance(data, dict) or data.get('format') not in INPUT_FORMATS:
            raise ValueError('Unsupported saved magnetic inputs.')
        for name in ['poloidal_flux_mx', 'toroidal_flux_mx']:
            value = data.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1e27:
                raise ValueError('Saved magnetic flux is outside its supported range.')
        for name in ['helicity_sign', 'axial_polarity']:
            if isinstance(data.get(name), bool) or data.get(name) not in [-1, 1]:
                raise ValueError('Saved magnetic signs must be +1 or -1.')
        if not isinstance(data.get('preview_requested', False), bool):
            raise ValueError('Invalid saved magnetic preview flag.')
        if data.get('preview_requested') and data['toroidal_flux_mx'] <= 0:
            raise ValueError('A magnetic preview needs positive toroidal flux.')
        if 'shell_opacity' in data:
            opacity = data['shell_opacity']
            if isinstance(opacity, bool) or not isinstance(opacity, (int, float)) or not np.isfinite(opacity) or not 0 <= opacity <= 1:
                raise ValueError('Saved shell opacity must be between 0 and 1.')
        return dict(data, format=INPUT_FORMAT, front_winding_ratio=validate_winding_ratio(
            data.get('front_winding_ratio', DEFAULT_WINDING_RATIO)))

    def restore(self, data):
        data = self.validate_state(data)
        if data is None:
            return
        self.timer.stop()
        self.poloidal.setValue(data['poloidal_flux_mx']/1e21)
        self.toroidal.setValue(data['toroidal_flux_mx']/1e21)
        self.winding.setValue(data['front_winding_ratio'])
        self.helicity.setCurrentIndex(self.helicity.findData(data['helicity_sign']))
        self.polarity.setCurrentIndex(self.polarity.findData(data['axial_polarity']))
        if 'shell_opacity' in data:
            self.opacity.setValue(round(100*data['shell_opacity']))
        self.invalidate()
        if data.get('preview_requested'):
            self.timer.start(0)

    def key(self):
        state = self.state()
        state.pop('preview_requested')
        state.pop('shell_opacity', None)
        return signature(dict(parameters=self.gui.get_params_dict(),
                              deformation=self.shape.model.to_dict(), magnetic=state))

    def apply_view(self, redraw=True):
        field_visible = self.result is not None and self.view.enabled('field_lines')
        if self.gcs_shell is not None:
            self.gcs_shell.set_visible(self.view.enabled('gcs_shell'))
            self.gcs_shell.set_color('forestgreen')
            self.gcs_shell.set_linestyle('-')
        if self.rendering is not None:
            if not field_visible:
                self.rendering.end(redraw=False)
            self.rendering.set_shell_visible(self.view.enabled('shell'))
        elif self.shell is not None:
            self.shell.set_visible(self.view.enabled('shell'))
        if self.shell is not None:
            self.shell.set_alpha(self.opacity.value()/100)
        if self.shape_wire is not None:
            self.shape_wire.set_visible(self.view.enabled('shell'))
            self.shape_wire.set_alpha(min(.9, self.opacity.value()/100*4))
        for artist in self.field_artists:
            artist.set_visible(field_visible)
        if self.colorbar is not None:
            self.colorbar.ax.set_visible(field_visible)
        layers = (self.view.enabled('gcs_shell'), self.view.enabled('shell'))
        if self.gcs_shell is not None and layers != self._legend_layers:
            if self.legend is not None:
                self.legend.remove()
            handles = []
            if layers[0]:
                handles.append(Line2D([], [], color='forestgreen', linestyle='-', linewidth=1,
                                      label='Cone' if is_cone(self.gui.get_params_dict()) else 'GCS'))
            if layers[1]:
                handles.append(Patch(facecolor='#e58b47', alpha=.5, label='Deformed CME'))
            self.legend = self.figure.axes[0].legend(handles=handles, loc='upper right',
                fontsize=8, frameon=False) if handles else None
            self._legend_layers = layers
        self.refresh_availability()
        self.ensure_field()
        if redraw:
            self.figure.canvas.draw_idle()

    def invalidate(self, *args, preserve_config=False):
        if not preserve_config:
            self._configured_inputs = None
        self._failed_key = None
        self.timer.stop()
        self.result = None
        self.shape.coronagraphs.clear_field()
        self.export.setEnabled(False)
        self.status.setText('Magnetic inputs changed.')
        self.clear_figure()
        self.ensure_field()

    def geometry_changed(self):
        if self.result is not None and self.result['key'] != self.key():
            self.invalidate(preserve_config=True)
            self.status.setText('Shape changed. Generate field to update the magnetic structure.')
        elif self._geometry_key != self.geometry_key():
            self._failed_key = None
            self.clear_figure()
        self.ensure_field()

    def geometry_key(self):
        return signature(dict(reference=self.gui.get_params_dict(), deformation=self.shape.model.to_dict()))

    def clear_figure(self):
        try:
            self.draw()
        except ValueError as exc:
            if self.rendering is not None:
                self.rendering.close()
                self.rendering = None
            self.shell, self.colorbar, self.field_artists = None, None, []
            self.shape_wire = None
            self.gcs_shell, self.legend, self._legend_layers = None, None, None
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.axis('off')
            ax.text(.5, .5, 'Adjust the GCS to show a valid 3D volume.\n'+str(exc),
                    ha='center', va='center', wrap=True, transform=ax.transAxes)
            self.apply_view()

    def start(self, reveal=True):
        if not reveal and (not self._configured or not self.wants_field()):
            return
        if self.gui._uncertainty.is_running() or getattr(self.gui, 'loading', False):
            return
        try:
            from .deform_gui import ShapeWorker
            if reveal:
                # Preserve the older programmatic Generate API while the visible
                # controls now live in Event setup.
                data = magnetic_configuration(self.state())
                self._configured, self._configured_inputs = True, data
                controller = getattr(self.gui, 'controller', None)
                if controller is not None:
                    from dataclasses import replace
                    controller.event = replace(controller.event, magnetic_inputs=data)
            inputs = MagneticInputs.from_dict(self.state())
            parameters = self.gui.get_params_dict().copy()
            deformation = Deformation(self.shape.model.coefficients, self.shape.model.anchor_mode)
            model = MagneticField(parameters, deformation, inputs)
            key = self.key()
            def task(cancelled, progress):
                return dict(model=model, preview=model.preview(cancelled), key=key)
            self.shape.timer.stop()
            self.timer.stop()
            self.shape._operation_error = None
            self.shape.worker = worker = ShapeWorker(task, self.gui)
            worker.completed.connect(self.completed)
            worker.failed.connect(self.failed)
            worker.finished.connect(self.shape.finished)
            self._active, self._requested_key = True, key
            self._reveal_result = reveal
            worker.start()
            self.gui._uncertainty.stop_editing()
            self.gui._uncertainty.set_running(True)
            for control in self.shape.editable:
                control.setEnabled(False)
            self.cancel.setEnabled(True)
            self.shape.cancel.setEnabled(True)
            self.status.setText('Generating field lines through the deformed volume…')
            self.notify('Calculating magnetic field lines…')
        except Exception as exc:
            self._failed_key = self.key()
            self.status.setText(str(exc))
            self.notify('Cannot calculate magnetic field: '+str(exc))

    def stop(self):
        if self._active:
            self._failed_key = self.key()
            self.shape.stop()
            self.status.setText('Cancelling field-line generation…')

    def completed(self, result):
        if result['preview'] is None:
            if self._failed_key != self.key():
                self._failed_key = result['key']
            self.status.setText('Field-line generation cancelled.')
            self.notify('Magnetic field calculation cancelled.')
            return
        if result['key'] != self.key():
            self.invalidate(preserve_config=True)
            return
        self.result = result
        if self._reveal_result:
            self.view.actions['field_lines'].setChecked(True)
            self.view.actions['projected_field_lines'].setChecked(True)
        try:
            self.draw()
            self.shape.coronagraphs.set_field(result, self.rendering.collection.norm)
        except Exception as exc:
            self.failed(str(exc) or type(exc).__name__)
            return
        if self.gui.statusBar().currentMessage() == 'Calculating magnetic field lines…':
            self.gui.statusBar().clearMessage()
        self.status.setText('Reference turns: {:.4g}. Colors show strength; arrows show direction. '
            'Use View to show or hide layers. Save Session keeps the inputs.'.format(result['model'].turns))

    def failed(self, details):
        self._failed_key = self._requested_key or self.key()
        self.result = None
        self.shape.coronagraphs.clear_field()
        self.clear_figure()
        self.status.setText('Cannot generate field: '+details.strip().splitlines()[-1])
        self.notify(self.status.text())

    def finished(self):
        self._active = False
        self.cancel.setEnabled(False)
        self.export.setEnabled(self.result is not None)
        self.ensure_field()

    def draw(self):
        camera = next(((ax.elev, ax.azim) for ax in self.figure.axes if hasattr(ax, 'elev')), None)
        if self.rendering is not None:
            self.rendering.close()
        self.rendering = None
        self.shell, self.colorbar, self.field_artists = None, None, []
        self.shape_wire = None
        self.gcs_shell, self.legend, self._legend_layers = None, None, None
        self.figure.clear()
        ax = self.figure.add_subplot(111, projection='3d')
        p, d = self.gui.get_params_dict(), self.shape.model
        rotation = native_to_hgs(p)
        reference = reference_mesh(p, 6, 12, 24)
        gcs = reference @ rotation.T
        mesh = d.evaluate(reference, reference_scale(p)) @ rotation.T
        rings = gcs.reshape((6+12)*2-3, 24, 3)
        wireframe = list(rings)+list(np.swapaxes(rings, 0, 1))
        self.gcs_shell = Line3DCollection(wireframe, colors='forestgreen', linestyles='-', linewidths=.65, alpha=.85)
        ax.add_collection3d(self.gcs_shell)
        faces = surface_faces((6+12)*2-3, 24)
        self.shell = Poly3DCollection(mesh[faces], facecolor='#e58b47',
            edgecolor='none', alpha=self.opacity.value()/100)
        ax.add_collection3d(self.shell)
        deformed_rings = mesh.reshape((6+12)*2-3, 24, 3)
        deformed_wires = list(deformed_rings)+list(np.swapaxes(deformed_rings, 0, 1))
        self.shape_wire = Line3DCollection(deformed_wires, colors='#b65c16',
                                           linestyles='-', linewidths=.55)
        ax.add_collection3d(self.shape_wire)
        if self.result is not None:
            data = self.result['preview']
            points, fields = data['points_hgs_rsun'], data['field_hgs_gauss']
            strength = np.linalg.norm(fields, axis=2)*1e5
            finite = np.isfinite(points).all(axis=2) & np.isfinite(strength) & (strength > 0)
            valid = finite[:, :-1] & finite[:, 1:]
            values = ((strength[:, :-1]+strength[:, 1:])/2)[valid]
            low, high = float(values.min()), float(values.max())
            norm = LogNorm(vmin=low, vmax=max(high, low*1.01))
            detailed = colored_paths(points, strength, norm, levels=64)
            interactive = colored_paths(points, strength, norm, levels=16)
            collection = Line3DCollection(detailed[0], cmap='viridis', norm=norm, linewidths=.9)
            collection.set_array(detailed[1])
            ax.add_collection3d(collection)
            self.field_artists.append(collection)
            self.colorbar = self.figure.colorbar(collection, ax=ax, shrink=.65, pad=.08, label='|B| [nT]')
            self.field_artists.append(ax.plot(*points[0].T, color='#303030', linewidth=1.3, linestyle='--')[0])
            for line, field in zip(points[1::4], fields[1::4]):
                visible = np.flatnonzero(np.isfinite(line).all(axis=1))
                if not len(visible):
                    continue
                for fraction in (.35, .65):
                    i = visible[int(fraction*(len(visible)-1))]
                    vector = field[i]/np.linalg.norm(field[i])
                    self.field_artists.append(ax.quiver(*line[i], *vector, length=.035*p['height'],
                        color='#282828', arrow_length_ratio=.45, linewidth=.9))
            self.rendering = FieldInteraction(ax, collection, detailed, interactive, self.shell)
        u, v = np.meshgrid(np.linspace(0, 2*np.pi, 36), np.linspace(0, np.pi, 18))
        ax.plot_surface(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v),
                        color='#f6c466', alpha=.35, linewidth=0)
        bounds = np.concatenate([mesh, gcs])
        lo, hi = np.minimum(bounds.min(axis=0), -1), np.maximum(bounds.max(axis=0), 1)
        center, span = (lo+hi)/2, max(np.max(hi-lo), 2)*.55
        ax.set(xlim=(center[0]-span, center[0]+span), ylim=(center[1]-span, center[1]+span),
               zlim=(center[2]-span, center[2]+span), xlabel='Stonyhurst X [Rsun]',
               ylabel='Stonyhurst Y [Rsun]', zlabel='Stonyhurst Z [Rsun]')
        set_equal_3d_scale(ax)
        if camera is not None:
            ax.view_init(elev=camera[0], azim=camera[1])
        self._geometry_key = self.geometry_key()
        self.apply_view(redraw=False)
        self.set_scene_title('CME '+self.member_label, redraw=False)
        self.figure.subplots_adjust(left=.06, right=.94, bottom=.12, top=.88)
        self.figure.canvas.draw_idle()

    def save_png(self, path, dpi=150):
        if self.rendering is None:
            self.figure.savefig(str(path), dpi=dpi)
        else:
            with self.rendering.full_quality():
                self.figure.savefig(str(path), dpi=dpi)

    def export_into(self, folder):
        self.geometry_changed()
        if self.result is None:
            return None
        path = export_magnetic(folder, self.result['model'], self.result['preview'], self.gui._date)
        self.save_png(path.parent/'magnetic_field.png')
        return path

    def export_dialog(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.gui, 'Export magnetic prescription and field lines')
        if not folder:
            return
        try:
            path = self.export_into(folder)
            if path:
                self.status.setText('Exported magnetic field to '+str(path))
        except Exception as exc:
            self.status.setText('Cannot export field: '+str(exc))
