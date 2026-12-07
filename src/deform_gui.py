"""One joint-fitting workflow with automatic diagnostics and a reversible reset."""

from .shape_models import cone_parameters
import copy
import json
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtWidgets
from .utils.widgets import CompactDoubleSpinBox, PositiveIntegerSpinBox
from .deformation import (Deformation, native_to_hgs, FIT_GRID, FIT_GRIDS, FIT_ANCHOR, fit_grid,
                          nearest_fit_grid, control_count, CONTROL_COUNT_MIN)
from .deform_fit import DEFAULT_TOLERANCES, make_checks, Projector, scores_for, score_rows, verification_density, compatibility, objective_name
from .shape_io import export_shape, write_json, signature, read_shape
from .search_scoring import available_cpus
from .joint_fit import TESTED_BUDGET, fit_joint_workflow, canonical_orientation
from .outline_spline import curve_inputs

DEFAULT_FIT_GRID = FIT_GRID
# Compatibility for callers that used the former GUI constant.
FIXED_GRID = DEFAULT_FIT_GRID
RASTER_RESOLUTION = 2048
SESSION_FORMAT = 'gcs-deformable-session-v2'


class ShapeWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(object)
    completed = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task, self.cancelled = task, threading.Event()

    def run(self):
        try:
            self.completed.emit(self.task(self.cancelled, self.progress.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())


class DeformationPanel:
    def __init__(self, gui):
        self.gui = gui
        self._selected_grid = DEFAULT_FIT_GRID
        self._requested_controls = control_count(DEFAULT_FIT_GRID)
        self._grid_selectors = []
        self.model = Deformation.identity(DEFAULT_FIT_GRID, FIT_ANCHOR)
        self.result = self.ensemble = self.verification = None
        self.worker = None
        self._operation_error = None
        self.last_progress, self.last_received = None, 0.
        self._live_started = None
        self.applying, self.initializing = False, True
        self.overlay, self._verified_inputs = [], None
        self.baseline = gui.get_params_dict().copy()
        self.starting_gcs = self.baseline.copy()
        self.context = 'Current shape.'
        self.timer = QtCore.QTimer(gui)
        self.timer.setSingleShot(True)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self.refresh)
        gui._control_tabs.setTabVisible(2, False)

        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        note = QtWidgets.QLabel('Fit one 3D shape to all drawn outlines while holding GCS parameters fixed. '
                               'The base can move while the Sun-center point stays fixed. '
                               'GCS is green and the deformed CME is orange.')
        note.setWordWrap(True)
        self.help_text = note.text()
        note.hide()
        self.settings = QtWidgets.QWidget()
        settings_layout = QtWidgets.QVBoxLayout(self.settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(5)
        self.rms_settings = QtWidgets.QWidget()
        rms_layout = QtWidgets.QVBoxLayout(self.rms_settings)
        rms_layout.setContentsMargins(0, 0, 0, 0)
        rms_layout.setSpacing(4)
        rms_layout.addWidget(QtWidgets.QLabel('<b>Allowed outline RMS [Rsun]</b>'))
        limits = QtWidgets.QGridLayout()
        for col, text in enumerate(['View', 'Clear', 'Uncertain']):
            limits.addWidget(QtWidgets.QLabel(text), 0, col)
        self.tolerances = {}
        for i, label in enumerate(gui._view_labels):
            limits.addWidget(QtWidgets.QLabel(label), i+1, 0)
            self.tolerances[str(i)] = {}
            for col, tier in enumerate(['1', '2'], 1):
                spin = CompactDoubleSpinBox()
                spin.setRange(.0001, 10)
                spin.setDecimals(4)
                spin.setSingleStep(.01)
                spin.setValue(DEFAULT_TOLERANCES[tier])
                spin.setKeyboardTracking(False)
                spin.setToolTip('Allowed RMS distance from your drawing to the projected shape, in solar radii.')
                self.tolerances[str(i)][tier] = spin
                limits.addWidget(spin, i+1, col)
        rms_layout.addLayout(limits)
        settings_layout.addWidget(self.rms_settings)
        options = QtWidgets.QFormLayout()
        options.setRowWrapPolicy(QtWidgets.QFormLayout.DontWrapRows)
        options.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.grid_selector = PositiveIntegerSpinBox()
        self.actual_controls = QtWidgets.QLabel()
        self.register_grid_selector(self.grid_selector, self.actual_controls)
        controls_box = QtWidgets.QWidget()
        controls_layout = QtWidgets.QHBoxLayout(controls_box)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(self.grid_selector)
        controls_layout.addWidget(self.actual_controls)
        self.budget = QtWidgets.QSpinBox()
        self.budget.setRange(20, 100000)
        self.budget.setValue(TESTED_BUDGET)
        self.budget.setToolTip('Maximum candidate trials, including GCS derivative probes. Fitting minimizes '
            'weighted RMS until improvement stalls or the budget ends. Final RMS limits are checked separately.')
        self.cpus = QtWidgets.QSpinBox()
        self.cpus.setRange(1, available_cpus())
        self.cpus.setValue(min(8, self.cpus.maximum()))
        self.cpus.setToolTip('CPU processes scoring different 3D candidates. Each candidate is checked in all traced views.')
        options.addRow('Controls', controls_box)
        self.budget_label = QtWidgets.QLabel('Trial budget')
        options.addRow(self.budget_label, self.budget)
        options.addRow('CPUs', self.cpus)
        settings_layout.addLayout(options)
        layout.addWidget(self.settings)
        row = QtWidgets.QHBoxLayout()
        self.fit_button = QtWidgets.QPushButton('Fit shape')
        self.fit_button.setToolTip(self.help_text)
        self.fit_button.clicked.connect(self.start)
        self.cancel = QtWidgets.QPushButton('Cancel')
        self.cancel.clicked.connect(self.stop)
        self.cancel.setEnabled(False)
        self.reset_button = QtWidgets.QPushButton('Reset shape')
        self.reset_button.setToolTip('Restore your starting GCS parameters and remove deformation. Drawings are kept.')
        self.reset_button.clicked.connect(self.reset)
        for button in [self.fit_button, self.cancel, self.reset_button]:
            row.addWidget(button)
        layout.addLayout(row)
        self.status = QtWidgets.QLabel('Ready to fit the current GCS to the outlines.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.diagnostics = QtWidgets.QPlainTextEdit()
        self.diagnostics.setReadOnly(True)
        self.diagnostics.setMinimumHeight(115)
        self.diagnostics.setMaximumHeight(180)
        layout.addWidget(self.diagnostics)
        actions = QtWidgets.QHBoxLayout()
        save = QtWidgets.QPushButton('Save Session')
        save.clicked.connect(gui.save)
        export = QtWidgets.QPushButton('Export shape')
        export.clicked.connect(self.export)
        load = QtWidgets.QPushButton('Load shape')
        load.clicked.connect(self.load)
        for button in [save, export, load]:
            actions.addWidget(button)
        layout.addLayout(actions)
        layout.addStretch(1)
        for label in body.findChildren(QtWidgets.QLabel):
            label.setWordWrap(True)
            label.setMinimumWidth(0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        gui._control_tabs.insertTab(2, scroll, 'Deform 3D')
        gui._control_tabs.setTabVisible(3, False)
        self.body = body
        self.editable = [self.fit_button, self.reset_button, self.grid_selector, self.budget, self.cpus, save, export, load]
        self.editable += [s for tiers in self.tolerances.values() for s in tiers.values()]
        from .coronagraph_layers import CoronagraphLayers
        self.coronagraphs = CoronagraphLayers(self)
        from .magnetic_gui import MagneticPanel
        self.magnetic = MagneticPanel(self)
        self.figure = self.magnetic.figure
        from .ensemble_live_view import EnsembleLiveView
        self.live_view = EnsembleLiveView(gui)
        self.live_timer = QtCore.QTimer(gui)
        self.live_timer.setInterval(1000)
        self.live_timer.timeout.connect(self.update_live_display)
        gui._view_controls.changed.connect(self.live_view_changed)
        gui._figure_tabs.currentChanged.connect(lambda unused: self.render_live())
        self.initializing = False
        self.timer.start()

    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def stop(self):
        if self.worker:
            self.worker.cancelled.set()
            self.status.setText('Cancelling. The best completed candidate will be retained.')

    def limits(self):
        return {v: {t: s.value() for t, s in row.items()} for v, row in self.tolerances.items()}

    def scientific_inputs(self, annotations=None):
        annotations = self.gui._uncertainty.annotation_payload() if annotations is None else annotations
        return copy.deepcopy(dict(date=self.gui._date.isoformat(), images=annotations['images'],
                    reference=self.gui.get_params_dict(), tier_outlines=annotations['tier_outlines'],
                    deformation_objective='mean_squared_rms_rsun', **curve_inputs(annotations)))

    def invalidate(self, *args):
        if self.initializing or self.applying:
            return
        if hasattr(self.gui, '_ensemble'):
            self.gui._ensemble.inputs_changed()
        self.result = self.ensemble = self.verification = None
        self._verified_inputs = None
        self.context = 'Current shape.'
        self.diagnostics.clear()
        self._operation_error = None
        self.status.setText('Inputs changed. Updating fit errors…')
        self.timer.start()

    def baseline_changed(self):
        now = self.gui.get_params_dict()
        if now != self.baseline:
            self.baseline = now.copy()
            if not self.applying:
                self.starting_gcs = now.copy()
                if hasattr(self.gui, '_ensemble'):
                    self.gui._ensemble.manual_reference = now.copy()
            self.invalidate()

    def selected_grid(self):
        """The shared single/ensemble choice, distinct from a browsed member map."""
        return self._selected_grid

    def requested_controls(self):
        """Requested count, which can differ from the actual supported count."""
        return self._requested_controls

    @staticmethod
    def grid_for_model(model):
        # Preserve exact grids in current free-base exports, including counts
        # outside the former two presets. Old plane-anchored files retain their
        # established minimum-grid migration.
        if model.anchor_mode == FIT_ANCHOR:
            return fit_grid(model.grid)
        for grid in FIT_GRIDS:
            if all(a <= b for a, b in zip(model.grid, grid)):
                return grid
        return fit_grid(model.grid)

    @staticmethod
    def validate_grid_selection(grid, requested_controls=None):
        grid = fit_grid(grid)
        requested = control_count(grid) if requested_controls is None else requested_controls
        nearest = nearest_fit_grid(requested)
        if requested != control_count(grid) and control_count(nearest) != control_count(grid):
            raise ValueError('Requested deformation controls disagree with the saved actual grid.')
        return grid, int(requested)

    def register_grid_selector(self, control, feedback):
        control.setKeyboardTracking(False)
        control.setToolTip('Enter a desired control count. The nearest supported count is used '
            '(minimum {}). A fitted shape may need Reset shape before a different '
            'resolution can be applied. This request is shared by single fits and ensemble members.'
            .format(CONTROL_COUNT_MIN))
        feedback.setWordWrap(True)
        self._grid_selectors.append((control, feedback))
        self.set_grid_selection(self.selected_grid(), self.requested_controls())
        control.valueChanged.connect(self.request_controls)

    def set_grid_selection(self, grid, requested_controls=None):
        grid, requested = self.validate_grid_selection(grid, requested_controls)
        self._selected_grid, self._requested_controls = grid, requested
        actual = control_count(grid)
        suffix = ' (minimum supported)' if requested < CONTROL_COUNT_MIN else ''
        for control, feedback in self._grid_selectors:
            blocker = QtCore.QSignalBlocker(control)
            control.setValue(requested)
            del blocker
            feedback.setText('Using {} controls{}'.format(actual, suffix))

    def request_controls(self, requested):
        grid = nearest_fit_grid(requested)
        # A stored grid may have a different axis order from the canonical
        # nearest-count representative. Keep it when the actual count is equal.
        if control_count(grid) == control_count(self.selected_grid()):
            grid = self.selected_grid()
        self.change_grid(grid, requested_controls=requested)

    def change_grid(self, grid, requested_controls=None):
        grid, requested = self.validate_grid_selection(grid, requested_controls)
        if self.initializing or self.applying or self.gui._uncertainty.is_running():
            self.set_grid_selection(self.selected_grid(), self.requested_controls())
            return
        if grid == self.selected_grid():
            # Changing 215 to a request of 216 changes only the preference, not
            # the physical shape, fit evidence or checkpoint compatibility.
            self.set_grid_selection(grid, requested)
            return
        incompatible = any(a > b for a, b in zip(self.model.grid, grid))
        if incompatible and np.any(self.model.coefficients != 0):
            self.set_grid_selection(self.selected_grid(), self.requested_controls())
            self.status.setText('Reset shape before applying this requested resolution. '
                                'The current fitted shape has been kept.')
            if hasattr(self.gui, '_ensemble'):
                self.gui._ensemble.status.setText(self.status.text())
            return
        model = (Deformation.identity(grid, FIT_ANCHOR) if incompatible
                 else self.fixed_model(self.model, grid))
        self.set_grid_selection(grid, requested)
        self.model = model
        self.invalidate()
        self.context = '{} requested; using {} deformation controls.'.format(requested, control_count(grid))
        self.refresh()

    @staticmethod
    def fixed_model(model, grid=None):
        # Re-anchoring a legacy map and increasing Bernstein degree preserve the
        # complete physical map. Never silently approximate a degree reduction.
        grid = DeformationPanel.grid_for_model(model) if grid is None else fit_grid(grid)
        model = model.with_anchor(FIT_ANCHOR)
        return model.elevated(tuple(max(a, b) for a, b in zip(model.grid, grid)))

    def reference(self, parameters):
        keys = set(self.gui.get_params_dict())
        if not isinstance(parameters, dict) or set(parameters) != keys:
            raise ValueError('Starting GCS must contain all six parameters.')
        p = {}
        for key, value in parameters.items():
            if key == 'model':
                p[key] = value
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError('Starting GCS parameters must be finite numbers.')
            p[key] = float(value)
        if not 0 <= p['lon'] <= 360:
            p['lon'] %= 360
        while p['tilt'] < -90 or p['tilt'] > 90:
            p['tilt'] += 180 if p['tilt'] < -90 else -180
        return self.gui.validate_gcs_parameters(p)

    def reset_reference(self, data, fallback):
        if data.get('starting_gcs') is not None:
            return self.reference(data['starting_gcs'])
        provenance = data.get('provenance') or {}
        if provenance.get('starting_gcs') is not None:
            return self.reference(provenance['starting_gcs'])
        fit = data.get('fit') or {}
        fit = fit.get('optimizer_result') or fit
        if fit.get('starting_gcs') is not None:
            return self.reference(fit['starting_gcs'])
        stages = fit.get('workflow_stages') or []
        if stages and stages[0].get('result', {}).get('parameters'):
            return self.reference(stages[0]['result']['parameters'])
        original = provenance.get('reference') or provenance.get('annotations', {}).get('reference')
        return self.reference(original or fallback)

    def reset(self):
        if self.is_running():
            return
        self.applying = True
        try:
            self.gui.set_gcs_parameters(self.starting_gcs, preserve_search=True)
            self.baseline = self.gui.get_params_dict().copy()
            self.model = Deformation.identity(self.selected_grid(), FIT_ANCHOR)
        finally:
            self.applying = False
        self.invalidate()
        self.context = 'Starting GCS restored.'
        self.refresh()

    def prepared(self):
        annotations = self.gui._uncertainty.annotation_payload()
        images = dict(enumerate(self.gui._images))
        checks = make_checks(annotations['tier_outlines'], images, None, **curve_inputs(annotations))
        traced = {c['view']: images[c['view']] for c in checks}
        return checks, Projector(traced, self.gui._date, RASTER_RESOLUTION, verification_density(self.model.grid))

    def has_outlines(self):
        return any(len(arc) >= 2 for tiers in self.gui._uncertainty.tier_outlines.values()
                   for arcs in tiers.values() for arc in arcs)

    def show_scores(self, rows):
        lines = ['Current outline RMS [Rsun]']
        for row in rows:
            lines.append('{} / tier {}: {:.5f}'.format(
                self.gui._view_labels[row['view']], row['tier'], row['rms_rsun']))
        self.diagnostics.setPlainText('\n'.join(lines))

    def refresh_scores(self):
        if self.is_running():
            return
        if not self.has_outlines():
            self.verification = None
            self._verified_inputs = None
            self.diagnostics.setPlainText('Draw an outline to measure fit errors.')
            self.status.setText('Draw outlines, adjust the starting GCS, then click Fit shape.')
            return
        key = signature(dict(inputs=self.scientific_inputs(), deformation=self.model.to_dict()))
        if key != self._verified_inputs:
            checks, projector = self.prepared()
            errors, ratios = scores_for(checks, projector(self.gui.get_params_dict(), self.model))
            self.verification = dict(scores=score_rows(checks, errors), compatible=compatibility(checks, errors), objective=objective_name(checks),
                                     resolution=RASTER_RESOLUTION, mesh_density=projector.density)
            self._verified_inputs = key
        self.show_scores(self.verification['scores'])
        if self.result is not None:
            self.result['verification'] = self.verification
            self.result['compatible'] = self.verification['compatible']
            prefix = 'Cancelled. Best completed candidate retained.' if self.result.get('status') == 'cancelled' else 'Fit finished.'
        else:
            prefix = self.context
        self.status.setText(prefix)

    def refresh(self):
        if self.is_running():
            return
        try:
            self.preview()
            self.refresh_scores()
            self.magnetic.geometry_changed()
        except (ValueError, FloatingPointError) as exc:
            self.verification = None
            self._verified_inputs = None
            self.diagnostics.setPlainText(str(exc))
            self.status.setText('Cannot measure the current shape. Adjust the GCS or outlines.')

    def preview(self):
        if self.is_running():
            return
        for artist in self.overlay:
            artist.remove()
        self.overlay.clear()
        p = self.gui.get_params_dict()
        self.draw_3d(p, self.model)
        self.coronagraphs.set_shape(p, self.model)
        if self.magnetic.result is not None and self.magnetic.rendering is not None:
            self.coronagraphs.set_field(self.magnetic.result, self.magnetic.rendering.collection.norm)
        for view, image in enumerate(self.gui._images):
            try:
                b = Projector({view: image}, self.gui._date, 512)(p, self.model)[view]
            except ValueError:
                continue
            self.overlay.append(self.gui._axes[view].plot(b[:, 0], b[:, 1], '.', color='#ed791e',
                ms=1.5, scalex=False, scaley=False, zorder=4)[0])
        self.gui._view_controls.apply_overlays()
        self.gui._figure.canvas.draw_idle()

    def draw_3d(self, p, d):
        self.magnetic.geometry_changed()

    def start(self):
        if self.is_running():
            return
        try:
            checks, projector = self.prepared()
            grid = self.selected_grid()
            if any(a > b for a, b in zip(self.model.grid, grid)):
                if np.any(self.model.coefficients != 0):
                    self.status.setText('Reset shape before fitting at this requested resolution, or restore the current resolution. '
                                        'The displayed shape has been kept.')
                    return
                self.model = Deformation.identity(grid, FIT_ANCHOR)
            p, d = self.gui.get_params_dict().copy(), self.fixed_model(self.model, grid)
            settings = dict(max_evaluations=TESTED_BUDGET, cpus=self.cpus.value())
            self._operation_error = None
            def task(cancel, progress):
                return fit_joint_workflow(p, d, checks, projector, **settings, cancelled=cancel, progress=progress)
            self.gui._uncertainty.stop_editing()
            self.timer.stop()
            self.magnetic.timer.stop()
            self.gui._uncertainty.stop_overlay_preview()
            self.stop_live_preview()
            self._live_started = time.monotonic()
            self.worker = ShapeWorker(task, self.gui)
            self.worker.progress.connect(self.progress)
            self.worker.completed.connect(self.completed)
            self.worker.failed.connect(self.failed)
            self.worker.finished.connect(self.finished)
            self.gui._uncertainty.set_running(True)
            for control in self.editable:
                control.setEnabled(False)
            self.cancel.setEnabled(True)
            self.diagnostics.setPlainText('Waiting for the first scored shape. Running RMS values will be provisional.')
            self.status.setText('Fitting the GCS and shape together… Cancel retains the best completed candidate.')
            self.live_timer.start()
            self.worker.start()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot fit shape', str(exc))

    def progress(self, info):
        if not self.live_timer.isActive():
            return
        # Keep only the latest compact display snapshot. The timer coalesces
        # solver reports; rendering never scores a candidate or changes inputs.
        self.last_progress = {key: info[key] for key in
            ('evaluations', 'evaluation_budget', 'cpu_workers', 'phase', 'stage_name') if key in info}
        if info.get('best') is not None:
            self.last_progress['best'] = copy.deepcopy({key: info['best'][key] for key in
                ('parameters', 'deformation', 'scores', 'cost') if key in info['best']})
        self.last_received = time.monotonic()
        self.update_live_status()

    def update_live_status(self):
        info = self.last_progress
        if info is None:
            return
        elapsed = int(max(0., time.monotonic()-(self._live_started or self.last_received)))
        cancelling = self.worker is not None and self.worker.cancelled.is_set()
        self.status.setText('{}{}… Trials: {:,} / {:,}. CPUs: {}. Elapsed {:02d}:{:02d}.'.format(
            'Cancelling; ' if cancelling else '', info.get('phase', 'Refining shape'),
            info.get('evaluations', 0), info.get('evaluation_budget', self.budget.value()),
            info.get('cpu_workers', self.cpus.value()), elapsed//60, elapsed % 60))
        lines = ['Running outline RMS — provisional [Rsun]']
        scores = (info.get('best') or {}).get('scores', [])
        for row in scores:
            tier = {'1': 'clear', '2': 'uncertain'}.get(str(row['tier']), 'outline')
            lines.append('{} / {}: {:.5f}'.format(self.gui._view_labels[row['view']], tier, row['rms_rsun']))
        if not scores:
            lines.append('Waiting for the first scored shape.')
        lines.append('The completed shape receives an independent fine RMS check.')
        self.diagnostics.setPlainText('\n'.join(lines))

    def update_live_display(self):
        if self.live_timer.isActive():
            self.update_live_status()
            self.render_live()

    def render_live(self):
        if not self.live_timer.isActive() or self.last_progress is None:
            return
        try:
            self.live_view.set_snapshot(dict(self.last_progress, status='fitting', starting_gcs=self.starting_gcs.copy(),
                stage_name=self.last_progress.get('stage_name', self.last_progress.get('phase', 'Joint fit'))))
        except Exception as error:
            self.live_view.stop(clear=False)
            self.gui.statusBar().showMessage('Live preview unavailable: '+str(error))

    def live_view_changed(self):
        if self.live_timer.isActive():
            self.render_live()
            self.live_view.apply_view()

    def stop_live_preview(self):
        self.live_timer.stop()
        self.live_view.stop()
        self.last_progress = None
        self._live_started = None

    def completed(self, result, preserve_grid=False):
        self.stop_live_preview()
        try:
            raw = Deformation.from_dict(result['deformation'])
            model = (raw.with_anchor(FIT_ANCHOR) if preserve_grid
                     else self.fixed_model(raw, self.selected_grid()))
            parameters, model = canonical_orientation(result['parameters'], model)
            p = self.reference(parameters)
            self.applying = True
            try:
                self.model = model
                self.gui.set_gcs_parameters(p, preserve_search=True)
                self.baseline = self.gui.get_params_dict().copy()
                result.pop('boundaries', None)
                result['parameters'] = self.baseline.copy()
                result['deformation'] = self.model.to_dict()
                result['search_compatible'] = result['compatible']
                self.result, self.ensemble = result, None
                self.verification, self._verified_inputs = None, None
            finally:
                self.applying = False
        except Exception:
            self.failed(traceback.format_exc())

    def failed(self, details):
        self.stop_live_preview()
        self._operation_error = details.strip().splitlines()[-1]
        self.status.setText('Shape operation failed: '+self._operation_error)
        self.diagnostics.setPlainText(self._operation_error)

    def finished(self):
        self.stop_live_preview()
        worker, self.worker = self.worker, None
        self.gui._uncertainty.set_running(False)
        for control in self.editable:
            control.setEnabled(True)
        self.cancel.setEnabled(False)
        self.magnetic.finished()
        if worker:
            worker.deleteLater()
        self.refresh()
        if self._operation_error:
            self.status.setText('Fit failed. '+self._operation_error)

    def state(self, inputs=None):
        return dict(format=SESSION_FORMAT, inputs=self.scientific_inputs() if inputs is None else inputs, starting_gcs=self.starting_gcs.copy(),
            deformation=self.model.to_dict(), fit=self.result, verification=self.verification, ensemble=self.ensemble,
            magnetic_inputs=self.magnetic.state(),
            view_settings=self.gui._view_controls.state(),
            settings=dict(budget=TESTED_BUDGET, cpus=self.cpus.value(),
                          fit_method=(self.result or {}).get('fit_mode', 'joint'), grid=list(self.model.grid),
                          deformation_grid=list(self.selected_grid()), requested_controls=self.requested_controls(),
                          anchor_mode=self.model.anchor_mode, resolution=RASTER_RESOLUTION, smoothness=0, magnitude=0))

    def save_state(self, folder, render=True):
        self.timer.stop()
        if render:
            self.refresh()
        write_json(Path(folder)/'deformable.json', self.state())
        if render:
            self.magnetic.save_png(Path(folder)/'shape_3d.png')
            if self.magnetic.result is not None:
                self.magnetic.save_png(Path(folder)/'magnetic_field.png')

    def restore_state(self):
        path = getattr(self.gui, 'session_folder', Path('.'))/'deformable.json'
        if not path.exists():
            return
        data = json.loads(path.read_text())
        if data.get('format') not in ('gcs-deformable-session-v1', SESSION_FORMAT):
            raise ValueError('Unsupported deformable session.')
        inputs, current = data['inputs'], self.scientific_inputs()
        for key in ['date', 'images', 'reference', 'tier_outlines']:
            if signature(inputs[key]) != signature(current[key]):
                raise ValueError('Saved deformation has different '+key+'.')
        if signature(curve_inputs(inputs)) != signature(curve_inputs(current)):
            raise ValueError('Saved deformation has different smooth outline curves.')
        raw = Deformation.from_dict(data['deformation'])
        settings = data.get('settings', {})
        if 'requested_controls' in settings and settings['requested_controls'] is None:
            raise ValueError('Saved requested deformation controls must be a positive integer.')
        grid, requested = self.validate_grid_selection(
            settings.get('deformation_grid', self.grid_for_model(raw)), settings.get('requested_controls'))
        model = self.fixed_model(raw, grid)
        starting = self.reset_reference(data, inputs['reference'])
        magnetic = self.magnetic.validate_state(data.get('magnetic_inputs'))
        display = self.gui._view_controls.validate_state(data.get('view_settings'))
        settings = data.get('settings', {})
        cpus, budget = settings.get('cpus', self.cpus.value()), settings.get('budget', TESTED_BUDGET)
        for value in [cpus, budget]:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('Saved CPU count and budget must be positive integers.')
        if data['format'] == 'gcs-deformable-session-v1' and budget < self.budget.minimum():
            budget = TESTED_BUDGET
        if not self.budget.minimum() <= budget <= self.budget.maximum():
            raise ValueError('Saved budget is outside its supported range.')
        values = []
        for view, tiers in self.tolerances.items():
            for tier, control in tiers.items():
                value = inputs.get('tolerances_rsun', self.limits())[view][tier]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not control.minimum() <= value <= control.maximum():
                    raise ValueError('Saved outline RMS limit is outside its supported range.')
                values.append((control, value))
        self.applying = True
        try:
            self.model, self.starting_gcs = model, starting
            self.set_grid_selection(grid, requested)
            self.result, self.ensemble = data.get('fit'), data.get('ensemble')
            self.verification, self._verified_inputs = None, None
            for control, value in values:
                control.setValue(value)
            self.budget.setValue(TESTED_BUDGET)
            self.cpus.setValue(min(cpus, self.cpus.maximum()))
            self.context = 'Saved shape restored.'
        finally:
            self.applying = False
        self.magnetic.restore(magnetic)
        self.gui._view_controls.restore(display)
        self.timer.start()

    def export(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.gui, 'Export 3D shape and volume map')
        if not folder:
            return
        try:
            self.refresh_scores()
            provenance = dict(self.scientific_inputs(), starting_gcs=self.starting_gcs.copy(),
                              requested_controls=(self.requested_controls() if control_count(self.model.grid) ==
                                  control_count(self.selected_grid()) else control_count(self.model.grid)),
                              magnetic_inputs=self.magnetic.state(), view_settings=self.gui._view_controls.state())
            fit = dict(self.verification, optimizer_result=self.result) if self.verification else None
            path = export_shape(folder, self.gui.get_params_dict(), self.model, self.gui._date,
                                provenance=provenance, fit=fit, ensemble=self.ensemble)
            self.magnetic.export_into(folder)
            self.status.setText('Exported shape to '+str(path))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot export shape', str(exc))

    def load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.gui, 'Load exported shape', '', 'JSON (*.json)')
        if not path:
            return
        try:
            data, raw = read_shape(path)
            grid = self.grid_for_model(raw)
            try:
                grid, requested = self.validate_grid_selection(
                    grid, data.get('provenance', {}).get('requested_controls'))
            except ValueError:
                # Export provenance is only a preference hint. A stale hint
                # cannot invalidate the independently valid physical map.
                grid, requested = self.validate_grid_selection(grid)
            model = self.fixed_model(raw, grid)
            reference = (cone_parameters(dict(data['reference_cone'], model='cone'))
                         if data.get('model') == 'cone' else data['reference_gcs'])
            parameters, model = canonical_orientation(reference, model)
            p = self.reference(parameters)
            starting = self.reset_reference(data, p)
            magnetic = self.magnetic.validate_state(data.get('provenance', {}).get('magnetic_inputs'))
            display = self.gui._view_controls.validate_state(data.get('provenance', {}).get('view_settings'))
            if magnetic is not None and np.dot(native_to_hgs(reference)[:, 1],
                                              native_to_hgs(p)[:, 1]) < 0:
                # A tilt half-turn preserves the volume but swaps the named legs.
                magnetic['axial_polarity'] *= -1
            self.applying = True
            try:
                self.model, self.starting_gcs = model, starting
                self.set_grid_selection(grid, requested)
                self.gui.set_gcs_parameters(p, preserve_search=True)
                self.baseline = self.gui.get_params_dict().copy()
            finally:
                self.applying = False
            self.invalidate()
            self.context = 'Loaded shape.'
            self.refresh()
            self.magnetic.restore(magnetic)
            self.gui._view_controls.restore(display)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot load shape', str(exc))
