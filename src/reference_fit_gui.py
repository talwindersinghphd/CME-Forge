"""Background best-reference fitting in the outline editor."""
import copy
import threading
import traceback

from PyQt5 import QtCore, QtWidgets

from .deformation import Deformation, FIT_ANCHOR
from .deform_fit import Projector, make_checks
from .outline_spline import curve_inputs
from .reference_fit import METHOD, fit_reference
from .shape_io import signature
from .shape_models import model_label
from .search_scoring import available_cpus
from .reference_fit_parallel import projection_maps
from .reference_fit_preview import ReferenceFitLiveView, project_wireframes


class ReferenceFitWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(object)
    completed = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, parameters, checks, images, date, evaluations, seed, parent, cpus=1, display_images=None):
        super().__init__(parent)
        self.parameters, self.checks, self.images = parameters, checks, images
        self.date, self.evaluations, self.seed = date, evaluations, seed
        self.cancelled = threading.Event()
        self.cpus = cpus
        self.views = {view: (image.data.shape, dict(image.meta))
                      for view, image in (images if display_images is None else display_images).items()}
        self.preview_images = None
        self.preview_key, self.preview_wires = None, {}

    def emit_progress(self, info):
        preview = info.get('preview')
        if preview is not None:
            key = signature(preview)
            if key != self.preview_key:
                if self.preview_images is None:
                    self.preview_images = projection_maps(self.views)
                self.preview_wires = project_wireframes(preview['parameters'], self.preview_images, self.date)
                self.preview_key = key
            info = dict(info, wireframes=self.preview_wires, preview_key=self.preview_key)
        self.progress.emit(info)

    def run(self):
        try:
            result = fit_reference(self.parameters, self.checks,
                Projector(self.images, self.date, resolution=512),
                max_evaluations=self.evaluations, seed=self.seed,
                cancelled=self.cancelled, progress=self.emit_progress, cpus=self.cpus)
            self.completed.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class ReferenceFitPanel:
    def __init__(self, gui):
        self.gui, self.worker, self.result = gui, None, None
        self.pending, self.error, self.applying = None, None, False
        self.live_view = None
        label = model_label(gui.get_params_dict())
        self.box = QtWidgets.QGroupBox('Best-fit '+label)
        layout = QtWidgets.QVBoxLayout(self.box)
        note = QtWidgets.QLabel('Draw the visible edge in each view, then fit the model. '
            'The best fit becomes Seed for uncertainties and deformation.')
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('Maximum evaluations'))
        self.evaluations = QtWidgets.QSpinBox()
        self.evaluations.setRange(100, 100000)
        self.evaluations.setSingleStep(500)
        self.evaluations.setValue(4000)
        self.evaluations.setToolTip('Total model trials, including global search, local refinement and denser final checks. '
            'More trials can improve difficult fits.')
        row.addWidget(self.evaluations)
        layout.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('CPUs'))
        self.cpus = QtWidgets.QSpinBox()
        self.cpus.setRange(1, available_cpus())
        self.cpus.setValue(min(4, available_cpus()))
        self.cpus.setToolTip('Maximum CPU workers. Global candidates run in parallel; local refinement '
            'shares the same workers across traced views. One CPU runs without child processes.')
        row.addWidget(self.cpus)
        layout.addLayout(row)
        self.button = QtWidgets.QPushButton('Find best-fit '+label)
        self.button.clicked.connect(self.start_or_cancel)
        layout.addWidget(self.button)
        self.progress = QtWidgets.QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QtWidgets.QLabel('Fits all traced views together. Multiple viewpoints help resolve depth.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        form = gui._uncertainty._form
        form.insertWidget(form.count()-1, self.box)
        gui._uncertainty.edit_controls.extend([self.evaluations, self.cpus])

    @staticmethod
    def input_signature(annotation):
        return signature(dict({key: annotation[key] for key in
            ('epoch_utc', 'images', 'reference', 'tier_outlines')}, **curve_inputs(annotation)))

    def saved_report(self, annotation):
        if (self.result is not None and self.result.get('input_signature') ==
                self.input_signature(annotation)):
            return copy.deepcopy(self.result)
        return None

    def settings(self):
        return dict(cpus=self.cpus.value(), max_evaluations=self.evaluations.value())

    def restore_report(self, annotation):
        settings = annotation.get('reference_fit_settings', {})
        if isinstance(settings, dict):
            for key, control in (('cpus', self.cpus), ('max_evaluations', self.evaluations)):
                value = settings.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    control.setValue(min(value, control.maximum()))
        report = annotation.get('reference_fit')
        if (isinstance(report, dict) and report.get('method') == METHOD and report.get('verified')
                and report.get('input_signature') == self.input_signature(
                    self.gui._uncertainty.annotation_payload())):
            self.result = copy.deepcopy(report)
            self.show_result(report)

    def is_running(self):
        # Remain busy until the GUI has consumed the finished signal too.
        return self.worker is not None

    def invalidate(self):
        if self.applying:
            return
        if self.result is not None:
            try:
                if self.saved_report(self.gui._uncertainty.annotation_payload()) is not None:
                    return
            except (ValueError, FloatingPointError):
                pass
        self.result = None
        self.status.setText('Fit or outlines updated. Run best-fit search when ready.')

    def update_controls(self, active):
        own = self.is_running()
        self.button.setEnabled(own or not active)
        self.button.setText('Cancel best-fit search' if own else
                            'Find best-fit '+model_label(self.gui.get_params_dict()))
        self.evaluations.setEnabled(not active)
        self.cpus.setEnabled(not active)

    def cancel(self):
        if self.worker is not None:
            self.worker.cancelled.set()
            self.button.setEnabled(False)
            self.status.setText('Cancelling; checking the best retained candidates…')

    def start_or_cancel(self):
        if self.is_running():
            self.cancel()
            return
        panel = self.gui._uncertainty
        if panel.is_running():
            return
        try:
            panel.stop_editing()
            annotation = panel.annotation_payload()
            images = dict(enumerate(self.gui._images))
            checks = make_checks(annotation['tier_outlines'], images, **curve_inputs(annotation))
            images = {view: images[view] for view in {c['view'] for c in checks}}
        except (ValueError, OSError) as error:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot fit outlines', str(error))
            return
        self.pending, self.error = None, None
        if self.live_view is None:
            self.live_view = ReferenceFitLiveView(self.gui)
        self.worker = ReferenceFitWorker(copy.deepcopy(annotation['reference']), checks, images,
            self.gui._date, self.evaluations.value(), panel.seed.value(), self.gui,
            cpus=self.cpus.value(), display_images=dict(enumerate(self.gui._images)))
        self.worker.progress.connect(self.show_progress)
        self.worker.completed.connect(self.receive)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.finished)
        panel.set_running(True)
        self.progress.setRange(0, self.evaluations.value())
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText('Estimating latitude/longitude from the outlines…')
        self.worker.start()

    def show_progress(self, info):
        self.progress.setValue(info['evaluations'])
        if self.live_view is not None:
            self.live_view.queue(info)
        preview = info.get('preview')
        rms = preview['rms_rsun'] if preview is not None else info.get('rms_rsun')
        text = '{}\n{} / {} evaluations · {} CPUs'.format(info['phase'], info['evaluations'],
                                                          info['max_evaluations'], info['cpu_workers'])
        if rms is not None:
            text += ' · RMS {:.4f} RSun'.format(rms)
        self.status.setText(text)

    def receive(self, result):
        self.pending = result

    def failed(self, error):
        self.error = error

    def finished(self):
        worker, self.worker = self.worker, None
        try:
            if self.live_view is not None:
                self.live_view.stop()
            if self.error:
                self.status.setText('Best-fit search failed: '+self.error.strip().splitlines()[-1])
                self.gui._uncertainty.report.setPlainText(self.error)
            elif self.pending is not None and self.pending['verified']:
                self.apply_result(self.pending)
            else:
                self.status.setText('Search cancelled before a model could be checked.')
        except Exception:
            self.status.setText('Could not apply best fit; see fit details.')
            self.gui._uncertainty.report.setPlainText(traceback.format_exc())
        finally:
            self.gui._uncertainty.set_running(False)
            self.progress.hide()
            self.pending = None
            if worker is not None:
                worker.deleteLater()

    def apply_result(self, result):
        self.applying = True
        shape = getattr(self.gui, '_deformation', None)
        try:
            if shape is not None:
                shape.applying = True
            try:
                self.gui.set_gcs_parameters(result['parameters'], preserve_search=True)
                if shape is not None:
                    shape.model = Deformation.identity(shape.selected_grid(), FIT_ANCHOR)
                    shape.baseline = self.gui.get_params_dict().copy()
                    shape.starting_gcs = shape.baseline.copy()
            finally:
                if shape is not None:
                    shape.applying = False
            self.gui._uncertainty.invalidate()
            if hasattr(self.gui, '_ensemble'):
                self.gui._ensemble.source_search = None
                self.gui._ensemble.clear_search_progress()
                self.gui._ensemble.use_manual_seed(include_result=False)
            self.result = copy.deepcopy(result)
            self.result['input_signature'] = self.input_signature(
                self.gui._uncertainty.annotation_payload())
            self.show_result(result)
            if shape is not None:
                shape.timer.start()
        finally:
            self.applying = False

    def show_result(self, result):
        rows = ['{} Tier {}: {:.5f} RSun'.format(self.gui._view_labels[row['view']], row['tier'], row['rms_rsun'])
                for row in result['scores']]
        self.gui._uncertainty.report.setPlainText('\n'.join(rows))
        prefix = ('Cancelled; best checked fit retained.' if result['status'] == 'cancelled' else
                  'Best checked fit applied to Seed.')
        before = result.get('initial_rms_rsun')
        change = ('{:.4f} → {:.4f}'.format(before, result['rms_rsun']) if before is not None else
                  '{:.4f}'.format(result['rms_rsun']))
        self.status.setText('{}\nRMS {} RSun · {} evaluations.\nReady for uncertainties and deformation.'
                            .format(prefix, change, result['total_evaluations']))
        self.status.setToolTip('\n'.join(rows)+'\n'+result['interpretation'])
