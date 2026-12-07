"""Background measurement and cached comparisons in the histogram popup."""

from .shape_models import is_cone, row_parameters
import copy

from PyQt5 import QtCore, QtWidgets
from threadpoolctl import threadpool_limits

from .deform_gui import ShapeWorker
from .outline_uncertainty import PARAMETERS
from .shape_histograms import COMMON_HELP, HELP, draw_shape_histograms
from .shape_io import signature
from .shape_properties import measure_shape
from .utils.info_label import InfoButton


class ShapeHistogramControls(QtCore.QObject):
    def __init__(self, gui, layout):
        super().__init__(gui)
        self.gui = gui
        self.cache, self.requested = {}, {}
        self.original, self.deformed = [], []
        self.worker, self.paused = None, False
        self.error = None
        self.selector = QtWidgets.QComboBox()
        self.selector.addItem('Cone parameters' if getattr(gui, '_model_kind', 'gcs') == 'cone' else 'GCS parameters', 'gcs')
        self.selector.addItem('Bulk shape parameters', 'shape')
        self.selector.setAccessibleName('Histogram measurements')
        self.layout_selector = QtWidgets.QComboBox()
        self.layout_selector.addItem('Overlaid', 'overlay')
        self.layout_selector.addItem('Side by side', 'side_by_side')
        self.layout_selector.setAccessibleName('Shape histogram layout')
        self.info = InfoButton('Shape measurements', COMMON_HELP)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.selector)
        row.addWidget(self.info)
        row.addStretch(1)
        row.addWidget(self.layout_selector)
        layout.insertLayout(0, row)
        self.progress_row = QtWidgets.QWidget()
        progress = QtWidgets.QHBoxLayout(self.progress_row)
        progress.setContentsMargins(0, 0, 0, 0)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.cancel = QtWidgets.QPushButton('Cancel')
        self.cancel.setMaximumWidth(110)
        progress.addWidget(self.status, 1)
        progress.addWidget(self.cancel)
        layout.insertWidget(1, self.progress_row)
        self.draw_timer = QtCore.QTimer(self)
        self.draw_timer.setSingleShot(True)
        self.draw_timer.setInterval(150)
        self.draw_timer.timeout.connect(self.draw)
        self.selector.currentIndexChanged.connect(self.changed)
        self.layout_selector.currentIndexChanged.connect(self.changed)
        self.cancel.clicked.connect(self.cancel_or_resume)
        self.info.hide()
        self.layout_selector.hide()
        self.progress_row.hide()
        gui.histogram_dialog.installEventFilter(self)
        gui.installEventFilter(self)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)

    def is_shape(self):
        return self.selector.currentData() != 'gcs'

    def changed(self, *unused):
        enabled = self.is_shape()
        self.info.setVisible(enabled)
        self.layout_selector.setVisible(enabled)
        self.progress_row.setVisible(enabled)
        if not enabled and self.worker is not None:
            self.worker.cancelled.set()
        self.paused = False
        self.gui.histogram_save_button.setEnabled(True)
        self.gui.refresh_parameter_histograms()

    def eventFilter(self, watched, event):
        if watched is self.gui and event.type() == QtCore.QEvent.Close:
            self.shutdown()
        elif watched is self.gui.histogram_dialog:
            if event.type() == QtCore.QEvent.Show:
                self.paused = False
                QtCore.QTimer.singleShot(0, self.gui.refresh_parameter_histograms)
            elif event.type() == QtCore.QEvent.Hide and self.worker is not None:
                self.worker.cancelled.set()
        return False

    def shutdown(self):
        self.paused = True
        self.draw_timer.stop()
        if self.worker is not None:
            self.worker.cancelled.set()
            self.worker.wait()

    def _snapshot(self):
        ensemble = getattr(self.gui, '_ensemble', None)
        seeds = list(getattr(ensemble, 'run_seeds', []))
        rows = list(getattr(ensemble, 'display_rows', {}).values())
        source = getattr(ensemble, 'run_source', {})
        if not seeds:
            payload = self.gui.parameter_histogram_payload()
            seeds = [dict(parameters=row_parameters(values, self.gui.get_params_dict())) for values in
                     (payload['accepted'] if payload is not None else [])]
        if not seeds:
            shape = self.gui._deformation
            seeds = [dict(parameters=shape.starting_gcs.copy())]
            if shape.result is not None and shape.verification is not None:
                rows = [dict(member_id=0, status='finished', verification=shape.verification,
                             parameters=self.gui.get_params_dict().copy(), deformation=shape.model.to_dict())]
        excluded = 1 if source.get('includes_manual_seed') and len(seeds) > 1 else 0
        originals = [(index, seed['parameters']) for index, seed in enumerate(seeds) if index >= excluded]
        finals = [row for row in rows if row['member_id'] >= excluded and row['member_id'] < len(seeds)
                  and row.get('status') in ('finished', 'cancelled')
                  and isinstance(row.get('verification'), dict) and row.get('deformation') is not None]
        return originals, finals

    def refresh(self):
        originals, finals = self._snapshot()
        requested = {}

        def request(parameters, deformation=None):
            key = signature(dict(parameters=parameters, deformation=deformation))
            requested[key] = (parameters, deformation)
            return key

        self.original = [request(p) for index, p in originals]
        self.deformed = [request(row['parameters'], row['deformation']) for row in finals]
        self.requested = requested
        if len(self.cache) > max(4096, len(requested)):
            self.cache = {key: value for key, value in self.cache.items() if key in requested}
        self.draw()
        if self.worker is None and not self.paused and self.gui.histogram_dialog.isVisible():
            self.start_missing()

    def ready(self):
        return all(key in self.cache for key in self.requested)

    def start_missing(self):
        jobs = [(key, copy.deepcopy(p), copy.deepcopy(d)) for key, (p, d) in self.requested.items()
                if key not in self.cache]
        if not jobs:
            self.draw()
            return
        self.error = None

        def task(cancelled, progress):
            with threadpool_limits(limits=1):
                for key, parameters, deformation in jobs:
                    if cancelled.is_set():
                        break
                    try:
                        result = dict(values=measure_shape(parameters, deformation, cancelled))
                    except InterruptedError:
                        break
                    except (ValueError, TypeError, KeyError, FloatingPointError) as error:
                        result = dict(error=str(error))
                    progress(dict(key=key, result=result))

        self.worker = ShapeWorker(task, self)
        self.worker.progress.connect(self.measured)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()
        self.draw()

    def measured(self, info):
        self.cache[info['key']] = info['result']
        if not self.draw_timer.isActive():
            self.draw_timer.start()

    def failed(self, message):
        self.paused = True
        self.error = message.strip().splitlines()[-1]

    def finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if not self.is_shape():
            return
        self.draw()
        if not self.paused and self.gui.histogram_dialog.isVisible() and not self.ready():
            self.start_missing()

    def cancel_or_resume(self):
        if self.worker is not None:
            self.paused = True
            self.worker.cancelled.set()
        else:
            self.paused = False
            self.refresh()
        self.draw()

    def draw(self):
        if not self.is_shape():
            return
        self.draw_timer.stop()
        populations = [[self.cache[key]['values'] for key in keys
                        if key in self.cache and 'values' in self.cache[key]]
                       for keys in (self.original, self.deformed)]
        pending = sum(key not in self.cache for key in self.requested)
        failures = [self.cache[key]['error'] for key in self.requested
                    if key in self.cache and 'error' in self.cache[key]]
        draw_shape_histograms(self.gui._histogram_figure, *populations,
                              layout=self.layout_selector.currentData(), pending=pending, model=self.gui._model_kind)
        self.gui._displayed_histogram_result = dict(histogram_kind='shape_measurements',
            original=populations[0], deformed=populations[1], pending=pending)
        self.gui._histogram_figure.canvas.draw_idle()
        total = len(self.requested)
        if self.error:
            self.status.setText('Measurement interrupted. '+self.error)
        elif pending:
            state = 'Paused' if self.paused else 'Measuring shapes'
            self.status.setText('{} · {:,} / {:,} measured'.format(state, total-pending, total))
        else:
            text = '{:,} original · {:,} deformed'.format(*map(len, populations))
            if failures:
                text += ' · {:,} measurement failures'.format(len(failures))
            self.status.setText(text)
        explanation = COMMON_HELP+HELP
        if is_cone(self.gui.get_params_dict()):
            explanation = ('The two populations are original cone volumes and deformed cone volumes, with physical volume weights above one solar radius. Bulk direction follows the volume centroid. Leading height is the greatest surface radius; this can differ from the cone axial-height input. Tilt is not shown in cone bulk-property histograms. Full angular width uses the bulk-direction/principal-transverse-axis plane; when that axis is unresolved, cone mode uses the local Stonyhurst-longitude plane. An axisymmetric reference has the same width in every transverse plane. Solar-interior clipping can make the measured width smaller than the full root opening 2ψ. Both populations use identical measurement and clipping rules. At a heliographic pole longitude is undefined, and the fallback width plane uses the HGS X direction. Histograms omit undefined values and report their valid counts.')
        if failures:
            explanation += '\n\nMeasurement failures\n'+'\n'.join(sorted(set(failures)))
        self.info.set_explanation(explanation)
        self.cancel.setVisible(bool(pending or self.worker is not None))
        self.cancel.setText('Cancel' if self.worker is not None else 'Continue')
        self.cancel.setEnabled(not self.paused or self.worker is None)
        self.gui.histogram_save_button.setEnabled(not pending)
