"""Read-only inspection of the GCS reference paired with a fitted volume."""

from .shape_models import is_cone, model_label
import copy

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from threadpoolctl import threadpool_limits
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .deformation import Deformation, native_to_hgs, reference_mesh, validate_reference
from .joint_fit import canonical_orientation
from .shape_io import signature
from .utils.axes3d import set_equal_3d_scale
from .utils.qt_canvas import FigureCanvas
from .cone_gui import ReferenceLabel
from .deform_gui import ShapeWorker
from .shape_histograms import HELP as BULK_HELP
from .shape_properties import measure_shape
from .utils.info_label import InfoButton


PARAMETERS = (
    ('lat', 'Latitude', 'deg'),
    ('lon', 'Longitude (Stonyhurst)', 'deg'),
    ('tilt', 'Tilt', 'deg'),
    ('height', 'Height', 'Rsun'),
    ('half_angle', 'Half angle', 'deg'),
    ('kappa', 'Aspect ratio (kappa)', 'dimensionless'),
)

GCS_COLOR, DEFORMED_COLOR = 'forestgreen', '#ed8b37'
NOT_APPLICABLE = 'Not applicable'

# key, deformed bulk measurement, label, unit, decimals. 'width' is measured for both columns.
ROWS = (
    ('lat', 'latitude', 'Latitude', 'deg', 3),
    ('lon', 'longitude', 'Longitude (Stonyhurst)', 'deg', 3),
    ('tilt', 'tilt', 'Tilt', 'deg', 3),
    ('height', 'leading_height', 'Height', 'Rsun', 3),
    ('width', 'angular_width', 'Full angular width', 'deg', 3),
    ('half_angle', None, 'Half angle', 'deg', 3),
    ('kappa', None, 'Aspect ratio (κ)', '', 4),
)
CONE_HIDDEN = ('tilt', 'kappa')
PERIODS = {'lon': 360., 'tilt': 180.}

ROW_HELP = {
    'lat': 'GCS: latitude of the reference axis.\nDeformed CME: latitude of the volume centroid seen from Sun center.',
    'lon': 'GCS: longitude of the reference axis.\nDeformed CME: longitude of the volume centroid, shown on the '
           'angular branch nearest the GCS value.',
    'tilt': 'GCS: reference tilt.\nDeformed CME: major transverse-axis angle from increasing Stonyhurst longitude '
            'toward solar north (180° period), shown on the branch nearest the GCS value.',
    'height': 'GCS: apex height.\nDeformed CME: leading height, the greatest heliocentric surface radius.',
    'width': 'Full surface span above one solar radius in the plane of the bulk direction and principal transverse '
             'axis. For a full classic GCS envelope this equals 2(α + arcsin κ). Measured for both columns.',
    'half_angle': 'GCS-only shape parameter. A deformed CME has no single half angle.',
    'kappa': 'GCS-only shape parameter. A deformed CME has no single aspect ratio.',
}
CONE_ROW_HELP = dict(ROW_HELP,
    height='Cone: axial height of the tip.\nDeformed CME: leading height, the greatest heliocentric surface radius. '
           'It can differ from the axial height even without deformation.',
    width='Full surface span above one solar radius in the plane of the bulk direction and principal transverse axis '
          '(the Stonyhurst-longitude plane when that axis is unresolved). Measured for both columns; '
          'solar-interior clipping can make it smaller than 2ψ.',
    half_angle='Cone-only shape parameter. A deformed CME has no single opening angle.')
DEFORMED_NOTE = ('Deformed CME values are bulk measurements of the filled volume above one solar radius, with '
                 'physical volume weights. They use the same definitions as the bulk shape parameter histograms.')
CONE_BULK_HELP = ('Bulk latitude and longitude point from Sun center toward the volume centroid. Leading height is '
                  'the greatest surface radius; it can differ from the cone axial-height input. Full angular width '
                  'uses the plane of the bulk direction and principal transverse axis; when that axis is unresolved, '
                  'the local Stonyhurst-longitude plane is used. Solar-interior clipping can make the measured width '
                  'smaller than the full opening angle. Tilt is not reported for cones.')


def _parameters(values):
    if values is None:
        return None
    result = {}
    for key, _, _ in PARAMETERS:
        value = values[key]
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
            raise ValueError('GCS parameters must be finite numbers.')
        result[key] = float(value)
    if is_cone(values):
        result['model'] = 'cone'
    validate_reference(result)
    return result


def _canonical_parameters(parameters, deformation):
    parameters = _parameters(parameters)
    if not isinstance(deformation, Deformation):
        deformation = Deformation.from_dict(deformation)
    parameters, _ = canonical_orientation(parameters, deformation)
    return parameters


class _SwatchHeader(QtWidgets.QHeaderView):
    """Header that draws a colour key immediately before right-aligned labels."""

    SIZE, GAP = 10, 6

    def __init__(self, colors, parent=None):
        super().__init__(QtCore.Qt.Horizontal, parent)
        self.colors = colors

    def paintSection(self, painter, rect, index):
        painter.save()
        super().paintSection(painter, rect, index)
        painter.restore()
        color = self.colors.get(index)
        if color is None or not rect.isValid():
            return
        text = self.model().headerData(index, QtCore.Qt.Horizontal) or ''
        margin = self.style().pixelMetric(QtWidgets.QStyle.PM_HeaderMargin, None, self)
        x = rect.right()-margin-self.fontMetrics().horizontalAdvance(text)-self.GAP-self.SIZE
        y = rect.center().y()-self.SIZE/2+1
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(color))
        painter.drawRoundedRect(QtCore.QRectF(x, y, self.SIZE, self.SIZE), 3, 3)
        painter.restore()

    def sectionSizeFromContents(self, index):
        size = super().sectionSizeFromContents(index)
        if index in self.colors:
            size.setWidth(size.width()+self.GAP+self.SIZE)
        return size


class GCSReferenceDialog(QtWidgets.QDialog):
    """Independent reference preview; polling never changes the main fit."""

    def __init__(self, gui):
        super().__init__(gui)
        self.gui = gui
        self.cone = is_cone(gui.get_params_dict())
        self.setWindowTitle('Cone reference and parameters' if self.cone else 'GCS reference and parameters')
        self.setModal(False)
        self.resize(790, 860)
        layout = QtWidgets.QVBoxLayout(self)
        self.context_label = ReferenceLabel('', self.cone)
        self.context_label.setWordWrap(True)
        layout.addWidget(self.context_label)
        note_row = QtWidgets.QHBoxLayout()
        note = QtWidgets.QLabel(
            ('The cone is green and the deformed CME is orange. The four cone parameters stay fixed during '
             'deformation fitting. Drag the preview to rotate it.') if self.cone else
            ('GCS is green and the deformed CME is orange. The six GCS parameters stay fixed during deformation '
             'fitting. Drag the preview to rotate it.'))
        note.setWordWrap(True)
        note_row.addWidget(note, 1)
        self.info = InfoButton('Reference and deformed CME parameters',
                               DEFORMED_NOTE+'\n\n'+(CONE_BULK_HELP if self.cone else BULK_HELP))
        note_row.addWidget(self.info, 0, QtCore.Qt.AlignTop)
        layout.addLayout(note_row)
        self._build_table()
        layout.addWidget(self.table)
        self.measure_status = QtWidgets.QLabel()
        palette = self.measure_status.palette()
        palette.setColor(QtGui.QPalette.WindowText, palette.color(QtGui.QPalette.Disabled, QtGui.QPalette.Text))
        self.measure_status.setPalette(palette)
        self.measure_status.hide()
        layout.addWidget(self.measure_status)
        self.figure = Figure(figsize=(5.5, 4.5), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(300)
        self.axes = self.figure.add_subplot(111, projection='3d')
        self.axes.set(xlabel='Stonyhurst X [Rsun]', ylabel='Stonyhurst Y [Rsun]',
                      zlabel='Stonyhurst Z [Rsun]')
        set_equal_3d_scale(self.axes)
        self.figure.subplots_adjust(left=.06, right=.94, bottom=.18, top=.90)
        layout.addWidget(self.canvas, 1)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
        self.current_snapshot = None
        self.wire = None
        self.reference_points = None
        self._geometry_key = None
        self._empty_artist = None
        self._measure_cache = {}
        self._measure_sources = {}
        self._measure_worker = None
        self._measure_error = None
        self._measure_crashed = set()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.stop_measurements)

    # ----- table -------------------------------------------------------------------------------------------------

    def _build_table(self):
        table = self.table = QtWidgets.QTableWidget(len(ROWS), 4)
        table.setHorizontalHeader(_SwatchHeader({1: GCS_COLOR, 2: DEFORMED_COLOR}, table))
        reference = model_label(self.gui.get_params_dict())
        headers = (('Parameter', None, QtCore.Qt.AlignLeft),
                   (reference, GCS_COLOR, QtCore.Qt.AlignRight),
                   ('Deformed CME', DEFORMED_COLOR, QtCore.Qt.AlignRight),
                   ('Unit', None, QtCore.Qt.AlignLeft))
        for column, (text, _, alignment) in enumerate(headers):
            item = QtWidgets.QTableWidgetItem(text)
            item.setTextAlignment(alignment | QtCore.Qt.AlignVCenter)
            table.setHorizontalHeaderItem(column, item)
        table.horizontalHeaderItem(1).setToolTip('The undeformed reference used by this shape.')
        table.horizontalHeaderItem(2).setToolTip('Bulk measurements of the shape with its deformation applied.')
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        table.setFocusPolicy(QtCore.Qt.NoFocus)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        table.setStyleSheet('QTableWidget::item { padding: 0px 12px; }')
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(30)
        header = table.horizontalHeader()
        header.setHighlightSections(False)
        header.setMinimumSectionSize(60)
        # Keep the two value columns adjacent and equally wide for side-by-side comparison.
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for column in (1, 2):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.Fixed)
            header.resizeSection(column, 170)
        header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeToContents)
        bold = QtGui.QFont(table.font())
        bold.setWeight(QtGui.QFont.DemiBold)
        help_text = CONE_ROW_HELP if self.cone else ROW_HELP
        for row, (key, _, name, unit, _) in enumerate(ROWS):
            if self.cone:
                name = {'height': 'Axial height', 'half_angle': 'Half opening angle'}.get(key, name)
            label = QtWidgets.QTableWidgetItem(name)
            label.setFont(bold)
            label.setToolTip(help_text[key])
            table.setItem(row, 0, label)
            for column in (1, 2):
                item = QtWidgets.QTableWidgetItem('—')
                item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                table.setItem(row, column, item)
            unit_item = QtWidgets.QTableWidgetItem(unit or '—')
            unit_item.setForeground(self._muted())
            unit_item.setToolTip('Dimensionless' if not unit else 'Solar radii' if unit == 'Rsun' else 'Degrees')
            table.setItem(row, 3, unit_item)
            table.setRowHidden(row, self.cone and key in CONE_HIDDEN)
        self._fit_table_height()

    def _muted(self):
        return self.palette().brush(QtGui.QPalette.Disabled, QtGui.QPalette.Text)

    def _fit_table_height(self):
        rows = sum(self.table.rowHeight(row) for row in range(self.table.rowCount()) if not self.table.isRowHidden(row))
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height()+rows+2*self.table.frameWidth())

    def _set_value(self, row, column, value, decimals, tooltip=''):
        item = self.table.item(row, column)
        item.setText('{:.{}f}'.format(round(float(value), decimals)+0., decimals))
        item.setToolTip(tooltip or repr(float(value)))
        item.setForeground(self.table.palette().brush(QtGui.QPalette.Text))
        font = item.font()
        font.setItalic(False)
        item.setFont(font)

    def _set_note(self, row, column, text, tooltip='', italic=False):
        item = self.table.item(row, column)
        item.setText(text)
        item.setToolTip(tooltip)
        item.setForeground(self._muted())
        font = item.font()
        font.setItalic(italic)
        item.setFont(font)

    def _measurement(self, name):
        """Return (state, values-or-message) for one measured column."""
        source = self._measure_sources.get(name)
        if source is None:
            return 'none', None
        key = source[0]
        if key in self._measure_crashed:
            return 'error', self._measure_error or 'Measurement interrupted.'
        result = self.measure_cache.get(key)
        if result is None:
            return 'pending', None
        if 'error' in result:
            return 'error', result['error']
        return 'ok', result['values']

    def fill_table(self):
        snapshot = self.current_snapshot or {}
        parameters = snapshot.get('parameters')
        reference_state, reference = self._measurement('reference')
        deformed_state, deformed = self._measurement('deformed')
        self.table.setColumnHidden(2, deformed_state == 'none')
        for row, (key, bulk_key, _, _, decimals) in enumerate(ROWS):
            # Reference column: inputs, plus the measured full angular width.
            if key != 'width':
                if parameters is None:
                    self._set_note(row, 1, '—')
                else:
                    value = parameters[key]
                    if key == 'lon':
                        value = round(value, decimals) % 360.  # 359.9996 reads as 0.000, not 360.000
                    self._set_value(row, 1, value, decimals, repr(parameters[key]))
            else:
                self._fill_measured(row, 1, reference_state, reference, bulk_key, decimals, None)
            # Deformed column: bulk measurements; GCS-only shape parameters have no counterpart.
            if bulk_key is None:
                self._set_note(row, 2, NOT_APPLICABLE, ROW_HELP[key] if not self.cone else CONE_ROW_HELP[key], True)
            else:
                anchor = parameters.get(key) if parameters is not None and key in PERIODS else None
                self._fill_measured(row, 2, deformed_state, deformed, bulk_key, decimals, anchor, PERIODS.get(key))
        states = (reference_state, deformed_state)
        if 'error' in states:
            message = reference if reference_state == 'error' else deformed
            text = 'Measurement failed: '+str(message).strip().splitlines()[-1]
        elif 'pending' in states:
            text = 'Measuring the deformed CME…' if deformed_state == 'pending' else 'Measuring the angular width…'
        else:
            text = ''
        self.measure_status.setText(text)
        self.measure_status.setVisible(bool(text))

    def _fill_measured(self, row, column, state, values, bulk_key, decimals, anchor, period=None):
        if state == 'none':
            self._set_note(row, column, '—')
        elif state == 'pending':
            self._set_note(row, column, '…', 'Measuring…')
        elif state == 'error':
            self._set_note(row, column, 'Failed', str(values))
        else:
            value = values.get(bulk_key)
            if value is None or not np.isfinite(value):
                self._set_note(row, column, 'Undefined', values.get('undefined', {}).get(bulk_key, ''), True)
                return
            value = float(value)
            if period is not None:
                # Show the measurement on the angular branch nearest the reference value.
                value = value if anchor is None else anchor+(value-anchor+period/2) % period-period/2
                if anchor is None and period == 360.:
                    value = round(value, decimals) % 360.
            self._set_value(row, column, value, decimals, repr(float(values[bulk_key])))

    # ----- background measurements -------------------------------------------------------------------------------

    @property
    def measure_cache(self):
        # Share measurements with the histogram popup; both run on the GUI thread.
        histograms = getattr(self.gui, '_shape_histograms', None)
        cache = getattr(histograms, 'cache', None)
        return cache if isinstance(cache, dict) else self._measure_cache

    def update_measurements(self, sources):
        """sources maps 'reference'/'deformed' to raw (parameters, deformation)."""
        self._measure_sources = {name: (signature(dict(parameters=p, deformation=d)), p, d)
                                 for name, (p, d) in (sources or {}).items()}
        if not self._measure_sources:
            if self._measure_worker is not None:
                self._measure_worker.cancelled.set()
            return
        self.start_measurements()

    def _missing_measurements(self):
        cache = self.measure_cache
        return {key: (parameters, deformation) for key, parameters, deformation in self._measure_sources.values()
                if key not in cache and key not in self._measure_crashed}

    def start_measurements(self):
        jobs = self._missing_measurements()
        if self._measure_worker is not None:
            # A changed selection makes the running job obsolete; finished() restarts.
            if not set(self._measure_worker.keys) <= set(jobs):
                self._measure_worker.cancelled.set()
            return
        if not jobs or not self.isVisible():
            return
        # Measure the deformed shape first; the reference width is usually analytic and fast.
        order = [source[0] for name, source in sorted(self._measure_sources.items(), key=lambda item: item[0] != 'deformed')]
        jobs = [(key, copy.deepcopy(jobs[key][0]), copy.deepcopy(jobs[key][1])) for key in dict.fromkeys(order) if key in jobs]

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

        worker = ShapeWorker(task, self)
        worker.keys = [key for key, _, _ in jobs]
        worker.progress.connect(self.measured)
        worker.failed.connect(self.measurement_failed)
        worker.finished.connect(self.measurement_finished)
        self._measure_worker = worker
        worker.start()

    def measured(self, info):
        self.measure_cache[info['key']] = info['result']
        self.fill_table()

    def measurement_failed(self, message):
        # Unexpected errors are not retried on every poll.
        self._measure_crashed.update(self.sender().keys)
        self._measure_error = message.strip().splitlines()[-1]
        self.fill_table()

    def measurement_finished(self):
        worker, self._measure_worker = self._measure_worker, None
        worker.deleteLater()
        if self.isVisible() and self._measure_sources:
            self.start_measurements()
        self.fill_table()

    def stop_measurements(self):
        self.timer.stop()
        if self._measure_worker is not None:
            self._measure_worker.cancelled.set()
            self._measure_worker.wait()

    # ----- sources ------------------------------------------------------------------------------------------------

    def source_snapshot(self):
        """Return copied display data without scientific-input or annotation getters."""
        shape = self.gui._deformation
        ensemble = getattr(self.gui, '_ensemble', None)
        if (ensemble is not None and self.gui._control_tabs.currentIndex() == ensemble.control_index
                and not shape.live_timer.isActive()
                and not (ensemble.run_source.get('manual_seed') and len(ensemble.run_seeds) == 1
                         and ensemble.result is None and not ensemble.live_timer.isActive())):
            return self._ensemble_snapshot(ensemble)
        starting = _parameters(shape.starting_gcs)
        if shape.live_timer.isActive():
            best = (shape.last_progress or {}).get('best') or {}
            parameters = (_canonical_parameters(best['parameters'], best['deformation'])
                          if best.get('parameters') is not None and best.get('deformation') is not None else None)
            return dict(parameters=parameters, starting_gcs=starting, label='Provisional GCS',
                        scope='Current shape', status='provisional' if parameters else 'pending',
                        message='Fit running; values are provisional.' if parameters else
                                'Waiting for the first scored GCS reference.')
        current = self.gui.get_params_dict()
        parameters = _canonical_parameters(current, shape.model)
        fit = shape.result or {}
        fitted = fit.get('status') not in (None, 'failed') or bool(fit.get('workflow_stages'))
        measure = dict(reference=(current, None))
        # Any displayed deformation counts, including restored or carried-over shapes without a fit record.
        if np.any(shape.model.coefficients != 0):
            measure['deformed'] = (current, shape.model.to_dict())
        return dict(parameters=parameters, starting_gcs=starting, measure=measure,
                    label='GCS', scope='Current shape',
                    status='fitted' if fitted else 'current',
                    message='GCS reference used by the fit, before deformation.' if fitted else
                            'Reference of the currently displayed volume.')

    def _ensemble_snapshot(self, panel):
        index = panel.table.currentRow()
        scope = 'Ensemble member {}'.format(index+1) if index >= 0 else 'Ensemble'
        seeds = panel.run_seeds or (panel.result or {}).get('seeds', [])
        starting = seeds[index]['parameters'] if 0 <= index < len(seeds) else None
        row = panel.display_rows.get(index)
        if row is not None:
            starting = row.get('starting_gcs', starting)
        raw_starting = starting
        starting = _parameters(starting)
        live = panel.live_rows.get(index)
        if live is not None:
            best = live.get('best') or {}
            parameters = (_canonical_parameters(best['parameters'], best['deformation'])
                          if best.get('parameters') is not None and best.get('deformation') is not None else None)
            return dict(parameters=parameters, starting_gcs=starting, label='Provisional GCS', scope=scope,
                        status='provisional' if parameters else 'pending',
                        message='Member fit running; values are provisional.' if parameters else
                                'Waiting for this member\'s first scored GCS reference.')
        fitted = (row is not None and row.get('verification') is not None and
                  row.get('status') != 'failed' and row.get('parameters') is not None and
                  row.get('deformation') is not None)
        if fitted:
            parameters = _canonical_parameters(row['parameters'], row['deformation'])
            message = 'GCS reference used by this member\'s fit, before deformation.'
            if panel.stale:
                message += ' Saved member; its observations differ from the current inputs.'
            # Raw values keep the measurement keys identical to the histogram popup.
            measure = dict(reference=(row['parameters'], None), deformed=(row['parameters'], row['deformation']))
            return dict(parameters=parameters, starting_gcs=starting, label='GCS', scope=scope,
                        status='fitted', message=message, measure=measure)
        failed = row is not None and row.get('status') == 'failed'
        message = ('Select an ensemble member.' if index < 0 else
                   'Deformation failed; showing this member’s GCS.' if failed else
                   'GCS before deformation fitting.')
        return dict(parameters=starting, starting_gcs=starting, label='GCS', scope=scope,
                    status='current' if starting is not None else 'unavailable', message=message,
                    measure=dict(reference=(raw_starting, None)) if starting is not None else None)

    def refresh(self):
        try:
            snapshot = self.source_snapshot()
        except (ValueError, KeyError, TypeError, FloatingPointError) as error:
            snapshot = dict(parameters=None, starting_gcs=None, label='GCS', scope='GCS reference',
                            status='unavailable', message='Reference unavailable: '+str(error))
        measure = snapshot.pop('measure', None)
        self.current_snapshot = copy.deepcopy(snapshot)
        self.update_measurements(measure)
        self.context_label.setText('{} — {}'.format(snapshot['scope'], snapshot['message']))
        label = snapshot['label'].replace('GCS', 'Cone') if self.cone else snapshot['label']
        self.table.horizontalHeaderItem(1).setText(label)
        self.fill_table()
        parameters = snapshot['parameters']
        geometry_key = signature(dict(parameters=parameters))
        if geometry_key == self._geometry_key:
            return
        self._geometry_key = geometry_key
        if self.wire is not None:
            self.wire.remove()
            self.wire = None
        if self._empty_artist is not None:
            self._empty_artist.remove()
            self._empty_artist = None
        self.reference_points = None
        if parameters is None:
            self.axes.set_axis_off()
            self.axes.set_title('')
            self._empty_artist = self.axes.text2D(.5, .5, 'No GCS reference available.',
                transform=self.axes.transAxes, ha='center', va='center', wrap=True)
        else:
            self.axes.set_axis_on()
            reference = reference_mesh(parameters, 6, 12, 24)
            points = reference @ native_to_hgs(parameters).T
            self.reference_points = points.copy()
            rings = points.reshape(33, 24, 3)
            self.wire = Line3DCollection(list(rings)+list(np.swapaxes(rings, 0, 1)),
                colors='forestgreen',
                linestyles='-', linewidths=.7, alpha=.85)
            self.axes.add_collection3d(self.wire)
            lower, upper = np.minimum(points.min(axis=0), -1), np.maximum(points.max(axis=0), 1)
            center, span = (lower+upper)/2, max(np.max(upper-lower), 2)*.55
            self.axes.set(xlim=(center[0]-span, center[0]+span), ylim=(center[1]-span, center[1]+span),
                          zlim=(center[2]-span, center[2]+span), title='Undeformed '+model_label(parameters)+' reference')
            set_equal_3d_scale(self.axes)
        self.canvas.draw_idle()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        if self._measure_worker is not None:
            self._measure_worker.cancelled.set()
        super().hideEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        if self._measure_worker is not None:
            self._measure_worker.cancelled.set()
        super().closeEvent(event)
