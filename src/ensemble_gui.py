"""GCS seeds -> independent joint fits -> browsable, resumable deformed members."""

from .shape_models import is_cone, row_parameters, model_label
import copy
import json
from datetime import datetime
from pathlib import Path
import uuid
import time
import math

from PyQt5 import QtCore, QtWidgets

from .deform_gui import ShapeWorker
from .deformation import Deformation, CERTIFICATE_METHOD, FIT_ANCHOR, fit_grid, control_count, validate_reference
from .ensemble_workflow import (fit_ensemble, export_ensemble, FORMAT, MINIMIZE_POLICY,
                                FIXED_MINIMIZE_POLICY, JOINT_MODE, FIXED_GCS_MODE, validate_fit_mode)
from .gcs_ensemble import seed_records
from .joint_fit import TESTED_BUDGET
from .multiscale_fit import FIXED_WORKFLOW
from .outline_spline import curve_inputs
from .search_scoring import available_cpus
from .shape_io import signature, write_json
from .utils.info_label import InfoLabel
from .utils.widgets import PositiveIntegerSpinBox
from .cone_gui import ReferenceLabel


MEMBER_COLUMNS = (
    ('Member', 'Seed is the member based on the manual GCS fit. Numbered rows are members from the GCS uncertainty search. '
     'Select a row to display that member; during fitting its best available shape updates live.'),
    ('Status', 'GCS shape: not yet deformed, or reverted. Working: fitting is in progress. '
     'Deformed: a fit finished, or a checked partial shape was kept after cancellation. '
     'Failed: fitting could not finish; hover over that status cell for the reason. '
     'Deformed does not mean a perfect outline match.'),
    ('RMS [Rsun]', 'Root mean square mismatch between the traced outlines and the projected model boundary, '
     'measured in projected solar radii (Rsun). Each traced view/tier gets equal weight when combining its RMS error. '
     'Smaller is better; zero is perfect agreement with the traces. Running values are provisional; '
     'finished values use an independent finer check. A dash means no measurement yet.'),
    ('Trials', 'Reported solver evaluations for this member, accumulated across resumes. '
     'A shape-scoring evaluation tests one candidate deformation against all traced views. '
     'Older joint fits also count GCS-parameter derivative probes. The normal budget is 1,000 shared across refinement stages per member; '
     'an asterisk (*) marks a reported count above that budget.'),
)


class MemberHeader(QtWidgets.QHeaderView):
    """Native header background with accessible, hoverable information buttons."""
    def __init__(self, table):
        super().__init__(QtCore.Qt.Horizontal, table)
        self.info_labels = []
        for title, explanation in MEMBER_COLUMNS:
            label = InfoLabel(title, explanation, self.viewport())
            label.setFont(self.font())
            if title == 'RMS [Rsun]':
                label.label.setText('RMS\n[Rsun]')
            label.label.setWordWrap(True)
            label.label.setAlignment(QtCore.Qt.AlignCenter)
            layout = label.layout()
            layout.takeAt(layout.count()-1)  # Center the title and its icon together.
            layout.setContentsMargins(4, 2, 4, 2)
            layout.setAlignment(QtCore.Qt.AlignHCenter)
            self.info_labels.append(label)
        self.setFixedHeight(self.help_height())
        self.sectionResized.connect(self.place_labels)
        self.sectionMoved.connect(self.place_labels)
        self.geometriesChanged.connect(self.place_labels)

    def help_height(self):
        # Cocoa's native header metrics can be shorter than QLabel's text layout.
        return max(label.label.sizeHint().height() for label in self.info_labels)+8

    def place_labels(self, *unused):
        for index, label in enumerate(self.info_labels):
            width = self.sectionSize(index)
            label.setGeometry(self.sectionViewportPosition(index), 0, width, self.height())
            label.setVisible(width > 0 and not self.isSectionHidden(index))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'info_labels'):
            self.place_labels()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.FontChange and hasattr(self, 'info_labels'):
            for label in self.info_labels:
                label.setFont(self.font())
            self.setFixedHeight(self.help_height())
            self.place_labels()

    def paintSection(self, painter, rect, index):
        option = QtWidgets.QStyleOptionHeader()
        self.initStyleOption(option)
        option.rect, option.section, option.text = rect, index, ''
        option.position = (QtWidgets.QStyleOptionHeader.Beginning if index == 0 else
                           QtWidgets.QStyleOptionHeader.End if index == self.count()-1 else
                           QtWidgets.QStyleOptionHeader.Middle)
        painter.save()
        self.style().drawControl(QtWidgets.QStyle.CE_Header, option, painter, self)
        painter.restore()


class MemberTable(QtWidgets.QTableWidget):
    """Keep every column visible without reacting to changing progress text."""
    def __init__(self):
        super().__init__(0, 4)
        self.setHorizontalHeaderLabels([title for title, _ in MEMBER_COLUMNS])
        header = MemberHeader(self)
        self.setHorizontalHeader(header)
        header.setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        header.setMinimumSectionSize(1)
        header.setStretchLastSection(False)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

    def fit_columns(self):
        if self.columnCount() != 4:
            return
        metrics, headings = self.fontMetrics(), self.horizontalHeader().fontMetrics()
        samples = ['999999', 'GCS shape', '0.12345', '1001*']
        widths = [max(metrics.horizontalAdvance(sample)+20,
                      max(headings.horizontalAdvance(word) for word in self.horizontalHeaderItem(i).text().split())+
                      self.horizontalHeader().info_labels[i].info.width()+16)
                  for i, sample in enumerate(samples)]
        available = self.viewport().width()
        if available < 4:
            return
        if sum(widths) <= available:
            widths[2] += available-sum(widths)
        else:
            total = sum(widths)
            widths = [max(1, int(width*available/total)) for width in widths[:3]]
            widths.append(available-sum(widths))
        for i, width in enumerate(widths):
            self.setColumnWidth(i, width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_columns()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.FontChange, QtCore.QEvent.StyleChange):
            self.fit_columns()


def member_state(status, reference_name='GCS'):
    """Short display labels; retain the original status in saved records."""
    return {'finished': 'Deformed', 'completed': 'Deformed', 'failed': 'Failed',
            'pending': reference_name+' shape', 'cancelled': reference_name+' shape'}.get(status, 'Working')


class EnsemblePanel:
    def __init__(self, gui):
        self.gui, self.shape = gui, gui._deformation
        self.result = None
        self.fit_mode = FIXED_GCS_MODE
        self.run_folder = None
        self.applying = False
        self.stale = False
        self._error = None
        self.source_search = None
        self.manual_reference = gui.get_params_dict().copy()
        self.gcs_search_active = False
        self._search_finished_pending = False
        self.search_counts = dict(tested=0, found=0, target=None)
        self._search_cancelling = False
        self._search_phase = 'Searching'
        self.live_rows, self.display_rows, self.run_seeds = {}, {}, []
        self._exporting = False
        self.last_progress, self.last_received = None, 0.
        self.run_source = {}
        self.pending_inputs = None
        self.selecting_live = False
        self._preview_key = self._preview_state = None
        from .ensemble_live_view import EnsembleLiveView
        self.live_view = EnsembleLiveView(gui)
        self.live_timer = QtCore.QTimer(gui)
        self.live_timer.setInterval(1000)
        self.live_timer.timeout.connect(self.update_live_display)
        # Retain the complete uncertainty interface and its GCS histograms.
        gui._control_tabs.setTabVisible(3, True)
        gui._control_tabs.setTabText(3, 'GCS ensemble')
        gui._uncertainty.target_accepted.setValue(100)
        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(6, 6, 6, 4)
        layout.setSpacing(6)
        note = QtWidgets.QLabel('Each member starts from its own GCS shape. Choose joint fitting '
            'or keep GCS parameters fixed in Deform GCS shape.')
        note.setWordWrap(True)
        note.hide()
        self.source_label = ReferenceLabel('No GCS seeds yet.', is_cone(gui.get_params_dict()))
        self.source_label.setWordWrap(True)
        self.source_label.hide()
        self.gcs_button = QtWidgets.QPushButton('Open GCS ensemble')
        self.gcs_button.setToolTip(note.text())
        self.gcs_button.clicked.connect(lambda: gui._control_tabs.setCurrentIndex(3))
        self.gcs_button.hide()
        self.search_progress_row = QtWidgets.QWidget()
        search_row = QtWidgets.QHBoxLayout(self.search_progress_row)
        search_row.setContentsMargins(0, 0, 0, 0)
        self.search_progress = QtWidgets.QLabel()
        self.search_progress.setWordWrap(True)
        self.search_progress.setMinimumHeight(self.search_progress.fontMetrics().lineSpacing()*2)
        self.search_cancel = QtWidgets.QPushButton('Cancel')
        self.search_cancel.setEnabled(False)
        self.search_cancel.clicked.connect(self.cancel_search)
        search_row.addWidget(self.search_progress, 1)
        search_row.addWidget(self.search_cancel)
        self.search_progress_row.hide()

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        self.grid_selector = PositiveIntegerSpinBox()
        self.actual_controls = QtWidgets.QLabel()
        self.shape.register_grid_selector(self.grid_selector, self.actual_controls)
        controls_box = QtWidgets.QWidget()
        controls_layout = QtWidgets.QVBoxLayout(controls_box)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(self.grid_selector)
        controls_layout.addWidget(self.actual_controls)
        self.budget = QtWidgets.QSpinBox()
        self.budget.setRange(20, 100000)
        self.budget.setValue(TESTED_BUDGET)
        self.budget.setToolTip('Maximum trials shared across all refinement stages per member. '
            'Each stage minimizes weighted RMS until improvement stalls or its budget ends. Final RMS limits are checked separately.')
        self.cpus = QtWidgets.QSpinBox()
        self.cpus.setRange(1, available_cpus())
        self.cpus.setValue(min(8, self.cpus.maximum()))
        self.cpus.setToolTip('Total CPU allowance. The first member uses candidate workers; '
            'later members run concurrently with one CPU each. No nested pools.')
        form.addRow('Requested deformation controls', controls_box)
        form.addRow('Joint evaluation budget per member', self.budget)
        form.addRow('CPUs to use', self.cpus)
        self.settings = QtWidgets.QWidget()
        self.settings.setLayout(form)
        layout.addWidget(self.settings)
        buttons = QtWidgets.QHBoxLayout()
        self.fit = QtWidgets.QPushButton('Deform GCS shape')
        self.fit.setToolTip('Deform GCS shape while keeping each member\'s starting GCS parameters fixed.')
        self.fit.clicked.connect(self.start)
        self.cancel = QtWidgets.QPushButton('Cancel')
        self.cancel.clicked.connect(self.cancel_work)
        self.cancel.setEnabled(False)
        buttons.addWidget(self.fit)
        buttons.addWidget(self.cancel)
        self.status = ReferenceLabel('Ready to fit each original GCS seed.', is_cone(gui.get_params_dict()))
        self.status.setToolTip('Each finished member is checkpointed automatically. Cancel keeps partial results.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = MemberTable()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(170)
        layout.addWidget(self.table, 1)
        self.details = QtWidgets.QLabel('Select a member for its RMS checks.')
        self.details.setWordWrap(True)
        self.details.hide()
        self.reset_button = QtWidgets.QPushButton('Restore GCS shape')
        self.reset_button.setToolTip('Clear the current deformations and start again from the original GCS seeds. '
                                    'Saved runs, outlines and fit settings are kept.')
        self.reset_button.clicked.connect(self.reset)
        self.delete_members_button = QtWidgets.QPushButton('Clear ensemble')
        self.delete_members_button.setToolTip('Return to Seed only. Saved run files are retained.')
        self.delete_members_button.clicked.connect(self.delete_members)
        self.table.itemSelectionChanged.connect(self.selection_changed)
        actions = QtWidgets.QHBoxLayout()
        self.save = QtWidgets.QPushButton('Save Session')
        self.save.clicked.connect(gui.save)
        self.export = QtWidgets.QPushButton('Export')
        self.export_menu = QtWidgets.QMenu(self.export)
        self.export_menu.setToolTipsVisible(True)
        self.export_actions = {}
        for mode, label in (('shapes', 'Shapes only…'), ('magnetic', 'Magnetic fields only…'),
                            ('both', 'Shapes and magnetic fields…')):
            action = self.export_menu.addAction(label)
            action.triggered.connect(lambda checked=False, mode=mode: self.export_results(mode))
            self.export_actions[mode] = action
        self.export_menu.aboutToShow.connect(self.refresh_export_actions)
        self.export.setMenu(self.export_menu)
        actions.addWidget(self.save)
        actions.addWidget(self.export)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        container = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(container)
        outer.setContentsMargins(6, 0, 6, 0)
        outer.setSpacing(4)
        outer.addWidget(scroll, 1)
        outer.addLayout(buttons)
        resets = QtWidgets.QHBoxLayout()
        resets.addWidget(self.reset_button, 1)
        resets.addWidget(self.delete_members_button, 2)
        outer.addLayout(resets)
        outer.addLayout(actions)
        self.control_index = gui._control_tabs.addTab(container, 'Deformed ensemble')
        self.controls = [self.gcs_button, self.fit, self.grid_selector, self.budget, self.cpus,
                         self.reset_button, self.delete_members_button, self.save, self.export]
        from .ensemble_outlines import EnsembleOutlines
        self.outlines = EnsembleOutlines(self)
        gui._view_controls.changed.connect(self.live_view_changed)
        gui._figure_tabs.currentChanged.connect(lambda unused: self.render_live())
        gui._control_tabs.currentChanged.connect(self.control_tab_changed)
        self.update_controls()

    def search_reference(self):
        return self.manual_reference.copy()

    def member_label(self, index):
        if self.run_source.get('manual_seed') or self.run_source.get('includes_manual_seed'):
            return 'Seed' if index == 0 else str(index)
        return str(index+1)

    def cancel_work(self):
        if self._exporting and self.shape.worker is not None:
            self.shape.worker.cancelled.set()
            self.status.setText('Cancelling export; completed files are retained.')
            self.cancel.setEnabled(False)
        elif self.gcs_search_active:
            self.gui._uncertainty.cancel()
        elif self.shape.magnetic._active:
            self.shape.magnetic.stop()
        else:
            self.shape.stop()


    @staticmethod
    def rms_text(scores):
        values = [s['rms_rsun'] for s in scores]
        return '{:.5f}'.format(math.sqrt(sum(v*v for v in values)/len(values))) if values else '—'

    @staticmethod
    def trial_text(count):
        return str(count)+('*' if count > TESTED_BUDGET else '')

    def set_trial_note(self, index, count):
        self.table.item(index, 3).setToolTip(
            'Exceeded the 1,000-trial budget: {:,} trials reported.'.format(count)
            if count > TESTED_BUDGET else 'Trials used; fixed budget of 1,000 per member.')
        self.table.item(index, 2).setToolTip(
            'RMS across the traced view/tier RMS errors, in solar radii. Running values are provisional.')

    def use_manual_seed(self, include_result=True):
        """Capture the manual seed and current map without changing the displayed shape."""
        self.shape.magnetic.set_member_label('Seed')
        self.applying = True
        try:
            self.result, self.run_folder, self.stale = None, None, False
            self.manual_reference = self.shape.starting_gcs.copy()
            self.run_source = dict(manual_seed=True, config=dict(reference=self.manual_reference.copy()))
            model = (self.shape.fixed_model(self.shape.model, self.shape.selected_grid())
                     if self.shape.model.coefficients.any() else
                     Deformation.identity(self.shape.selected_grid(), FIT_ANCHOR))
            self.run_seeds = [dict(parameters=self.shape.starting_gcs.copy(),
                initial_parameters=self.gui.get_params_dict().copy(), initial_deformation=model.to_dict())]
            self.pending_inputs = self.context()
            self.display_rows, self.live_rows = {}, {}
            self.selecting_live = True
            try:
                self.reset_table(self.run_seeds)
                if include_result and self.shape.result is not None:
                    row = dict(member_id=0, status='finished', starting_gcs=self.shape.starting_gcs.copy(),
                        fit_mode=self.shape.result.get('fit_mode', JOINT_MODE),
                        parameters=self.gui.get_params_dict().copy(), deformation=model.to_dict(),
                        total_evaluations=self.shape.result.get('total_evaluations', 0),
                        verification=(self.shape.verification or self.shape.result.get('verification')), compatible=None)
                    self.display_rows[0] = row
                    self.upsert(row)
                self.table.selectRow(0)
            finally:
                self.selecting_live = False
            self.status.setText('Ready.')
            self.sync_histograms(activate=False)
            self.update_controls()
        finally:
            self.applying = False

    def context(self):
        data = self.shape.scientific_inputs()
        return copy.deepcopy(dict({key: data[key] for key in ['date', 'images', 'tier_outlines', 'deformation_objective']},
                    **curve_inputs(data)))

    def inputs_changed(self):
        if self.applying:
            return
        if self.run_source.get('manual_seed') and not self.gui._uncertainty.is_running():
            # Manual edits create a new seed snapshot; existing run files stay on disk.
            now = self.context()
            if (self.pending_inputs is not None and signature(now) != signature(self.pending_inputs) or
                    self.run_seeds and self.shape.starting_gcs != self.run_seeds[0]['parameters']):
                self.use_manual_seed(include_result=False)
                return
        saved = self.result['inputs'] if self.result is not None else self.pending_inputs
        if self.applying or saved is None:
            return
        current = self.context()
        # Legacy tolerance weights do not alter which observations were traced.
        # The policy/fingerprint prevents resuming them under the new objective.
        saved = {k: v for k, v in saved.items() if k not in ('tolerances_rsun', 'deformation_objective')}
        current = {k: v for k, v in current.items() if k not in ('tolerances_rsun', 'deformation_objective')}
        self.stale = signature(current) != signature(saved)
        if self.result is not None and not self.stale and self.result.get('deformation_grid') != list(self.shape.selected_grid()):
            self.status.setText('The selected controls differ from this saved run. Fitting starts a new run '
                                'from its GCS seeds; saved members remain available.')
        if self.stale:
            self.status.setText('Members retained with their original observations and outlines. '
                'Deform {} shape starts a fresh fit against the current images and outlines; '
                'previous runs remain saved.'.format(model_label(self.gui.get_params_dict())))
        self.sync_histograms(activate=False)
        self.update_controls()

    def sync_histograms(self, running=None, activate=True):
        self.outlines.refresh()
        if self.run_source.get('manual_seed'):
            self.gui.clear_ensemble_histograms()
            return
        seeds, rows = self.run_seeds, list(self.display_rows.values())
        if self.run_source.get('includes_manual_seed'):
            # The manual Seed is a reference, not an uncertainty-search sample.
            seeds = seeds[1:]
            rows = [dict(row, member_id=row['member_id']-1) for row in rows if row['member_id'] > 0]
        self.gui.set_ensemble_histograms(seeds, rows,
            source=self.run_source, running=self.live_timer.isActive() if running is None else running,
            stale=self.stale, activate=activate)

    @staticmethod
    def search_population(result):
        reference = copy.deepcopy(result['config']['reference'])
        seeds = [dict(parameters=reference, proposal_source='manual_seed')]+seed_records(result)
        source = {key: copy.deepcopy(result[key]) for key in
                  ('config', 'score_components', 'stop_reason', 'tested') if key in result}
        source.update(includes_manual_seed=True, manual_seed=len(seeds) == 1)
        return seeds, source

    def update_search_counts(self, counts):
        self.search_counts = dict(tested=int(counts['tested']), found=int(counts['found']), target=counts.get('target'))
        if self.gcs_search_active:
            self.run_source['tested'] = self.search_counts['tested']
        target = self.search_counts['target']
        found = '{:,}'.format(self.search_counts['found'])
        if target is not None:
            found += '/{:,}'.format(target)
        phase = 'Cancelling' if self._search_cancelling else self._search_phase
        self.search_progress.setText('{}: {:,} tried | {} found'.format(phase, self.search_counts['tested'], found))
        self.search_progress_row.show()

    def cancel_search(self):
        if not self.gcs_search_active:
            return
        self._search_cancelling = True
        self.gui._uncertainty.cancel()
        self.update_search_counts(self.search_counts)
        self.search_cancel.setEnabled(False)

    def clear_search_progress(self):
        self.search_counts = dict(tested=0, found=0, target=None)
        self._search_cancelling = False
        self.search_progress_row.hide()
        self.search_cancel.setEnabled(False)

    def begin_gcs_search(self, config):
        self.gcs_search_active = True
        self._search_finished_pending = True
        self.source_search = None
        self.result, self.run_folder, self.stale = None, None, False
        self.run_seeds, self.run_source = self.search_population(dict(config=config, accepted=[]))
        self.pending_inputs = self.context()
        self.display_rows, self.live_rows = {}, {}
        self.gui.clear_ensemble_histograms()
        self.selecting_live = True
        try:
            self.reset_table(self.run_seeds)
            self.table.selectRow(0)
        finally:
            self.selecting_live = False
        self._search_cancelling = False
        self._search_phase = 'Searching'
        self.update_search_counts(dict(tested=0, found=0, target=config.get('target_accepted')))
        self.outlines.refresh()
        self.status.setText('Searching for GCS shapes…')
        workspace = getattr(self.gui, '_workspace_controls', None)
        if workspace is not None:
            workspace.search_dialog.hide()
            workspace.open_section(2)
        self.update_controls(active=True)

    def append_gcs_sample(self, values, offsets):
        if not self.gcs_search_active:
            return
        keys = ('lat', 'lon', 'tilt', 'height', 'half_angle', 'kappa')
        parameters = row_parameters(values, self.gui.get_params_dict())
        validate_reference(parameters)
        self.run_seeds.append(dict(parameters=parameters))
        self.run_source['manual_seed'] = False
        i = len(self.run_seeds)-1
        blocker = QtCore.QSignalBlocker(self.table)
        self.table.setRowCount(len(self.run_seeds))
        for col, value in enumerate([self.member_label(i), model_label(self.gui.get_params_dict())+' shape', '—', 0]):
            self.table.setItem(i, col, QtWidgets.QTableWidgetItem(str(value)))
        del blocker
        self.status.setText('Searching for GCS shapes…')
        self.sync_histograms(running=True, activate=False)

    def search_stopped(self):
        if not self._search_finished_pending:
            return
        self._search_finished_pending = False
        if self.gcs_search_active:
            self.gcs_search_active = False
            self.run_source['stop_reason'] = 'interrupted'
            self._search_phase = 'Stopped'
            self._search_cancelling = False
            self.update_search_counts(dict(self.search_counts, found=len(self.run_seeds)-1))
            self.status.setText('Search stopped. {} GCS shapes and Seed are available.'.format(len(self.run_seeds)-1))
        self.outlines.refresh()
        self.update_controls()
        if self.gui._control_tabs.currentIndex() == self.control_index:
            self.preview_selected()

    def gcs_finished(self, result):
        self.gcs_search_active = False
        self.source_search = result
        self.manual_reference = copy.deepcopy(result['config']['reference'])
        count = len(result['accepted'])
        self._search_phase = 'Cancelled' if result.get('cancelled') else 'Finished'
        self._search_cancelling = False
        self.update_search_counts(dict(tested=result.get('tested', 0), found=count,
                                      target=result['config'].get('target_accepted')))
        self.result, self.run_folder, self.stale = None, None, False
        self.run_seeds, self.run_source = self.search_population(result)
        self.pending_inputs = self.context()
        self.display_rows, self.live_rows = {}, {}
        selected = self.table.currentRow()
        self.selecting_live = True
        try:
            self.reset_table(self.run_seeds)
            self.table.selectRow(min(max(selected, 0), count))
        finally:
            self.selecting_live = False
        self.sync_histograms(activate=False)
        self.status.setText('{} GCS shapes and Seed ready{}.'.format(count,
            ' (search cancelled)' if result.get('cancelled') else ''))
        self.update_controls()

    def gcs_cleared(self):
        self.source_search = None
        self.clear_search_progress()
        if self.result is None and not self.run_source.get('retained_seeds'):
            self.use_manual_seed()
        if self.run_seeds:
            self.source_label.setText('GCS search cleared. {} original seeds retained for this joint run.'
                                      .format(len(self.run_seeds)))
        else:
            self.source_label.setText('No GCS ensemble yet. Run uncertainty search to generate members.')
        self.update_controls()

    def update_controls(self, active=None):
        busy = self.gui._uncertainty.is_running() if active is None else active
        for control in self.controls:
            control.setEnabled(not busy)
        available = self.gui._uncertainty.result is not None and len(self.gui._uncertainty.result['accepted']) > 0
        # Old scores cannot be resumed after an input change, but their reference
        # parameters remain usable starting points for a new deformation run.
        stored = self.result is not None or bool(self.run_seeds)
        self.fit.setEnabled(not busy and (available or stored or not self.run_seeds or self.run_source.get('manual_seed', False)))
        name = model_label(self.gui.get_params_dict())
        self.fit.setText('Deform {} shape'.format(name))
        self.fit.setToolTip('Fit retained {} members against the current images and outlines. '
            'Changed inputs start a fresh run; previous checkpoints remain saved.'.format(name))
        self.cancel.setEnabled(busy and self.shape.worker is not None)
        self.search_cancel.setEnabled(busy and self.gcs_search_active and not self._search_cancelling)
        self.export.setEnabled(not busy and (self.result is not None or self.run_source.get('manual_seed', False)))
        self.refresh_export_actions()
        only_seed = (self.run_source.get('manual_seed') or self.run_source.get('includes_manual_seed')) and len(self.run_seeds) <= 1
        self.delete_members_button.setEnabled(not busy and bool(self.run_seeds) and not only_seed)
        self.reset_button.setEnabled(not busy and (self.result is not None or bool(self.display_rows) or
            self.run_source.get('manual_seed', False) and bool(self.shape.model.coefficients.any())))

    def delete_members(self):
        if self.gui._uncertainty.is_running():
            return
        has_seed = self.run_source.get('includes_manual_seed') or self.run_source.get('manual_seed')
        seed = copy.deepcopy(self.run_seeds[0] if has_seed and self.run_seeds else dict(parameters=self.manual_reference))
        row = copy.deepcopy(self.display_rows.get(0)) if has_seed else None
        if row and row.get('status') == 'failed':
            row = None
        try:
            validate_reference(seed['parameters'])
            model = (Deformation.from_dict(row['deformation']) if row and row.get('deformation') else
                     Deformation.identity(self.shape.selected_grid(), FIT_ANCHOR))
            model.validate()
            parameters = row['parameters'] if row and row.get('parameters') else seed['parameters']
            self.shape.reference(parameters)
        except (ValueError, TypeError, KeyError) as error:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot retain Seed', str(error))
            return
        self.last_progress, self.last_received, self._error = None, 0., None
        self.live_timer.stop()
        self.live_view.stop()
        self.gui._uncertainty._clear_search_result()
        self.gui.saved_search = None
        self.source_search = self.result = self.run_folder = None
        self.clear_search_progress()
        self.gcs_search_active = self._search_finished_pending = self.stale = False
        self.live_rows, self.display_rows = {}, {}
        self.applying = True
        try:
            self.shape.starting_gcs = seed['parameters'].copy()
            self.shape.completed(dict(parameters=parameters, deformation=model.to_dict(), compatible=None,
                fit_mode=row.get('fit_mode', JOINT_MODE) if row else self.fit_mode,
                status=row.get('status') if row else None,
                total_evaluations=row.get('total_evaluations', 0) if row else 0), preserve_grid=True)
            self.shape.refresh()
        finally:
            self.applying = False
        self.manual_reference = seed['parameters'].copy()
        self.use_manual_seed(include_result=bool(row))
        self.status.setText('Ensemble members deleted. Seed retained.')
        self.save_state(self.gui.session_folder)
        self.gui.save()

    def can_resume(self, search=None):
        if search is not None and not len(search.get('accepted', search.get('seeds', []))):
            search = None
        return (self.result is not None and self.run_folder is not None and not self.stale and
                self.result.get('deformation_certificate') == CERTIFICATE_METHOD and
                self.result.get('deformation_grid') == list(self.shape.selected_grid()) and
                self.result.get('deformation_anchor') == FIT_ANCHOR and
                self.result.get('fit_mode', JOINT_MODE) == self.fit_mode and
                (self.fit_mode == JOINT_MODE or self.result.get('refinement_workflow') == FIXED_WORKFLOW) and
                self.result.get('policy') == (MINIMIZE_POLICY if self.fit_mode == JOINT_MODE else FIXED_MINIMIZE_POLICY) and
                (search is None or signature(seed_records(search)) == signature(
                    self.result['seeds'][1:] if self.result.get('source', {}).get('includes_manual_seed') else self.result['seeds'])) and
                self.result['completed_members'] < len(self.result['seeds']) and
                self.result['evaluation_budget_per_member'] == TESTED_BUDGET)

    def start(self):
        if self.gui._uncertainty.is_running():
            return
        try:
            current = self.context()
            search = self.gui._uncertainty.result
            if search is not None and not len(search['accepted']):
                search = None
            grid = self.shape.selected_grid()
            resumable = self.can_resume(search)
            if not resumable and (not self.run_seeds or self.run_source.get('manual_seed')) and (search is None or not len(search['accepted'])):
                self.use_manual_seed()
            if resumable:
                seeds, source, resume = self.result['seeds'], self.result['source'], self.result
            else:
                if self.run_seeds and (self.pending_inputs is not None or self.stale):
                    seeds, source = self.run_seeds, self.run_source
                elif search is None:
                    if self.result is None:
                        raise ValueError('Generate a GCS ensemble in the GCS ensemble tab first.')
                    seeds, source = self.result['seeds'], self.result['source']
                else:
                    seeds, source = self.search_population(search)
                resume = None
                source = copy.deepcopy(source)
                if self.stale:
                    # Preserve the origin of these proposals without treating old
                    # acceptance scores or deformation checkpoints as current.
                    previous_inputs = (self.result['inputs'] if self.result is not None else self.pending_inputs)
                    source['retained_seeds'] = True
                    source['refit_from'] = dict(inputs=copy.deepcopy(previous_inputs),
                        inputs_signature=signature(previous_inputs),
                        checkpoint_signature=(self.result or {}).get('input_signature'),
                        run_folder=str(self.run_folder) if self.run_folder is not None else None)
            if not seeds:
                raise ValueError('The GCS search accepted no members. Review its ranges and acceptance limits.')
            for seed in seeds:
                initial = seed.get('initial_deformation')
                if initial is not None:
                    initial_grid = Deformation.from_dict(initial).grid
                    if initial_grid != grid:
                        raise ValueError('The retained shape uses {} controls. Restore its saved control setting, '
                            'or choose Restore GCS shape before fitting with the new controls. The shape has been kept.'
                            .format(control_count(initial_grid)))
            invalid = []
            for index, seed in enumerate(seeds):
                try:
                    validate_reference(seed['parameters'])
                except (ValueError, TypeError, KeyError):
                    invalid.append(index+1)
            if invalid:
                raise ValueError('This saved ensemble has {} invalid GCS references (members {}). '
                    'Run uncertainty search again with kappa < sin(half-angle); saved seeds have been kept unchanged.'.format(
                        len(invalid), ', '.join(map(str, invalid))))
            checks, projector = self.shape.prepared()
            if not self.gui.save():
                return
            if not resumable:
                key = datetime.utcnow().strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:6]
                self.run_folder = self.gui.session_folder/'ensembles'/key
            output = self.run_folder
            budget, cpus = TESTED_BUDGET, self.cpus.value()
            write_json(self.gui.session_folder/'ensemble_session.json', dict(format=FORMAT,
                result=resume, run_folder=str(output.relative_to(self.gui.session_folder)),
                fit_mode=self.fit_mode,
                budget=budget, cpus=cpus, deformation_grid=list(grid), requested_controls=self.shape.requested_controls()))
            self._error = None
            self.pending_inputs = None
            self.result = resume
            self.stale = False
            self.run_seeds = seeds
            self.run_source = source
            self.live_rows = {}
            self.display_rows = {r['member_id']: r for r in (resume or {}).get('members', [])}
            self.sync_histograms(running=True)
            self.last_progress = None
            self.live_view.stop()
            self.selecting_live = True
            selected = self.table.currentRow()
            self.table.clearSelection()
            self.reset_table(seeds)
            for row in self.display_rows.values():
                self.upsert(row)
            self.table.selectRow(min(max(selected, 0), len(seeds)-1))
            self.selecting_live = False
            self.shape.timer.stop()
            self.shape.magnetic.timer.stop()
            self.gui._uncertainty.stop_editing()
            self.gui._uncertainty.stop_overlay_preview()
            fit_mode = self.fit_mode
            def task(cancel, progress):
                return fit_ensemble(seeds, checks, projector, current, output, budget=budget,
                    cpus=cpus, source=source, resume=resume, cancelled=cancel, progress=progress, grid=grid,
                    fit_mode=fit_mode)
            worker = ShapeWorker(task, self.gui)
            self.shape.worker = worker
            worker.progress.connect(self.progress)
            worker.completed.connect(self.completed)
            worker.failed.connect(self.failed)
            worker.finished.connect(self.finished)
            for control in self.shape.editable:
                control.setEnabled(False)
            self.shape.cancel.setEnabled(True)
            self.gui._uncertainty.set_running(True)
            self.status.setText(('Running separate joint fits. ' if fit_mode == JOINT_MODE else
                                 'Refining each member from coarse to fine with its GCS parameters fixed. ')+
                                'The first member supplies a reusable starting deformation.')
            self.live_timer.start()
            worker.start()
        except Exception as error:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot fit ensemble', str(error))

    def progress(self, info):
        self.last_progress, self.last_received = info, time.monotonic()
        active = set(info.get('active_members', []))
        for live in info.get('members_live', []):
            i = live['member_id']
            self.live_rows[i] = live
            self.upsert_live(live)
        if info.get('member') is not None:
            row = info['member']
            self.display_rows[row['member_id']] = row
            self.live_rows.pop(row['member_id'], None)
            self.upsert(row)
            self.sync_histograms(running=True)
        for i in list(self.live_rows):
            if i not in active and 'active_members' in info:
                self.live_rows.pop(i, None)
        self.update_status()
        self.describe_member()

    def update_status(self):
        info = self.last_progress
        if info is None:
            return
        if info.get('phase') == 'representative':
            text = 'Member 1 / {}: {}, {} evaluations.'.format(
                info['target'], info.get('stage_name', 'joint fit'), info.get('evaluations', 0))
        else:
            text = '{} / {} finished. {:,} trials.'.format(
                info['completed'], info['target'], info['evaluations'])
            if len(info.get('active_members', [])) > 1:
                text += ' {} members fitting concurrently.'.format(len(info['active_members']))
            live = info.get('members_live', [])
            if len(live) == 1 and live[0].get('stage_name'):
                row = live[0]
                text += ' {}: '.format(self.member_label(row['member_id']))
                if row.get('stage_index') is not None:
                    text += 'stage {} / {} — '.format(row['stage_index'], row['stage_count'])
                text += row['stage_name']+'.'
        elapsed = int(info.get('elapsed_seconds', 0)+max(0., time.monotonic()-self.last_received))
        text += ' Elapsed {:02d}:{:02d}.'.format(elapsed//60, elapsed % 60)
        self.status.setText(text)

    def update_live_display(self):
        self.update_status()
        self.describe_member()
        self.render_live()

    def upsert_live(self, live):
        blocker = QtCore.QSignalBlocker(self.table)
        i = live['member_id']
        scores = (live.get('best') or {}).get('scores', [])
        values = [self.member_label(i), 'Working', self.rms_text(scores),
                  self.trial_text(live['member_evaluations'])]
        for col, value in enumerate(values):
            item = self.table.item(i, col)
            if item is None:
                item = QtWidgets.QTableWidgetItem()
                self.table.setItem(i, col, item)
            item.setText(str(value))
            item.setToolTip('Running stage results are provisional. Each completed member gets an independent fine RMS check.')
        self.table.item(i, 1).setToolTip(live.get('stage_name') or live['status'])
        self.set_trial_note(i, live['member_evaluations'])
        del blocker

    def selection_changed(self):
        self.describe_member()
        if self.live_timer.isActive() and not self.selecting_live:
            self.render_live()
        else:
            self.preview_selected()

    def control_tab_changed(self, index):
        if index == self.control_index:
            if not self.run_seeds:
                self.use_manual_seed()
            if not self.run_source.get('manual_seed') or self.result is not None:
                self.preview_selected()

    def preview_selected(self):
        if self.selecting_live or self.applying or self.live_timer.isActive() or self.gui._uncertainty.is_running():
            return
        row = self.selected()
        if row is not None:
            try:
                self.preview(original=self.stale, activate=False)
            except (ValueError, KeyError, TypeError) as error:
                self.gui.statusBar().showMessage('Selected member preview unavailable: '+str(error))

    def live_view_changed(self):
        if self.live_timer.isActive():
            self.render_live()
            self.live_view.apply_view()

    def render_live(self):
        if not self.live_timer.isActive():
            return
        i = self.table.currentRow()
        live = self.live_rows.get(i)
        if live is None:
            row = self.display_rows.get(i)
            if row is not None and row.get('verification') is not None:
                live = dict(member_id=i, status=row['status'], stage_name='Final checked shape',
                    best=dict(parameters=row['parameters'], deformation=row['deformation'],
                              scores=row['verification']['scores']))
        if live is not None:
            try:
                seeds = self.run_seeds or (self.result or {}).get('seeds', [])
                row = self.display_rows.get(i) or {}
                starting = row.get('starting_gcs')
                if starting is None and 0 <= i < len(seeds):
                    starting = seeds[i]['parameters']
                self.live_view.set_snapshot(dict(live, starting_gcs=starting))
            except Exception as error:
                self.live_view.stop(clear=False)
                self.gui.statusBar().showMessage('Live preview unavailable: '+str(error))
        elif self.live_view.key is not None:
            self.live_view.stop()

    def completed(self, result):
        self.result, self.stale = result, False
        self.fill_table()
        if self.table.currentRow() < 0 and self.table.rowCount():
            self.selecting_live = True
            self.table.selectRow(0)
            self.selecting_live = False

    def failed(self, message):
        self._error = message.strip().splitlines()[-1]
        checkpoint = self.run_folder/'ensemble.json'
        if checkpoint.exists():
            self.result = json.loads(checkpoint.read_text())
            self.fill_table()

    def finished(self):
        self.live_timer.stop()
        self.live_view.stop()
        self.last_progress = None
        self.sync_histograms(running=False)
        worker, self.shape.worker = self.shape.worker, None
        self.gui._uncertainty.set_running(False)
        for control in self.shape.editable:
            control.setEnabled(True)
        self.shape.cancel.setEnabled(False)
        self.shape.magnetic.finished()
        if worker is not None:
            worker.deleteLater()
        self.preview_selected()
        self.update_controls()
        self.save_state(self.gui.session_folder)
        if self._error:
            self.status.setText('Ensemble interrupted: '+self._error+'. Completed checkpoints are retained.')
        elif self.result is not None:
            r = self.result
            self.status.setText('{}: {} / {} finished.'.format(
                r['status'].capitalize(), r['completed_members'], len(r['seeds'])))

    def upsert(self, row):
        blocker = QtCore.QSignalBlocker(self.table)
        index = row['member_id']
        self.table.setRowCount(max(self.table.rowCount(), index+1))
        state = ('Deformed' if row.get('verification') is not None and row['status'] == 'cancelled' else member_state(row['status'], model_label(self.gui.get_params_dict())))
        for col, value in enumerate([self.member_label(index), state,
                self.rms_text((row.get('verification') or {}).get('scores', [])),
                self.trial_text(row['total_evaluations'])]):
            self.table.setItem(index, col, QtWidgets.QTableWidgetItem(str(value)))
        tooltip = ('Cancelled; pending resume.' if row['status'] == 'cancelled'
                   else row.get('error') or row['status'].capitalize())
        self.table.item(index, 1).setToolTip(tooltip)
        self.set_trial_note(index, row['total_evaluations'])
        del blocker

    def fill_table(self):
        self.run_seeds = self.result['seeds']
        self.run_source = self.result.get('source', {})
        self.manual_reference = copy.deepcopy(self.run_source.get('config', {}).get('reference', self.run_seeds[0]['parameters']))
        self.display_rows = {row['member_id']: row for row in self.result['members']}
        self.live_rows.clear()
        self.reset_table(self.result['seeds'])
        for row in self.result['members']:
            self.upsert(row)
        self.source_label.setText('{} original GCS seeds retained with this run.'.format(len(self.result['seeds'])))
        self.sync_histograms(running=False)

    def reset_table(self, seeds):
        blocker = QtCore.QSignalBlocker(self.table)
        self.table.setRowCount(len(seeds))
        for i in range(len(seeds)):
            for col, value in enumerate([self.member_label(i), model_label(self.gui.get_params_dict())+' shape', '—', 0]):
                self.table.setItem(i, col, QtWidgets.QTableWidgetItem(str(value)))
        del blocker

    def selected(self):
        index = self.table.currentRow()
        if index in self.live_rows:
            live = self.live_rows[index]
            return dict(member_id=index, status=live['status'], total_evaluations=live['member_evaluations'],
                        provisional_scores=(live.get('best') or {}).get('scores', []),
                        stage_name=live.get('stage_name', ''), pass_index=live.get('pass_index'), live=True)
        record = self.display_rows.get(index)
        seeds = self.run_seeds or (self.result or {}).get('seeds', [])
        if record is None and 0 <= index < len(seeds):
            record = dict(member_id=index, starting_gcs=seeds[index]['parameters'],
                          status='pending', total_evaluations=0)
        return record

    def describe_member(self):
        row = self.selected()
        if row is not None:
            lines = ['Member {}: {}. Joint evaluations: {}.'.format(row['member_id']+1, row['status'], row['total_evaluations'])]
            mode = row.get('fit_mode', (self.result or {}).get('fit_mode', self.fit_mode))
            lines.append('GCS parameters are fixed at the start of this fit.' if mode == FIXED_GCS_MODE else
                         'GCS parameters may change; the original seed is retained.')
            if row.get('live'):
                lines.append('{}; pass {}. Running RMS values are provisional.'.format(row['stage_name'], row.get('pass_index') or 1))
            scores = row.get('provisional_scores', (row.get('verification') or {}).get('scores', []))
            for score in scores:
                lines.append('{} / tier {}: {:.5f} Rsun'.format(
                    self.gui._view_labels[score['view']], score['tier'], score['rms_rsun']))
            if row.get('error'):
                lines.append(row['error'])
            self.details.setText('\n'.join(lines))
        self.update_controls()

    def preview(self, original=False, activate=True):
        row = self.selected()
        if row is None or self.gui._uncertainty.is_running() or (self.stale and not original):
            return
        starting = row['starting_gcs'].copy()
        retained_start = (self.run_source.get('manual_seed') and row.get('status') != 'failed'
                          and row.get('parameters') is not None and row.get('deformation') is not None)
        original = original or row.get('verification') is None and not retained_start
        p = starting if original else row['parameters']
        stored = (Deformation.from_dict(row['deformation']) if row.get('deformation') is not None
                  else Deformation.identity(self.shape.selected_grid(), FIT_ANCHOR))
        d = Deformation.identity(stored.grid, FIT_ANCHOR) if original else stored
        payload = dict(parameters=p, deformation=d.to_dict(),
                       fit_mode=row.get('fit_mode', (self.result or {}).get('fit_mode', JOINT_MODE)),
                       compatible=row.get('compatible', False),
                       status=None if original else row['status'],
                       total_evaluations=row.get('total_evaluations', 0))
        key = signature(dict(member_id=row['member_id'], starting_gcs=starting, **payload))
        if key == self._preview_key and self.preview_state() == self._preview_state:
            self.shape.magnetic.set_member_label(self.member_label(row['member_id']))
            if activate:
                self.gui._figure_tabs.setCurrentIndex(self.shape.magnetic.figure_index)
            return
        self._preview_key = self._preview_state = None
        self.applying = True
        try:
            self.shape.starting_gcs = starting
            self.shape.completed(payload, preserve_grid=True)
            self.shape.magnetic.set_member_label(self.member_label(row['member_id']))
            self.shape.context = 'Ensemble member {}.'.format(row['member_id']+1)
            self.shape.refresh()
            if self.shape.result is payload and (self.shape.verification is not None or not self.shape.has_outlines()):
                self._preview_key, self._preview_state = key, self.preview_state()
            if activate:
                self.gui._figure_tabs.setCurrentIndex(self.shape.magnetic.figure_index)
        finally:
            self.applying = False

    def preview_state(self):
        """Cheap display fingerprint; outline edits invalidate through their revision.

        Avoid annotation_payload/image_identity here: building those performs WCS
        transformations. Include the actual map and verification state so manual
        edits or restored shapes cannot reuse an unrelated member preview.
        """
        fit = self.shape.result
        return signature(dict(parameters=self.gui.get_params_dict(),
            deformation=self.shape.model.to_dict(), starting_gcs=self.shape.starting_gcs,
            revision=self.gui._uncertainty.settings_revision,
            verified_inputs=self.shape._verified_inputs, verification=self.shape.verification,
            fit=None if fit is None else {key: fit.get(key) for key in
                ('status', 'total_evaluations', 'compatible', 'fit_mode')}))

    def reset(self):
        if self.gui._uncertainty.is_running():
            return
        if self.result is None:
            if self.run_source.get('manual_seed'):
                self.applying = True
                try:
                    self.shape.reset()
                finally:
                    self.applying = False
                self.use_manual_seed()
                self.save_state(self.gui.session_folder)
            return
        seeds = copy.deepcopy(self.result['seeds'])
        try:
            for seed in seeds:
                validate_reference(seed['parameters'])
        except (ValueError, KeyError, TypeError):
            self.status.setText('Original GCS seeds contain invalid references. Generate a new GCS ensemble first.')
            return
        source = copy.deepcopy(self.result.get('source', {}))
        source['retained_seeds'] = True
        inputs = copy.deepcopy(self.result['inputs'])
        selected = self.table.currentRow()
        self.live_timer.stop()
        self.live_view.stop()
        self.result, self.run_folder = None, None
        self.run_seeds, self.run_source, self.pending_inputs = seeds, source, inputs
        self.live_rows, self.display_rows = {}, {}
        self.last_progress, self.last_received, self._error = None, 0., None
        self.selecting_live = True
        try:
            self.reset_table(seeds)
            if seeds:
                self.table.selectRow(min(max(selected, 0), len(seeds)-1))
        finally:
            self.selecting_live = False
        self.inputs_changed()
        self.applying = True
        try:
            if seeds:
                self.shape.starting_gcs = seeds[self.table.currentRow()]['parameters'].copy()
            self.shape.reset()
        finally:
            self.applying = False
        self.describe_member()
        self.source_label.setText('{} original GCS seeds retained. Deformations reset.'.format(len(seeds)))
        self.status.setText('Deformations reset. '+
            ('The next fit uses the current images and outlines with the original GCS seeds. ' if self.stale else
             'The next fit starts fresh from the original GCS seeds. ')+
            'Previous runs remain saved.')
        self.sync_histograms(running=False)
        self.save_state(self.gui.session_folder)

    def session_state(self):
        if self.result is None:
            if self.pending_inputs is not None:
                return dict(format=FORMAT,
                    result=None, run_folder=None,
                    fit_mode=self.fit_mode,
                    pending=dict(seeds=self.run_seeds, source=self.run_source, inputs=self.pending_inputs),
                    selected_member=self.table.currentRow(),
                    budget=TESTED_BUDGET, cpus=self.cpus.value(),
                    deformation_grid=list(self.shape.selected_grid()), requested_controls=self.shape.requested_controls())
            return None
        relative = None
        if self.run_folder is not None:
            try:
                relative = str(self.run_folder.relative_to(self.gui.session_folder))
            except ValueError:
                pass  # Retained members keep their original inputs in the inline checkpoint.
        return dict(format=FORMAT, result=self.result,
            fit_mode=self.fit_mode,
            run_folder=relative, selected_member=self.table.currentRow(), budget=TESTED_BUDGET, cpus=self.cpus.value(),
            deformation_grid=list(self.shape.selected_grid()), requested_controls=self.shape.requested_controls())

    def save_state(self, folder):
        state = self.session_state()
        if state is not None:
            write_json(Path(folder)/'ensemble_session.json', state)

    def restore_state(self):
        path = self.gui.session_folder/'ensemble_session.json'
        if not path.exists():
            return
        state = json.loads(path.read_text())
        if state.get('format') != FORMAT:
            raise ValueError('Unsupported ensemble session.')
        saved_mode = validate_fit_mode(state.get('fit_mode', (state.get('result') or {}).get('fit_mode', JOINT_MODE)))
        selector = getattr(getattr(self.gui, '_workspace_controls', None), 'deformation_method', None)
        self.fit_mode = saved_mode if selector is not None else FIXED_GCS_MODE
        if state.get('run_folder') is None and state.get('result') is None and state.get('pending') is not None:
            pending = state['pending']
            seeds = pending['seeds']
            if not isinstance(seeds, list) or not seeds:
                raise ValueError('Reset ensemble needs its original GCS seeds.')
            for seed in seeds:
                validate_reference(seed['parameters'])
            grid, requested = self.shape.validate_grid_selection(state['deformation_grid'], state.get('requested_controls'))
            self.shape.set_grid_selection(grid, requested)
            self.run_seeds, self.run_source = copy.deepcopy(seeds), copy.deepcopy(pending.get('source', {}))
            self.pending_inputs = copy.deepcopy(pending['inputs'])
            self.result, self.run_folder = None, None
            self.budget.setValue(TESTED_BUDGET)
            self.cpus.setValue(min(state['cpus'], self.cpus.maximum()))
            if self.run_source.get('manual_seed'):
                self.use_manual_seed()
                return
            self.selecting_live = True
            try:
                self.reset_table(seeds)
                selected = state.get('selected_member', 0)
                if not isinstance(selected, int) or not 0 <= selected < len(seeds):
                    selected = 0
                self.table.selectRow(selected)
            finally:
                self.selecting_live = False
            self.inputs_changed()
            self.applying = True
            try:
                self.shape.starting_gcs = seeds[selected]['parameters'].copy()
                self.shape.reset()
            finally:
                self.applying = False
            self.shape.magnetic.set_member_label(self.member_label(selected))
            self.describe_member()
            self.source_label.setText('{} original GCS seeds retained. Deformations reset.'.format(len(seeds)))
            self.status.setText('Deformations were reset. Ready to fit again from the original GCS seeds.')
            return
        folder = None
        if state.get('run_folder') is not None:
            folder = (self.gui.session_folder/Path(state['run_folder'])).resolve()
            if self.gui.session_folder.resolve() not in folder.parents:
                raise ValueError('Ensemble checkpoint must stay within this session.')
        data = state.get('result')
        checkpoint = folder/'ensemble.json' if folder is not None else None
        if checkpoint is not None and checkpoint.exists():
            durable = json.loads(checkpoint.read_text())
            if data is not None and durable.get('input_signature') != data.get('input_signature'):
                raise ValueError('Ensemble session and checkpoint disagree.')
            data = durable
        if data is None or data.get('format') != FORMAT:
            raise ValueError('No initial ensemble checkpoint was completed; generate a new run.')
        selected = state.get('deformation_grid', data.get('deformation_grid'))
        if 'requested_controls' in state and (state['requested_controls'] is None or selected is None):
            raise ValueError('Saved requested deformation controls need a positive integer and actual grid.')
        if selected is not None:
            selected = fit_grid(selected)
            shape_exists = (self.gui.session_folder/'deformable.json').exists()
            if not shape_exists and 'requested_controls' not in state:
                anchor = 'base_plane' if data.get('deformation_anchor') == 'base_plane' else FIT_ANCHOR
                selected = self.shape.grid_for_model(Deformation.identity(selected, anchor))
            selected, requested = self.shape.validate_grid_selection(selected, state.get('requested_controls'))
            if not shape_exists:
                self.shape.set_grid_selection(selected, requested)
                if not self.shape.model.coefficients.any():
                    self.shape.model = Deformation.identity(selected, FIT_ANCHOR)
        self.result, self.run_folder, self.pending_inputs = data, folder, None
        self.budget.setValue(TESTED_BUDGET)
        self.cpus.setValue(min(state['cpus'], self.cpus.maximum()))
        self.fill_table()
        self.selecting_live = True
        try:
            self.table.selectRow(min(max(state.get('selected_member', 0), 0), len(self.run_seeds)-1))
        finally:
            self.selecting_live = False
        self.inputs_changed()
        self.shape.magnetic.set_member_label(self.member_label(self.table.currentRow()))
        if not self.stale:
            self.status.setText('Saved members restored: {} / {} finished.'.format(
                self.result['completed_members'], len(self.result['seeds'])) )

    def refresh_export_actions(self):
        configured = self.shape.magnetic._configured
        for mode, action in self.export_actions.items():
            enabled = mode == 'shapes' or configured
            if is_cone(self.gui.get_params_dict()) and mode != 'shapes':
                action.setVisible(False)
            action.setEnabled(enabled)
            action.setToolTip(('Export the checked member shapes.' if mode == 'shapes' else
                               'Export each checked member using Event setup magnetic values.') if enabled else
                              'Set magnetic values in Event setup first.')
        self.export.setToolTip('Export cone shapes only.' if is_cone(self.gui.get_params_dict()) else 'Export shapes, magnetic fields, or both. Magnetic exports use Event setup values.')

    def export_results(self, mode='shapes'):
        if self.shape.worker is not None or self.gui._uncertainty.is_running():
            return
        if mode not in ('shapes', 'magnetic', 'both'):
            raise ValueError('Unsupported export choice.')
        include_shapes, include_magnetic = mode != 'magnetic', mode != 'shapes'
        if include_magnetic and not self.shape.magnetic._configured:
            QtWidgets.QMessageBox.information(self.gui, 'Set magnetic values',
                'Set magnetic values in Event setup before exporting magnetic fields.')
            return
        if self.result is None and not self.run_source.get('manual_seed'):
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.gui, 'Export CME members')
        if not folder:
            return
        self.gui._uncertainty.stop_editing()
        magnetic_inputs = copy.deepcopy(self.shape.magnetic.state()) if self.shape.magnetic._configured else None
        result = copy.deepcopy(self.result)
        if result is None:
            self.shape.refresh_scores()
            from .deformation import control_count
            record = dict(member_id=0, member_number=0, parameters=self.gui.get_params_dict().copy(),
                deformation=self.shape.model.to_dict(),
                provenance=dict(self.shape.scientific_inputs(), starting_gcs=self.shape.starting_gcs.copy(),
                    requested_controls=control_count(self.shape.model.grid), magnetic_inputs=magnetic_inputs,
                    view_settings=self.gui._view_controls.state()),
                fit=dict(self.shape.verification, optimizer_result=copy.deepcopy(self.shape.result))
                    if self.shape.verification else None,
                ensemble=copy.deepcopy(self.shape.ensemble))
            date = self.gui._date
        def task(cancelled, progress):
            if result is not None:
                export_ensemble(folder, result, magnetic_inputs, include_shapes=include_shapes,
                    include_magnetic=include_magnetic, cancelled=cancelled, progress=progress)
                return json.loads((Path(folder)/'export_summary.json').read_text())
            from .volume_export import export_records
            return export_records(folder, [record], date, include_shapes=include_shapes,
                include_magnetic=include_magnetic, magnetic_inputs=magnetic_inputs,
                cancelled=cancelled, progress=progress)
        self.shape.timer.stop()
        self.shape.magnetic.timer.stop()
        self.shape._operation_error = None
        self._exporting = True
        worker = self.shape.worker = ShapeWorker(task, self.gui)
        worker.progress.connect(self.export_progress)
        worker.completed.connect(self.export_completed)
        worker.failed.connect(self.export_failed)
        worker.finished.connect(self.export_finished)
        self.gui._uncertainty.set_running(True)
        self.table.setEnabled(False)
        self.cancel.setEnabled(True)
        self.status.setText('Exporting CME members…')
        self._export_folder = folder
        worker.start()

    def export_progress(self, info):
        self.status.setText('Exporting: {} / {} members complete.'.format(info['completed'], info['total']))

    def export_completed(self, report):
        prefix = 'Export cancelled' if report['status'] == 'cancelled' else 'Export complete'
        self.status.setText('{}: {} / {} members.'.format(
            prefix, report['completed_members'], report['total_members']))
        self.status.setToolTip(self._export_folder)

    def export_failed(self, details):
        message = details.strip().splitlines()[-1]
        self.status.setText('Export failed: '+message)
        QtWidgets.QMessageBox.warning(self.gui, 'Cannot export members', message)

    def export_finished(self):
        self._exporting = False
        self.shape.finished()
        self.table.setEnabled(True)
        self.update_controls()
