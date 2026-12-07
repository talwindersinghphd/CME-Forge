"""Optional, nonblocking uncertainty panel for the existing manual GCS GUI."""

from .shape_models import is_cone, row_parameters, CONE_POLICY, CONE_PARAMETERS
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading
import time
import traceback

import numpy as np
from PyQt5 import QtCore, QtWidgets

from .distance_metric import PHYSICAL_UNIT, ProjectedDistance, score_unit
from .outline_uncertainty import (PARAMETERS, DEFAULT_SCALES, SCALE_SOURCES,
    resample_trace, outline_error,
    search_candidates, summarize, GCS_GEOMETRY_POLICY)
from .historical_sampling import guided_candidates, DEFAULT_HISTORY, load_history, suggested_scales
from .tiered_outlines import (prepare_checks, check_error, allowed_rms, allowance_mode,
    PERCENT_ALLOWANCE, DEFAULT_ALLOWANCES)
from .search_scoring import (STRAIGHT, FRONT, CIRCLE, project_boundaries, display_boundaries,
    available_cpus, score_candidate, parallel_scores, create_scoring_pool)
from .utils.widgets import SearchStatusLabel, CompactDoubleSpinBox
from .utils.info_label import InfoLabel
from .outline_preview import OutlinePreview

DEFAULT_MAX_PROPOSALS = 262144
LIVE_PREVIEW_INTERVAL_MS = 1000
LIVE_HISTOGRAM_INTERVAL_MS = 1000
PROGRESS_INTERVAL_SECONDS = .1
ACCEPTED_OUTLINE_STYLE = dict(color='forestgreen', alpha=.25, ms=1)
MANUAL_OUTLINE_STYLE = dict(color='forestgreen', alpha=.85, ms=1.5, zorder=3)


def ensemble_selection(result):
    """Choose the requested number reproducibly from all accepted rows."""
    count = len(result['accepted'])
    target = result['config'].get('target_accepted') or 512
    if result.get('stopping_rule') == 'first-accepted-in-candidate-order':
        return np.arange(min(target, count))
    return np.sort(np.random.default_rng(result['config']['seed']).choice(
        count, min(target, count), replace=False))


def completion_status(result):
    target = result['config'].get('target_accepted')
    count = len(result['accepted'])
    if target is None:
        return '{}Fits tried: {} | Accepted: {}.\nChoose Save to save the fit, outlines and search results.'.format(
            'Search cancelled. ' if result['cancelled'] else 'Search complete. ', result['tested'], count)
    reason = {'target_reached': 'Target reached.', 'proposal_limit': 'Search limit reached.',
              'cancelled': 'Search cancelled.'}[result['stop_reason']]
    return '{} Fits tried: {} | Accepted: {} / {}.\nEnsemble: {} fits. Choose Save to save all results.'.format(
        reason, result['tested'], count, target, min(target, count))


from .gcs_ensemble import candidate_design, validate_candidate_design


class SearchWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str)
    progress_counts = QtCore.pyqtSignal(object)
    preview_ready = QtCore.pyqtSignal(object)
    accepted_fit = QtCore.pyqtSignal(object, object)
    completed = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, config, images, date, parent=None, display_images=None):
        super().__init__(parent)
        self.config, self.images, self.date = config, images, date
        # Capture metadata on the GUI thread; construct private WCS instances in
        # run() so reference/serial scoring cannot race display projections.
        self._scoring_views = {i: (image.data.shape, dict(image.meta))
                               for i, image in images.items()}
        self.display_images = display_images if display_images is not None else images
        self._last_overlay_preview = None
        self.cancelled = threading.Event()
        self._target_reached = threading.Event()
        self._last_progress = None
        self._last_counts_time = None
        self._last_found = None

    def report_progress(self, tried, total, accepted, force=False):
        now = time.monotonic()
        if (force or self._last_counts_time is None or accepted != self._last_found or
                now-self._last_counts_time >= PROGRESS_INTERVAL_SECONDS):
            self.progress_counts.emit(dict(tested=int(tried), found=int(accepted),
                                           target=self.config.get('target_accepted')))
            self._last_counts_time, self._last_found = now, accepted
        if not force and self._last_progress is not None and now-self._last_progress < PROGRESS_INTERVAL_SECONDS:
            return
        self._last_progress = now
        target = self.config.get('target_accepted')
        if target is None:
            text = 'Fits tried: {} / {} | Accepted: {}'.format(tried, total, accepted)
        else:
            text = 'Fits tried: {} | Accepted: {} / {}'.format(tried, accepted, target)
            if accepted >= target:
                text += ' — target reached'
        self.progress.emit(text)

    def report_stage(self, stage):
        self.progress.emit('Fits tried: 0 | Accepted: 0{}\n{}'.format(
            ' / {}'.format(self.config['target_accepted']) if self.config.get('target_accepted') else '', stage))

    def report_preview(self, reference, choices, force=False):
        if choices and not force and self._last_overlay_preview is not None and (
                time.monotonic() - self._last_overlay_preview < LIVE_PREVIEW_INTERVAL_MS / 1000.):
            return
        if choices:
            self._last_overlay_preview = time.monotonic()
        ordered = sorted(choices, key=lambda item: item[0])
        preview = dict(reference_boundaries=reference, config=self.config,
            overlays=[item[2] for item in ordered], overlay_keys=[item[0] for item in ordered],
            overlay_parameters=[row_parameters(item[1], self.config['reference']) for item in ordered])
        self.preview_ready.emit(preview)
        return preview

    def serial_scores(self, values, checks, baseline):
        for index, row in enumerate(values):
            if self.cancelled.is_set() or self._target_reached.is_set():
                break
            yield (index, *score_candidate(row, self.config, self.images, self.date,
                                          checks, baseline, project=project_boundaries))

    def run(self):
        pool = None
        self._target_reached.clear()
        self._last_overlay_preview = None
        try:
            from sunpy.map import Map
            self.images = {i: Map(np.broadcast_to(np.zeros((1, 1)), shape), metadata)
                           for i, (shape, metadata) in self._scoring_views.items()}
            c = dict(self.config, geometry_policy=CONE_POLICY if is_cone(self.config['reference']) else GCS_GEOMETRY_POLICY)
            self.config = c
            from .deformation import validate_reference
            validate_reference(c['reference'])
            halfwidth = validate_candidate_design(c)
            self.report_stage('Preparing outline checks and the manual reference...')
            checks = prepare_checks(c, self.images)
            boundaries = project_boundaries(c['reference'], self.date, self.images,
                                            c['resolution'], c.get('mesh_density', 1))
            baseline = {check['key']: check_error(check, boundaries[check['view']]) for check in checks}
            if not all(np.isfinite(v) for v in baseline.values()):
                raise ValueError('Reference scores must be finite.')
            self.report_preview(boundaries, [])
            target = c.get('target_accepted')
            if target is not None and (type(target) is not int or target < 1):
                raise ValueError('Target accepted fits must be a positive integer.')
            batch_size = 2 ** c['exponent']
            budget = c.get('max_proposals', max(DEFAULT_MAX_PROPOSALS, batch_size)) if target is not None else batch_size
            if type(budget) is not int or not batch_size <= budget <= 2 ** 20:
                raise ValueError('Proposal limit must cover a full batch and be at most 1048576.')
            accepted_records, errors, overlay_choices = [], [], []
            projection_failures, tested, invalid, proposed, duplicates = 0, 0, 0, 0, 0
            inflight_accepted = 0
            seen, batches = set(), []
            sampling_info = None
            indices = sorted(set(check['view'] for check in checks))
            requested_cpus = c.get('cpus', 1)
            if not isinstance(requested_cpus, int) or requested_cpus < 1:
                raise ValueError('CPU count must be a positive integer.')
            cpus = min(requested_cpus, available_cpus())
            while proposed + batch_size <= budget and not self.cancelled.is_set():
                # Generate complete Sobol designs, but evaluate only the prefix
                # needed for the first N accepted fits in candidate order.
                batch_seed = (c['seed'] + len(batches)) % (2 ** 32)
                design = dict(c, seed=batch_seed)
                if not batches:
                    self.report_stage('Generating search proposals...')
                values, offsets, bad, halfwidth, labels, cases, info = candidate_design(design, self.cancelled)
                if self.cancelled.is_set():
                    break
                if sampling_info is None:
                    sampling_info = dict(info)
                else:
                    for key in ('historical_rows_proposed', 'historical_rows_with_joint_tilt',
                                'outside_box_attempts', 'broad_fallback_rows'):
                        if key in info:
                            sampling_info[key] += info[key]
                keep = []
                for index, row in enumerate(values):
                    identity = tuple(row)
                    if identity not in seen:
                        seen.add(identity)
                        keep.append(index)
                batch_duplicates = len(values) - len(keep)
                duplicates += batch_duplicates
                values, offsets, labels, cases = (array[keep] for array in (values, offsets, labels, cases))
                start = proposed
                proposed += batch_size
                invalid += bad
                batch_tested, before_accepted = tested, len(accepted_records)
                before_inflight = inflight_accepted
                self.report_progress(tested, tested + len(values), len(accepted_records), force=True)
                if pool is None and cpus > 1 and len(values) and not self.cancelled.is_set():
                    if not batches:
                        self.report_stage('Starting {} CPU workers...'.format(cpus))
                    pool = create_scoring_pool(c, self.images, self.date, baseline, cpus)
                scores = (parallel_scores(values, c, self.images, self.date, baseline,
                                         cpus, self.cancelled, pool=pool,
                                         stop_submitting=self._target_reached)
                          if cpus > 1 and len(values) and not self.cancelled.is_set()
                          else self.serial_scores(values, checks, baseline))
                for index, score, b in scores:
                    tested += 1
                    if score is None:
                        projection_failures += 1
                    elif b is not None:
                        if self._target_reached.is_set():
                            # These later candidates were already running when
                            # the target was established. Keep the exact first N.
                            inflight_accepted += 1
                            self.report_progress(tested, batch_tested + len(values), len(accepted_records))
                            continue
                        ordinal = start + index
                        record = (ordinal, values[index].copy(), offsets[index].copy(),
                                  str(labels[index]), int(cases[index]))
                        accepted_records.append(record)
                        self.accepted_fit.emit(record[1], record[2])
                        errors.append(score)
                        # Each snapshot includes every accepted fit so earlier
                        # outlines remain visible as the search progresses.
                        overlay_choices.append((ordinal, record[1], b))
                        self.report_preview(boundaries, overlay_choices)
                        if target is not None and len(accepted_records) >= target:
                            self._target_reached.set()
                    self.report_progress(tested, batch_tested + len(values), len(accepted_records))
                complete = tested - batch_tested == len(values)
                batches.append(dict(seed=batch_seed, proposed=batch_size, invalid_geometry=bad,
                    duplicate_proposals=batch_duplicates,
                    tested=tested-batch_tested, accepted=len(accepted_records)-before_accepted,
                    inflight_accepted_not_retained=inflight_accepted-before_inflight,
                    complete=complete, sampling_info=info))
                if self.cancelled.is_set():
                    break
                if target is None or len(accepted_records) >= target:
                    break
            self.report_progress(tested, tested, len(accepted_records), force=True)
            order = sorted(range(len(accepted_records)), key=lambda index: accepted_records[index][0])
            records = [accepted_records[index] for index in order]
            accepted = np.asarray([row[1] for row in records]).reshape(-1, 6)
            accepted_offsets = np.asarray([row[2] for row in records]).reshape(-1, 6)
            errors = np.asarray(errors).reshape(-1, len(checks))[order]
            preview = self.report_preview(boundaries, overlay_choices, force=True)
            summary, edges = summarize(accepted, accepted_offsets, c['reference'], halfwidth)
            result = dict(config=c, reference_scores=baseline,
                          accepted=accepted, offsets=accepted_offsets,
                          errors=errors,
                          view_indices=indices, display_view_indices=sorted(self.display_images),
                          summary=summary, search_edges=edges,
                          distance_unit=score_unit(c),
                          distance_geometry={str(i): ProjectedDistance(image).provenance()
                              for i, image in self.images.items()} if score_unit(c) == PHYSICAL_UNIT else {},
                          score_components=[dict(
                              {k: check[k] for k in ('key', 'view', 'tier', 'allowance', 'allowance_mode')},
                              manual_rms=baseline[check['key']],
                              allowed_rms=allowed_rms(check, baseline[check['key']])) for check in checks],
                          invalid_geometry=invalid, projection_failures=projection_failures,
                          tested=tested, proposed=proposed, proposal_limit=budget,
                          duplicate_proposals=duplicates,
                          inflight_accepted_not_retained=inflight_accepted,
                          stopping_rule=('first-accepted-in-candidate-order' if target is not None else 'fixed-budget'),
                          target_candidate_ordinal=(records[-1][0] if target is not None and len(records) >= target else None),
                          batches=batches,
                          batch_sampling='Independent scrambled Sobol batches are generated; seed = (seed + batch index) modulo 2^32. Evaluation can stop mid-batch. Filtering and early stopping do not preserve pure Sobol balance.',
                          stop_reason=('cancelled' if self.cancelled.is_set() else
                              'target_reached' if target is not None and len(records) >= target else
                              'proposal_limit' if target is not None else 'fixed_budget'),
                          cpu_workers=cpus,
                          cancelled=self.cancelled.is_set(), overlays=preview['overlays'],
                          overlay_keys=preview['overlay_keys'], overlay_parameters=preview['overlay_parameters'],
                          sampling_info=sampling_info or {},
                          accepted_sampling_labels=np.asarray([row[3] for row in records], dtype='U32'),
                          accepted_history_cases=np.asarray([row[4] for row in records], dtype=int),
                          reference_boundaries=boundaries)
            self.completed.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            if pool is not None:
                pool.shutdown(wait=True)


class UncertaintyPanel:
    def __init__(self, gui, layout):
        self.gui = gui
        self.worker = None
        self.result = None
        self.outlines, self.lines, self.overlays = {}, {}, []
        self._accepted_overlay_artists = {}
        self._manual_overlay_artists = {}
        self._pending_preview = None
        self._preview_projection = None
        self._preview_future = None
        self._preview_source = None
        self._final_preview_result = None
        self._preview_timer = QtCore.QTimer(gui)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(LIVE_PREVIEW_INTERVAL_MS)
        self._preview_timer.timeout.connect(self.flush_preview)
        gui.destroyed.connect(self._shutdown_preview_projection)
        self._live_histogram_result = None
        self._histogram_dirty = False
        self._histogram_timer = QtCore.QTimer(gui)
        self._histogram_timer.setSingleShot(True)
        self._histogram_timer.setInterval(LIVE_HISTOGRAM_INTERVAL_MS)
        self._histogram_timer.timeout.connect(self.flush_live_histograms)
        self.settings_revision = 0
        self._paused_shape_timers = []
        box = QtWidgets.QGroupBox('Draw Outline')
        form = QtWidgets.QVBoxLayout(box)
        self._form = form
        note = QtWidgets.QLabel('Trace visible leading edge / flanks.\nLeft-click adds points; right-click ends tracing.')
        note.setWordWrap(True)
        note.hide()
        # Keep search/persistence controls for scripts and saved sessions, but
        # expose only the annotation workflow in the GUI.
        self._internal_controls = QtWidgets.QWidget(box)
        internal_form = QtWidgets.QVBoxLayout(self._internal_controls)
        self._internal_controls.hide()
        self.sampling = QtWidgets.QComboBox()
        self.sampling.addItem('Historical differences + broad search', 'historical-mixture')
        self.sampling.addItem('Broad search only', 'uniform')
        self.sampling.setToolTip('History guides angular proposals only. Current event date and '
                                'three convention-flagged events are excluded. No speed or flux is inferred.')
        internal_form.addWidget(self.sampling)
        self.broad_fraction = QtWidgets.QSpinBox()
        self.broad_fraction.setRange(0, 100)
        self.broad_fraction.setSingleStep(5)
        self.broad_fraction.setValue(30)
        self.broad_fraction.setSuffix(' %')
        self.broad_fraction.setToolTip('Requested broad Sobol proposal share within the configured ranges around the manual fit. '
                                      'The history-guided percentage automatically makes up the remainder.')
        self.guided_fraction = QtWidgets.QSpinBox()
        self.guided_fraction.setRange(0, 100)
        self.guided_fraction.setSingleStep(5)
        self.guided_fraction.setValue(70)
        self.guided_fraction.setSuffix(' %')
        self.guided_fraction.setToolTip('Requested share guided by historical angular differences. Height, half-angle and aspect '
            'ratio stay broadly sampled. Historical proposals outside the bounds can fall back to broad search, '
            'so actual tried and accepted proportions can differ.')
        self.trace_button = QtWidgets.QPushButton('Trace outline')
        self.trace_button.setCheckable(True)
        self.trace_button.toggled.connect(self.toggle_trace)
        form.addWidget(self.trace_button)
        self.mode_label = QtWidgets.QLabel('Mode: VIEWING — editing off')
        self.mode_label.setWordWrap(True)
        font = self.mode_label.font()
        font.setBold(True)
        self.mode_label.setFont(font)
        form.addWidget(self.mode_label)
        self.mode_label.hide()
        self.view = QtWidgets.QComboBox()
        for i, sc in enumerate(gui._view_labels):
            self.view.addItem('{}: {}'.format(i + 1, sc), i)
        form.addWidget(self.view)
        row = QtWidgets.QHBoxLayout()
        undo = QtWidgets.QPushButton('Undo point')
        self.undo_button = undo
        clear = QtWidgets.QPushButton('Clear view')
        undo.clicked.connect(lambda: self.edit_trace(False))
        clear.clicked.connect(lambda: self.edit_trace(True))
        row.addWidget(undo)
        row.addWidget(clear)
        internal_form.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        save_trace = QtWidgets.QPushButton('Save traces + fit')
        load_trace = QtWidgets.QPushButton('Load traces + fit')
        save_trace.clicked.connect(self.save_traces)
        load_trace.clicked.connect(self.load_traces)
        row.addWidget(save_trace)
        row.addWidget(load_trace)
        internal_form.addLayout(row)
        self.scales = {}
        self.scale_sources = SCALE_SOURCES.copy()
        starting_scales = DEFAULT_SCALES.copy()
        self.historical_scales = {}
        self._history_available = True
        try:
            historical_events, _ = load_history(exclude_date=gui._date.date().isoformat())
            self.historical_scales = suggested_scales(historical_events)
            starting_scales.update(self.historical_scales)
            for key in PARAMETERS[:3]:
                self.scale_sources[key] = 'Mean eventwise pairwise angular range after review exclusions and target-date holdout; not a sigma'
        except (OSError, ValueError):
            self._history_available = False
            self.sampling.setCurrentIndex(1)
        grid = QtWidgets.QFormLayout()
        self._parameter_form = grid
        for key in PARAMETERS:
            spin = QtWidgets.QDoubleSpinBox()
            spin.setDecimals(2 if key == 'kappa' else 1)
            spin.setSingleStep(.01 if key == 'kappa' else .1)
            spin.setRange(0, 180 if key != 'kappa' else 1)
            spin.setValue(starting_scales[key])
            spin.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
            spin.setToolTip(self.scale_sources[key] + '; zero fixes this parameter')
            self.scales[key] = spin
        self.default_scales = {key: spin.value() for key, spin in self.scales.items()}
        self.default_scale_sources = self.scale_sources.copy()
        self.multiplier = QtWidgets.QDoubleSpinBox()
        self.multiplier.setRange(0.1, 10)
        self.multiplier.setSingleStep(0.5)
        self.multiplier.setValue(2)
        self.multiplier.setToolTip('Search half-width = scale × multiplier. The default multiplier of 2 is exploratory, not a confidence level.')
        self.tolerances = {}
        for i, sc in enumerate(gui._view_labels):
            spin = CompactDoubleSpinBox()
            spin.setRange(0, 1000000)
            spin.setDecimals(10)
            spin.setSingleStep(1)
            spin.setSuffix('%')
            spin.setValue(DEFAULT_ALLOWANCES['1'])
            spin.setToolTip('Extra RMS as a percentage of this view\'s manual RMS. '
                            '10% allows a candidate RMS up to 1.10 times the manual RMS.')
            grid.addRow('{} {} extra RMS [%]'.format(i + 1, sc), spin)
            self.tolerances[i] = spin
        self.exponent = QtWidgets.QSpinBox()
        self.exponent.setRange(6, 20)
        self.exponent.setValue(12)
        grid.addRow('Sobol batch size = 2^', self.exponent)
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(2022)
        grid.addRow('Random seed', self.seed)
        self.resolution = QtWidgets.QComboBox()
        for n in (512, 1024, 2048):
            self.resolution.addItem(str(n), n)
        self.resolution.setCurrentIndex(1)
        grid.addRow('Silhouette raster size', self.resolution)
        self.mesh_density = QtWidgets.QComboBox()
        self.mesh_density.addItem('Standard', 1)
        self.mesh_density.addItem('Fine (slower)', 2)
        grid.addRow('Scoring surface mesh', self.mesh_density)
        internal_form.addLayout(grid)
        self.preview_button = QtWidgets.QPushButton('Score manual fit only')
        self.preview_button.clicked.connect(self.preview)
        internal_form.addWidget(self.preview_button)
        self.range_control = QtWidgets.QWidget()
        range_layout = QtWidgets.QVBoxLayout(self.range_control)
        range_layout.setContentsMargins(0, 0, 0, 0)
        range_layout.setSpacing(3)
        ranges = QtWidgets.QGridLayout()
        ranges.setContentsMargins(0, 0, 0, 0)
        ranges.setHorizontalSpacing(6)
        ranges.setVerticalSpacing(2)
        ranges.setAlignment(QtCore.Qt.AlignLeft)
        header_help = {
            'Scale': 'Sets the search range around your manual GCS fit. The half-width is Scale times the range multiplier; '
                     'for example, 5 degrees times 2 searches within ±10 degrees. Zero holds a parameter fixed. '
                     'These settings are not confidence intervals.',
            'Historical\ndifference': 'Computed from the past GCS fits in the Zenodo dataset '
                     '(zenodo.org/records/5515483), using the bundled curated table. '
                     'For each past CME, we compare its published fits and take the largest absolute '
                     'fit-to-fit difference for latitude, longitude and tilt, then average these event ranges. '
                     'Longitude wraps at 360° and shell tilt at 180°. The current event date and cases '
                     'flagged for convention review are excluded. These describe disagreement between fits, '
                     'not a standard deviation or confidence interval. Height, half-angle and κ have no '
                     'historical value here. The range multiplier does not change this reference column.'}

        for column, title in enumerate(('Parameter', 'Scale', 'Historical\ndifference')):
            label = InfoLabel(title, header_help[title]) if title in header_help else QtWidgets.QLabel(title)
            font = label.font()
            font.setBold(True)
            label.setFont(font)
            ranges.addWidget(label, 0, column)
        self._range_grid = ranges
        self.historical_labels = {}
        self.parameter_info = {}
        labels = {'lat': 'Latitude [°]', 'lon': 'Longitude [°]', 'tilt': 'Tilt [°]',
                  'height': 'Height [RSun]', 'half_angle': 'Half-angle [°]', 'kappa': 'κ'}
        for row, key in enumerate(PARAMETERS, 1):
            caption = InfoLabel(labels[key], self.scale_sources[key])
            self.parameter_info[key] = caption.info
            ranges.addWidget(caption, row, 0)
            ranges.addWidget(self.scales[key], row, 1)
            historical = self.historical_scales.get(key)
            self.historical_labels[key] = QtWidgets.QLabel('' if historical is None else '{:.1f}'.format(historical))
            self.historical_labels[key].setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            ranges.addWidget(self.historical_labels[key], row, 2)
        range_layout.addLayout(ranges)
        multiplier_form = QtWidgets.QFormLayout()
        multiplier_form.setContentsMargins(0, 0, 0, 0)
        multiplier_form.addRow(InfoLabel('Range = ± scale ×',
            'Multiplies every parameter scale to set the search half-width around the manual fit. '
            'A larger value explores farther away. The default 2 is an exploratory setting, not a confidence level.'), self.multiplier)
        self.multiplier.setToolTip('')
        range_layout.addLayout(multiplier_form)
        internal_form.addWidget(self.range_control)
        self.cpu_control = QtWidgets.QWidget()
        cpu_form = QtWidgets.QFormLayout(self.cpu_control)
        cpu_form.setContentsMargins(0, 0, 0, 0)
        cpu_form.setVerticalSpacing(3)
        self.cpus = QtWidgets.QSpinBox()
        self.cpus.setRange(1, available_cpus())
        self.cpus.setValue(min(4, self.cpus.maximum()))
        cpu_form.addRow(InfoLabel('CPUs to use',
            'Number of worker processes scoring candidate GCS fits. One runs sequentially; more workers can '
            'score different candidates at the same time. This changes speed, not the acceptance limits.'), self.cpus)
        self.target_accepted = QtWidgets.QSpinBox()
        self.target_accepted.setRange(1, DEFAULT_MAX_PROPOSALS)
        self.target_accepted.setValue(100)
        cpu_form.addRow(InfoLabel('Target accepted fits',
            'Desired number of distinct GCS fits that pass every traced view and tier. The search stops when '
            'this target is reached, you cancel, or the {:,}-proposal limit is reached. '
            'An interrupted search can contain fewer members.'.format(DEFAULT_MAX_PROPOSALS)), self.target_accepted)
        cpu_form.addRow(InfoLabel('History-guided',
            'Requested percentage of proposals guided by historical angular fit differences. Height, half-angle '
            'and κ still use broad sampling. The broad percentage supplies the remainder; accepted shares can differ.'), self.guided_fraction)
        cpu_form.addRow(InfoLabel('Broad search',
            'Requested percentage of proposals exploring the full configured ranges around your manual fit. '
            'History-guided supplies the remainder. Out-of-range historical proposals can fall back to broad '
            'sampling, so tried and accepted shares may differ from these percentages.'), self.broad_fraction)
        for control in (self.cpus, self.target_accepted, self.guided_fraction, self.broad_fraction):
            control.setToolTip('')
        self.mixture_note = QtWidgets.QLabel(
            'Proposal mix; accepted shares may differ.'
            if self._history_available else 'No eligible historical fits available. Using broad search only.')
        self.mixture_note.setWordWrap(True)
        cpu_form.addRow(self.mixture_note)
        self.history_source_note = QtWidgets.QLabel(
            'Historical differences and guided samples use GCS fits from the '
            '<a href="https://zenodo.org/records/5515483">Zenodo dataset</a>.')
        self.history_source_note.setWordWrap(True)
        self.history_source_note.setContentsMargins(0, 8, 0, 0)
        self.history_source_note.setOpenExternalLinks(True)
        cpu_form.addRow(self.history_source_note)
        self.history_source_note.hide()
        self.search_help = QtWidgets.QLabel(
            '<b>Ranges:</b> Explore ± Scale × multiplier around the manual fit; 5° × 2 means ±10°. '
            'Zero fixes a parameter.<br><br>'
            '<b>Search mix:</b> History-guided uses previous angular differences; broad explores your full ranges. '
            'Height, half-angle and κ remain broad.<br><br>'
            '<b>Running:</b> CPUs score fits in parallel. Target accepted fits sets the desired match count; '
            'cancelling or reaching the search limit can leave fewer.<br><br>'
            '<b>Results:</b> Green shows the original GCS ensemble found so far. '
            'Use View to show or hide ensemble outlines; parameter histograms show their distributions. '
            'Save after the search to keep the fit, outlines and all accepted results.')
        self.search_help.setWordWrap(True)
        self.search_help.setContentsMargins(0, 12, 0, 0)
        cpu_form.addRow(self.search_help)
        self.search_help.hide()
        self.cpu_control.setToolTip('')
        internal_form.addWidget(self.cpu_control)
        self.run_button = QtWidgets.QPushButton('Run uncertainty search')
        self.run_button.clicked.connect(self.run_or_cancel)
        self.cancel_button = QtWidgets.QPushButton('Cancel search')
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button = QtWidgets.QPushButton('Export search and accepted fits')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export)
        self.clear_ensemble_button = QtWidgets.QPushButton('Clear GCS ensemble')
        self.clear_ensemble_button.setToolTip('Clear the current uncertainty-search results. '
            'Keep outlines, fit settings, saved exports and existing joint fits.')
        self.clear_ensemble_button.setEnabled(False)
        self.clear_ensemble_button.clicked.connect(self.clear_ensemble)
        internal_form.addWidget(self.run_button)
        internal_form.addWidget(self.cancel_button)
        internal_form.addWidget(self.export_button)
        self.status = SearchStatusLabel('No outline search yet.')
        self.status.setWordWrap(True)
        form.addWidget(self.status)
        self.search_status = SearchStatusLabel('Draw outlines and adjust the manual fit, then run the search.')
        self.search_status.setWordWrap(True)
        internal_form.addWidget(self.search_status)
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(160)
        internal_form.addWidget(self.report)
        form.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(box)
        scroll.setMinimumWidth(300)
        layout.addWidget(scroll, stretch=1)
        gui._figure.canvas.mpl_connect('button_press_event', self.click)
        self.edit_controls = [self.trace_button, self.view, undo, clear, save_trace, load_trace,
                              self.sampling, self.broad_fraction, self.guided_fraction,
                              self.multiplier, self.exponent, self.seed, self.resolution,
                              self.mesh_density, self.preview_button, self.cpus, self.target_accepted,
                              *self.scales.values(), *self.tolerances.values()]
        # Changes after a completed run invalidate its exports to prevent stale results.
        for control in self.scales.values():
            control.valueChanged.connect(self.update_scale_sources)
        self.update_scale_sources()
        for control in [*self.scales.values(), *self.tolerances.values(),
                        self.multiplier, self.exponent, self.seed]:
            control.valueChanged.connect(self.invalidate)
        self.broad_fraction.valueChanged.connect(self._set_mixture)
        self.guided_fraction.valueChanged.connect(lambda value: self._set_mixture(100-value))
        self.sampling.currentIndexChanged.connect(self._sync_sampling_mode)
        self._sync_sampling_mode()
        self.broad_fraction.valueChanged.connect(self.invalidate)
        self.guided_fraction.valueChanged.connect(self.invalidate)
        self.sampling.currentIndexChanged.connect(self.invalidate)
        self.resolution.currentIndexChanged.connect(self.invalidate)
        self.mesh_density.currentIndexChanged.connect(self.invalidate)
        self.target_accepted.valueChanged.connect(self.invalidate)
        for slider in self.sliders():
            slider.valueChanged.connect(self.invalidate)
        self.update_edit_mode()

    def sliders(self):
        return [getattr(self.gui, '_s_' + k) for k in PARAMETERS]

    def update_scale_sources(self, *args):
        meanings = {
            'lat': 'Latitude is the north–south direction of the CME apex in heliographic coordinates. '
                   '0° is the solar equator; positive is north and negative is south.',
            'lon': 'Longitude is the east–west direction of the CME apex, using the SunPy '
                   'heliographic Stonyhurst coordinates of this app. 0° is the Earth-facing central meridian; '
                   'positive longitudes are westward. It is an angle around the Sun, not a position on the image.',
            'tilt': 'Tilt rotates the croissant around its outward propagation direction. '
                    'It sets the orientation of the plane containing the two GCS legs relative to the '
                    'solar equator. A 180° change gives the same unlabelled shell geometry.',
            'height': 'Height is the distance from the Sun’s center to the outer leading edge '
                      'of the GCS apex, in solar radii. It is not height above the solar surface. '
                      'Increasing it expands the overall shell.',
            'half_angle': 'Half-angle is half the angular separation of the two conical GCS legs. '
                          'Increasing it spreads the legs and widens the croissant. It does not include '
                          'the extra apparent width due to the tube thickness.',
            'kappa': 'κ (kappa) is the dimensionless GCS aspect ratio controlling the tube thickness. '
                     'Larger κ makes a fatter shell at the same leading-edge height. The conical-leg '
                     'half-width is arcsin(κ). Valid references here require κ < sin(half-angle).'}
        if is_cone(self.gui.get_params_dict()):
            meanings.update(height='Axial height is the distance from Sun center to the rounded cone tip, in solar radii. A very wide cone can have a greater heliocentric radius off axis.',
                half_angle='Half opening angle ψ is half the full opening at the Sun-center root. The full opening is 2ψ. This scales the transverse Bernoulli-lemniscate profile while keeping the axial tip fixed.',
                tilt='The reference cone is axisymmetric and has no tilt parameter.',
                kappa='The cone has no GCS aspect-ratio parameter.')
        for key, spin in self.scales.items():
            is_default = spin.value() == self.default_scales[key]
            self.scale_sources[key] = (self.default_scale_sources[key] if is_default else
                                      'Custom or saved search scale; not a measured uncertainty')
            spin.setToolTip('')
            self.parameter_info[key].set_explanation(
                meanings[key]+'\n\nSearch scale for this parameter, in the units shown. The range is ± this scale times the '
                'range multiplier around the manual fit. Zero keeps the parameter fixed.\n\n'
                'Scale source: '+self.scale_sources[key]+'.')

    def _set_mixture(self, broad_percent):
        broad_percent = int(broad_percent) if self._history_available else 100
        blockers = [QtCore.QSignalBlocker(widget) for widget in
                    (self.broad_fraction, self.guided_fraction, self.sampling)]
        self.broad_fraction.setValue(broad_percent)
        self.guided_fraction.setValue(100-broad_percent)
        self.sampling.setCurrentIndex(1 if broad_percent == 100 else 0)
        enabled = self._history_available and not self.is_running()
        self.broad_fraction.setEnabled(enabled)
        self.guided_fraction.setEnabled(enabled)
        del blockers

    def _sync_sampling_mode(self, *args):
        self._set_mixture(100 if self.sampling.currentData() == 'uniform' else self.broad_fraction.value())

    def invalidate(self, *args):
        self.settings_revision += 1
        self._clear_search_result()
        self.search_status.setText('Fit or outlines changed. Run uncertainty search when ready.')
        self.status.setText('Inputs changed. Freeze current fit and sample again.')

    def _clear_search_result(self):
        self.result = None
        self.export_button.setEnabled(False)
        self.clear_ensemble_button.setEnabled(False)
        self.stop_overlay_preview()
        for artist in self.overlays:
            artist.remove()
        self.overlays = []
        self._accepted_overlay_artists.clear()
        self._manual_overlay_artists.clear()
        self.report.clear()
        self.stop_live_histograms()
        self.gui.update_parameter_histograms()
        self.gui._figure.canvas.draw_idle()

    def clear_ensemble(self):
        if self.is_running() or self.result is None:
            return
        # Clearing search output is not an input edit: retain independently
        # fitted deformations and the GCS seeds recorded in their own runs.
        self._clear_search_result()
        if hasattr(self.gui, 'saved_search'):
            self.gui.saved_search = None
        if hasattr(self.gui, '_ensemble'):
            self.gui._ensemble.gcs_cleared()
        self.set_search_status('GCS ensemble cleared. Run uncertainty search to generate new members.')
        self.status.setText('GCS ensemble cleared. Outlines and fit settings retained.')

    def queue_preview(self, preview):
        # Keep one newest snapshot; never queue a backlog of projection jobs.
        self._pending_preview = preview
        if self.gui._figure.canvas.isVisible() and not self._preview_timer.isActive():
            self._preview_timer.start(LIVE_PREVIEW_INTERVAL_MS)

    def _shutdown_preview_projection(self, *args):
        if self._preview_projection is not None:
            self._preview_projection.close()
        self._preview_projection = None
        self._preview_future = None
        self._preview_source = None

    def stop_overlay_preview(self):
        self._preview_timer.stop()
        self._pending_preview = None
        self._final_preview_result = None
        self._shutdown_preview_projection()

    def _prepare_preview(self, source):
        preview = source
        views = set(range(len(self.gui._images)))
        missing = any(views.difference(boundaries) for boundaries in
                      [preview['reference_boundaries']] + preview['overlays'])
        if missing and 'overlay_parameters' in preview:
            if self._preview_projection is None:
                self._preview_projection = OutlinePreview(self.gui._images, self.gui._date)
            self._preview_source = source
            self._preview_future = self._preview_projection.submit(preview)
        else:
            self._paint_preview(preview, source)

    def _paint_preview(self, preview, source):
        if self._final_preview_result is not None and source is not self._final_preview_result:
            return
        if source is self._final_preview_result:
            source.update(reference_boundaries=preview['reference_boundaries'], overlays=preview['overlays'])
            self._final_preview_result = None
        self.update_search_overlays(preview)

    def _receive_projected_preview(self):
        future, source = self._preview_future, self._preview_source
        self._preview_future = None
        self._preview_source = None
        preview = future.result()
        if preview is not None:
            self._paint_preview(preview, source)

    def flush_preview(self):
        self._preview_timer.stop()
        if not self.gui._figure.canvas.isVisible():
            return
        try:
            if self._preview_future is not None:
                if not self._preview_future.done():
                    self._preview_timer.start(100)
                    return
                self._receive_projected_preview()
            if self._pending_preview is not None:
                preview, self._pending_preview = self._pending_preview, None
                self._prepare_preview(preview)
            if self._preview_future is not None:
                self._preview_timer.start(100)
        except Exception as error:
            self.stop_overlay_preview()
            self.status.setText('Outline preview unavailable: ' + str(error))

    def _update_overlay_group(self, artists, outlines, style):
        for key in list(artists):
            if key not in outlines:
                artist = artists.pop(key)
                artist.remove()
                self.overlays.remove(artist)
        for key, (view, xy) in outlines.items():
            if key in artists:
                artists[key].set_data(xy[:, 0], xy[:, 1])
            else:
                artist = self.gui._axes[view].plot(xy[:, 0], xy[:, 1], '.',
                    scalex=False, scaley=False, **style)[0]
                artists[key] = artist
                self.overlays.append(artist)

    def update_search_overlays(self, preview):
        keys = preview.get('overlay_keys', range(len(preview['overlays'])))
        accepted = {(key, view): (view, xy)
                    for key, boundaries in zip(keys, preview['overlays'])
                    for view, xy in boundaries.items()}
        reference = {view: (view, xy) for view, xy in preview['reference_boundaries'].items()}
        self._update_overlay_group(self._accepted_overlay_artists, accepted, ACCEPTED_OUTLINE_STYLE)
        self._update_overlay_group(self._manual_overlay_artists, reference, MANUAL_OUTLINE_STYLE)
        ensemble = getattr(self.gui, '_ensemble', None)
        if ensemble is not None:
            ensemble.outlines.refresh()
        self.gui._view_controls.apply_overlays()
        if self.gui._figure.canvas.isVisible():
            self.gui._figure.canvas.draw_idle()

    def finish_overlay_preview(self, result):
        self._preview_timer.stop()
        self._final_preview_result = result
        self._pending_preview = result
        if self.gui._figure.canvas.isVisible():
            self.flush_preview()

    def complete_overlay_preview(self):
        """Finish the final display when saving; scoring never waits for it."""
        if self._final_preview_result is None:
            return
        self._preview_timer.stop()
        while self._preview_future is not None or self._pending_preview is not None:
            if self._preview_future is not None:
                self._receive_projected_preview()
            if self._pending_preview is not None:
                preview, self._pending_preview = self._pending_preview, None
                self._prepare_preview(preview)

    def begin_live_histograms(self, config):
        self._live_histogram_result = dict(config=dict(reference=config['reference']),
                                           accepted=[], offsets=[], running=True)
        self._histogram_dirty = True
        self.gui.update_parameter_histograms(self._live_histogram_result)
        self.flush_live_histograms()

    def queue_histogram_sample(self, values, offsets):
        if self._live_histogram_result is None:
            return
        self._live_histogram_result['accepted'].append(values)
        self._live_histogram_result['offsets'].append(offsets)
        self._histogram_dirty = True
        if self.gui._histogram_figure.canvas.isVisible() and not self._histogram_timer.isActive():
            self._histogram_timer.start()

    def flush_live_histograms(self):
        self._histogram_timer.stop()
        if not self._histogram_dirty or self._live_histogram_result is None or not self.gui._histogram_figure.canvas.isVisible():
            return
        self._histogram_dirty = False
        self.gui.update_parameter_histograms(self._live_histogram_result)

    def stop_live_histograms(self):
        self._histogram_timer.stop()
        self._live_histogram_result = None
        self._histogram_dirty = False

    def stop_editing(self):
        self.trace_button.setChecked(False)
        if hasattr(self, 'assign'):
            self.assign.setChecked(False)

    def navigation_mode_changed(self):
        if self.gui._figure.canvas.toolbar.mode:
            self.stop_editing()
            self.status.setText('Navigation active. Choose Trace outline or segment assignment to resume editing.')
        elif not self.trace_button.isChecked() and not (hasattr(self, 'assign') and self.assign.isChecked()):
            self.status.setText('Viewing only. Choose Trace outline to draw or segment assignment to change tiers.')
        self.update_edit_mode()

    def prepare_editing(self):
        self.gui._figure_tabs.setCurrentIndex(0)
        toolbar = self.gui._figure.canvas.toolbar
        mode = str(toolbar.mode).lower()
        if 'pan' in mode:
            toolbar.pan()
        elif 'zoom' in mode:
            toolbar.zoom()

    def update_edit_mode(self):
        self.trace_button.setText('Stop tracing' if self.trace_button.isChecked() else 'Trace outline')
        assigning = hasattr(self, 'assign') and self.assign.isChecked()
        if hasattr(self, 'assign'):
            self.assign.setText('Stop assigning segments' if assigning else 'Assign segments to selected tier')
        mode = str(self.gui._figure.canvas.toolbar.mode).lower()
        if 'pan' in mode:
            text = 'Mode: PAN — editing off'
        elif 'zoom' in mode:
            text = 'Mode: ZOOM — editing off'
        elif self.trace_button.isChecked():
            text = 'Mode: TRACING — ON'
        elif assigning:
            text = 'Mode: ASSIGNING — ON'
        else:
            text = 'Mode: VIEWING — editing off'
        self.mode_label.setText(text)

    def toggle_trace(self, active):
        if active:
            self.prepare_editing()
            if hasattr(self, 'assign'):
                self.assign.setChecked(False)
            self.status.setText('Click along one visible outline per image. Do not bridge hidden arcs. '
                                'Right-click or Stop tracing ends tracing. Your current zoom is kept.')
        else:
            self.status.setText('Tracing stopped. Choose Trace outline to add more points.')
        self.update_edit_mode()

    def click(self, event):
        if not self.trace_button.isChecked() or self.is_running():
            return
        if event.button == 3:
            self.trace_button.setChecked(False)
            return
        if event.button != 1 or event.inaxes not in self.gui._axes:
            return
        if getattr(self.gui._figure.canvas.toolbar, 'mode', ''):
            return
        index = self.gui._axes.index(event.inaxes)
        self.view.setCurrentIndex(index)
        x, y = event.xdata, event.ydata
        h, w = self.gui._images[index].data.shape
        margin = 3 * max(h, w) / self.resolution.currentData()
        if x is None or y is None or not (margin < x < w - 1 - margin and margin < y < h - 1 - margin):
            self.status.setText('Trace inside the image, away from its cropped edge.')
            return
        self.outlines.setdefault(index, []).append([float(x), float(y)])
        self.invalidate()
        self.draw_trace(index)

    def draw_trace(self, index):
        if index in self.lines:
            self.lines[index].remove()
            del self.lines[index]
        points = self.outlines.get(index, [])
        if points:
            xy = np.asarray(points)
            self.lines[index] = self.gui._axes[index].plot(xy[:, 0], xy[:, 1],
                'o-', color='cyan', lw=1, ms=3, scalex=False, scaley=False)[0]
        self.gui._figure.canvas.draw_idle()

    def edit_trace(self, clear):
        index = self.view.currentData()
        if clear:
            self.outlines.pop(index, None)
        elif self.outlines.get(index):
            self.outlines[index].pop()
        self.invalidate()
        self.draw_trace(index)

    def is_running(self):
        shape = getattr(self.gui, "_deformation", None)
        reference = getattr(self.gui, '_reference_fit', None)
        return ((self.worker is not None and self.worker.isRunning()) or
                (shape is not None and shape.is_running()) or
                (reference is not None and reference.is_running()))

    def image_identity(self, images=None):
        cache = self.__dict__.setdefault('_image_identity_cache', {})
        result = []
        for spacecraft, image in zip(self.gui._spacecraft, self.gui._images if images is None else images):
            metadata = {str(k): str(v) for k, v in image.meta.items()}
            key = spacecraft, id(image)
            cached = cache.get(key)
            if (not image.data.flags.writeable and cached is not None and cached[0] is image
                    and cached[1] == id(image.data) and cached[2] == metadata):
                identity = cached[3]
            else:
                identity = dict(spacecraft=spacecraft, date=str(image.date), shape=list(image.data.shape),
                                data_sha256=hashlib.sha256(np.ascontiguousarray(image.data).tobytes()).hexdigest(),
                                metadata=metadata)
                if not image.data.flags.writeable:
                    cache[key] = image, id(image.data), metadata, identity
            result.append(deepcopy(identity))
        return result

    def save_traces(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.gui, 'Save traces and current manual fit', 'gcs_traces.json', 'JSON (*.json)')
        if not filename:
            return
        try:
            payload = dict(format='gcs-outlines-v1', images=self.image_identity(),
                           reference=self.gui.get_params_dict(), outlines=self.outlines)
            Path(filename).write_text(json.dumps(payload, indent=2, allow_nan=False))
            self.status.setText('Saved traces and manual fit.')
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot save traces', str(exc))

    def load_traces(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.gui, 'Load traces and manual fit for these exact images', '', 'JSON (*.json)')
        if not filename:
            return
        try:
            payload = json.loads(Path(filename).read_text())
            if payload.get('format') != 'gcs-outlines-v1' or payload.get('images') != self.image_identity():
                raise ValueError('These traces belong to different images, viewpoints, or image metadata.')
            reference = payload['reference']
            outlines = {int(k): v for k, v in payload['outlines'].items()}
            if set(reference) != set(self.gui.get_params_dict()):
                raise ValueError('Invalid saved manual-fit parameter names.')
            reference = self.gui.validate_gcs_parameters(reference)
            for index, points in outlines.items():
                if index < 0 or index >= len(self.gui._images):
                    raise ValueError('Invalid image index in trace file.')
                if points:
                    xy = np.asarray(points, dtype=float)
                    h, w = self.gui._images[index].data.shape
                    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
                        raise ValueError('Invalid outline coordinates.')
                    if (xy < 0).any() or (xy[:, 0] >= w).any() or (xy[:, 1] >= h).any():
                        raise ValueError('Saved outline lies outside its image.')
            for index in list(self.lines):
                self.outlines.pop(index, None)
                self.draw_trace(index)
            self.outlines = outlines
            self.gui.set_gcs_parameters(reference)
            for index in outlines:
                self.draw_trace(index)
            self.invalidate()
            self.status.setText('Restored traces and manual fit. Search settings remain as displayed.')
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot load traces', str(exc))

    def run_or_cancel(self):
        if self.is_running():
            self.cancel()
        else:
            self.start()

    def set_search_status(self, text):
        if is_cone(self.gui.get_params_dict()):
            text = text.replace('GCS', 'cone')
        self.status.setText(text)
        self.search_status.setText(text)

    def cancel(self):
        reference = getattr(self.gui, '_reference_fit', None)
        if reference is not None and reference.is_running():
            reference.cancel()
            return
        shape = getattr(self.gui, "_deformation", None)
        if shape is not None and shape.is_running():
            if shape.magnetic._active:
                shape.magnetic.stop()
            else:
                shape.stop()
            return
        if self.worker is not None:
            self.worker.cancelled.set()
            self.set_search_status(self.search_status.text() + '\nWaiting for fits already running to finish...')
            self.run_button.setText('Cancelling...')
            self.run_button.setEnabled(False)

    def preview(self):
        try:
            traces = {k: resample_trace(v) for k, v in self.outlines.items() if len(v)}
            if not traces:
                raise ValueError('Draw at least three points in one image first.')
            boundaries = project_boundaries(self.gui.get_params_dict(), self.gui._date,
                {k: self.gui._images[k] for k in traces}, self.resolution.currentData(),
                self.mesh_density.currentData())
            self.invalidate()
            lines = ['Reference RMS / allowed RMS [projected RSun]:']
            for k, xy in boundaries.items():
                metric = ProjectedDistance(self.gui._images[k])
                error = outline_error(resample_trace(metric.transform(self.outlines[k])), metric.transform(xy))
                lines.append('{}: {:.5f} / {:.5f}'.format(self.gui._view_labels[k], error,
                    error * (1 + self.tolerances[k].value() / 100.)))
            boundaries = display_boundaries(self.gui.get_params_dict(), self.gui._date,
                dict(enumerate(self.gui._images)), self.resolution.currentData(),
                self.mesh_density.currentData(), existing=boundaries)
            for k, xy in boundaries.items():
                self.overlays.append(self.gui._axes[k].plot(xy[:, 0], xy[:, 1], '.',
                    scalex=False, scaley=False, **MANUAL_OUTLINE_STYLE)[0])
            self.report.setPlainText('\n'.join(lines))
            self.status.setText('Magenta: reference exterior. Check it follows the same feature you traced. '
                                'Use allowance to represent boundary ambiguity, then sample.')
            self.gui._figure.canvas.draw_idle()
        except (ValueError, FloatingPointError) as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot score reference', str(exc))

    def start(self):
        if self.is_running():
            return
        try:
            outlines = {str(k): v for k, v in self.outlines.items() if len(v)}
            if not outlines:
                raise ValueError('Draw an outline with at least three points in one or more images.')
            for points in outlines.values():
                resample_trace(points)
            config = dict(score_unit=PHYSICAL_UNIT, allowance_mode=PERCENT_ALLOWANCE,
                reference=(self.gui._ensemble.search_reference() if hasattr(self.gui, '_ensemble') else self.gui.get_params_dict()),
                outlines=outlines, geometry_policy=GCS_GEOMETRY_POLICY,
                scales={k: v.value() for k, v in self.scales.items()},
                scale_sources=self.scale_sources, multiplier=self.multiplier.value(),
                exponent=self.exponent.value(), seed=self.seed.value(),
                cpus=self.cpus.value(),
                target_accepted=self.target_accepted.value(),
                max_proposals=max(DEFAULT_MAX_PROPOSALS, 2 ** self.exponent.value()),
                resolution=self.resolution.currentData(),
                mesh_density=self.mesh_density.currentData(),
                tolerances={k: self.tolerances[int(k)].value() for k in outlines},
                date=self.gui._date.isoformat(),
                sampling=self.sampling.currentData(),
                broad_fraction=self.broad_fraction.value() / 100.,
                history_path=str(DEFAULT_HISTORY),
                running_difference=bool(self.gui._runndiff),
                image_identity=self.image_identity(),
                views={str(i): dict(spacecraft=self.gui._spacecraft[i],
                    image_date=str(image.date), shape=list(image.data.shape),
                    metadata={str(k): str(v) for k, v in image.meta.items()})
                    for i, image in enumerate(self.gui._images)},
                geometry_mesh=dict(straight=STRAIGHT * self.mesh_density.currentData(),
                    front=FRONT * self.mesh_density.currentData(),
                    circle=CIRCLE * self.mesh_density.currentData()),
                interpretation='Proposal-dependent compatibility search; accepted quantiles are NOT calibrated credible/confidence intervals.',
                score='Per-view observed-to-model exterior-boundary RMS in projected solar radii; 128 physical arclength trace points.',
                angular_convention='Longitude modulo 360; geometric tilt modulo 180. No magnetic polarity is inferred.')
            validate_candidate_design(config)
            p = config['reference']
            from .deformation import validate_reference
            validate_reference(p)
        except (ValueError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Cannot start search', str(exc))
            return
        self.trace_button.setChecked(False)
        self.invalidate()
        self.set_running(True)
        images = {int(k): self.gui._images[int(k)] for k in outlines}
        self.worker = SearchWorker(config, images, self.gui._date, self.gui,
                                   display_images=dict(enumerate(self.gui._images)))
        self.begin_live_histograms(config)
        if hasattr(self.gui, '_ensemble'):
            self.gui._ensemble.begin_gcs_search(config)
            self.worker.accepted_fit.connect(self.gui._ensemble.append_gcs_sample)
            self.worker.progress_counts.connect(self.gui._ensemble.update_search_counts)
        self.worker.progress.connect(self.set_search_status)
        self.worker.preview_ready.connect(self.queue_preview)
        self.worker.accepted_fit.connect(self.queue_histogram_sample)
        self.worker.completed.connect(self.finished)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(lambda: self.set_running(False))
        self.set_search_status('Fits tried: 0 | Accepted: 0 / {}\nPreparing the manual reference and search...'
                               .format(self.target_accepted.value()))
        self.worker.start()

    def set_running(self, active):
        if active and hasattr(self.gui, '_deformation'):
            shape = self.gui._deformation
            self._paused_shape_timers = [timer for timer in (shape.timer, shape.magnetic.timer)
                                         if timer.isActive()]
            for timer in self._paused_shape_timers:
                timer.stop()
        elif not active:
            for timer in self._paused_shape_timers:
                timer.start()
            self._paused_shape_timers = []
        for control in [*self.edit_controls, *self.sliders()]:
            control.setEnabled(not active)
        self.run_button.setText('Cancel search' if active else 'Start search')
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(active)
        self.clear_ensemble_button.setEnabled(not active and self.result is not None)
        self.broad_fraction.setEnabled(not active and self._history_available)
        self.guided_fraction.setEnabled(not active and self._history_available)
        if hasattr(self.gui, 'update_navigation'):
            self.gui.update_navigation(active)
        if hasattr(self.gui, '_ensemble'):
            self.gui._ensemble.update_controls(active)
            for control in self.gui._deformation.editable:
                control.setEnabled(not active)
        if hasattr(self.gui, '_workspace_controls'):
            self.gui._workspace_controls.set_running(active)
        if hasattr(self.gui, '_reference_fit'):
            self.gui._reference_fit.update_controls(active)
        if not active and hasattr(self.gui, '_ensemble'):
            self.gui._ensemble.search_stopped()
            self.gui._deformation.magnetic.ensure_field()

    def failed(self, message):
        self.stop_overlay_preview()
        self.stop_live_histograms()
        self.gui.update_parameter_histograms()
        self.set_search_status('Search failed: ' + message.strip().splitlines()[-1])
        self.report.setPlainText(message)

    def finished(self, result):
        self.result = result
        self.stop_live_histograms()
        self.export_button.setEnabled(True)
        self.clear_ensemble_button.setEnabled(not self.is_running())
        self.finish_overlay_preview(result)
        count = len(result['accepted'])
        self.set_search_status('{}Accepted {} of {} scored; {} invalid geometries, {} unusable projections. '
            'Cyan: your trace. Green: original GCS ensemble. Use View to show or hide ensemble outlines.'
            .format('CANCELLED — partial search. ' if result['cancelled'] else '', count,
                    result['tested'], result['invalid_geometry'], result['projection_failures']))
        lines = ['DESIGN-DEPENDENT RANGES; NOT CONFIDENCE INTERVALS.', 'Reference RMS / allowed RMS [RSun]:']
        sampling = result.get('sampling_info', {})
        if 'eligible_events' in sampling:
            lines.insert(1, 'History: {} eligible events; target date held out. {} guided proposals; '
                         '{} outside-box attempts; {} broad fallbacks.'.format(
                             sampling['eligible_events'], sampling['historical_rows_proposed'],
                             sampling['outside_box_attempts'], sampling['broad_fallback_rows']))
            lines.append('History guides exploration. Accepted frequencies depend on the proposal mixture.')
        for k, e in result['reference_scores'].items():
            lines.append('{}: {:.5f} / {:.5f}'.format(self.gui._view_labels[k], e,
                allowed_rms(dict(allowance=result['config']['tolerances'][str(k)],
                                 allowance_mode=allowance_mode(result['config'])), e)))
        lines.append('Parameter: manual | median | accepted min..max')
        for k, s in result['summary'].items():
            lines.append('{}: {:.3f} | {:.3f} | {:.3f}..{:.3f}'.format(
                k, result['config']['reference'][k], s['median'], s['min'], s['max']))
        if result['search_edges']:
            lines.append('Accepted fits near search limits: ' + ', '.join(result['search_edges']) +
                         '. Widen these ranges and rerun; angular ranges cannot repeat orientations.')
        target = result['config'].get('target_accepted') or 512
        if count < target:
            lines.append('Fewer accepted fits than requested; the saved ensemble will be partial.')
        lines.append('Check stability at higher raster and mesh resolution before scientific use.')
        self.report.setPlainText('\n'.join(lines))
        self.set_search_status(completion_status(result))
        self.gui.update_parameter_histograms(result)
        self.gui._figure.canvas.draw_idle()

    def export(self):
        if self.result is None:
            return
        root = QtWidgets.QFileDialog.getExistingDirectory(self.gui, 'Choose parent folder for search export')
        if not root:
            return
        try:
            destination = export_result(self.result, root)
            self.gui.save_search_figures(destination)
            self.status.setText('Saved search to ' + str(destination))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self.gui, 'Export failed', str(exc))


def export_result(result, root):
    """Export every accepted row plus a reproducible subset, without duplicates."""
    from datetime import datetime
    import uuid
    destination = Path(root) / ('gcs_uncertainty_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
    destination.mkdir(parents=True, exist_ok=False)
    metadata = {k: v for k, v in result.items()
                if k not in ('accepted', 'offsets', 'errors', 'overlays', 'reference_boundaries',
                             'accepted_sampling_labels', 'accepted_history_cases')}
    metadata['accepted_count'] = len(result['accepted'])
    selected = ensemble_selection(result)
    target = result['config'].get('target_accepted')
    selection_file = 'selected_fits.csv' if target is not None else 'selected_up_to_512.csv'
    metadata['ensemble_requested'] = target if target is not None else 512
    metadata['ensemble_count'] = len(selected)
    metadata['ensemble_file'] = selection_file
    if result.get('stopping_rule') == 'first-accepted-in-candidate-order':
        metadata['summary_population'] = 'Retained accepted fits in candidate order; later in-flight matches are excluded.'
        metadata['selection_method'] = 'First requested number of accepted candidates in proposal order; NOT a balanced Sobol design or calibrated posterior.'
    else:
        metadata['summary_population'] = 'All distinct accepted fits, including any excess from the final batch.'
        metadata['selection_method'] = 'Seeded uniform subset of accepted rows; NOT a Sobol design or calibrated posterior.'
    metadata['software'] = dict(numpy=np.__version__)
    metadata['units'] = dict(lat='degrees', lon='degrees modulo 360',
                             tilt='geometric degrees modulo 180', height='solar radii',
                             half_angle='degrees', kappa='dimensionless', errors=result.get('distance_unit', score_unit(result['config'])))
    metadata['units']['allowance'] = (PERCENT_ALLOWANCE if allowance_mode(result['config']) == PERCENT_ALLOWANCE
                                      else metadata['units']['errors'])
    if len(result['offsets']) > 1:
        metadata['parameter_order'] = list(PARAMETERS)
        metadata['accepted_offset_covariance'] = np.cov(result['offsets'], rowvar=False).tolist()
    with (destination / 'search.json').open('w') as file:
        json.dump(metadata, file, indent=2, allow_nan=False)
    with (destination / 'parameter_summary.csv').open('w', newline='') as file:
        fields = ['parameter', 'manual', 'median', 'min', 'max', 'p2_5', 'p16', 'p84', 'p97_5']
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for key, stats in result['summary'].items():
            writer.writerow(dict(parameter=key, manual=result['config']['reference'][key], **stats))
    components = result.get('score_components', [])
    prefix = 'rms_rsun_' if metadata['units']['errors'] == PHYSICAL_UNIT else 'rms_px_'
    score_names = [prefix + c['key'] if c['tier'] is not None else prefix + 'view_' + str(c['view'])
                   for c in components] if components else [prefix + 'view_' + str(k) for k in result['view_indices']]
    columns = CONE_PARAMETERS if is_cone(result['config']['reference']) else PARAMETERS
    fieldnames = list(columns) + score_names
    has_sources = 'accepted_sampling_labels' in result
    if has_sources:
        fieldnames += ['proposal_source', 'historical_case']
    def write_rows(path, selection):
        with path.open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['candidate_row'] + fieldnames)
            for i in selection:
                row = [int(i)] + [float(result['accepted'][i, PARAMETERS.index(key)]) for key in columns] + result['errors'][i].tolist()
                if has_sources:
                    row += [str(result['accepted_sampling_labels'][i]), int(result['accepted_history_cases'][i])]
                writer.writerow(row)
    count = len(result['accepted'])
    write_rows(destination / 'accepted_all.csv', np.arange(count))
    write_rows(destination / selection_file, selected)
    np.savez_compressed(destination / 'accepted_arrays.npz', parameters=result['accepted'],
                        offsets=result['offsets'], errors=result['errors'], selected=selected,
                        error_unit=metadata['units']['errors'])
    return destination
