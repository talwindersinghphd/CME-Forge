"""Fit/outlines and a shared member workspace, retaining backend tab APIs."""
from PyQt5 import QtCore, QtWidgets
from .utils.widgets import PositiveIntegerSpinBox

# Developer switch for restoring the optional joint-fit selector in the future.
# The normal GUI always fits deformation with its starting GCS parameters fixed.
SHOW_FIT_METHOD_SELECTOR = False


class WorkspaceStack(QtWidgets.QStackedWidget):
    """Let the active page's scroll areas handle short windows."""
    def minimumSizeHint(self):
        return QtCore.QSize(120, 80)


class WorkspaceControls(QtCore.QObject):
    """Reuse every scientific control while consolidating the visible pages.

    The hidden tab widget remains the logical router. Its original indices are
    still used by worker callbacks, ensemble previews and saved-view dialogs;
    only its child content moves into the visible workspace stack.
    """
    def __init__(self, gui):
        super().__init__(gui)
        self.gui, self.tabs = gui, gui._control_tabs
        self.shape, self.ensemble = gui._deformation, gui._ensemble
        self.ensemble_index = self.ensemble.control_index
        self.magnetic_index = self.shape.magnetic.control_index
        self.running = False
        self.deformation_index = 2
        self._routing = False
        self.pages = {}
        self.stack = WorkspaceStack()
        self.stack.setObjectName('workflowPages')
        gui._control_container.setMinimumWidth(360)
        gui._control_container.setMaximumWidth(440)
        layout = gui._control_container.layout()
        layout.removeWidget(self.tabs)
        self.tabs.hide()
        layout.addWidget(self.stack, 1)

        self.pages[0] = self._fit_page()
        self._build_search_dialog()
        self.pages[2] = self._deformation_page()
        self._build_deformation_dialog()
        self._legacy_magnetic = self._extract(self.tabs.widget(self.magnetic_index))
        self._legacy_magnetic.setParent(self.gui)
        self._legacy_magnetic.hide()
        for page in self.pages.values():
            self.stack.addWidget(page)
        navigation = gui._control_navigation
        navigation.sections = [(0, 'Fit & outlines'), (2, 'CME members')]
        navigation.aliases = {1: 0, 3: 2, self.ensemble_index: 2, self.magnetic_index: 2}
        navigation.activate = self.open_section
        self.tabs.setTabText(0, 'Fit & outlines')
        self.tabs.setTabText(2, 'CME members')
        for index in (1, 3, self.ensemble_index, self.magnetic_index):
            self.tabs.setTabVisible(index, False)
        self.tabs.currentChanged.connect(self.control_changed)
        self.tabs.setCurrentIndex(0)
        self.control_changed(0)

    @staticmethod
    def _extract(page):
        if isinstance(page, QtWidgets.QScrollArea):
            return page.takeWidget()
        content = QtWidgets.QWidget()
        content.setLayout(page.layout())
        return content

    @staticmethod
    def _scroll(content):
        scroll = QtWidgets.QScrollArea()
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        return scroll

    def _fit_page(self):
        outline_page = self.tabs.widget(0)
        old_scroll = outline_page.findChild(QtWidgets.QScrollArea)
        outlines = old_scroll.takeWidget()
        if isinstance(outlines, QtWidgets.QGroupBox):
            outlines.setTitle('Outlines')
        panel = self.gui._uncertainty
        # The same editor widgets now occupy two compact rows.
        for control in (panel.view, panel.tier, panel.arc, panel.trace_button):
            panel._form.removeWidget(control)
        selection = QtWidgets.QHBoxLayout()
        selection.addWidget(panel.view, 1)
        selection.addWidget(panel.tier, 1)
        editing = QtWidgets.QHBoxLayout()
        editing.addWidget(panel.trace_button)
        editing.addWidget(panel.arc, 1)
        panel._form.insertLayout(0, selection)
        panel._form.insertLayout(1, editing)
        panel.assign.setText('Assign segment to tier')
        panel.status.setText('Select an arc or start a new one.')

        manual = self._extract(self.tabs.widget(1))
        manual.layout().setSpacing(4)
        sliders = (self.gui._s_half_angle, self.gui._s_height, self.gui._s_kappa,
                   self.gui._s_lat, self.gui._s_lon, self.gui._s_tilt)
        number_width = max(slider.numbox.fontMetrics().horizontalAdvance('-360.00')+30
                           for slider in sliders)
        for slider in sliders:
            slider.numbox.setFixedWidth(number_width)
        self.manual_group = QtWidgets.QGroupBox('GCS fit')
        manual_layout = QtWidgets.QVBoxLayout(self.manual_group)
        manual_layout.setContentsMargins(8, 6, 8, 6)
        manual_layout.addWidget(manual)
        body = QtWidgets.QWidget()
        body_layout = QtWidgets.QVBoxLayout(body)
        body_layout.setContentsMargins(4, 4, 4, 4)
        body_layout.setSpacing(6)
        body_layout.addWidget(outlines)
        body_layout.addWidget(self.manual_group)
        body_layout.addStretch(1)
        page = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.addWidget(self._scroll(body), 1)
        outer.addWidget(self.gui._manual_save)
        self.outline_controls, self.manual_controls = outlines, manual
        return page

    def _build_search_dialog(self):
        self.search_dialog = QtWidgets.QDialog(self.gui)
        self.search_dialog.setObjectName('gcsSearchDialog')
        self.search_dialog.setWindowTitle('Get GCS ensembles')
        self.search_dialog.setModal(False)
        self.search_dialog.resize(540, 760)
        layout = QtWidgets.QVBoxLayout(self.search_dialog)
        settings = self._extract(self.tabs.widget(3))
        layout.addWidget(settings, 1)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(self.search_dialog.hide)
        layout.addWidget(close)
        self.ensemble.gcs_button.clicked.disconnect()
        self.ensemble.gcs_button.clicked.connect(self.open_search)
        self.gui._uncertainty.run_button.setText('Start search')
        self.shape.cpus.valueChanged.connect(self.gui._uncertainty.cpus.setValue)
        self.gui._uncertainty.cpus.valueChanged.connect(self.shape.cpus.setValue)

    def open_search(self):
        if self.running:
            return
        self.open_section(2)
        self.search_dialog.show()
        self.search_dialog.raise_()
        self.search_dialog.activateWindow()

    def _deformation_page(self):
        self._legacy_single = self._extract(self.tabs.widget(2))
        self._legacy_single.setParent(self.gui)
        self._legacy_single.hide()
        ensemble = self._extract(self.tabs.widget(self.ensemble_index))
        self.ensemble.settings.hide()
        self.shape.settings.hide()
        self.shared_settings = QtWidgets.QWidget()
        settings = QtWidgets.QHBoxLayout(self.shared_settings)
        settings.setContentsMargins(0, 0, 0, 0)
        settings.addWidget(QtWidgets.QLabel('Controls'))
        settings.addWidget(self.shape.grid_selector)
        settings.addStretch(1)
        settings.addWidget(QtWidgets.QLabel('CPUs'))
        settings.addWidget(self.shape.cpus)
        self.shape.cpus.valueChanged.connect(self.ensemble.cpus.setValue)
        self.ensemble.cpus.valueChanged.connect(self.shape.cpus.setValue)
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 16, 6, 4)
        layout.setSpacing(18)
        self.ensemble.gcs_button.setText('Get GCS ensembles…')
        self.ensemble.gcs_button.setToolTip('Set up an uncertainty search. Accepted GCS shapes appear here as they are found.')
        layout.addWidget(self.ensemble.gcs_button)
        self.ensemble.gcs_button.show()
        self.histogram_button = QtWidgets.QPushButton('Show ensemble histogram')
        self.histogram_button.clicked.connect(self.gui.show_ensemble_histogram)
        layout.addWidget(self.histogram_button)
        layout.addSpacing(4)
        self.shared_settings.setParent(self.gui)
        self.shared_settings.hide()
        layout.addWidget(self.ensemble.search_progress_row)
        layout.addWidget(ensemble, 1)
        self.deformation_index = self.ensemble_index
        return page

    def _build_deformation_dialog(self):
        from .utils.info_label import InfoLabel
        self.deformation_dialog = QtWidgets.QDialog(self.gui)
        self.deformation_dialog.setObjectName('deformationSetupDialog')
        self.deformation_dialog.setWindowTitle('Deform GCS shape')
        self.deformation_dialog.setWindowModality(QtCore.Qt.WindowModal)
        layout = QtWidgets.QVBoxLayout(self.deformation_dialog)
        self.deformation_controls = PositiveIntegerSpinBox()
        self.deformation_controls.setKeyboardTracking(False)
        self.deformation_cpus = QtWidgets.QSpinBox()
        self.deformation_cpus.setRange(1, self.shape.cpus.maximum())
        self.deformation_method = None
        form = QtWidgets.QFormLayout()
        if SHOW_FIT_METHOD_SELECTOR:
            self.deformation_method = QtWidgets.QComboBox()
            self.deformation_method.addItem('Joint fit: GCS + deformation', 'joint')
            self.deformation_method.addItem('Keep GCS parameters fixed', 'fixed_gcs')
            form.addRow(InfoLabel('Fit method',
                'Joint fit adjusts the six GCS parameters and the deformation together. '
                'Keep GCS parameters fixed fits only the deformation. Each ensemble member keeps its own starting '
                'parameters; continuing a retained Seed holds its current GCS parameters. Changing method starts a new run, '
                'while previous runs remain saved.'), self.deformation_method)
        form.addRow(InfoLabel('Controls',
            'Number of movable 3D shape controls. Enter a desired count; the nearest supported count is used. '
            'Fitting automatically starts coarse and refines to this count, keeping the best checked shape. '
            'More controls allow finer deformations and may require more work. These are not outline points.'), self.deformation_controls)
        form.addRow(InfoLabel('CPUs',
            'Total CPU workers available to the fit. The first member uses workers to score trial shapes; '
            'later ensemble members fit concurrently within this allowance. This changes speed, not the fit objective.'), self.deformation_cpus)
        layout.addLayout(form)
        actions = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.start_deformation_button = actions.addButton('Start deformation', QtWidgets.QDialogButtonBox.AcceptRole)
        self.start_deformation_button.setDefault(True)
        self.start_deformation_button.clicked.connect(self.start_deformation)
        actions.rejected.connect(self.deformation_dialog.hide)
        layout.addWidget(actions)
        self.ensemble.fit.clicked.disconnect()
        self.ensemble.fit.clicked.connect(self.open_deformation)

    def open_deformation(self):
        if self.running:
            return
        self.deformation_controls.setValue(self.shape.requested_controls())
        self.deformation_cpus.setValue(self.shape.cpus.value())
        if self.deformation_method is not None:
            self.deformation_method.setCurrentIndex(self.deformation_method.findData(self.ensemble.fit_mode))
        self.deformation_dialog.show()
        self.deformation_dialog.raise_()
        self.deformation_dialog.activateWindow()
        self.start_deformation_button.setFocus(QtCore.Qt.OtherFocusReason)

    def start_deformation(self):
        from .deformation import nearest_fit_grid, control_count
        if self.gui._uncertainty.is_running():
            return
        requested = self.deformation_controls.value()
        grid = nearest_fit_grid(requested)
        if control_count(grid) == control_count(self.shape.selected_grid()):
            grid = self.shape.selected_grid()
        manual = self.ensemble.run_source.get('manual_seed')
        if manual and self.shape.model.coefficients.any():
            if control_count(grid) == control_count(self.shape.model.grid):
                grid = self.shape.model.grid
            if any(a > b for a, b in zip(self.shape.model.grid, grid)):
                QtWidgets.QMessageBox.warning(self.deformation_dialog, 'Retained Seed controls',
                    'Choose Restore GCS shape before reducing controls on the retained Seed, or restore its saved control setting.')
                return
        self.shape.set_grid_selection(grid, requested)
        self.shape.cpus.setValue(self.deformation_cpus.value())
        self.ensemble.fit_mode = ('fixed_gcs' if self.deformation_method is None
                                 else self.deformation_method.currentData())
        self.ensemble.inputs_changed()
        self.ensemble.start()
        if self.shape.worker is not None:
            self.deformation_dialog.hide()

    def open_section(self, index):
        self.tabs.setCurrentIndex(self.ensemble_index if index in (2, 3, self.magnetic_index) else index)

    def control_changed(self, index):
        if self._routing:
            return
        section = 0 if index in (0, 1) else 2 if index in (2, 3, self.ensemble_index, self.magnetic_index) else index
        if section == 2 and index != self.ensemble_index:
            self.tabs.setCurrentIndex(self.ensemble_index)
            return
        if section in self.pages:
            self.stack.setCurrentWidget(self.pages[section])
        self.gui._control_navigation.sync_selection(self.tabs.currentIndex())

    def set_running(self, active):
        self.running = bool(active)
        self.shared_settings.setEnabled(not active)
        self.deformation_controls.setEnabled(not active)
        self.deformation_cpus.setEnabled(not active)
        if self.deformation_method is not None:
            self.deformation_method.setEnabled(not active)
        self.start_deformation_button.setEnabled(not active)
