"""Always-visible magnetic prescription in Event setup, without science imports."""
from PyQt5 import QtCore, QtWidgets
from .magnetic_config import (magnetic_configuration, INPUT_FORMAT, DEFAULT_MAGNETIC_INPUTS,
                              DEFAULT_WINDING_RATIO, MAX_WINDING_RATIO, WINDING_RATIO_HELP)
from .utils.info_label import InfoLabel


class MagneticSettings(QtWidgets.QGroupBox):
    configuration_changed = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__('Magnetic field', parent)
        self.setObjectName('event_magnetic_settings')
        self._populating, self._loaded, self._edited = False, None, set()
        layout = QtWidgets.QVBoxLayout(self)
        self.inputs_widget = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.inputs_widget)
        form.setContentsMargins(0, 0, 0, 0)
        self.poloidal, self.toroidal = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for key, control in (('poloidal_flux_mx', self.poloidal), ('toroidal_flux_mx', self.toroidal)):
            control.setObjectName('event_'+key)
            control.setDecimals(2)
            control.setRange(0, 1e6)
            control.setSingleStep(.1)
            control.setKeyboardTracking(False)
            control.valueChanged.connect(lambda value, key=key: self._changed(key))
        self.winding = QtWidgets.QDoubleSpinBox()
        self.winding.setObjectName('event_front_winding_ratio')
        self.winding.setDecimals(2)
        self.winding.setRange(1, MAX_WINDING_RATIO)
        self.winding.setSingleStep(.5)
        self.winding.setValue(DEFAULT_WINDING_RATIO)
        self.winding.setKeyboardTracking(False)
        self.winding.valueChanged.connect(lambda: self._changed('front_winding_ratio'))
        self.helicity, self.polarity = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.helicity.addItem('+1: right-handed', 1)
        self.helicity.addItem('-1: left-handed', -1)
        self.polarity.addItem('+1: along axis', 1)
        self.polarity.addItem('-1: opposite axis', -1)
        self.helicity.currentIndexChanged.connect(lambda: self._changed('helicity_sign'))
        self.polarity.currentIndexChanged.connect(lambda: self._changed('axial_polarity'))
        form.addRow(InfoLabel('Poloidal flux [10²¹ Mx]',
            'Unsigned flux through a full-length material ribbon. This sets the wrapping field; zero gives an untwisted field.'), self.poloidal)
        form.addRow(InfoLabel('Toroidal flux [10²¹ Mx]',
            'Positive axial flux through a complete cross-section of the full model rope. One here means 10²¹ Mx.'), self.toroidal)
        form.addRow(InfoLabel('Front/legs winding ratio', WINDING_RATIO_HELP), self.winding)
        form.addRow(InfoLabel('Helicity sign', 'Handedness sets the sense of magnetic twist, rather than a total helicity in Mx².'), self.helicity)
        form.addRow(InfoLabel('Axial polarity',
            'Sets field direction along the reference axis, from the native negative-Y leg over the apex to the positive-Y leg.'), self.polarity)
        layout.addWidget(self.inputs_widget)
        self.hint = QtWidgets.QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.set_configuration(None)

    def set_configuration(self, data):
        data = magnetic_configuration(DEFAULT_MAGNETIC_INPUTS if data is None else data)
        self._populating = True
        try:
            self._loaded = data
            self._edited.clear()
            self.poloidal.setValue(data['poloidal_flux_mx']/1e21)
            self.toroidal.setValue(data['toroidal_flux_mx']/1e21)
            self.winding.setValue(data['front_winding_ratio'])
            self.helicity.setCurrentIndex(self.helicity.findData(data['helicity_sign']))
            self.polarity.setCurrentIndex(self.polarity.findData(data['axial_polarity']))
            self.hint.setText('Choose field lines in View to calculate them. Edits update visible lines.')
        finally:
            self._populating = False

    def configuration(self):
        values = dict(format=INPUT_FORMAT, poloidal_flux_mx=self.poloidal.value()*1e21,
            toroidal_flux_mx=self.toroidal.value()*1e21,
            helicity_sign=self.helicity.currentData(), axial_polarity=self.polarity.currentData(),
            front_winding_ratio=self.winding.value())
        if self._loaded:
            values.update({k: v for k, v in self._loaded.items() if k not in self._edited})
        return magnetic_configuration(values)

    def _changed(self, key):
        if not self._populating:
            self._edited.add(key)
            self._notify()

    def _notify(self):
        if self._populating:
            return
        try:
            values = self.configuration()
        except ValueError as error:
            self.hint.setText(str(error))
            return
        self.hint.setText('Choose field lines in View to calculate them. Edits update visible lines.')
        self.configuration_changed.emit(values)
