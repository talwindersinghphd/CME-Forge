import math
from html import escape
from numbers import Integral
import re

from PyQt5 import QtCore, QtGui, QtWidgets


class PositiveIntegerSpinBox(QtWidgets.QAbstractSpinBox):
    """A positive count without QSpinBox's signed 32-bit upper limit."""
    valueChanged = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 1
        self.setKeyboardTracking(False)
        self.lineEdit().setText('1')
        self.editingFinished.connect(self._commit)

    def value(self):
        # macOS buttons can be clicked without taking focus from the editor.
        # Commit valid typed text when an action reads it, even if Qt has not
        # emitted editingFinished yet.
        self._commit()
        return self._value

    def setValue(self, value):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError('Use a positive integer count.')
        value = int(value)
        changed = value != self._value
        self._value = value
        self.lineEdit().setText(str(value))
        self.updateGeometry()
        if changed:
            self.valueChanged.emit(value)

    def validate(self, text, position):
        state = QtGui.QValidator.Invalid
        if not text:
            state = QtGui.QValidator.Intermediate
        elif text.isascii() and text.isdecimal():
            state = QtGui.QValidator.Acceptable if int(text) > 0 else QtGui.QValidator.Intermediate
        return state, text, position

    def fixup(self, text):
        return str(self._value)

    def _commit(self):
        text = self.lineEdit().text()
        if self.validate(text, len(text))[0] == QtGui.QValidator.Acceptable:
            self.setValue(int(text))
        else:
            self.lineEdit().setText(str(self._value))

    def stepBy(self, steps):
        self._commit()
        self.setValue(max(1, self._value+steps))

    def stepEnabled(self):
        flags = QtWidgets.QAbstractSpinBox.StepNone
        if not self.isReadOnly():
            flags |= QtWidgets.QAbstractSpinBox.StepUpEnabled
            if self._value > 1:
                flags |= QtWidgets.QAbstractSpinBox.StepDownEnabled
        return flags

    def sizeHint(self):
        size = super().sizeHint()
        size.setWidth(max(size.width(), self.fontMetrics().horizontalAdvance(str(self._value))+35))
        return size


class PanelWheelFilter(QtCore.QObject):
    """Scroll the surrounding panel instead of editing controls under the pointer."""
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        # A window-scoped application filter also covers controls added later,
        # such as the time selector, and spin boxes' embedded line editors.
        QtWidgets.QApplication.instance().installEventFilter(self)

    def eventFilter(self, widget, event):
        if (event.type() != QtCore.QEvent.Wheel or not isinstance(widget, QtWidgets.QWidget) or
                not self.window.isAncestorOf(widget)):
            return False
        control = widget
        while control is not None and control is not self.window:
            # An open dropdown's list and the figure pages keep their own scrolling.
            if isinstance(control, QtWidgets.QAbstractScrollArea):
                return False
            if isinstance(control, (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QtWidgets.QSlider)):
                panel = control.parentWidget()
                while panel is not None and panel is not self.window:
                    if isinstance(panel, QtWidgets.QAbstractScrollArea):
                        delta = event.pixelDelta()
                        if not delta.isNull():
                            # Some Qt styles ignore pixel-only trackpad events.
                            x, y = delta.x(), delta.y()
                            if event.modifiers() & QtCore.Qt.ShiftModifier and not x:
                                x, y = y, 0
                            panel.horizontalScrollBar().setValue(panel.horizontalScrollBar().value() - x)
                            panel.verticalScrollBar().setValue(panel.verticalScrollBar().value() - y)
                        else:
                            viewport = panel.viewport()
                            forwarded = QtGui.QWheelEvent(
                                QtCore.QPointF(viewport.mapFromGlobal(event.globalPos())), event.globalPosF(),
                                event.pixelDelta(), event.angleDelta(), event.buttons(), event.modifiers(),
                                event.phase(), event.inverted(), event.source())
                            QtWidgets.QApplication.sendEvent(viewport, forwarded)
                        break
                    panel = panel.parentWidget()
                event.accept()
                return True
            control = control.parentWidget()
        return False


class CompactDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """Hide trailing fractional zeros while retaining the full stored precision."""
    def textFromValue(self, value):
        text = super().textFromValue(value)
        if self.decimals():
            text = text.rstrip(self.locale().zeroDigit()).rstrip(self.locale().decimalPoint())
        return text


class RoundedDoubleSpinBox(CompactDoubleSpinBox):
    """Short manual edits without rounding an untouched saved parameter."""
    def __init__(self, display_decimals):
        self.display_decimals = display_decimals
        self._user_edited = False
        super().__init__()
        self.lineEdit().textEdited.connect(self._mark_edited)
        self.editingFinished.connect(self._clear_edited)

    def _mark_edited(self, text):
        self._user_edited = True

    def _clear_edited(self):
        self._user_edited = False

    def setValue(self, value):
        self._clear_edited()
        super().setValue(value)

    def textFromValue(self, value):
        locale = QtCore.QLocale(self.locale())
        if not self.isGroupSeparatorShown():
            locale.setNumberOptions(locale.numberOptions() | QtCore.QLocale.OmitGroupSeparator)
        text = locale.toString(value, 'f', self.display_decimals)
        return text.rstrip(locale.zeroDigit()).rstrip(locale.decimalPoint()) if self.display_decimals else text

    def _unchanged_display(self, text):
        editor = self.lineEdit()
        return (editor is not None and not self._user_edited and
                text == self.prefix()+self.textFromValue(self.value())+self.suffix())

    def validate(self, text, position):
        if self._unchanged_display(text):
            return QtGui.QValidator.Acceptable, text, position
        number = text[len(self.prefix()):]
        if self.suffix():
            number = number[:-len(self.suffix())]
        point = self.locale().decimalPoint()
        if point in number and len(number.split(point, 1)[1]) > self.display_decimals:
            return QtGui.QValidator.Invalid, text, position
        return super().validate(text, position)

    def valueFromText(self, text):
        if self._unchanged_display(text):
            return self.value()
        return super().valueFromText(text)

    def _step_value(self, steps):
        scale = 10**self.display_decimals
        lower = math.ceil(self.minimum()*scale)/scale
        upper = math.floor(self.maximum()*scale)/scale
        if lower > upper:
            return self.value()
        shown, _ = self.locale().toDouble(self.textFromValue(self.value()))
        value = min(upper, max(lower, round(shown+steps/scale, self.display_decimals)))
        if steps > 0 and value <= self.value() or steps < 0 and value >= self.value():
            return self.value()
        return value

    def stepBy(self, steps):
        self.setValue(self._step_value(steps))

    def stepEnabled(self):
        flags = QtWidgets.QAbstractSpinBox.StepNone
        if not self.isReadOnly():
            if self._step_value(1) > self.value():
                flags |= QtWidgets.QAbstractSpinBox.StepUpEnabled
            if self._step_value(-1) < self.value():
                flags |= QtWidgets.QAbstractSpinBox.StepDownEnabled
        return flags


class SearchStatusLabel(QtWidgets.QLabel):
    """Render live counts in stable columns while keeping plain status text."""
    _counts = re.compile(r'^Fits tried: (\d+)(?: / (\d+))? \| Accepted: (\d+)(?: / (\d+))?(.*)$', re.S)

    def __init__(self, text):
        super().__init__()
        self.setText(text)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.FontChange and hasattr(self, '_plain_text'):
            self.setText(self._plain_text)

    def text(self):
        return self._plain_text

    def setText(self, text):
        self._plain_text = text
        counts = self._counts.match(text)
        if counts is None:
            self.setTextFormat(QtCore.Qt.PlainText)
            super().setText(text)
            return
        tried, total, accepted, target, hint = counts.groups()
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        # Keep the fixed-width number family, but inherit the surrounding UI's
        # size rather than the often smaller system monospace default.
        if self.font().pixelSize() > 0:
            font.setPixelSize(self.font().pixelSize())
            size = '{}px'.format(font.pixelSize())
        else:
            font.setPointSizeF(self.font().pointSizeF())
            size = '{}pt'.format(font.pointSizeF())
        number_style = 'font-family: {}; font-size: {}'.format(escape(font.family(), quote=True), size)
        number_width = QtGui.QFontMetrics(font).horizontalAdvance('9' * 7) + 8
        rows = []
        for label, count, limit in (('Fits tried:', tried, total), ('Accepted:', accepted, target)):
            rows.append('<tr><td>{}</td><td width="{}" align="right" style="{}">{}</td>'
                        '<td style="{}">{}</td></tr>'.format(
                            label, number_width, number_style, count,
                            number_style, '/ ' + limit if limit else ''))
        rendered = '<table cellspacing="0" cellpadding="2" style="font-size: {}">{}</table>'.format(size, ''.join(rows))
        hint = hint.strip(' \n—')
        if hint:
            rendered += '<div>{}</div>'.format(escape(hint).replace('\n', '<br>'))
        self.setTextFormat(QtCore.Qt.RichText)
        super().setText(rendered)


class SliderAndTextbox(QtWidgets.QWidget):
    """
    Widget representing a slider with label and textbox
    """

    def __init__(self, label, min, max, init, resolution=0.1, display_decimals=None):
        super(SliderAndTextbox, self).__init__()
        self.resolution = resolution
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setMinimum(int(min / resolution))
        self.slider.setMaximum(int(max / resolution))
        self.slider.setValue(int(init / resolution))
        self.slider.valueChanged.connect(self.handleSliderValueChange)

        self.numbox = (CompactDoubleSpinBox() if display_decimals is None else
                       RoundedDoubleSpinBox(display_decimals))
        self.numbox.setDecimals(12)
        self.numbox.setMinimum(min)
        self.numbox.setMaximum(max)
        self.numbox.setValue(init)
        self.numbox.setSingleStep(resolution if display_decimals is None else 10**-display_decimals)
        self.numbox.setKeyboardTracking(False)  # when editing text, only update after return key pressed
        self.numbox.valueChanged.connect(self.handleNumboxValueChange)

        self.label = QtWidgets.QLabel()
        self.label.setText(label)

        vlayout = QtWidgets.QVBoxLayout(self)
        vlayout.setContentsMargins(0, 0, 0, 0)
        vlayout.setSpacing(2)
        layout = QtWidgets.QHBoxLayout()
        vlayout.addWidget(self.label)
        layout.addWidget(self.slider)
        layout.addWidget(self.numbox)
        vlayout.addLayout(layout)

        self.valueChanged = self.numbox.valueChanged

    @property
    def val(self):
        return self.numbox.value()

    @QtCore.pyqtSlot(int)
    def handleSliderValueChange(self, value):
        self.numbox.setValue(value * self.resolution)


    @QtCore.pyqtSlot(float)
    def handleNumboxValueChange(self, value):
        # The spin box enforces physical limits. Synchronize the coarse slider
        # without quantizing the stored fitted parameter back to a slider tick.
        blocker = QtCore.QSignalBlocker(self.slider)
        self.slider.setValue(int(round(self.numbox.value() / self.resolution)))
        del blocker
