"""Compact contextual help that appears only at an explicit information icon."""
from html import escape

from PyQt5 import QtCore, QtWidgets


class InfoButton(QtWidgets.QToolButton):
    def __init__(self, title, explanation, parent=None):
        super().__init__(parent)
        self.title = title.replace('\n', ' ')
        self.setText('i')
        self.setFixedSize(18, 18)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAccessibleName('About '+self.title)
        self.setStyleSheet('''QToolButton { border: 1px solid palette(mid);
            border-radius: 8px; padding: 0; color: palette(link);
            background: transparent; font-weight: bold; font-size: 12px; }
            QToolButton:hover, QToolButton:focus { border-color: palette(highlight);
            background: palette(alternate-base); }''')
        font = QtWidgets.QToolTip.font()
        font.setKerning(False)
        QtWidgets.QToolTip.setFont(font)
        self.set_explanation(explanation)
        self.clicked.connect(self.show_info)

    def set_explanation(self, explanation):
        self.explanation = explanation
        self.setAccessibleDescription(explanation)
        body = escape(explanation).replace('\n', '<br>')
        self.setToolTip('<qt><table width="300"><tr><td><b>{}</b><br><br>{}</td></tr></table></qt>'
                        .format(escape(self.title), body))

    def show_info(self):
        position = self.mapToGlobal(QtCore.QPoint(self.width()+4, self.height()))
        QtWidgets.QToolTip.showText(position, self.toolTip(), self, self.rect(), 30000)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if event.reason() in (QtCore.Qt.TabFocusReason, QtCore.Qt.BacktabFocusReason,
                              QtCore.Qt.ShortcutFocusReason):
            self.show_info()

    def focusOutEvent(self, event):
        QtWidgets.QToolTip.hideText()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            QtWidgets.QToolTip.hideText()
            event.accept()
            return
        super().keyPressEvent(event)


class InfoLabel(QtWidgets.QWidget):
    def __init__(self, text, explanation, parent=None):
        super().__init__(parent)
        self.label = QtWidgets.QLabel(text)
        self.info = InfoButton(text, explanation, self)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.label)
        layout.addWidget(self.info, 0, QtCore.Qt.AlignVCenter)
        layout.addStretch(1)
