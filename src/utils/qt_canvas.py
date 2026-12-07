"""Application canvas compatible with positionless Qt5 enter events.

Matplotlib 3.5 assumes enterEvent receives a wrapper with pos(). PyQt5 can
instead expose a QShowEvent/QResizeEvent wrapper during native show/resize:
https://github.com/matplotlib/matplotlib/issues/22409
Read the current cursor in logical canvas coordinates, then let Matplotlib
perform the normal Retina/pixel-coordinate conversion. No package patching.
"""
from PyQt5 import QtGui
from matplotlib.backend_bases import LocationEvent
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg


class FigureCanvas(FigureCanvasQTAgg):
    def enterEvent(self, event):
        position = self.mapFromGlobal(QtGui.QCursor.pos())
        x, y = self.mouseEventCoords(position)
        # Legacy backends use these for subsequent pointer notifications.
        self._lastx, self._lasty = x, y
        notification = LocationEvent('figure_enter_event', self, x, y, guiEvent=event)
        try:
            self.callbacks.process('figure_enter_event', notification)
        finally:
            # Qt owns this event; do not retain its borrowed wrapper after dispatch.
            # Matplotlib 3.8 exposes guiEvent through a read-only property.
            if hasattr(notification, '_guiEvent'):
                notification._guiEvent = None
            else:
                notification.guiEvent = None
