"""Tie point toggle: click a coronagraph view to draw that line of sight in the others."""
import numpy as np
from astropy import units as u
from PyQt5 import QtCore, QtWidgets

from .tie_point import in_field, tie_line

COLOR = '#ff4fd8'
HELP = ('Tie point: click a feature in one coronagraph view to draw its line of sight in the other '
        'views. The same feature lies somewhere along that line. Right-click clears. '
        'Image zoom and outline editing are turned off while this is on.')


class TiePointTool(QtCore.QObject):
    def __init__(self, gui):
        super().__init__(gui)
        self.gui = gui
        self.artists = []
        self._images = None
        self.button = QtWidgets.QPushButton('Tie point')
        self.button.setCheckable(True)
        self.button.setToolTip(HELP)
        self.button.toggled.connect(self.toggle)
        self.action = QtWidgets.QWidgetAction(gui)
        self.action.setText('Tie point')
        self.action.setToolTip(HELP)
        self.action.setDefaultWidget(self.button)
        canvas = gui._figure.canvas
        canvas.mpl_connect('button_press_event', self.click)
        canvas.mpl_connect('draw_event', self.check_images)
        gui._figure_toolbars[0].mode_changed.connect(self.navigation_changed)
        gui._figure_tabs.currentChanged.connect(self.tab_changed)
        panel = gui._uncertainty
        for name in ('trace_button', 'assign'):
            editing = getattr(panel, name, None)
            if editing is not None:
                editing.toggled.connect(self.editing_changed)

    def message(self, text):
        self.gui.statusBar().showMessage(text)

    def toggle(self, active):
        if active:
            self.gui._figure_tabs.setCurrentIndex(0)
            self.gui._uncertainty.stop_editing()
            toolbar = self.gui._figure_toolbars[0]
            mode = str(toolbar.mode).lower()
            if 'zoom' in mode:
                toolbar.zoom()
            elif 'pan' in mode:
                toolbar.pan()
            self.message('Tie point on: click a feature in one coronagraph view. Right-click clears.')
        else:
            self.clear()
            self.message('Tie point off.')

    def navigation_changed(self, *args):
        if self.gui._figure_toolbars[0].mode:
            self.button.setChecked(False)

    def editing_changed(self, active):
        if active:
            self.button.setChecked(False)

    def tab_changed(self, index):
        if index != 0:
            self.button.setChecked(False)

    def clear(self, draw=True):
        for artist in self.artists:
            try:
                artist.remove()
            except (ValueError, AttributeError, NotImplementedError):
                pass
        had = bool(self.artists)
        self.artists = []
        self._images = None
        if had and draw:
            self.gui._figure.canvas.draw_idle()

    def check_images(self, event=None):
        # Pixels and WCS of a view can be replaced in place (time step or source switch).
        if self.artists and tuple(map(id, self.gui._images)) != self._images:
            self.clear()
            self.message('Tie point cleared because the images changed. Click again to draw a new one.')

    def click(self, event):
        gui = self.gui
        if not self.button.isChecked() or getattr(gui, 'loading', False):
            return
        if getattr(gui._figure.canvas.toolbar, 'mode', ''):
            return
        if event.inaxes not in gui._axes:
            return
        if event.button == 3:
            self.clear()
            self.message('Tie point cleared. Click a feature to draw a new line of sight.')
            return
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return
        index = gui._axes.index(event.inaxes)
        source = gui._images[index]
        height, width = source.data.shape
        x, y = float(event.xdata), float(event.ydata)
        if not (-.5 <= x <= width-.5 and -.5 <= y <= height-.5):
            self.message('Click inside the image.')
            return
        try:
            lines = {target: tie_line(source, x, y, gui._images[target])
                     for target in range(len(gui._images)) if target != index}
        except (ValueError, ArithmeticError) as error:
            self.message('No line of sight for this point: {}'.format(error))
            return
        self.clear(draw=False)
        style = dict(color=COLOR, zorder=4.5, scalex=False, scaley=False)
        self.artists += event.inaxes.plot([x], [y], marker='+', markersize=16, markeredgewidth=1.8,
                                          linestyle='none', transform=event.inaxes.transData, **style)
        missing = []
        for target, (pixels, collapsed) in lines.items():
            axes, image = gui._axes[target], gui._images[target]
            if collapsed:
                # Same observer: the whole ray falls on one pixel.
                point = pixels[np.isfinite(pixels).all(axis=1)][0]
                self.artists += axes.plot([point[0]], [point[1]], marker='o', markersize=10,
                                          markerfacecolor='none', markeredgewidth=1.6, linestyle='none',
                                          transform=axes.transData, **style)
            else:
                self.artists += axes.plot(pixels[:, 0], pixels[:, 1], linewidth=1.3,
                                          transform=axes.transData, **style)
            if not in_field(pixels, image):
                missing.append(gui._view_labels[target])
        self._images = tuple(map(id, gui._images))
        gui._figure.canvas.draw_idle()
        coordinate = source.pixel_to_world(x*u.pix, y*u.pix)
        text = 'Tie point in {}: Tx {:.0f}″, Ty {:.0f}″. Line of sight drawn in the other views.'.format(
            gui._view_labels[index], coordinate.Tx.to_value('arcsec'), coordinate.Ty.to_value('arcsec'))
        if missing:
            text += ' Outside the field of: {}.'.format(', '.join(missing))
        self.message(text)

