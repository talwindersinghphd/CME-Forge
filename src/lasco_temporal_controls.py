"""Native segmented source and time choices above the coronagraph panels.

Merged C2+C3 and COR1+COR2 panels also get a choice below them: which camera is drawn
where the two fields overlap.
"""
from PyQt5 import QtCore, QtGui, QtWidgets

from .event_config import composite_cameras, image_modes, is_stereo_cor_family, top_camera


COR2_TOOLTIPS = {
    'nearest': 'Display the observed science image for this view.',
    'enhanced_science': 'Apply the bundled full-field {camera} model to this Science image (model estimate; '
                        'pixels outside the model field are left empty).',
    'beacon': 'Display the calibrated observed {camera} beacon base difference.',
    'enhanced_beacon': 'Apply the bundled full-field {camera} model to the same beacon base difference.',
}
LASCO_TOOLTIPS = {
    'nearest': 'Closest observed exposure to the event UTC; earlier exposure wins a tie.',
    'lower': 'Latest qualified observed exposure at or before the event UTC.',
    'upper': 'Earliest qualified observed exposure at or after the event UTC.',
    'interpolated': 'Model prediction at the event UTC from the bounding exposures and a shared observed background. Exact observed times remain observed anchors.',
}
IMAGE_BUTTON_GAP = 2
TITLE_BUTTON_GAP = 12
TOP_TOOLTIP = ('Draw {camera} where the {first} and {second} fields overlap. The other camera fills the rest '
               'of its own field.\nChanging this preserves your outlines, image zoom and reference shape.')


class LascoModeTabs(QtWidgets.QTabBar):
    """Fit native tab shapes and their labels directly to the available pixels."""
    def __init__(self, parent):
        super().__init__(parent)
        self._tab_sizes = []

    def tabSizeHint(self, index):
        if index < len(self._tab_sizes):
            return self._tab_sizes[index]
        return super().tabSizeHint(index)

    def minimumTabSizeHint(self, index):
        return self.tabSizeHint(index)

    def fit_width(self, available, font):
        self._tab_sizes = []
        self.setFont(font)
        natural = [super(LascoModeTabs, self).tabSizeHint(i) for i in range(self.count())]
        total = sum(size.width() for size in natural)
        width = min(total, available)
        scale = width / max(1, total)
        offsets, used = [0], 0
        for size in natural:
            used += size.width()
            offsets.append(round(used * scale))
        widths = [b-a for a, b in zip(offsets, offsets[1:])]
        fitted = QtGui.QFont(font)
        fitted.setPointSizeF(max(.1, font.pointSizeF() * scale))
        # Native macOS tabs impose fixed label insets. Draw text ourselves at
        # its actual fitted font size so those insets cannot crop the labels.
        while fitted.pointSizeF() > .1:
            metrics = QtGui.QFontMetrics(fitted)
            if all(metrics.horizontalAdvance(self.tabText(i)) + 4 <= space for i, space in enumerate(widths)):
                break
            fitted.setPointSizeF(max(.1, fitted.pointSizeF() - .25))
        height = max(QtGui.QFontMetrics(fitted).height() + 2,
                     max(size.height() for size in natural))
        self.setFont(fitted)
        self._tab_sizes = [QtCore.QSize(space, height) for space in widths]
        self.setExpanding(True)
        self.resize(width, height)
        self.setExpanding(False)
        self.updateGeometry()
        self.update()

    def paintEvent(self, event):
        painter = QtWidgets.QStylePainter(self)
        selected = self.currentIndex()
        order = [i for i in range(self.count()) if i != selected] + ([selected] if selected >= 0 else [])
        mac_style = self.style().objectName().lower() == 'macintosh' or self.style().inherits('QMacStyle')
        for index in order:
            option = QtWidgets.QStyleOptionTab()
            self.initStyleOption(option, index)
            text = option.text
            option.text = ''
            highlighted = mac_style and index == selected and bool(option.state & QtWidgets.QStyle.State_Enabled)
            painter.save()
            painter.setClipRect(option.rect)
            color = option.palette.color(QtGui.QPalette.WindowText)
            if highlighted:
                # Draw the fill and label together. AppKit can dim a native
                # selected tab when another window takes focus.
                painter.setRenderHint(QtGui.QPainter.Antialiasing)
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor('#146ecd'))
                rect = QtCore.QRectF(option.rect).adjusted(.5, 1., -.5, -1.)
                painter.drawRoundedRect(rect, 4., 4.)
                color = QtGui.QColor(QtCore.Qt.white)
            else:
                painter.drawControl(QtWidgets.QStyle.CE_TabBarTabShape, option)
            painter.setFont(self.font())
            painter.setPen(color)
            painter.drawText(option.rect, QtCore.Qt.AlignCenter, text)
            painter.restore()


class LascoTemporalControls(QtCore.QObject):
    def __init__(self, gui):
        super().__init__(gui)
        self.gui = gui
        self.rows = []
        # Merged views: (index, tabs below the panel, invisible spacer reserving their height).
        self.top_rows = []
        self._spacer_heights = {}
        self._title_padding = {}
        self._layout_pending = False
        self._font = QtGui.QFont(gui._figure_tabs.tabBar().font())
        canvas = gui._figure.canvas
        for index, view in enumerate(gui.frame.views):
            modes = image_modes(view.spacecraft, view.coronagraph)
            if not modes:
                continue
            cor2 = is_stereo_cor_family(view.spacecraft, view.coronagraph)
            row = LascoModeTabs(canvas)
            row.setObjectName((view.coronagraph.lower() + '_source_controls_' if cor2 else 'lasco_time_controls_') + str(index))
            row.setAccessibleName(view.label + (' image source' if cor2 else ' image time'))
            row.setExpanding(False)
            row.setUsesScrollButtons(False)
            row.setDrawBase(False)
            row.setShape(QtWidgets.QTabBar.RoundedNorth)
            row.setElideMode(QtCore.Qt.ElideNone)
            row.setFont(self._font)
            observation = gui.observations[index]
            detail = ''
            if observation.get('lower') and observation.get('upper'):
                detail = '\nLower: {}\nUpper: {}'.format(observation['lower']['time'], observation['upper']['time'])
                if observation.get('background_time'):
                    detail += '\nShared reference: ' + observation['background_time']
            for mode, label in modes.items():
                tab = row.addTab(label)
                row.setTabData(tab, mode)
                descriptions = COR2_TOOLTIPS if cor2 else LASCO_TOOLTIPS
                convention = '' if cor2 else '\nAll times are corrected exposure midpoints in UTC.'
                row.setTabToolTip(tab, descriptions[mode].format(camera=view.coronagraph) + convention +
                    '\nChanging mode preserves your outlines, image zoom and reference shape.' + detail)
            row.setCurrentIndex(tuple(modes).index(view.image_mode))
            row.currentChanged.connect(lambda tab, i=index, bar=row: self.select(i, bar.tabData(tab)))
            row.adjustSize()
            self.rows.append((index, row))
        for index, view in enumerate(gui.frame.views):
            cameras = composite_cameras(view.spacecraft, view.coronagraph)
            if cameras is not None:
                self.top_rows.append(self.top_row(index, view, cameras))
        self.draw_connection = canvas.mpl_connect('draw_event', self.position)
        self.resize_connection = canvas.mpl_connect('resize_event', self.position)
        if self.rows or self.top_rows:
            columns = min(3, len(gui.frame.views))
            gui._figure_pages[0].set_minimum_page_size(columns * 300,
                ((len(gui.frame.views) + columns - 1) // columns) * 360)
        self.position()

    def top_row(self, index, view, cameras):
        row = LascoModeTabs(self.gui._figure.canvas)
        row.setObjectName('top_camera_controls_' + str(index))
        row.setAccessibleName(view.label + ' camera drawn on top')
        row.setExpanding(False)
        row.setUsesScrollButtons(False)
        row.setDrawBase(False)
        row.setShape(QtWidgets.QTabBar.RoundedNorth)
        row.setElideMode(QtCore.Qt.ElideNone)
        row.setFont(self._font)
        for camera in cameras:
            tab = row.addTab('{} on top'.format(camera))
            row.setTabData(tab, camera)
            row.setTabToolTip(tab, TOP_TOOLTIP.format(camera=camera, first=cameras[0], second=cameras[1]))
        row.setCurrentIndex(cameras.index(top_camera(view)))
        row.currentChanged.connect(lambda tab, i=index, bar=row: self.select_top(i, bar.tabData(tab)))
        row.adjustSize()
        # Tight layout counts visible text, so this transparent block keeps room below the panel.
        spacer = self.gui._axes[index].annotate(
            '\u2588', xy=(.5, 0.), xycoords='axes fraction', xytext=(0., -IMAGE_BUTTON_GAP),
            textcoords='offset points', ha='center', va='top', alpha=0., fontsize=10, annotation_clip=False)
        return index, row, spacer

    def select_top(self, index, camera):
        view = self.gui.frame.views[index]
        cameras = composite_cameras(view.spacecraft, view.coronagraph)
        if cameras is None or camera not in cameras or self.gui.switching:
            return
        row = next(row for i, row, _ in self.top_rows if i == index)
        # Commit the selection only once the merged image has loaded.
        blocker = QtCore.QSignalBlocker(row)
        row.setCurrentIndex(cameras.index(top_camera(view)))
        del blocker
        self.gui.controller.change_top_camera(index, camera)

    def select(self, index, mode):
        view = self.gui.frame.views[index]
        modes = image_modes(view.spacecraft, view.coronagraph)
        if mode not in modes or self.gui.switching:
            return
        row = next(row for i, row in self.rows if i == index)
        # Commit the selected segment only once its image has loaded.
        blocker = QtCore.QSignalBlocker(row)
        row.setCurrentIndex(tuple(modes).index(view.image_mode))
        del blocker
        self.gui.controller.change_image_mode(index, mode)

    def refresh(self):
        for index, row, _ in self.top_rows:
            view = self.gui.frame.views[index]
            blocker = QtCore.QSignalBlocker(row)
            row.setCurrentIndex(composite_cameras(view.spacecraft, view.coronagraph).index(top_camera(view)))
            del blocker
        for index, row in self.rows:
            view = self.gui.frame.views[index]
            observation = self.gui.observations[index]
            blocker = QtCore.QSignalBlocker(row)
            row.setCurrentIndex(tuple(image_modes(view.spacecraft, view.coronagraph)).index(view.image_mode))
            del blocker
            for tab in range(row.count()):
                if observation.get('lower') and observation.get('upper'):
                    base = row.tabToolTip(tab).split('\nLower:')[0]
                    detail = '\nLower: {}\nUpper: {}'.format(observation['lower']['time'], observation['upper']['time'])
                    if observation.get('background_time'):
                        detail += '\nShared reference: ' + observation['background_time']
                    row.setTabToolTip(tab, base + detail)
        self.position()

    def relayout(self):
        self._layout_pending = False
        self.gui._figure.tight_layout()
        # WCS tight-layout can produce negative subplot spacing after a Retina
        # resize. Separate the panels so updating one cannot cover its neighbour.
        spacing = self.gui._figure.subplotpars
        if spacing.wspace < .08 or spacing.hspace < .08:
            self.gui._figure.subplots_adjust(wspace=max(.08, spacing.wspace),
                                             hspace=max(.08, spacing.hspace))
        self.gui._figure.canvas.draw_idle()

    def title_padding(self, index):
        row = next(row for i, row in self.rows if i == index)
        canvas = self.gui._figure.canvas
        return ((row.height() + IMAGE_BUTTON_GAP + TITLE_BUTTON_GAP)
                * canvas.device_pixel_ratio * 72 / self.gui._figure.dpi)

    def position(self, event=None):
        canvas = self.gui._figure.canvas
        ratio = canvas.device_pixel_ratio
        for index, row in self.rows:
            bbox = self.gui._axes[index].get_window_extent()
            # Qt uses logical pixels and Matplotlib uses physical pixels.
            # Scale with the figure page and stay above the scientific pixels.
            font = QtGui.QFont(self._font)
            font.setPointSizeF(self._font.pointSizeF() * self.gui._figure_pages[0].zoom)
            columns = min(3, len(self.gui.frame.views))
            available = max(1, canvas.width() // columns - 12)
            row.fit_width(available, font)
            width = row.width()
            # Keep the title just above the native tabs as the page is zoomed.
            padding = self.title_padding(index)
            if abs(padding - self._title_padding.get(index, -100)) > .5:
                axes = self.gui._axes[index]
                title = axes.title
                axes.set_title(title.get_text(), pad=padding, y=1., verticalalignment='bottom',
                               fontsize=title.get_fontsize(), color=title.get_color(),
                               fontweight=title.get_fontweight())
                self._title_padding[index] = padding
                if not self._layout_pending:
                    self._layout_pending = True
                    QtCore.QTimer.singleShot(0, self.relayout)
            row.move(round(bbox.x0 / ratio + (bbox.width / ratio - width) / 2),
                     round(canvas.height() - bbox.y1 / ratio - row.height() - IMAGE_BUTTON_GAP))
            row.raise_()
            row.show()
        for index, row, spacer in self.top_rows:
            bbox = self.gui._axes[index].get_window_extent()
            font = QtGui.QFont(self._font)
            font.setPointSizeF(self._font.pointSizeF() * self.gui._figure_pages[0].zoom)
            columns = min(3, len(self.gui.frame.views))
            row.fit_width(max(1, canvas.width() // columns - 12), font)
            # Reserve the tabs' height below the panel, in points, as the page is zoomed.
            height = (row.height() + 2 * IMAGE_BUTTON_GAP) * ratio * 72 / self.gui._figure.dpi
            if abs(height - self._spacer_heights.get(index, -100)) > .5:
                spacer.set_fontsize(height / 1.2)
                self._spacer_heights[index] = height
                if not self._layout_pending:
                    self._layout_pending = True
                    QtCore.QTimer.singleShot(0, self.relayout)
            row.move(round(bbox.x0 / ratio + (bbox.width / ratio - row.width()) / 2),
                     round(canvas.height() - bbox.y0 / ratio + IMAGE_BUTTON_GAP))
            row.raise_()
            row.show()
