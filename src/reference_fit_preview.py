"""Transient best-reference wireframes that never edit the saved Seed."""
import numpy as np
from PyQt5 import QtCore
from matplotlib.collections import LineCollection

from .deformation import native_to_hgs, reference_mesh
from .shape_models import model_label


def project_wireframes(parameters, images, date):
    """Small display mesh projected off the GUI thread, including untraced views."""
    from .contour_model import project_vertices
    world = reference_mesh(parameters, 6, 12, 24) @ native_to_hgs(parameters).T
    wires = {}
    for view, image in images.items():
        try:
            wires[view] = project_vertices(world, image, date).reshape(33, 24, 2)
        except (ValueError, FloatingPointError):
            continue
    return wires


class ReferenceFitLiveView:
    def __init__(self, gui):
        self.gui = gui
        self.pending = None
        self.key = None
        self.artists, self.labels, self.hidden = {}, {}, {}
        self.timer = QtCore.QTimer(gui)
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.flush)
        gui._view_controls.changed.connect(self.apply_view)

    def queue(self, info):
        if not info.get('wireframes') or info.get('preview_key') == self.key:
            return
        self.pending = info
        if not self.timer.isActive():
            self.timer.start()

    def flush(self):
        info, self.pending = self.pending, None
        if info is None:
            return
        preview = info['preview']
        label = '{} · live best fit · {}'.format(model_label(preview['parameters']),
            'checked' if preview['verified'] else 'provisional')
        label += '\nRMS {:.4f} RSun'.format(preview['rms_rsun'])
        for view, rings in info['wireframes'].items():
            axes = self.gui._axes[view]
            segments = list(rings)+list(np.swapaxes(rings, 0, 1))
            if view not in self.artists:
                artist = LineCollection([], colors='forestgreen', linewidths=.7,
                                        zorder=5, transform=axes.transData)
                axes.add_collection(artist, autolim=False)
                self.artists[view] = artist
                self.labels[view] = axes.text(.02, .98, '', transform=axes.transAxes,
                    va='top', fontsize=9, color='#165b27', zorder=10,
                    bbox=dict(facecolor='white', alpha=.8, edgecolor='none'))
            self.artists[view].set_segments(segments)
            self.labels[view].set_text(label)
        for view in set(self.artists)-set(info['wireframes']):
            self.artists.pop(view).remove()
            self.labels.pop(view).remove()
        self.key = info['preview_key']
        self.apply_view()

    def _hide_base(self):
        actors = list(self.gui._mesh_plots)
        actors += list(self.gui._uncertainty._manual_overlay_artists.values())
        shape = getattr(self.gui, '_deformation', None)
        if shape is not None:
            actors += shape.overlay+shape.coronagraphs.shell_artists+shape.coronagraphs.wire_artists
            actors += shape.coronagraphs.field_artists
        for artist in actors:
            self.hidden.setdefault(artist, artist.get_visible())
            artist.set_visible(False)

    def apply_view(self):
        if self.key is None:
            return
        self._hide_base()
        visible = self.gui._view_controls.enabled('gcs_fit')
        for artist in [*self.artists.values(), *self.labels.values()]:
            artist.set_visible(visible)
        self.gui._figure.canvas.draw_idle()

    def stop(self):
        self.timer.stop()
        self.pending = None
        self.key = None
        for artist in [*self.artists.values(), *self.labels.values()]:
            artist.remove()
        self.artists.clear()
        self.labels.clear()
        for artist, visible in self.hidden.items():
            if artist.axes is not None:
                artist.set_visible(visible)
        self.hidden.clear()
        self.gui._view_controls.apply_overlays()
