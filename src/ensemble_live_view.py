"""Coarse, provisional fit overlays without changing any scientific GUI inputs."""

from .shape_models import reference_scale
import numpy as np
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from .coronagraph_layers import project_hgs
from .deformation import Deformation, native_to_hgs, reference_mesh, validate_reference
from .joint_fit import canonical_orientation
from .outline_uncertainty import surface_faces, silhouette_boundary
from .shape_io import signature
from .utils.axes3d import set_equal_3d_scale


class EnsembleLiveView:
    def __init__(self, gui):
        self.gui = gui
        self.snapshot = None
        self.key = None
        self.artists = []
        self.hidden = {}
        self.axes_state = None
        self.pending_images = True

    def set_snapshot(self, info):
        self.snapshot = info
        best = info.get('best')
        if not best or 'parameters' not in best or 'deformation' not in best:
            return
        member = info.get('member_id')
        magnetic = self.gui._deformation.magnetic
        panel = getattr(self.gui, '_ensemble', None)
        member_label = (panel.member_label(member) if panel is not None else str(member+1)) if member is not None else magnetic.member_label
        label = 'LIVE CME '+member_label
        key = signature(dict(member=member, parameters=best['parameters'], deformation=best['deformation'],
                             stage=info.get('stage_name'), status=info.get('status')))
        current_tab = self.gui._figure_tabs.currentIndex()
        if key == self.key and not (current_tab == 0 and self.pending_images):
            return
        p, d = canonical_orientation(best['parameters'], Deformation.from_dict(best['deformation']))
        validate_reference(p)
        reference = reference_mesh(p, 6, 12, 24)
        rotation = native_to_hgs(p)
        gcs = reference @ rotation.T
        mesh = d.evaluate(reference, reference_scale(p)) @ rotation.T
        faces = surface_faces(33, 24)
        self._remove_artists()
        magnetic = self.gui._deformation.magnetic
        ax = next((a for a in magnetic.figure.axes if hasattr(a, 'elev')), None)
        if ax is None:
            return
        if self.axes_state is None:
            self.axes_state = (ax, ax.get_xlim(), ax.get_ylim(), ax.get_zlim(), magnetic.title_artist.get_text())
        if magnetic.rendering is not None:
            magnetic.rendering.end(redraw=False)
        self._hide_base()
        def wire(points):
            rings = points.reshape(33, 24, 3)
            return list(rings)+list(np.swapaxes(rings, 0, 1))
        self.gcs_wire = Line3DCollection(wire(gcs), colors='forestgreen', linestyles='solid', linewidths=.65, alpha=.85)
        self.shell = Poly3DCollection(mesh[faces], facecolor='#e58b47', edgecolor='none')
        self.shape_wire = Line3DCollection(wire(mesh), colors='#b65c16', linewidths=.55)
        for artist in [self.gcs_wire, self.shell, self.shape_wire]:
            ax.add_collection3d(artist)
            self.artists.append(artist)
        stage = info.get('stage_name', info.get('status', 'fitting'))
        magnetic.set_scene_title('CME {}\nLive preview — {}'.format(member_label, stage), fontsize=10)
        bounds = np.concatenate([mesh, gcs])
        lo, hi = np.minimum(bounds.min(axis=0), -1), np.maximum(bounds.max(axis=0), 1)
        center, span = (lo+hi)/2, max(np.max(hi-lo), 2)*.55
        ax.set(xlim=(center[0]-span, center[0]+span), ylim=(center[1]-span, center[1]+span),
               zlim=(center[2]-span, center[2]+span))
        set_equal_3d_scale(ax)
        self.image_shapes, self.image_gcs, self.image_wires = [], [], []
        self.pending_images = current_tab != 0
        if current_tab == 0:
            for image, axes in zip(self.gui._images, self.gui._axes):
                pixels = project_hgs(np.concatenate([gcs, mesh]), image, self.gui._date)
                ref, projected = np.split(pixels, 2)
                rings = projected.reshape(33, 24, 2)
                wires = LineCollection(list(rings)+list(np.swapaxes(rings, 0, 1)),
                    colors='#b65c16', linewidths=.55, zorder=4.1, transform=axes.transData)
                axes.add_collection(wires, autolim=False)
                self.image_wires.append(wires)
                self.artists.append(wires)
                try:
                    outline = silhouette_boundary(projected, faces, image.data.shape, 512)
                except ValueError:
                    continue
                rings = ref.reshape(33, 24, 2)
                fitted = LineCollection(list(rings)+list(np.swapaxes(rings, 0, 1)),
                    colors='forestgreen', linestyles='solid', alpha=.85, linewidths=.65, zorder=4)
                axes.add_collection(fitted, autolim=False)
                orange = axes.plot(outline[:, 0], outline[:, 1], '.', color='#ed791e', ms=2,
                    zorder=5, scalex=False, scaley=False)[0]
                note = axes.text(.02, .98, '{} · provisional'.format(label),
                    transform=axes.transAxes, va='top', fontsize=9, color='#9b4200', zorder=10,
                    bbox=dict(facecolor='white', alpha=.75, edgecolor='none'))
                self.image_shapes.append(orange)
                self.image_gcs.append(fitted)
                self.artists.extend([fitted, orange, note])
        self.key = key
        self.apply_view()

    def _hide_base(self):
        shape = self.gui._deformation
        magnetic = shape.magnetic
        actors = [magnetic.gcs_shell, magnetic.shell, magnetic.shape_wire, magnetic.legend]+magnetic.field_artists
        if magnetic.colorbar is not None:
            actors.append(magnetic.colorbar.ax)
        actors += list(self.gui._mesh_plots)+shape.overlay
        actors += list(self.gui._uncertainty._manual_overlay_artists.values())
        actors += (shape.coronagraphs.shell_artists+shape.coronagraphs.wire_artists
                   +shape.coronagraphs.field_artists)
        for artist in actors:
            if artist is not None:
                self.hidden.setdefault(artist, artist.get_visible())
                artist.set_visible(False)

    def apply_view(self):
        if self.key is None:
            return
        view = self.gui._view_controls
        self._hide_base()
        opacity = view.opacity.value()/100
        self.gcs_wire.set_visible(view.enabled('gcs_shell'))
        self.shell.set_visible(view.enabled('shell'))
        self.shape_wire.set_visible(view.enabled('shell'))
        self.shell.set_alpha(opacity)
        self.shape_wire.set_alpha(min(.9, opacity*4))
        for artist in self.image_gcs:
            artist.set_visible(view.enabled('gcs_fit'))
        for artist in self.image_shapes:
            artist.set_visible(view.enabled('deformed_outline'))
        for artist in self.image_wires:
            artist.set_visible(view.enabled('projected_shell'))
            artist.set_alpha(min(.9, opacity*4))
        self.gui._deformation.magnetic.figure.canvas.draw_idle()
        self.gui._figure.canvas.draw_idle()

    def _remove_artists(self):
        for artist in self.artists:
            if artist.axes is not None:
                artist.remove()
        self.artists.clear()

    def stop(self, clear=True):
        if not self.artists and not self.hidden and self.axes_state is None:
            if clear:
                self.snapshot = None
            return
        self._remove_artists()
        self.key = None
        for artist, visible in self.hidden.items():
            artist.set_visible(visible)
        self.hidden.clear()
        if self.axes_state is not None:
            ax, xlim, ylim, zlim, title = self.axes_state
            ax.set(xlim=xlim, ylim=ylim, zlim=zlim)
            set_equal_3d_scale(ax)
            self.gui._deformation.magnetic.set_scene_title(title)
        self.axes_state = None
        self.gui._view_controls.apply_overlays()
        self.gui._deformation.magnetic.apply_view()
        if clear:
            self.snapshot = None
