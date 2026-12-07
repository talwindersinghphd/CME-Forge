"""Prepare cached coronagraph displays during idle time and blit the selected panel."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
from PyQt5 import QtCore
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, Bbox, Transform

from .distance_metric import ProjectedDistance
from .event_config import frame_folder, image_modes
from .image_transfer import ImageRegistration
from .outline_spline import SPLINE_POLICY
from .session import capture_image_switch, persist_image_switch, write_json
from .utils.image_display import difference_norm, fixed_norm, home_limits, image_colormap, shows_home, use_norm


class RegistrationTransform(Transform):
    input_dims = output_dims = 2
    has_inverse = True

    def __init__(self, registration):
        super().__init__()
        self.registration = registration

    def transform_non_affine(self, values):
        values = np.asarray(values)
        result = np.full_like(values, np.nan, dtype=float)
        valid = np.isfinite(values).all(axis=1)
        result[valid] = self.registration.points(values[valid])
        return result

    def inverted(self):
        return RegistrationTransform(ImageRegistration(self.registration.target.image,
                                                       self.registration.source.image))


def registration_transform(registration):
    if registration.matrix is None:
        return RegistrationTransform(registration)
    matrix = np.eye(3)
    matrix[:2, :2], matrix[:2, 2] = registration.matrix, registration.offset
    return Affine2D(matrix)


class ImageViewSwitcher(QtCore.QObject):
    save_failed = QtCore.pyqtSignal(str)

    def __init__(self, gui):
        super().__init__(gui)
        self.gui = gui
        self.cache = gui.controller.image_cache
        self.packets = OrderedDict()
        self.maximum_bytes = 96 * 1024 * 1024
        self.queue = []
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dgcs-image-save')
        self.writes = []
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.prepare_next)
        self.save_timer = QtCore.QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(300)
        self.save_timer.timeout.connect(self.save_current)
        self.save_failed.connect(lambda message: gui.statusBar().showMessage('Cannot autosave image selection: '+message))
        gui._figure.canvas.mpl_connect('draw_event', self.request)
        self.closed = False
        self.request()

    def region(self, index):
        gui, axes = self.gui, self.gui._axes[index]
        limits = dict(xlim=list(axes.get_xlim()), ylim=list(axes.get_ylim()))
        previous = getattr(gui, '_registered_image_view', None)
        if previous is not None and np.allclose(list(limits.values()), list(previous[0][index].values()), rtol=0, atol=1e-8):
            return limits, previous[1][index]
        x, y = limits['xlim'], limits['ylim']
        return limits, ProjectedDistance(gui._images[index]).transform(
            [[x[0], y[0]], [x[0], y[1]], [x[1], y[0]], [x[1], y[1]]]).tolist()

    def unzoomed(self, index):
        gui = self.gui
        return shows_home(gui._axes[index], gui._images[index], gui.observations[index])

    @staticmethod
    def home_view(image, observation, limits):
        """The new image's unzoomed limits in the current axis directions, and their solar region."""
        home = home_limits(image, observation)
        result = {axis: home[axis] if limits[axis][0] < limits[axis][1] else home[axis][::-1]
                  for axis in ('xlim', 'ylim')}
        x, y = result['xlim'], result['ylim']
        region = ProjectedDistance(image).transform(
            [[x[0], y[0]], [x[0], y[1]], [x[1], y[0]], [x[1], y[1]]]).tolist()
        return result, region

    def key(self, index, view):
        gui, axes = self.gui, self.gui._axes[index]
        _, region = self.region(index)
        artists = (*axes.lines, *axes.collections, *axes.images)
        background = gui._image_artists[index]
        fields = gui._deformation.coronagraphs.field_artists
        def content(artist):
            if artist is background or artist in fields:
                return None
            if hasattr(artist, 'get_xdata'):
                return id(artist.get_xdata()), id(artist.get_ydata())
            if hasattr(artist, 'get_paths'):
                return id(artist.get_paths())
            if hasattr(artist, 'get_array'):
                return id(artist.get_array())
            return None
        return (index, self.cache.key(gui.controller.event, gui.frame, view),
                tuple(gui.get_params_dict().items()), id(gui._deformation.model),
                gui._uncertainty.settings_revision, id(gui._deformation.magnetic.result),
                json.dumps(gui._view_controls.state(), sort_keys=True),
                json.dumps(gui._image_controls[index].settings(view.image_mode), sort_keys=True),
                tuple(np.asarray(region).round(9).ravel()), self.unzoomed(index),
                tuple(round(v, 9) for v in axes.get_position(original=True).bounds), gui._figure.dpi,
                # Prepared buffers hold canvas pixels; a resized page needs new ones.
                tuple(round(float(v), 6) for v in gui._figure.bbox.size),
                round(gui._lasco_temporal.title_padding(index), 6),
                tuple((id(image), tuple(a.get_xlim()), tuple(a.get_ylim()),
                       json.dumps(gui._image_controls[i].settings(), sort_keys=True))
                      for i, (image, a) in enumerate(zip(gui._images, gui._axes)) if i != index),
                tuple((id(a), a.get_visible(), a.get_alpha(), content(a)) for a in artists))

    def request(self, event=None):
        if self.closed or self.gui.loading or self.gui._uncertainty.is_running():
            return
        self.queue = [(i, replace(view, image_mode=mode))
                      for i, view in enumerate(self.gui.frame.views)
                      for mode in image_modes(view.spacecraft, view.coronagraph)]
        if not self.timer.isActive():
            self.timer.start(0)

    def prepare_next(self):
        if self.closed or self.gui.loading or self.gui._uncertainty.is_running():
            return
        while self.queue:
            index, view = self.queue.pop(0)
            result = self.cache.get_shared(self.gui.controller.event, self.gui.frame, view)
            if result is None:
                continue
            key = self.key(index, view)
            if key not in self.packets:
                try:
                    self.prepare(index, view, result, key)
                except Exception:
                    # A foreground selection reports an error without replacing the current view.
                    pass
                break
        if self.queue:
            self.timer.start(10)

    def annotation(self, index, registration):
        panel = self.gui._uncertainty
        groups = deepcopy(panel.tier_outlines.get(index, {}))
        specs = {}
        for tier, arcs in groups.items():
            specs[tier] = []
            for arc_index, points in enumerate(arcs):
                spec = None
                if len(points) >= 2 and panel.outline_curve_policy == SPLINE_POLICY:
                    curve = panel._curve(index, tier, arc_index)
                    spec = dict(curve.to_dict(), tangents=registration.tangents(curve.points, curve.tangents).tolist())
                specs[tier].append(spec)
                arcs[arc_index] = registration.points(points).tolist() if len(points) else []
        source = None
        if panel.outline_source_points is not None:
            source = {tier: [registration.points(arc).tolist() if len(arc) else [] for arc in arcs]
                      for tier, arcs in panel.outline_source_points.get(index, panel.outline_source_points.get(str(index), {})).items()}
        return groups, specs, source

    def visual_state(self, index):
        gui, axes = self.gui, self.gui._axes[index]
        background = gui._image_artists[index]
        control = gui._image_controls[index]
        return dict(image=gui._images[index], observation=gui.observations[index],
                    data=background.get_array(), norm=background.norm,
                    original_limits=control.original_limits, display_settings=control.settings(),
                    position=axes.get_position().frozen(), in_layout=axes.get_in_layout(),
                    title_box=axes.title.get_window_extent(gui._figure.canvas.get_renderer()).frozen(),
                    fields=[(a, [p.vertices for p in a.get_paths()], a.get_array(), a.get_transform())
                            for a in gui._deformation.coronagraphs.field_artists if a.axes is axes],
                    transforms=[(a, a.get_transform()) for a in (*axes.lines, *axes.collections, *axes.images)
                                if a is not background],
                    limits=dict(xlim=axes.get_xlim(), ylim=axes.get_ylim()))

    def apply_visual(self, index, packet):
        gui, axes = self.gui, self.gui._axes[index]
        image, background = packet['image'], gui._image_artists[index]
        axes.reset_wcs(image.wcs)
        gui.hide_image_coordinates(axes)
        background.set_data(packet['data'])
        height, width = image.data.shape
        background.set_extent((-.5, width-.5, -.5, height-.5))
        use_norm(background, packet['norm'])
        background.set_cmap(image_colormap(packet['observation']))
        control = gui._image_controls[index]
        control.original_limits = packet['original_limits']
        control.update_display(redraw=False, settings=packet['display_settings'])
        for artist, transform in packet['transforms']:
            artist.set_transform(transform)
        for artist, segments, values, transform in packet.get('fields', []):
            artist.set_segments(segments)
            artist.set_array(values)
            artist.set_transform(transform)
        axes.set_xlim(packet['limits']['xlim'], emit=False)
        axes.set_ylim(packet['limits']['ylim'], emit=False)
        if 'position' in packet:
            axes.set_position(packet['position'], which='active')
            axes.set_in_layout(packet.get('in_layout', True))
        # WCSAxes refreshes its mouse and clipping boundary during draw.
        # A blit or a return from a prepared preview also needs the current path.
        axes.patch.set_path(axes.coords.frame.patch.get_path())
        gui.set_observation_title(axes, image, index, timing=packet['observation'])

    def dirty_box(self, index):
        gui, axes = self.gui, self.gui._axes[index]
        figure, canvas = gui._figure, gui._figure.canvas
        columns = min(3, len(gui.frame.views))
        column = index % columns
        title = axes.title.get_window_extent(canvas.get_renderer())
        slot = axes.get_position(original=True).transformed(figure.transFigure)
        row = next(row for i, row in gui._lasco_temporal.rows if i == index)
        title_padding = (row.height()+10)*canvas.device_pixel_ratio
        return Bbox.from_extents(max(0, min(column*figure.bbox.width/columns, axes.bbox.x0-3, title.x0-3)),
                                 max(0, min(slot.y0, axes.bbox.y0)-3),
                                 min(figure.bbox.width, max((column+1)*figure.bbox.width/columns, axes.bbox.x1+3, title.x1+3)),
                                 min(figure.bbox.height, max(title.y1+6, slot.y1+title.height+title_padding)))

    def prepare(self, index, view, result, key):
        gui, axes = self.gui, self.gui._axes[index]
        canvas = gui._figure.canvas
        # Settle an already queued paint while preparing, rather than letting
        # Qt's synchronous blit flush a full figure draw on the next mode click.
        if getattr(canvas, '_draw_pending', False):
            canvas._draw_idle()
        key = self.key(index, view)
        pending = getattr(canvas, '_draw_pending', False)
        image, observation = result
        old = self.visual_state(index)
        registration = ImageRegistration(old['image'], image)
        mapping = registration_transform(registration)
        _, region = self.region(index)
        limits = registration.limits(old['limits'], region)
        if self.unzoomed(index):
            # Without a user zoom, keep the same solar region (Beacon then matches the Science scale)
            # only where the new image's unzoomed view covers it. Otherwise show that unzoomed view
            # rather than blank margins, e.g. COR1 Science (+/-3.9 Rsun) framed at the beacon's
            # +/-5.25 Rsun grid.
            home = home_limits(image, observation)
            if not all(min(home[axis])-.5 <= min(limits[axis]) and max(limits[axis]) <= max(home[axis])+.5
                       for axis in ('xlim', 'ylim')):
                limits, region = self.home_view(image, observation, old['limits'])
        data = np.ma.array(image.data, mask=image.mask if image.mask is not None else False, copy=False)
        if fixed_norm(observation) is not None:
            norm = fixed_norm(observation)
        elif gui._runndiff or observation.get('cor2_source') or observation.get('cor1_source'):
            norm = difference_norm(data, observation)
        else:
            norm = deepcopy(image.plot_settings['norm'])
            norm.autoscale(data)
        packet = dict(image=image, observation=observation, data=data, norm=norm,
                      original_limits=(norm.vmin, norm.vmax),
                      display_settings=gui._image_controls[index].settings(view.image_mode),
                      transforms=[(a, (transform + axes.transData.inverted()).frozen() + mapping + axes.transData)
                                  for a, transform in old['transforms']],
                      limits=limits, region=region,
                      annotation=self.annotation(index, registration))
        field = gui._deformation.magnetic.result
        preview = field.get('preview') if isinstance(field, dict) else None
        if preview is not None and old['fields']:
            from .coronagraph_layers import project_hgs
            from .field_rendering import colored_paths
            pixels = project_hgs(preview['points_hgs_rsun'], image, gui._date)
            strength = np.linalg.norm(preview['field_hgs_gauss'], axis=2)*1e5
            packet['fields'] = []
            for artist, _, _, _ in old['fields']:
                paths, values = colored_paths(np.pad(pixels, ((0, 0), (0, 0), (0, 1))),
                                              strength, deepcopy(artist.norm), levels=64)
                packet['fields'].append((artist, [p[:, :2] for p in paths], values, axes.transData))
            packet['projected_fields'] = pixels
        before = canvas.copy_from_bbox(gui._figure.bbox)
        try:
            old_box = self.dirty_box(index)
            old_axes = axes.bbox.frozen()
            self.apply_visual(index, packet)
            axes.apply_aspect()
            box = Bbox.union([old_box, self.dirty_box(index)])
            renderer = canvas.get_renderer()
            gc = renderer.new_gc()
            gc.set_linewidth(0)
            gc.set_foreground(gui._figure.get_facecolor())
            # Clear the old/new view and title, preserving neighbouring
            # pixels in the bounding rectangle around those separate regions.
            for area in (old_axes.padded(3), axes.bbox.frozen().padded(3),
                         old['title_box'].padded(3), axes.title.get_window_extent(renderer).padded(3)):
                rectangle = Affine2D().scale(area.width, area.height).translate(area.x0, area.y0)
                renderer.draw_path(gc, Path.unit_rectangle(), rectangle, gui._figure.get_facecolor())
            gc.restore()
            axes.draw(renderer)
            buffer = canvas.copy_from_bbox(box)
            geometry_bytes = sum(segment.nbytes for _, segments, _, _ in packet.get('fields', []) for segment in segments)
            geometry_bytes += np.asarray(packet.get('projected_fields', [])).nbytes
            packet.update(buffer=buffer, bbox=box,
                          position=axes.get_position().frozen(), in_layout=axes.get_in_layout(),
                          bytes=np.asarray(buffer).nbytes + geometry_bytes + data.nbytes + np.asarray(data.mask).nbytes)
        finally:
            self.apply_visual(index, old)
            canvas.restore_region(before)
            if hasattr(canvas, '_draw_pending'):
                canvas._draw_pending = pending
        self.packets[key] = packet
        self.packets.move_to_end(key)
        while sum(p['bytes'] for p in self.packets.values()) > self.maximum_bytes and len(self.packets) > 1:
            self.packets.popitem(last=False)
        return packet

    def submit_save(self, snapshot):
        future = self.writer.submit(persist_image_switch, snapshot)
        self.writes.append(future)
        future.add_done_callback(self.saved)

    def saved(self, future):
        try:
            future.result()
        except Exception as error:
            if not self.closed:
                self.save_failed.emit(str(error))

    def save_current(self):
        if not self.closed and not self.gui._uncertainty.is_running():
            self.submit_save(capture_image_switch(self.gui))

    def flush(self):
        if self.save_timer.isActive():
            self.save_current()
        self.save_timer.stop()
        for future in self.writes:
            future.result()
        self.writes.clear()

    def switch(self, index, view, event, result):
        gui = self.gui
        if self.closed:
            raise ValueError('This observation window is closed.')
        key = self.key(index, view)
        packet = self.packets.get(key)
        if packet is None:
            packet = self.prepare(index, view, result, key)
        # Capture before changing scientific inputs; file I/O happens after the image is displayed.
        snapshot = capture_image_switch(gui)
        old = self.visual_state(index)
        old_event, old_frame, old_folder = gui.controller.event, gui.frame, gui.session_folder
        canvas = gui._figure.canvas
        before = canvas.copy_from_bbox(gui._figure.bbox)
        try:
            self.apply_visual(index, packet)
            gui._images[index] = gui._provided_images[index] = packet['image']
            gui.observations[index] = gui._observations[index] = packet['observation']
            gui.controller.event = event
            gui.frame = event.frames[gui.index]
            gui.session_folder = frame_folder(event, gui.frame)
            gui._lasco_temporal.refresh()
        except Exception:
            self.apply_visual(index, old)
            gui._images[index] = gui._provided_images[index] = old['image']
            gui.observations[index] = gui._observations[index] = old['observation']
            gui.controller.event, gui.frame, gui.session_folder = old_event, old_frame, old_folder
            gui._lasco_temporal.refresh()
            canvas.restore_region(before)
            canvas.blit(gui._figure.bbox)
            raise
        gui._image_controls[index].select_mode(view.image_mode)
        panel, shape, ensemble = gui._uncertainty, gui._deformation, gui._ensemble
        groups, specs, source = deepcopy(packet['annotation'])
        panel.tier_outlines[index] = groups
        panel.outline_splines[index] = specs
        if source is not None:
            panel.outline_source_points[index] = source
        panel._edit_history.clear()
        panel.outline_registration = dict(method='sun_plane_wcs', unit='R_sun')
        # Retain the displayed fitted geometry and members, with their original input provenance.
        # New diagnostics are calculated on explicit fitting/saving actions, never on mode clicks.
        panel.result = None
        panel.export_button.setEnabled(False)
        gui.saved_search = None
        shape.result = shape.ensemble = shape.verification = shape._verified_inputs = None
        shape.timer.stop()
        ensemble.stale = not ensemble.run_source.get('manual_seed', False)
        ensemble.update_controls()
        if ensemble.stale:
            ensemble.status.setText('Members retained. Click {} to fit current images and outlines.'
                                    .format(ensemble.fit.text()))
        ensemble.outlines.views[index] = (packet['image'].data.shape, dict(packet['image'].meta))
        if 'projected_fields' in packet:
            shape.coronagraphs.projected_fields[index] = packet['projected_fields']
        limits = [dict(xlim=list(a.get_xlim()), ylim=list(a.get_ylim())) for a in gui._axes]
        regions = deepcopy(snapshot['annotations']['image_regions_rsun'])
        regions[index] = packet['region']
        gui._registered_image_view = limits, regions
        gui._figure_toolbars[0].reset_history()
        canvas.restore_region(packet['buffer'])
        canvas.blit(packet['bbox'])
        gui.statusBar().showMessage('Image changed. Current outlines, fitted shape, members and field lines retained.')
        self.submit_save(snapshot)
        self.save_timer.start()
        self.request()
        future = self.writer.submit(write_json, event.output_directory/'event.json', event.manifest())
        self.writes.append(future)
        future.add_done_callback(self.saved)

    def close(self):
        if self.closed:
            return
        self.timer.stop()
        try:
            self.flush()
        except Exception as error:
            self.save_failed.emit(str(error))
        self.closed = True
        self.writer.shutdown(wait=True)
        self.packets.clear()
        self.queue.clear()
