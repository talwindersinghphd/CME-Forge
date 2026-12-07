"""Cached ensemble silhouettes for display, independent of fitting and selection."""

from .shape_models import row_parameters, reference_scale
from concurrent.futures import ThreadPoolExecutor
import threading

import contourpy
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes
from PyQt5 import QtCore, QtWidgets
from matplotlib.collections import LineCollection
from sunpy.map import Map

from .coronagraph_layers import project_hgs
from .deformation import Deformation, native_to_hgs, reference_mesh, validate_reference
from .outline_uncertainty import PARAMETERS, surface_faces
from .shape_io import signature

LAYERS = ('original', 'deformed')
COLORS = dict(original='forestgreen', deformed='#ed791e')


def ensemble_shapes(panel):
    """Use a run's original seeds and its checked results; exclude manual Seed."""
    groups = {name: [] for name in LAYERS}
    if panel.run_source.get('manual_seed'):
        return groups
    first = int(bool(panel.run_source.get('includes_manual_seed')))
    for index, seed in enumerate(panel.run_seeds):
        if index < first:
            continue
        groups['original'].append(dict(parameters=seed['parameters'], deformation=None))
        row = panel.display_rows.get(index)
        if (not row or row.get('status') not in ('finished', 'cancelled') or
                not isinstance(row.get('verification'), dict) or
                row.get('parameters') is None or row.get('deformation') is None):
            continue
        groups['deformed'].append(dict(parameters=row['parameters'], deformation=row['deformation']))
    return groups


def silhouette_paths(points, faces, image_shape, resolution=512):
    """Ordered exterior contours for drawing dashes, retaining concavities.

    This is a display raster only. It does not change the RMS scoring boundary.
    Contours at an image crop are left open rather than drawn as physical edges.
    """
    points = np.asarray(points, dtype=float)
    if not np.isfinite(points).all():
        return []
    height, width = image_shape
    scale = max(height, width)/float(resolution)
    low = np.maximum(np.floor(points.min(axis=0)/scale)-2, [-4, -4]).astype(int)
    high = np.minimum(np.ceil(points.max(axis=0)/scale)+3,
                      [np.ceil(width/scale)+4, np.ceil(height/scale)+4]).astype(int)
    if np.any(high <= low):
        return []
    raster = Image.new('1', tuple(high-low), 0)
    draw = ImageDraw.Draw(raster)
    pixels = points/scale-low
    triangles = pixels[np.asarray(faces)[:, (0, 1, 2, 0, 2, 3)]].reshape(-1, 3, 2)
    for triangle in triangles:
        draw.polygon([tuple(point) for point in triangle], fill=1)
    mask = binary_fill_holes(np.asarray(raster, dtype=bool))
    mask = np.pad(mask, 1).astype(float)
    x = (np.arange(mask.shape[1])+low[0]-1)*scale
    y = (np.arange(mask.shape[0])+low[1]-1)*scale
    paths = contourpy.contour_generator(x=x, y=y, z=mask).lines(.5)
    for path in paths:
        inside = ((path[:, 0] > scale) & (path[:, 0] < width-1-scale) &
                  (path[:, 1] > scale) & (path[:, 1] < height-1-scale))
        path[~inside] = np.nan
    return [path for path in paths if np.isfinite(path).all(axis=1).any()]


class EnsembleOutlines(QtCore.QObject):
    """One cancellable projection batch, private WCS, four collection artists."""
    def __init__(self, panel):
        super().__init__(panel.gui)
        self.panel, self.gui = panel, panel.gui
        self.artists = {name: {} for name in LAYERS}
        self.cache, self.groups, self.records = {}, {name: [] for name in LAYERS}, {}
        self.executor = self.future = self.cancelled = None
        self.closed = False
        self._maps = None
        self.views = {i: (image.data.shape, dict(image.meta)) for i, image in enumerate(self.gui._images)}
        self.date = self.gui._date
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.advance)
        self.gui._view_controls.changed.connect(self.refresh)
        self.gui._figure_tabs.currentChanged.connect(self.refresh)
        self.gui.destroyed.connect(self.close)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.close)

    def using_search_original(self):
        """The live search already supplies the same original silhouettes."""
        search = self.gui._uncertainty
        if self.panel.gcs_search_active:
            return True
        if search.result is None or not search._accepted_overlay_artists:
            return False
        rows = [row_parameters(values, self.gui.get_params_dict())
                for values in search.result['accepted']]
        return signature(rows) == signature([row['parameters'] for row in ensemble_shapes(self.panel)['original']])

    def refresh(self, *unused):
        if self.closed:
            return
        shapes = ensemble_shapes(self.panel)
        self.groups = {name: [signature(shape) for shape in shapes[name]] for name in LAYERS}
        self.records = {signature(shape): shape for group in shapes.values() for shape in group}
        self.cache = {key: value for key, value in self.cache.items() if key in self.records}
        view = self.gui._view_controls
        for name in LAYERS:
            view.actions['ensemble_'+name].setEnabled(bool(shapes[name]))
        self.paint()
        if self.future is not None:
            self.cancelled.set()
        if self.active_keys() or self.future is not None:
            self.timer.start()
        else:
            self.timer.stop()

    def active_keys(self):
        if self.gui._figure_tabs.currentIndex() != 0:
            return set()
        view = self.gui._view_controls
        return {key for name in LAYERS if view.enabled('ensemble_'+name) and
                not (name == 'original' and self.using_search_original()) for key in self.groups[name]}

    def paint(self):
        view = self.gui._view_controls
        legacy = self.using_search_original()
        for artist in self.gui._uncertainty._accepted_overlay_artists.values():
            artist.set_visible(legacy and view.enabled('ensemble_original'))
        for name in LAYERS:
            visible = view.enabled('ensemble_'+name) and not (name == 'original' and legacy)
            for index, axes in enumerate(self.gui._axes):
                paths = [path for key in self.groups[name] for path in self.cache.get(key, {}).get(index, [])]
                artist = self.artists[name].get(index)
                if artist is None and paths:
                    artist = LineCollection([], colors=COLORS[name], linewidths=.7,
                        linestyles='-', alpha=.35, zorder=3.8)
                    axes.add_collection(artist, autolim=False)
                    self.artists[name][index] = artist
                if artist is not None:
                    artist.set_segments(paths)
                    artist.set_visible(visible and bool(paths))
        self.gui._figure.canvas.draw_idle()

    def advance(self):
        if self.closed:
            return
        if self.future is not None:
            if not self.future.done():
                return
            future, self.future = self.future, None
            try:
                self.cache.update({key: value for key, value in future.result().items() if key in self.records})
            except Exception as error:
                self.timer.stop()
                self.gui.statusBar().showMessage('Ensemble outline preview unavailable: '+str(error))
                return
            self.paint()
        missing = sorted(self.active_keys()-self.cache.keys())
        if not missing:
            self.timer.stop()
            return
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ensemble-outlines')
        self.cancelled = threading.Event()
        self.future = self.executor.submit(self.project, [(key, self.records[key]) for key in missing[:8]], self.cancelled)

    def project(self, records, cancelled):
        if self._maps is None:
            self._maps = {i: Map(np.broadcast_to(np.zeros((1, 1)), shape), metadata)
                          for i, (shape, metadata) in self.views.items()}
        result = {}
        faces = surface_faces(65, 48)
        for key, record in records:
            if cancelled.is_set():
                break
            p = record['parameters']
            try:
                validate_reference(p)
                mesh = reference_mesh(p, 10, 24, 48)
                if record['deformation'] is not None:
                    mesh = Deformation.from_dict(record['deformation']).evaluate(mesh, reference_scale(p))
                points = mesh @ native_to_hgs(p).T
                boundaries = {}
                for index, image in self._maps.items():
                    if cancelled.is_set():
                        return result
                    pixels = project_hgs(points, image, self.date)
                    boundaries[index] = silhouette_paths(pixels, faces, image.data.shape)
                result[key] = boundaries
            except (ValueError, FloatingPointError):
                result[key] = {}  # An invalid or out-of-frame shape must not retry forever.
        return result

    def close(self, *unused):
        if self.closed:
            return
        self.closed = True
        self.timer.stop()
        if self.cancelled is not None:
            self.cancelled.set()
        if self.executor is not None:
            self.executor.shutdown(wait=False)
