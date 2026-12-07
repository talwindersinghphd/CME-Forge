"""Render sampled magnetic curves without one Matplotlib path per tiny edge.

All field-line vertices and exported samples are retained. Adjacent edges in
the same logarithmic color band share one continuous artist path. During a
camera drag, a smaller field-line color palette reduces work while the shell stays visible.
"""
from contextlib import contextmanager

import numpy as np


def colored_paths(points, strength, norm, levels=64):
    """Return continuous paths and representative strengths; never bridge NaNs.

    Each original visible edge occurs exactly once. Color quantization changes
    only the display, by at most half a palette interval in normalized log B.
    """
    points, strength = np.asarray(points), np.asarray(strength)
    if points.ndim != 3 or points.shape[2] != 3 or strength.shape != points.shape[:2]:
        raise ValueError('Use (lines, samples, 3) positions and matching strengths.')
    if not isinstance(levels, int) or levels < 2:
        raise ValueError('Use at least two display color levels.')
    paths, values = [], []
    for line, field in zip(points, strength):
        finite = np.isfinite(line).all(axis=1) & np.isfinite(field) & (field > 0)
        edges = np.flatnonzero(finite[:-1] & finite[1:])
        if not len(edges):
            continue
        middle = (field[edges]+field[edges+1])/2
        colors = np.minimum(levels-1, np.maximum(0, np.floor(np.asarray(norm(middle))*levels))).astype(int)
        boundaries = np.flatnonzero((np.diff(edges) != 1) | (np.diff(colors) != 0))+1
        starts, stops = np.r_[0, boundaries], np.r_[boundaries, len(edges)]
        for start, stop in zip(starts, stops):
            paths.append(line[edges[start]:edges[stop-1]+2])
            values.append(float(norm.inverse((colors[start]+.5)/levels)))
    return paths, np.asarray(values)


class FieldInteraction:
    """Swap only display artists for mouse interaction and restore on release."""
    def __init__(self, axes, collection, detailed, interactive, shell):
        self.axes = axes
        self.canvas = axes.figure.canvas
        self.collection = collection
        self.detailed, self.interactive = detailed, interactive
        self.shell = shell
        self.dragging = False
        self._callbacks = [
            self.canvas.mpl_connect('button_press_event', self._press),
            self.canvas.mpl_connect('button_release_event', self._release),
            self.canvas.mpl_connect('figure_leave_event', self._release)]

    def _press(self, event):
        if event.inaxes is self.axes and event.button is not None:
            self.begin()

    def _release(self, event):
        self.end()

    def _set(self, data):
        paths, values = data
        self.collection.set_segments(paths)
        self.collection.set_array(values)

    def begin(self, redraw=True):
        if self.dragging or not self.collection.get_visible():
            return
        self.dragging = True
        self._set(self.interactive)
        if redraw:
            self.canvas.draw_idle()

    def end(self, redraw=True):
        if not self.dragging:
            return
        self.dragging = False
        self._set(self.detailed)
        if redraw:
            self.canvas.draw_idle()

    def set_shell_visible(self, visible):
        self.shell.set_visible(visible)

    @contextmanager
    def full_quality(self):
        """Saving uses the detailed palette and the current shell visibility."""
        was_dragging = self.dragging
        self.end(redraw=False)
        try:
            yield
        finally:
            if was_dragging:
                self.begin(redraw=False)

    def close(self):
        self.end(redraw=False)
        for callback in self._callbacks:
            self.canvas.mpl_disconnect(callback)
        self._callbacks.clear()
