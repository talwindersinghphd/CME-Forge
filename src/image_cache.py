"""Bounded, thread-safe observation cache shared by loading and prefetching."""
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import threading
from concurrent.futures import CancelledError

from sunpy.map import Map

from .event_config import frame_folder, frame_fingerprint


class ImageMemoryCache:
    def __init__(self, maximum_bytes=256 * 1024 * 1024):
        self.maximum_bytes = maximum_bytes
        self._entries = OrderedDict()
        self._bytes = 0
        self._guard = threading.RLock()
        self._locks = {}

    def key(self, event, frame, view):
        single = replace(frame, views=(view,))
        # Includes the clock convention and checkpoint size/mtime for predictions.
        return str(frame_folder(event, single)), frame_fingerprint(single)

    @contextmanager
    def loading(self, event, frame, view, cancelled):
        key = self.key(event, frame, view)
        with self._guard:
            # Re-entrant: a merged C2+C3 or COR1+COR2 view loads its cameras while the frame
            # already holds the lock of a separate view of the same camera.
            lock = self._locks.setdefault(key, threading.RLock())
        while not lock.acquire(timeout=.1):
            if cancelled.is_set():
                raise CancelledError()
        try:
            if cancelled.is_set():
                raise CancelledError()
            yield
        finally:
            lock.release()

    def get(self, event, frame, view):
        key = self.key(event, frame, view)
        with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            image, observation, _ = entry
            return self.copy(image, observation)

    def get_shared(self, event, frame, view):
        """Borrow an immutable, already prepared map for display on the GUI thread."""
        key = self.key(event, frame, view)
        with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0], deepcopy(entry[1])

    @staticmethod
    def copy(image, observation):
        return (Map(image.data.copy(), dict(image.meta),
                    mask=image.mask.copy() if image.mask is not None else None),
                deepcopy(observation))

    def put(self, event, frame, view, image, observation):
        image, observation = self.copy(image, observation)
        image.data.setflags(write=False)
        if image.mask is not None:
            image.mask.setflags(write=False)
        # Resolve the lazy WCS before handing this map to the display thread.
        image.wcs
        size = image.data.nbytes + (image.mask.nbytes if image.mask is not None else 0)
        key = self.key(event, frame, view)
        with self._guard:
            old = self._entries.pop(key, None)
            if old is not None:
                self._bytes -= old[2]
            if size > self.maximum_bytes:
                return
            self._entries[key] = image, observation, size
            self._bytes += size
            while self._bytes > self.maximum_bytes:
                _, (_, _, removed) = self._entries.popitem(last=False)
                self._bytes -= removed
