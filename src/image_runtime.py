"""Resolve an environment's JPEG 2000 decoder without relying on startup hooks."""
import ctypes
import importlib.util
from pathlib import Path
import sys
import threading


_decoder_lock = threading.Lock()


def prepare_jpeg2000():
    """Use Pillow's bundled OpenJPEG on macOS if Glymur cannot find a decoder.

    Some copied/macOS-managed environments have hidden .pth files, which Python
    skips. Load by absolute path so decoding also works in those environments,
    including when Glymur was imported before the app started. Retain a working
    system/conda decoder and leave other platforms unchanged.
    """
    if sys.platform != 'darwin' or importlib.util.find_spec('glymur') is None:
        return None
    with _decoder_lock:
        import glymur
        from packaging.version import Version
        binding = glymur.lib.openjp2
        if binding.OPENJP2 is not None and Version(binding.version()) >= Version('2.4.0'):
            return str(binding.OPENJP2._name)
        candidates = [Path(sys.prefix) / 'lib/libopenjp2.dylib']
        pillow = importlib.util.find_spec('PIL')
        if pillow is not None and pillow.submodule_search_locations:
            for root in pillow.submodule_search_locations:
                candidates.extend(sorted((Path(root) / '.dylibs').glob('libopenjp2*.dylib')))
        for path in candidates:
            if not path.is_file():
                continue
            try:
                library = ctypes.CDLL(str(path.resolve()))
                library.opj_version.restype = ctypes.c_char_p
                version = library.opj_version().decode('ascii')
                if Version(version) < Version('2.4.0'):
                    continue
            except (OSError, AttributeError, ValueError):
                continue
            # Glymur resolves this handle at import time. Repair that resolution
            # and its cached version together; never bypass its decoder checks.
            binding.OPENJP2 = library
            glymur.version.openjpeg_version = version
            glymur.version.openjpeg_version_tuple = Version(version).release
            return str(path.resolve())
    return None
