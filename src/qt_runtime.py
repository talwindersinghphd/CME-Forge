"""Prepare Qt's native plugins before constructing the application."""
import os
from pathlib import Path
import stat
import sys


_numerical_thread_limit = None


def prepare_numerical_threads():
    """Keep BLAS serial while application workers supply CPU parallelism.

    Starting a spawn worker can run OpenBLAS's fork handlers on macOS. If a
    GUI preview is concurrently using its BLAS pool, those handlers can wait
    for math threads that the preview itself is waiting for. A persistent
    one-thread limit prevents that deadlock and nested CPU oversubscription.
    Environment settings cover libraries loaded later and spawned children;
    threadpoolctl also handles NumPy/SciPy already imported by another entry point.
    """
    for name in ('OPENBLAS_NUM_THREADS', 'GOTO_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '1'
    global _numerical_thread_limit
    if _numerical_thread_limit is None:
        from threadpoolctl import threadpool_limits
        _numerical_thread_limit = threadpool_limits(limits=1)


def restore_plugin_visibility(root):
    """Clear only macOS's hidden flag on Qt plugin directories and libraries.

    Qt excludes hidden entries when discovering plugins. A library can therefore
    exist and import correctly by path while remaining invisible to that scan.
    File contents, permissions and all other filesystem flags are retained.
    """
    hidden = getattr(stat, 'UF_HIDDEN', 0)
    if not hidden or not hasattr(os, 'chflags'):
        return []
    root = Path(root)
    restored = []
    for path in [root, *sorted(root.rglob('*'))]:
        if path.is_symlink() or not (path.is_dir() or path.suffix == '.dylib'):
            continue
        try:
            flags = path.stat().st_flags
            if flags & hidden:
                os.chflags(path, flags & ~hidden)
                restored.append(path)
        except OSError as error:
            raise RuntimeError('Cannot restore Qt plugin visibility for {}: {}. '
                               'Python: {}'.format(path, error, sys.executable)) from error
    return restored


def prepare_qt_plugins():
    """Use this interpreter's Qt installation; leave other platforms unchanged."""
    if sys.platform != 'darwin':
        return []
    from PyQt5 import QtCore
    root = Path(QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath))
    cocoa = root/'platforms'/'libqcocoa.dylib'
    if not cocoa.is_file():
        raise RuntimeError('The macOS Qt platform plugin is missing: {}. '
                           'Check PyQt5 in this Python environment: {}'.format(cocoa, sys.executable))
    restored = restore_plugin_visibility(root)
    QtCore.QCoreApplication.addLibraryPath(str(root))
    return restored


def get_application(arguments=None):
    prepare_numerical_threads()
    from .image_runtime import prepare_jpeg2000
    prepare_jpeg2000()
    from PyQt5 import QtCore
    if QtCore.QCoreApplication.instance() is None:
        prepare_qt_plugins()
    from PyQt5 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication(
        sys.argv if arguments is None else arguments)
