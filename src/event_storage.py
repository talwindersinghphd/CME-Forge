"""Detect incompatible saved observations and clear only application session data."""
import json
from pathlib import Path
import re
import shutil
import tempfile

from .event_config import frame_fingerprint, frame_folder, parse_event
from .paths import SESSION_ROOT
from .shape_models import model_kind

FRAME_KEY = re.compile(r'\d{8}T\d{6}(?:\.\d{6})?Z')
SESSION_FILES = ('event.json', 'time_series.csv', 'manual_fit.json', 'manual_traces.json',
    'observations.json', 'state.json', 'deformable.json', 'ensemble_session.json',
    'images.npz', 'manual_fit.png', 'shape_3d.png', 'magnetic_field.png')


def _read_event_settings(path):
    try:
        settings = json.loads(path.read_text(encoding='utf-8'))
        parse_event(settings)
        return settings
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def recent_event_settings():
    """Use the last session opened or saved, with a fallback for existing installs."""
    try:
        saved_path = json.loads((SESSION_ROOT / '.last_event.json').read_text(encoding='utf-8'))
        settings = _read_event_settings(SESSION_ROOT / saved_path)
        if settings is not None:
            return settings
    except (OSError, ValueError, TypeError):
        pass

    candidates = []
    for path in SESSION_ROOT.glob('*/event.json'):
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    for _, path in sorted(candidates, reverse=True):
        settings = _read_event_settings(path)
        if settings is not None:
            return settings
    return None


def remember_event(event):
    """Record the location of the saved manifest after the workspace opens or saves."""
    manifest = event.output_directory / 'event.json'
    if manifest.is_relative_to(SESSION_ROOT):
        manifest = manifest.relative_to(SESSION_ROOT)
    try:
        SESSION_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SESSION_ROOT, prefix='.last_event-') as folder:
            temporary = Path(folder) / 'event_path.json'
            temporary.write_text(json.dumps(str(manifest)), encoding='utf-8')
            temporary.replace(SESSION_ROOT / '.last_event.json')
    except OSError:
        # An event saved elsewhere can still be used when this folder is unwritable.
        pass


def session_conflicts(event):
    """Find requested time steps whose saved image identity would be replaced.

    Read a saved manifest even when its image cache is absent. Older/cache-only
    sessions are checked against the same fingerprint used by the image loader.
    """
    folder = event.output_directory
    manifest = folder/'event.json'
    saved = parse_event(json.loads(manifest.read_text())) if manifest.exists() else None
    previous = {frame.key: frame for frame in saved.frames} if saved else {}
    conflicts = []
    if saved is not None and saved.model != event.model:
        return [frame.key for frame in event.frames]
    for frame in event.frames:
        target = frame_folder(event, frame)
        manual = target/'manual_fit.json'
        traces = target/'manual_traces.json'
        stored = (json.loads(manual.read_text()).get('parameters') if manual.exists() else
                  json.loads(traces.read_text()).get('reference') if traces.exists() else None)
        if stored is not None and model_kind(stored) != event.model:
            conflicts.append(frame.key)
            continue
        if (frame.key in previous and frame_fingerprint(previous[frame.key]) != frame_fingerprint(frame)
                and frame_folder(event, previous[frame.key]) == target):
            conflicts.append(frame.key)
            continue
        cache = target/'images.npz'
        if cache.exists():
            import numpy as np
            with np.load(cache, allow_pickle=False) as arrays:
                if str(arrays['fingerprint']) != frame_fingerprint(frame):
                    conflicts.append(frame.key)
    return conflicts


def clear_saved_session(folder):
    """Remove saved session artifacts after explicit confirmation in Event setup.

    Keep the output directory and unrelated files. Never recursively remove an
    arbitrary selected output folder or follow a linked frames directory.
    """
    folder = Path(folder)
    manifest = folder/'event.json'
    previous = parse_event(json.loads(manifest.read_text())) if manifest.exists() else None
    frames = folder/'frames'
    if frames.is_symlink():
        raise ValueError('The saved frames folder is a link. Choose another output folder.')
    entries = []
    if frames.is_dir():
        known = {frame.key for frame in previous.frames} if previous else set()
        entries += [path for path in frames.iterdir() if FRAME_KEY.fullmatch(path.name) and
                    (path.name in known or any((path/name).is_file() for name in SESSION_FILES))]
    if previous is None and not entries:
        raise ValueError('No saved GCS session was found to overwrite.')
    entries += [folder/name for name in SESSION_FILES if (folder/name).is_file() or (folder/name).is_symlink()]
    # Legacy flat sessions may point at a root-level search export.
    state = folder/'state.json'
    if state.is_file():
        data = json.loads(state.read_text())
        name = data.get('search_export')
        if isinstance(name, str) and name not in ('', '.', '..', 'frames', 'ensembles') and Path(name).name == name:
            search = folder/name
            if (search/'search.json').is_file() and (search/'accepted_arrays.npz').is_file():
                entries.append(search)
    if (folder/'ensemble_session.json').is_file() and (folder/'ensembles').is_dir():
        entries.append(folder/'ensembles')
    # Move first so a permissions error can restore the whole session before
    # anything is deleted. Only the recognized entries above enter this folder.
    staging = Path(tempfile.mkdtemp(prefix='.gcs-session-replace-', dir=str(folder.parent)))
    moved = []
    try:
        for index, path in enumerate(entries):
            target = staging/str(index)
            path.rename(target)
            moved.append((path, target))
    except Exception:
        for path, target in reversed(moved):
            target.rename(path)
        shutil.rmtree(staging)
        raise
    shutil.rmtree(staging)
