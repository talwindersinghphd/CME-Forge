"""Per-time persistence and restoration of fits, annotations and accepted searches."""

from .shape_models import row_parameters, CONE_PARAMETERS
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .event_config import utc_string, frame_folder
from .event_storage import remember_event
from .outline_uncertainty import PARAMETERS, valid_gcs_candidates
from .search_scoring import display_boundaries
from .uncertainty_gui import export_result
from .outline_spline import curve_inputs


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temporary.replace(path)


def annotation_signature(payload):
    # Worker count changes execution, not the saved scientific inputs.
    inputs = {key: payload[key] for key in ('images', 'reference', 'tier_outlines',
                                          'tier_tolerances', 'search_settings')}
    inputs['search_settings'] = dict(inputs['search_settings'])
    inputs['search_settings'].pop('cpus', None)
    if 'allowance_mode' in payload:
        inputs['allowance_mode'] = payload['allowance_mode']
    inputs.update(curve_inputs(payload))
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def load_result(folder, images, date):
    """Restore accepted rows exactly; regenerate only the display silhouettes."""
    result = json.loads((folder / 'search.json').read_text())
    with np.load(folder / 'accepted_arrays.npz', allow_pickle=False) as data:
        result.update(accepted=data['parameters'], offsets=data['offsets'], errors=data['errors'])
    invalid = np.flatnonzero(~valid_gcs_candidates(result['accepted'], result['config']['reference']))
    if len(invalid):
        raise ValueError('Saved GCS search has {} members with overlapping reference legs. '
                         'Run uncertainty search again with kappa < sin(half-angle).'.format(len(invalid)))
    with (folder / 'accepted_all.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    if rows and 'proposal_source' in rows[0]:
        result['accepted_sampling_labels'] = np.array([row['proposal_source'] for row in rows])
        result['accepted_history_cases'] = np.array([int(row['historical_case']) for row in rows])
    config = result['config']
    views = dict(enumerate(images))
    result['display_view_indices'] = list(views)
    def boundaries(parameters):
        return display_boundaries(parameters, date, views, config['resolution'], config.get('mesh_density', 1))
    result['reference_boundaries'] = boundaries(config['reference'])
    # Older exports saved only a small display sample. Rebuild from every
    # accepted row so those sessions also show the complete set of outlines.
    parameters = [row_parameters(row, config['reference']) for row in result['accepted']]
    result['overlay_parameters'] = parameters
    result['overlay_keys'] = list(range(len(parameters)))
    result['overlays'] = [boundaries(values) for values in parameters]
    return result


def restore_search(window):
    state_file = window.session_folder / 'state.json'
    if not state_file.exists():
        return
    state = json.loads(state_file.read_text())
    export = state.get('search_export')
    panel = window._uncertainty
    current = annotation_signature(panel.annotation_payload())
    original, converted = getattr(window, 'restored_annotation_signatures', (None, None))
    matches = (state.get('annotation_signature') == current or
               (state.get('annotation_signature') == original and current == converted))
    if export and matches:
        folder = (window.session_folder / export).resolve()
        if folder.parent != window.session_folder.resolve():
            raise ValueError('Saved search path must stay within its time-step folder.')
        result = load_result(folder, window._images, window._date)
        annotation = panel.annotation_payload()
        curves = curve_inputs(annotation)
        if curve_inputs(result['config']) != curves:
            raise ValueError('Saved GCS search used a different outline curve policy or geometry.')
        if curves:
            # Tangents refer to anchor indices; identical tangent arrays with
            # moved anchors are still a different target. New spline searches
            # must carry both source geometry and observation identity.
            for key, expected in [('tier_outlines', annotation['tier_outlines']),
                                  ('image_identity', annotation['images'])]:
                actual = result['config'].get(key)
                if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
                    raise ValueError('Saved GCS search used different ' + key + '.')
        panel.finished(result)
        window.saved_search = (result, folder)


def persist(window, render=True):
    panel = window._uncertainty
    if panel.is_running():
        raise ValueError('Finish or cancel the search before saving or changing times.')
    panel.complete_overlay_preview()
    folder = window.session_folder
    folder.mkdir(parents=True, exist_ok=True)
    annotations = panel.annotation_payload()
    export = None
    if panel.result is not None:
        if window.saved_search is not None and window.saved_search[0] is panel.result:
            export = window.saved_search[1]
        else:
            export = export_result(panel.result, folder)
            window.saved_search = panel.result, export
        if render:
            window.save_search_figures(export)
    write_json(folder / 'manual_fit.json', dict(date=utc_string(window._date),
        parameters=window.get_params_dict(), note='Current GCS baseline, set manually or by baseline optimization. Deformation and its diagnostics are saved separately.'))
    write_json(folder / 'manual_traces.json', annotations)
    write_json(folder / 'observations.json', window.observations)
    state=dict(annotation_signature=annotation_signature(annotations),
        search_export=export.name if export else None,
        accepted_count=len(panel.result['accepted']) if panel.result is not None else 0,
        search_status=panel.result.get('stop_reason', 'complete') if panel.result is not None else 'not_run')
    if hasattr(window, '_deformation'):
        shape=window._deformation
        shape.save_state(folder, render=render)
        state.update(deformable_state='deformable.json',
            shape_fit_status=shape.result.get('status','checked') if shape.result is not None else 'not_run',
            shape_compatible=shape.result.get('compatible') if shape.result is not None else None,
            compatible_shape_count=len((shape.ensemble or {}).get('accepted',[])))
    if hasattr(window, '_ensemble'):
        window._ensemble.save_state(folder)
    write_json(folder / 'state.json', state)
    if render:
        window._figure.savefig(str(folder / 'manual_fit.png'), dpi=150)
    write_summary(window.controller.event)


def capture_image_switch(window):
    """Capture GUI values once; serialization and image compression run off-thread."""
    panel, shape = window._uncertainty, window._deformation
    annotations = panel.annotation_payload()
    return dict(folder=window.session_folder, frame=window.frame,
                images=tuple(window._images), observations=deepcopy(window.observations),
                annotations=annotations, search=panel.result, saved_search=window.saved_search,
                deformation=shape.state(inputs=shape.scientific_inputs(annotations)),
                ensemble=window._ensemble.session_state())


def persist_image_switch(snapshot):
    """Persist a captured observation without rendering figures or touching Qt."""
    from .images import save_image_cache
    from .shape_io import write_json as write_scientific_json
    folder, frame = snapshot['folder'], snapshot['frame']
    folder.mkdir(parents=True, exist_ok=True)
    annotations, result = snapshot['annotations'], snapshot['search']
    export = None
    if result is not None:
        saved = snapshot['saved_search']
        export = (saved[1] if saved is not None and saved[0] is result and saved[1].parent == folder
                  else export_result(result, folder))
    write_json(folder/'manual_fit.json', dict(date=utc_string(frame.time), parameters=annotations['reference']))
    write_json(folder/'manual_traces.json', annotations)
    write_json(folder/'observations.json', snapshot['observations'])
    write_scientific_json(folder/'deformable.json', snapshot['deformation'])
    if snapshot['ensemble'] is not None:
        write_scientific_json(folder/'ensemble_session.json', snapshot['ensemble'])
    fit = snapshot['deformation'].get('fit') or {}
    write_scientific_json(folder/'state.json', dict(annotation_signature=annotation_signature(annotations),
        search_export=export.name if export else None,
        accepted_count=len(result['accepted']) if result is not None else 0,
        search_status=result.get('stop_reason', 'complete') if result is not None else 'not_run',
        deformable_state='deformable.json', shape_fit_status=fit.get('status', 'not_run'),
        shape_compatible=fit.get('compatible'),
        compatible_shape_count=len((snapshot['deformation'].get('ensemble') or {}).get('accepted', []))))
    cache = folder/'images.npz'
    if not cache.exists():
        save_image_cache(cache, frame, snapshot['images'], snapshot['observations'])


def write_summary(event):
    """One row per requested time, including unfinished time steps."""
    event.output_directory.mkdir(parents=True, exist_ok=True)
    write_json(event.output_directory / 'event.json', event.manifest())
    path = event.output_directory / 'time_series.csv'
    temporary = path.with_name(path.name + '.pending')
    with temporary.open('w', newline='') as file:
        columns = list(CONE_PARAMETERS) if event.model == 'cone' else list(PARAMETERS)
        writer = csv.DictWriter(file, fieldnames=['time_utc'] + columns +
            ['accepted_count', 'search_status', 'search_export', 'shape_fit_status',
             'shape_compatible', 'compatible_shape_count', 'deformable_state', 'observations'])
        writer.writeheader()
        for frame in event.frames:
            folder = frame_folder(event, frame)
            row = dict(time_utc=utc_string(frame.time), accepted_count=0, search_status='not_fitted',
                       shape_fit_status='not_run',compatible_shape_count=0)
            if (folder / 'manual_fit.json').exists():
                saved_parameters = json.loads((folder / 'manual_fit.json').read_text())['parameters']
                row.update({key: saved_parameters[key] for key in columns})
                if (folder / 'state.json').exists():
                    state = json.loads((folder / 'state.json').read_text())
                    row.update({key: state[key] for key in ('accepted_count', 'search_status')})
                    row.update({key:state[key] for key in ('shape_fit_status','shape_compatible','compatible_shape_count') if key in state})
                    if state.get('deformable_state'):
                        row['deformable_state']=str(folder.relative_to(event.output_directory) / state['deformable_state'])
                    if state.get('search_export'):
                        row['search_export'] = str(folder.relative_to(event.output_directory) / state['search_export'])
                if (folder / 'observations.json').exists():
                    row['observations'] = json.dumps(json.loads((folder / 'observations.json').read_text()))
            writer.writerow(row)
    temporary.replace(path)
    remember_event(event)
