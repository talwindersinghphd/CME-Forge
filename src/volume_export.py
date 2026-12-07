"""Geometry and magnetic exports from frozen member snapshots, without GUI state."""

from .shape_models import is_cone
from pathlib import Path

from .deformation import Deformation
from .shape_io import export_shape, normalize_epoch, write_json

EXPORT_FORMAT = 'gcs-volume-export-v1'


def export_records(folder, records, date, *, include_shapes=True, include_magnetic=False,
                   magnetic_inputs=None, member_folders=True, cancelled=None, progress=None):
    """Write the requested products, recording completed and interrupted members.

    Magnetic files contain the full field prescription and traced field-line
    arrays/VTK for each member, regardless of which field is displayed in the GUI.
    """
    if not include_shapes and not include_magnetic:
        raise ValueError('Choose shapes, magnetic fields, or both.')
    records = list(records)
    if include_magnetic and any(is_cone(record['parameters']) for record in records):
        raise ValueError('Cone mode exports shapes only; magnetic fields are unavailable.')
    inputs = None
    if include_magnetic:
        from .magnetic_field import MagneticInputs
        if magnetic_inputs is None:
            raise ValueError('Set magnetic values in Event setup before exporting magnetic fields.')
        inputs = MagneticInputs.from_dict(magnetic_inputs)
    folder, date, records = Path(folder), normalize_epoch(date), list(records)
    report = dict(format=EXPORT_FORMAT, epoch_utc=date, status='exporting',
                  includes=dict(shapes=include_shapes, magnetic_fields=include_magnetic),
                  total_members=len(records), completed_members=0, members=[])
    report_path = folder/'export_summary.json'
    write_json(report_path, report)
    stopped = lambda: cancelled is not None and cancelled.is_set()
    try:
        for ordinal, record in enumerate(records):
            if stopped():
                break
            index = record.get('member_id', ordinal)
            number = record.get('member_number', index+1)
            destination = folder/('member_{:04d}'.format(number)) if member_folders else folder
            entry = dict(member_id=index, member_number=number, status='exporting', files={})
            report['members'].append(entry)
            if progress is not None:
                progress(dict(completed=report['completed_members'], total=len(records), member_id=index))
            deformation = record['deformation']
            if not isinstance(deformation, Deformation):
                deformation = Deformation.from_dict(deformation)
            if include_shapes:
                path = export_shape(destination, record['parameters'], deformation, date,
                    provenance=record.get('provenance'), fit=record.get('fit'), ensemble=record.get('ensemble'))
                entry['files']['shape'] = str(path.relative_to(folder))
            if include_magnetic and not stopped():
                from .magnetic_field import MagneticField, export_magnetic
                model = MagneticField(record['parameters'], deformation, inputs)
                preview = model.preview(cancelled)
                if preview is not None and not stopped():
                    path = export_magnetic(destination, model, preview, date)
                    entry['files']['magnetic_field'] = str(path.relative_to(folder))
            complete = ((not include_shapes or 'shape' in entry['files']) and
                        (not include_magnetic or 'magnetic_field' in entry['files']))
            entry['status'] = 'completed' if complete else 'cancelled'
            report['completed_members'] += int(complete)
            write_json(report_path, report)
            if progress is not None:
                progress(dict(completed=report['completed_members'], total=len(records), member_id=index))
        report['status'] = 'completed' if report['completed_members'] == len(records) else 'cancelled'
    except Exception as error:
        report['status'], report['error'] = 'failed', str(error)
        if report['members']:
            report['members'][-1]['status'] = 'failed'
        write_json(report_path, report)
        raise
    write_json(report_path, report)
    return report
