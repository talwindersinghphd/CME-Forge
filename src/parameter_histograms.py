"""GCS seed and joint-fit distributions, with continuous angular axes."""

from .shape_models import is_cone
from numbers import Integral, Real

import numpy as np
from matplotlib.ticker import MaxNLocator

from .outline_uncertainty import PARAMETERS

PANELS = (
    ('half_angle', 'Half angle', 'Degrees'),
    ('height', 'Apex height', 'RSun'),
    ('kappa', 'Aspect ratio', 'Dimensionless'),
    ('lat', 'Latitude', 'Degrees'),
    ('lon', 'Longitude', 'Degrees (unwrapped)'),
    ('tilt', 'Tilt', 'Degrees (unwrapped)'),
)


def _parameter_values(parameters, name):
    if not isinstance(parameters, dict) or any(key not in parameters for key in PARAMETERS):
        raise ValueError('{} must contain all six GCS parameters.'.format(name))
    if any(not isinstance(parameters[key], Real) or isinstance(parameters[key], (bool, np.bool_)) or
           not np.isfinite(parameters[key]) for key in PARAMETERS):
        raise ValueError('{} must contain six finite numeric GCS parameters.'.format(name))
    result = {key: float(parameters[key]) for key in PARAMETERS}
    if is_cone(parameters):
        result['model'] = 'cone'
    return result


def _anchor(seeds, reference):
    manual = reference is not None
    if manual:
        values = _parameter_values(reference, 'Original manual reference')
    elif seeds:
        values = _parameter_values(seeds[0]['parameters'], 'First original seed')
    else:
        values = {key: 0. for key in PARAMETERS}
    return values, manual


def _offsets(values, anchor):
    values = np.asarray(values, dtype=float).reshape((-1, len(PARAMETERS)))
    offsets = values-np.asarray([anchor[key] for key in PARAMETERS])
    for key, period in (('lon', 360.), ('tilt', 180.)):
        index = PARAMETERS.index(key)
        offsets[:, index] = (offsets[:, index]+period/2.) % period-period/2.
    return offsets


def _display_result(values, offsets, anchor, manual, kind, title, note, empty, counts):
    return dict(accepted=np.asarray(values, dtype=float).reshape((-1, len(PARAMETERS))),
        offsets=np.asarray(offsets, dtype=float).reshape((-1, len(PARAMETERS))),
        config=dict(reference=dict(anchor)), histogram_kind=kind,
        histogram_title=title, histogram_note=note,
        histogram_reference_label='original manual fit', show_reference=manual,
        empty_message=empty, histogram_counts=counts)


def seed_histogram_result(seeds, reference=None):
    """Original ensemble rows, independent of the current/browsed GUI shape.

    Stored search offsets are retained when the original manual reference is
    known. Without that reference, the first seed is only an angular display
    anchor; it is never drawn or labeled as a manual fit.
    """
    seeds = list(seeds)
    for seed in seeds:
        if not isinstance(seed, dict) or 'parameters' not in seed:
            raise ValueError('Every original seed needs its GCS parameters.')
    anchor, manual = _anchor(seeds, reference)
    values = [_parameter_values(seed['parameters'], 'Original seed') for seed in seeds]
    rows = np.asarray([[row[key] for key in PARAMETERS] for row in values], dtype=float).reshape((-1, len(PARAMETERS)))
    offsets = _offsets(rows, anchor)
    if manual:
        for index, seed in enumerate(seeds):
            if 'offsets' not in seed:
                continue
            raw = np.asarray(seed['offsets'])
            if (raw.shape != (len(PARAMETERS),) or raw.dtype.kind not in 'iuf' or
                    not np.isfinite(raw).all()):
                raise ValueError('Stored original seed offsets must contain six finite numbers.')
            offsets[index] = raw
    count = len(rows)
    note = 'Original uncertainty-search ensemble before deformation fitting. Proposal-dependent samples; not confidence intervals.'
    if not manual:
        note += ' Original manual reference unavailable; angles are centered on the first original seed for display only.'
    counts = dict(total=count, original=count, checked=0, passing=0,
                  cancelled=0, failed=0, pending=0, invalid=0)
    return _display_result(rows, offsets, anchor, manual, 'original',
        'GCS ensemble — {:,} members'.format(count), note,
        'No GCS ensemble is available yet. Run the uncertainty search first.', counts)


def joint_histogram_result(seeds, members, reference=None, running=False, stale=False):
    """Verified final member references, including explicitly labeled cancellations.

    Every final RMS-checked member is shown, whether inside or outside its RMS
    limits. Running best shapes and failed/unverified members are excluded.
    Invalid final parameter records are counted rather than silently plotted.
    """
    seeds = list(seeds)
    anchor, manual = _anchor(seeds, reference)
    total = len(seeds)
    by_id = {}
    for ordinal, row in enumerate(members):
        if not isinstance(row, dict):
            raise ValueError('Joint histogram members must be records.')
        index = row.get('member_id', ordinal)
        if (not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)) or
                not 0 <= index < total or index in by_id):
            raise ValueError('Joint histogram member IDs must be unique original-seed indices.')
        by_id[int(index)] = row
    rows, failed, invalid, cancelled, passing = [], 0, 0, 0, 0
    for index in sorted(by_id):
        row = by_id[index]
        status, verification = row.get('status'), row.get('verification')
        if status == 'failed':
            failed += 1
            continue
        if status not in ('finished', 'cancelled') or not isinstance(verification, dict):
            continue
        try:
            parameters = _parameter_values(row.get('parameters'), 'Joint-fit member')
        except ValueError:
            invalid += 1
            continue
        rows.append([parameters[key] for key in PARAMETERS])
        cancelled += int(status == 'cancelled')
        compatible = verification.get('compatible', row.get('compatible', False))
        passing += int(isinstance(compatible, (bool, np.bool_)) and compatible)
    minimize_only = any((row.get('verification') or {}).get('objective') == 'mean_squared_rms_rsun'
                        for row in by_id.values())
    checked = len(rows)
    pending = total-checked-failed-invalid
    counts = dict(total=total, checked=checked, passing=passing, cancelled=cancelled,
                  failed=failed, pending=pending, invalid=invalid)
    title = 'GCS ensemble after fitting — {:,}/{:,} checked members; {:,} pass RMS'.format(checked, total, passing)
    if minimize_only:
        title = 'GCS ensemble after fitting — {:,}/{:,} checked members'.format(checked, total)
    if running:
        title = 'GCS ensemble after fitting (fitting in progress) — ' + title.split(' — ', 1)[1]
    note = ('All checked fits shown, including those outside RMS limits. '
            '{} cancelled partial; {} failed; {} pending/unverified; {} invalid records excluded. '
            'Proposal-dependent fit results; not confidence intervals.').format(cancelled, failed, pending, invalid)
    if minimize_only:
        note = note.replace('All checked fits shown, including those outside RMS limits. ',
                            'All checked fits shown; the fitter minimizes RMS toward zero. ')
    if not manual:
        note += ' Original manual reference unavailable; angles are centered on the first original seed for display only.'
    if stale:
        note += ' Saved run: observations or RMS limits differ from the current inputs.'
    empty = ('No fitted GCS members have final RMS verification yet. Running best shapes are not included.\n'
             '{} failed; {} pending/unverified; {} invalid final records.').format(failed, pending, invalid)
    return _display_result(rows, _offsets(rows, anchor), anchor, manual,
                           'joint', title, note, empty, (dict(counts, minimize_only=True) if minimize_only else counts))


def comparison_histogram_result(seeds, members, reference=None, running=False,
                                stale=False, layout='overlay'):
    """Compare a joint run with all of that run's original GCS seeds.

    Both snapshots use the same angular branch, centered on the original manual
    reference when known, or otherwise on the first seed. Stored search offsets
    can contain extra full turns, so comparison offsets are always reconstructed
    from the raw parameters. Single-source displays retain their usual offsets.
    """
    if layout not in ('overlay', 'side_by_side'):
        raise ValueError('Histogram comparison layout must be overlay or side_by_side.')
    seeds = list(seeds)
    # Offsets have no role in a comparison. Do not modify the original records,
    # which may still be used for the original-only histogram or export.
    display_seeds = [{key: value for key, value in seed.items() if key != 'offsets'}
                     if isinstance(seed, dict) else seed for seed in seeds]
    original = seed_histogram_result(display_seeds, reference=reference)
    joint = joint_histogram_result(seeds, members, reference=reference,
                                   running=running, stale=stale)
    counts = dict(joint['histogram_counts'])
    counts['original'] = len(original['accepted'])
    title = ('GCS before vs after fitting\n{:,} original; {:,}/{:,} checked fitted; '
             '{:,} pass RMS').format(counts['original'], counts['checked'],
                                     counts['total'], counts['passing'])
    if counts.get('minimize_only'):
        title = 'GCS before vs after fitting\n{:,} original; {:,}/{:,} checked fitted'.format(
            counts['original'], counts['checked'], counts['total'])
    if running:
        title += ' (in progress)'
    note = ('All {:,} original uncertainty-search members are compared with {:,} '
            'final RMS-checked fitted members. Each distribution is normalized '
            'separately. ').format(counts['original'], counts['checked'])
    note += joint['histogram_note']
    return dict(histogram_kind='comparison', histogram_layout=layout,
                original=original, joint=joint,
                config=dict(reference=dict(original['config']['reference'])),
                show_reference=original['show_reference'],
                histogram_reference_label=original['histogram_reference_label'],
                histogram_counts=counts, histogram_title=title,
                histogram_note=note, running=bool(running), stale=bool(stale))


def _comparison_samples(result, key):
    values = np.asarray(result['accepted'], dtype=float)
    index = PARAMETERS.index(key)
    if key in ('lon', 'tilt'):
        return result['config']['reference'][key] + np.asarray(result['offsets'])[:, index]
    return values[:, index]


def _comparison_bins(original, joint, anchor):
    samples = np.concatenate((original, joint))
    if not len(samples):
        width = max(abs(float(anchor)) * .01, .001)
        return np.asarray([anchor-width, anchor+width])
    if np.ptp(samples) == 0:
        center = float(samples[0])
        width = max(abs(center) * .01, .001)
        return np.asarray([center-width, center+width])
    bins = min(40, max(5, int(np.ceil(np.sqrt(len(samples))))))
    return np.histogram_bin_edges(samples, bins=bins)


def _comparison_state(figure, layout, panels=PANELS):
    state = getattr(figure, '_parameter_histogram_state', None)
    expected_axes = len(panels) * (2 if layout == 'side_by_side' else 1)
    if (state is not None and state.get('kind') == 'comparison' and
            state.get('layout') == layout and state.get('panels') == panels and len(figure.axes) == expected_axes and
            all(axis in figure.axes for axis in state['axes'])):
        return state
    figure.clear()
    figure.set_constrained_layout(True)
    if layout == 'side_by_side':
        columns = 2 if len(panels) <= 3 else 4
    else:
        columns = 2 if len(panels) == 4 else 3
    rows = int(np.ceil(expected_axes/columns))
    axes = [figure.add_subplot(rows, columns, index+1) for index in range(expected_axes)]
    if layout == 'side_by_side':
        for original_axis, joint_axis in zip(axes[::2], axes[1::2]):
            joint_axis.sharex(original_axis)
            joint_axis.sharey(original_axis)
    state = dict(kind='comparison', layout=layout, panels=panels, axes=axes,
                 bars=[[None, None] for _ in panels], reference_lines=[], empty_messages=[])
    for axis in axes:
        state['reference_lines'].append(axis.axvline(0, color='#c74936', linestyle='--', linewidth=1.5))
        state['empty_messages'].append(axis.text(.5, .5, '', transform=axis.transAxes,
                                                ha='center', va='center', wrap=True,
                                                fontsize=9, color='.4'))
        axis.set_ylabel('Fraction')
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=3))
        axis.ticklabel_format(axis='x', style='plain', useOffset=False)
        axis.tick_params(labelsize=8 if layout == 'side_by_side' else 9)
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    figure._parameter_histogram_state = state
    return state


def _draw_comparison_histograms(figure, result):
    layout = result['histogram_layout']
    if layout not in ('overlay', 'side_by_side'):
        raise ValueError('Histogram comparison layout must be overlay or side_by_side.')
    state = _comparison_state(figure, layout)
    reference = result['config']['reference']
    show_reference = result['show_reference']
    subtitle = ('Dashed red line: '+result['histogram_reference_label'] if show_reference else
                'Original manual reference unavailable; common angular display anchor only')
    figure.suptitle(result['histogram_title']+'\n'+subtitle, fontsize=12)
    sources = (result['original'], result['joint'])
    colors = ('forestgreen', '#377eb8')
    names = ('Starting GCS', 'GCS after fitting')
    totals = [len(source['accepted']) for source in sources]
    for panel, (key, title, unit) in enumerate(PANELS):
        samples = [_comparison_samples(source, key) for source in sources]
        edges = _comparison_bins(samples[0], samples[1], reference[key])
        fractions = [np.histogram(values, bins=edges)[0] / float(total) if total else
                     np.zeros(len(edges)-1) for values, total in zip(samples, totals)]
        panel_axes = state['axes'][2*panel:2*panel+2] if layout == 'side_by_side' else [state['axes'][panel]]
        for population, (color, name, total) in enumerate(zip(colors, names, totals)):
            axis = panel_axes[population] if layout == 'side_by_side' else panel_axes[0]
            bars = state['bars'][panel][population]
            label = '{} (n={:,})'.format(name, total)
            if bars is None or len(bars) != len(edges)-1:
                if bars is not None:
                    bars.remove()
                bars = axis.bar(edges[:-1], fractions[population], width=np.diff(edges),
                                align='edge', color=color, edgecolor=color,
                                linewidth=.8, alpha=.4, label=label)
                state['bars'][panel][population] = bars
            else:
                bars.set_label(label)
                for bar, left, width, fraction in zip(bars, edges[:-1], np.diff(edges), fractions[population]):
                    bar.set_x(left)
                    bar.set_width(width)
                    bar.set_height(fraction)
            if layout == 'side_by_side':
                axis.set_title('{}\n{} (n={:,})'.format(title, name, total), fontsize=10)
        if layout == 'overlay':
            panel_axes[0].set_title(title, fontsize=11)
            panel_axes[0].legend(handles=state['bars'][panel], fontsize=8, loc='best')
        xmin, xmax = float(edges[0]), float(edges[-1])
        if show_reference:
            xmin, xmax = min(xmin, reference[key]), max(xmax, reference[key])
        padding = .03*(xmax-xmin)
        ymax = max(float(np.max(population)) for population in fractions)
        for local, axis in enumerate(panel_axes):
            axis_index = 2*panel+local if layout == 'side_by_side' else panel
            axis.set_xlabel(unit)
            axis.set_xlim(xmin-padding, xmax+padding)
            axis.set_ylim(0, 1.1*ymax if ymax else 1.)
            line = state['reference_lines'][axis_index]
            line.set_xdata([reference[key], reference[key]])
            line.set_visible(show_reference)
            if layout == 'side_by_side':
                message = ('No original members' if local == 0 else
                           'No final RMS-checked\nfitted GCS members yet') if not totals[local] else ''
            elif not any(totals):
                message = 'No original or final RMS-checked\nfitted GCS members yet'
            elif not totals[0]:
                message = 'No original members'
            elif not totals[1]:
                message = 'No final RMS-checked\nfitted GCS members yet'
            else:
                message = ''
            state['empty_messages'][axis_index].set_text(message)


def draw_parameter_histograms(figure, result=None):
    if result is not None and is_cone(result.get('config', {}).get('reference', {})):
        from .cone_gui import draw_cone_histograms
        return draw_cone_histograms(figure, result)
    """Plot a source-specific display payload or an unchanged legacy search."""
    if result is not None and result.get('histogram_kind') == 'comparison':
        _draw_comparison_histograms(figure, result)
        return
    if result is None or len(result['accepted']) == 0:
        figure.clear()
        figure._parameter_histogram_state = None
        figure.set_constrained_layout(True)
        message = ('Run uncertainty search to see accepted parameter histograms.' if result is None else
                   'Search running — waiting for the first accepted fit.' if result.get('running', False) else
                   'No fits were accepted. There are no parameter histograms to display.')
        if result is not None:
            message = result.get('empty_message', message)
            if result.get('histogram_title'):
                figure.suptitle(result['histogram_title'], fontsize=13)
        figure.text(.5, .5, message, ha='center', va='center', wrap=True, fontsize=12)
        return

    state = getattr(figure, '_parameter_histogram_state', None)
    if (state is None or state.get('kind') == 'comparison' or len(figure.axes) != len(PANELS) or
            any(axis not in figure.axes for axis in state['axes'])):
        figure.clear()
        figure.set_constrained_layout(True)
        axes = figure.subplots(2, 3).ravel()
        state = dict(axes=axes, bars=[None] * len(PANELS), reference_lines=[])
        for axis, (key, title, unit) in zip(axes, PANELS):
            state['reference_lines'].append(axis.axvline(0, color='#c74936', linestyle='--', linewidth=1.5))
            axis.set_title(title, fontsize=11)
            axis.set_xlabel(unit)
            axis.set_ylabel('Fraction')
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3))
            axis.ticklabel_format(axis='x', style='plain', useOffset=False)
            axis.tick_params(labelsize=9)
            axis.grid(axis='y', alpha=.2)
            axis.set_axisbelow(True)
        figure._parameter_histogram_state = state

    values = np.asarray(result['accepted'])
    offsets = np.asarray(result['offsets'])
    reference = result['config']['reference']
    count = len(values)
    partial = result.get('cancelled', False) or result.get('stop_reason') == 'proposal_limit'
    title = ('Search running — {:,} accepted fits so far'.format(count) if result.get('running', False) else
             '{}All {:,} accepted fits'.format('Partial search — ' if partial else '', count))
    title = result.get('histogram_title', title)
    show_reference = result.get('show_reference', True)
    reference_label = result.get('histogram_reference_label', 'manual fit')
    subtitle = 'Dashed red line: '+reference_label if show_reference else 'Original manual reference unavailable'
    figure.suptitle(title + '\n' + subtitle, fontsize=13)
    color = 'forestgreen' if result.get('histogram_kind') == 'original' else '#377eb8'
    for panel, (axis, (key, _, _)) in enumerate(zip(state['axes'], PANELS)):
        index = PARAMETERS.index(key)
        # Match the exported summary: avoid splitting a narrow distribution
        # across the equivalent 0/360 longitude or -90/90 tilt boundaries.
        samples = reference[key] + offsets[:, index] if key in ('lon', 'tilt') else values[:, index]
        bins = min(40, max(5, int(np.ceil(np.sqrt(count)))))
        limits = None
        if np.ptp(samples) == 0:
            width = max(abs(float(samples[0])) * .01, .001)
            limits = (samples[0] - width, samples[0] + width)
            bins = 1
        counts, edges = np.histogram(samples, bins=bins, range=limits)
        fractions = counts / float(count)
        bars = state['bars'][panel]
        if bars is None or len(bars) != bins:
            if bars is not None:
                bars.remove()
            bars = axis.bar(edges[:-1], fractions, width=np.diff(edges), align='edge',
                            color=color, edgecolor='white', linewidth=.5)
            state['bars'][panel] = bars
        else:
            for bar, left, width, fraction in zip(bars, edges[:-1], np.diff(edges), fractions):
                bar.set_x(left)
                bar.set_width(width)
                bar.set_height(fraction)
                bar.set_facecolor(color)
        state['reference_lines'][panel].set_xdata([reference[key], reference[key]])
        state['reference_lines'][panel].set_visible(show_reference)
        axis.relim(visible_only=True)
        axis.autoscale_view()
