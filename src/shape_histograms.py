"""Definitions and plots for measured original/deformed CME properties."""
import numpy as np
from matplotlib.ticker import FuncFormatter

from .parameter_histograms import _comparison_bins, _comparison_state

PANELS = (
    ('latitude', 'Bulk latitude', 'Degrees'),
    ('longitude', 'Bulk longitude', 'Degrees (unwrapped)'),
    ('leading_height', 'Leading height', r'$R_\odot$'),
    ('tilt', 'Shape tilt', 'Degrees (unwrapped)'),
    ('angular_width', 'Full angular width', 'Degrees'),
)

COMMON_HELP = ('The bulk direction and tilt use the filled volume above one solar radius, with physical volume weights. '
               'Values are numerical measurements of each saved shape. Green shows original GCS volumes and orange '
               'shows final checked deformed members, including checked shapes retained after cancellation. '
               'The manual Seed is excluded when an ensemble is present. Each histogram is normalized separately. '
               'Longitude and tilt use a shared unwrapped angular branch.\n\n')
HELP = ('Bulk latitude and longitude point from Sun center toward the volume centroid. '
        'Leading height is the numerically refined greatest heliocentric surface radius.\n\n'
        'Shape tilt is the major transverse-axis angle from increasing Stonyhurst longitude toward solar north, '
        'with a 180-degree period. An undeformed GCS has its usual GCS tilt.\n\n'
        'Full angular width is the difference between the largest and smallest outer-boundary angles in the '
        'plane containing the bulk direction and tilt axis. The two boundaries can extend unequally about '
        'the bulk direction. The surface portion above one solar radius is used. For a full classic GCS envelope '
        'this equals 2*(alpha + arcsin(kappa)), where alpha is the GCS half-angle. Tube thickness contributes '
        'to this width. Both populations use the same definition.\n\n'
        'Tilt and its directional angular width are omitted when the transverse covariance eigenvalues differ '
        'by less than 5% of the larger value. At a heliographic pole, longitude and tilt are undefined. '
        'Each legend reports the valid sample count.')


def _samples(records, key):
    return np.asarray([row[key] for row in records if row.get(key) is not None and
                       np.isfinite(row[key])], dtype=float)


def draw_shape_histograms(figure, original, deformed, layout='overlay', pending=0, model=None):
    cone = model == 'cone' or any(row.get('model') == 'cone' for row in original+deformed)
    panels = tuple(panel for panel in PANELS if not cone or panel[0] != 'tilt')
    state = _comparison_state(figure, layout, panels)
    reference_name = 'Original cone' if cone else 'Original GCS'
    figure.suptitle('Bulk shape parameters\n'+reference_name+' and deformed CME', fontsize=12)
    sources = (original, deformed)
    colors, names = ('forestgreen', '#ed8b37'), (reference_name, 'Deformed CME')
    for panel, (key, heading, unit) in enumerate(panels):
        samples = [_samples(source, key) for source in sources]
        period = {'tilt': 180., 'longitude': 360.}.get(key)
        if period is not None:
            anchor = next((float(values[0]) for values in samples if len(values)), 0.)
            samples = [anchor+(values-anchor+period/2) % period-period/2 for values in samples]
        combined = np.concatenate(samples)
        if len(combined) and np.ptp(combined) < 1e-8*max(1., abs(float(np.mean(combined)))):
            center = float(np.mean(combined))
            width = max(abs(center)*.01, .001)
            edges = np.array([center-width, center+width])
        else:
            edges = _comparison_bins(samples[0], samples[1], 0.)
        fractions = [np.histogram(values, bins=edges)[0]/float(len(values)) if len(values) else
                     np.zeros(len(edges)-1) for values in samples]
        axes = state['axes'][2*panel:2*panel+2] if layout == 'side_by_side' else [state['axes'][panel]]
        for population, (color, name) in enumerate(zip(colors, names)):
            axis = axes[population] if layout == 'side_by_side' else axes[0]
            label = '{} (n={:,})'.format(name, len(samples[population]))
            bars = state['bars'][panel][population]
            if bars is None or len(bars) != len(edges)-1:
                if bars is not None:
                    bars.remove()
                bars = axis.bar(edges[:-1], fractions[population], width=np.diff(edges), align='edge',
                                color=color, edgecolor=color, alpha=.45, linewidth=.8, label=label)
                state['bars'][panel][population] = bars
            else:
                bars.set_label(label)
                for bar, left, width, fraction in zip(bars, edges[:-1], np.diff(edges), fractions[population]):
                    bar.set_x(left)
                    bar.set_width(width)
                    bar.set_height(fraction)
            if layout == 'side_by_side':
                axis.set_title(heading+'\n'+label, fontsize=10)
        if layout == 'overlay':
            axes[0].set_title(heading, fontsize=11)
            axes[0].legend(handles=state['bars'][panel], fontsize=8, loc='best')
        padding = .03*(edges[-1]-edges[0])
        ymax = max(float(np.max(values)) for values in fractions)
        for local, axis in enumerate(axes):
            index = 2*panel+local if layout == 'side_by_side' else panel
            axis.set_xlabel(unit)
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, position: '{:.5g}'.format(value)))
            axis.set_xlim(edges[0]-padding, edges[-1]+padding)
            axis.set_ylim(0, 1.1*ymax if ymax else 1.)
            state['reference_lines'][index].set_visible(False)
            values = samples[local] if layout == 'side_by_side' else np.concatenate(samples)
            message = ''
            if not len(values):
                message = 'Measuring shapes…' if pending else 'No defined measurements'
            state['empty_messages'][index].set_text(message)
