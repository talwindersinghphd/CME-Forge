"""Consistent physical scaling and tick spacing for CME volume views."""
from matplotlib.ticker import MaxNLocator, MultipleLocator


def set_equal_3d_scale(axes):
    """Give X/Y/Z equal length per data unit and the same major-tick interval."""
    limits = (axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d())
    spans = [abs(high-low) for low, high in limits]
    axes.set_box_aspect(spans)
    ticks = MaxNLocator(nbins=5).tick_values(0., max(spans))
    spacing = ticks[1]-ticks[0]
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.set_major_locator(MultipleLocator(spacing))
