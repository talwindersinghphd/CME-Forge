"""Cone-specific presentation of the shared GCS/cone workspace."""
from PyQt5 import QtWidgets


class ReferenceLabel(QtWidgets.QLabel):
    """Keep changing progress text consistent with its event's model."""
    def __init__(self, text, cone=False):
        self.cone = cone
        super().__init__()
        self.setText(text)

    def setText(self, text):
        super().setText(text.replace('GCS', 'cone') if self.cone else text)


def configure_cone_workspace(gui):
    panel = gui._uncertainty
    panel._history_available = False
    panel.historical_scales = {}
    panel.sampling.setCurrentIndex(panel.sampling.findData('uniform'))
    panel.sampling.model().item(0).setEnabled(False)
    panel.sampling.hide()
    panel._set_mixture(100)
    scales = dict(lat=5., lon=10., tilt=0., height=.6, half_angle=5., kappa=0.)
    panel.default_scales = scales.copy()
    panel.default_scale_sources = {key: 'Exploratory cone search range; not a measured uncertainty' for key in scales}
    for key, control in panel.scales.items():
        control.setValue(scales[key])
        panel.historical_labels[key].hide()
    ranges = panel._range_grid
    for i in range(ranges.count()):
        item = ranges.itemAt(i)
        row, column, _, _ = ranges.getItemPosition(i)
        if column == 2 or row in (3, 6):
            if item.widget() is not None:
                item.widget().hide()
    for control in (panel.guided_fraction, panel.broad_fraction):
        control.hide()
        parent_layout = control.parentWidget().layout()
        if isinstance(parent_layout, QtWidgets.QFormLayout):
            label = parent_layout.labelForField(control)
            if label is not None:
                label.hide()
    panel.update_scale_sources()
    gui._s_half_angle.setToolTip('Half opening angle ψ of the SWPC/PyCAT lemniscate at its Sun-center root. The full opening is 2ψ. The rounded front follows the Bernoulli-lemniscate profile.')
    gui._s_height.setToolTip('Distance from Sun center to the axial tip, in solar radii. Very wide cones can extend farther radially away from their axis. The bulk histogram measures the greatest surface radius separately.')
    gui._s_kappa.hide()
    gui._s_tilt.hide()
    gui._view_controls.sync_context()


def draw_cone_histograms(figure, result):
    import numpy as np
    from .outline_uncertainty import PARAMETERS
    figure.clear()
    figure._parameter_histogram_state = None
    figure._parameter_comparison_state = None
    figure.set_constrained_layout(True)
    values = np.asarray(result['accepted'])
    reference = result['config']['reference']
    if not len(values):
        figure.text(.5,.5,'Run the cone ensemble search to see accepted parameters.',ha='center',va='center')
        return
    panels = (('lat','Latitude','Degrees',1.), ('lon','Longitude','Degrees (unwrapped)',1.),
              ('height','Axial height',r'$R_\odot$',1.), ('half_angle','Full opening angle','Degrees',2.))
    for axis,(key,label,unit,factor) in zip(figure.subplots(2,2).flat,panels):
        column=PARAMETERS.index(key)
        samples=values[:,column]
        if key=='lon':
            samples=reference[key]+(samples-reference[key]+180)%360-180
        samples=samples*factor
        count=min(40,max(5,int(np.ceil(np.sqrt(len(samples))))))
        limits=None
        if np.ptp(samples)==0:
            span=max(.001,abs(float(samples[0]))*.01)
            limits=(samples[0]-span,samples[0]+span)
            count=1
        axis.hist(samples,bins=count,range=limits,weights=np.ones(len(samples))/len(samples),
                  color='forestgreen',edgecolor='white')
        if result.get('show_reference',True):
            axis.axvline(reference[key]*factor,color='firebrick',ls='--',lw=1.2,label='Manual cone')
            axis.legend(fontsize=8)
        axis.set(title=label,xlabel=unit,ylabel='Fraction')
        axis.ticklabel_format(axis='x',style='plain',useOffset=False)
        axis.grid(axis='y',alpha=.2)
    figure.suptitle('Cone ensemble — {:,} members'.format(len(values)),fontsize=13)
