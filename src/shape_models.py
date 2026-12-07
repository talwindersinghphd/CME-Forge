"""Reference-model policy shared by the GUI, workers and saved shapes.

Cone geometry is an independent implementation of the Bernoulli-lemniscate
equation used in NOAA's public PyCAT prototype (cat-proto.js, f4169a0).
The existing six-column worker arrays are retained for compatibility: the
axisymmetric cone fixes tilt and kappa to zero and varies only four columns.
The explicit model tag travels with every parameter dictionary; it is never
inferred from kappa and never substituted for a GCS shape.
"""
import math
from numbers import Real

MODEL_KINDS = ('gcs', 'cone')
PARAMETER_COLUMNS = ('lat', 'lon', 'tilt', 'height', 'half_angle', 'kappa')
CONE_PARAMETERS = ('lat', 'lon', 'height', 'half_angle')
CONE_POLICY = 'swpc_pycat_bernoulli_lemniscate_v1'
CONE_SOURCE = 'https://github.com/NOAA-SWPC/pycat-ui/blob/f4169a00b509bc7378b97fc849f81973010c53dc/cat-proto.js'


def model_kind(parameters):
    return parameters.get('model', 'gcs')


def is_cone(parameters):
    return model_kind(parameters) == 'cone'


def model_label(parameters):
    return 'Cone' if is_cone(parameters) else 'GCS'


def default_parameters(kind='gcs'):
    result = dict(lat=0., lon=0., tilt=0., height=10., half_angle=25., kappa=.25)
    if kind == 'cone':
        result.update(model='cone', tilt=0., kappa=0., half_angle=35.)
    elif kind != 'gcs':
        raise ValueError('Choose GCS or cone mode.')
    return result


def copy_parameters(parameters):
    return {key: (value if key == 'model' else float(value)) for key, value in parameters.items()}


def row_parameters(values, reference):
    result = dict(zip(PARAMETER_COLUMNS, map(float, values)))
    if is_cone(reference):
        result.update(model='cone', tilt=0., kappa=0.)
    return result


def public_parameters(parameters):
    keys = CONE_PARAMETERS if is_cone(parameters) else PARAMETER_COLUMNS
    return {key: float(parameters[key]) for key in keys}


def cone_parameters(parameters):
    """Canonicalize a four-parameter cone or its six-column worker equivalent."""
    if not isinstance(parameters, dict):
        raise ValueError('Provide the cone latitude, longitude, axial height and half opening angle.')
    if parameters.get('model', 'cone') != 'cone':
        raise ValueError('Cone parameters have the wrong model tag.')
    required = set(CONE_PARAMETERS)
    if not required <= set(parameters) or set(parameters)-required-{'model', 'tilt', 'kappa'}:
        raise ValueError('A cone needs lat, lon, height and half_angle (degrees).')
    for key in required | ({'tilt', 'kappa'} & set(parameters)):
        value = parameters[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError('Cone parameters must be finite numbers.')
    if any(parameters.get(key, 0) != 0 for key in ('tilt', 'kappa')):
        raise ValueError('An axisymmetric cone has no GCS tilt or kappa; these compatibility columns must be zero.')
    p = {key: float(parameters[key]) for key in CONE_PARAMETERS}
    if not (-90 <= p['lat'] <= 90 and p['height'] > 0 and 0 < p['half_angle'] < 90):
        raise ValueError('Cone mode requires |latitude| <= 90, height > 0 and 0 < half opening angle < 90 degrees.')
    return dict(p, model='cone', tilt=0., kappa=0.)


def reference_scale(parameters):
    """Side scale of the certified map box; wide cones must fit inside it too."""
    height = parameters['height']
    if not is_cone(parameters):
        return height
    # max radius of the unit Bernoulli profile is 1/(2 sqrt(2)).
    return height * max(1., math.tan(math.radians(parameters['half_angle']))/(2*math.sqrt(2)))


def cone_radius_fraction(p):
    import numpy as np
    p = np.asarray(p, dtype=float)
    p2 = np.clip(p, 0., 1.)**2
    # Positive root of beta^2 + (1+2p^2) beta + p^2(p^2-1)=0.
    # This rationalized form avoids cancellation at the root and axial tip.
    beta = 2*p2*(1-p2)/(np.sqrt(1+8*p2)+1+2*p2)
    return np.sqrt(np.maximum(0., beta))


def cone_mesh(parameters, straight=10, front=24, circle=48):
    import numpy as np
    p = cone_parameters(parameters)
    rows = 2*(straight+front)-3
    t = np.linspace(0, np.pi/2, rows)
    axial = np.sin(t)
    radius = p['height']*np.tan(np.deg2rad(p['half_angle']))*cone_radius_fraction(axial)
    angle = np.linspace(0, 2*np.pi, circle)
    points = np.empty((rows, circle, 3))
    points[:, :, 0] = radius[:, None]*np.sin(angle)
    points[:, :, 1] = radius[:, None]*np.cos(angle)
    points[:, :, 2] = p['height']*axial[:, None]
    points[0] = 0.
    points[-1] = [0., 0., p['height']]
    return points.reshape(-1, 3)


class ConeSections:
    """Circular sections for volume quadrature and surface extrema.

    The length-like coordinate v=2*H*t/pi makes the tip smooth in the sampling
    parameter. It is deliberately not axis arclength; normal=dz/dv supplies
    the exact volume metric. No magnetic prescription uses these sections.
    """
    def __init__(self, parameters):
        p = cone_parameters(parameters)
        self.length = p['height']
        self.join_length = 0.
        self.slope = math.tan(math.radians(p['half_angle']))

    def geometry(self, v):
        import numpy as np
        v = np.atleast_1d(np.asarray(v, dtype=float))
        if not np.isfinite(v).all() or np.any(v < 0) or np.any(v > self.length):
            raise ValueError('Cone section coordinate is outside its reference volume.')
        t = np.pi*v/(2*self.length)
        p = np.sin(t)
        radius = cone_radius_fraction(p)
        # d(beta)/dp = p*(-2+4/sqrt(1+8p^2)).
        beta_p = p*(-2+4/np.sqrt(1+8*p*p))
        derivative = np.divide(beta_p*np.cos(t), 2*radius,
                               out=np.ones_like(p), where=radius > 1e-10)
        derivative = np.where(p > 1-1e-12, -1/np.sqrt(3), derivative)
        normal = np.maximum(0., np.pi/2*np.cos(t))
        n = len(v)
        center = np.column_stack([np.zeros(n), np.zeros(n), self.length*p])
        e = np.broadcast_to([0.,-1.,0.], (n,3))
        f = np.broadcast_to([0.,0.,1.], (n,3))
        return dict(center=center, tangent=normal[:,None]*f, e=e, f=f,
                    radius=self.length*self.slope*radius,
                    radius_s=self.slope*np.pi/2*derivative,
                    normal=normal, drift=np.zeros(n), rotation=np.zeros(n))


def configure_mode_labels(gui):
    """Name the shared workspace for its selected, immutable event model."""
    if not is_cone(gui.get_params_dict()):
        return
    from PyQt5 import QtWidgets
    from .cone_gui import configure_cone_workspace
    configure_cone_workspace(gui)
    for widget in gui.findChildren(QtWidgets.QWidget):
        for getter, setter in (('text', 'setText'), ('toolTip', 'setToolTip'),
                               ('title', 'setTitle'), ('windowTitle', 'setWindowTitle')):
            if not callable(getattr(widget, getter, None)) or not callable(getattr(widget, setter, None)):
                continue
            value = getattr(widget, getter)()
            if isinstance(value, str) and 'GCS' in value:
                getattr(widget, setter)(value.replace('GCS', 'cone').replace('six parameters', 'four parameters'))
    from .utils.info_label import InfoButton
    for info in gui.findChildren(InfoButton):
        info.set_explanation(info.explanation.replace('GCS', 'cone').replace('six parameters', 'four parameters'))
    for action in gui.findChildren(QtWidgets.QAction):
        action.setText(action.text().replace('GCS', 'cone'))
        action.setToolTip(action.toolTip().replace('GCS', 'cone').replace('six parameters', 'four parameters'))
