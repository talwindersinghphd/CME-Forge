"""Flux-preserving fields with selectable front winding in the GCS volume.

The reference construction extends the solenoidal uniform-twist torus field of
Vandas & Romashets (2017), A&A 608 A118, doi:10.1051/0004-6361/201731412.
Its flux-surface radial motion is essential when the GCS section radius varies.
The fitted Bernstein map is applied by B(F(q)) = DF(q) B_ref(q) / det(DF(q)).
This is an initial-condition prescription, not a force-free equilibrium solver.
Lengths are Rsun, fields gauss, fluxes Mx. No observational magnetic inference.
"""

from .shape_models import is_cone
from dataclasses import dataclass
from pathlib import Path
from numbers import Real

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .deformation import Deformation, SOLAR_RADIUS_CM, native_to_hgs, validate_gcs
from .shape_io import normalize_epoch, write_json

FIELD_FORMAT = 'gcs-deformable-magnetic-field-v1'
from .magnetic_config import INPUT_FORMAT, DEFAULT_WINDING_RATIO, validate_winding_ratio
MODEL = 'constant_turn_reference_with_piola_deformation'
VARIABLE_FIELD_FORMAT = 'gcs-deformable-magnetic-field-v2'
VARIABLE_MODEL = 'front_weighted_reference_with_piola_deformation'


@dataclass(frozen=True)
class MagneticInputs:
    poloidal_flux_mx: float
    toroidal_flux_mx: float
    helicity_sign: int = 1
    axial_polarity: int = 1
    front_winding_ratio: float = DEFAULT_WINDING_RATIO

    def __post_init__(self):
        for name in ['poloidal_flux_mx', 'toroidal_flux_mx']:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError('Magnetic fluxes must be finite numbers in Mx.')
        if self.poloidal_flux_mx < 0 or self.toroidal_flux_mx <= 0:
            raise ValueError('Use poloidal flux >= 0 and toroidal flux > 0.')
        for value in [self.helicity_sign, self.axial_polarity]:
            if isinstance(value, bool) or value not in (-1, 1):
                raise ValueError('Handedness and axial polarity must be +1 or -1.')
        validate_winding_ratio(self.front_winding_ratio)

    def to_dict(self):
        return dict(poloidal_flux_mx=float(self.poloidal_flux_mx),
                    toroidal_flux_mx=float(self.toroidal_flux_mx),
                    helicity_sign=int(self.helicity_sign), axial_polarity=int(self.axial_polarity),
                    front_winding_ratio=float(self.front_winding_ratio))

    @classmethod
    def from_dict(cls, data):
        values = {key: data[key] for key in
            ['poloidal_flux_mx', 'toroidal_flux_mx', 'helicity_sign', 'axial_polarity']}
        values['front_winding_ratio'] = data.get('front_winding_ratio', DEFAULT_WINDING_RATIO)
        return cls(**values)


class ReferenceTube:
    """Original GCS circular sections; the outline is never smoothed or resized.

    s increases from the native negative-Y leg, over the apex, to positive Y.
    The section basis (e, g) has e x g along the increasing-s section normal.
    Both roots at the Sun center are singular and excluded from field sampling.
    """
    def __init__(self, parameters):
        if is_cone(parameters):
            raise ValueError('Cone mode is shape-only and has no magnetic-field prescription.')
        validate_gcs(parameters)
        self.parameters = dict(parameters)
        self.alpha = np.deg2rad(parameters['half_angle'])
        self.kappa = parameters['kappa']
        self.denominator = 1-self.kappa**2
        self.b = parameters['height']*(1-self.kappa)/(1+np.sin(self.alpha))
        self.rho = self.b*np.sin(self.alpha)
        self.join_length = self.b*np.cos(self.alpha)
        self.cone_slope = self.kappa/np.sqrt(self.denominator)
        self.front_end = np.pi/2+self.alpha
        phi = np.linspace(-self.front_end, self.front_end, 4097)
        q, qp, a = self.front_values(phi)
        self._length_integral = CubicSpline(phi, np.hypot(q, qp)).antiderivative()
        self._length_origin = float(self._length_integral(phi[0]))
        distance = self._length_integral(phi)-self._length_origin
        self.front_length = float(distance[-1])
        self.length = 2*self.join_length+self.front_length
        self._phi = PchipInterpolator(distance, phi)

    def front_values(self, phi):
        co, si = np.cos(phi), np.sin(phi)
        q = (self.rho+self.b*self.kappa**2*co)/self.denominator
        qp = -self.b*self.kappa**2*si/self.denominator
        a = self.kappa/self.denominator*np.hypot(
            self.rho+self.b*co, self.b*np.sqrt(self.denominator)*si)
        return q, qp, a

    def geometry(self, s):
        s = np.atleast_1d(np.asarray(s, dtype=float))
        if not np.isfinite(s).all() or np.any(s < 0) or np.any(s > self.length):
            raise ValueError('Tube arclength is outside the reference rope.')
        n = len(s)
        center, tangent, e, f = [np.zeros((n, 3)) for _ in range(4)]
        radius, radius_s, normal, drift, rotation = [np.zeros(n) for _ in range(5)]
        lower = s < self.join_length
        upper = s > self.join_length+self.front_length
        front = ~(lower | upper)
        ca, sa = np.cos(self.alpha), np.sin(self.alpha)
        for mask, side in [(lower, -1), (upper, 1)]:
            l = s[mask] if side == -1 else self.length-s[mask]
            center[mask] = np.column_stack([np.zeros(len(l)), side*l*sa, l*ca])
            e[mask] = [0, side*ca, -sa]
            f[mask] = [0, -sa, -side*ca]
            tangent[mask] = f[mask]
            radius[mask] = l*self.cone_slope
            radius_s[mask] = -side*self.cone_slope
            normal[mask] = 1
        phi = self._phi(s[front]-self.join_length)
        q, qp, a = self.front_values(phi)
        ell = np.hypot(q, qp)
        co, si = np.cos(phi), np.sin(phi)
        center[front] = np.column_stack([np.zeros(len(phi)), q*si, self.b+q*co])
        e[front] = np.column_stack([np.zeros(len(phi)), si, co])
        f[front] = np.column_stack([np.zeros(len(phi)), co, -si])
        normal[front], drift[front], rotation[front] = q/ell, qp/ell, 1/ell
        tangent[front] = normal[front, None]*f[front]+drift[front, None]*e[front]
        radius[front], radius_s[front] = a, q*qp/(a*ell)
        return dict(center=center, tangent=tangent, e=e, f=f, radius=radius,
                    radius_s=radius_s, normal=normal, drift=drift, rotation=rotation)

    def locate(self, points):
        """Invert the section foliation, including oblique front sections."""
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError('Use finite (N,3) native Cartesian points in Rsun.')
        phi = np.arctan2(p[:, 1], p[:, 2]-self.b)
        front = np.abs(phi) <= self.front_end
        s = np.empty(len(p))
        s[front] = self.join_length+self._length_integral(phi[front])-self._length_origin
        side = np.where(p[~front, 1] < 0, -1, 1)
        l = side*p[~front, 1]*np.sin(self.alpha)+p[~front, 2]*np.cos(self.alpha)
        s[~front] = np.where(side == -1, l, self.length-l)
        in_length = (s > 0) & (s < self.length)
        safe_s = np.clip(s, self.length*1e-12, self.length*(1-1e-12))
        geometry = self.geometry(safe_s)
        outward = np.sum((p-geometry['center'])*geometry['e'], axis=1)
        r = np.hypot(outward, p[:, 0])
        theta = np.arctan2(p[:, 0], outward)
        inside = in_length & (r <= geometry['radius']*(1+1e-9))
        return safe_s, r, theta, inside


class _FrontWinding:
    """Smooth angular rate with a fixed total phase over the reference rope.

    The front window has quintic ramps centred on the cone/front joins. Its
    full-length integral equals the front length. A stable primitive handles
    short fronts without subtracting two large antiderivative values.
    """
    def __init__(self, tube, ratio, mean_rate):
        self.ratio = float(ratio)
        self.length = tube.length
        self.front_start = tube.join_length
        self.front_end = tube.join_length+tube.front_length
        self.half_width = .1*min(tube.join_length, tube.front_length/2)
        self.width = 2*self.half_width
        self.plateau_length = tube.front_length-self.width
        self.weight_integral = tube.length+(ratio-1)*tube.front_length
        self.leg_rate = mean_rate/(1+(ratio-1)*tube.front_length/tube.length)

    @staticmethod
    def _smoothstep(t):
        t = np.clip(t, 0, 1)
        return t**3*(10+t*(-15+6*t))

    @staticmethod
    def _primitive(t):
        t = np.clip(t, 0, 1)
        return t**4*(2.5+t*(-3+t))

    def _front_integral(self, s):
        s = np.asarray(s, dtype=float)
        left = (s-self.front_start+self.half_width)/self.width
        right = np.clip((s-self.front_end+self.half_width)/self.width, 0, 1)
        plateau = np.clip(s-self.front_start-self.half_width, 0, self.plateau_length)
        return self.width*(self._primitive(left)+right-self._primitive(right))+plateau

    def integral(self, s):
        return np.asarray(s, dtype=float)+(self.ratio-1)*self._front_integral(s)

    def rate(self, s):
        s = np.asarray(s, dtype=float)
        left = (s-self.front_start+self.half_width)/self.width
        right = (s-self.front_end+self.half_width)/self.width
        weight = 1+(self.ratio-1)*(self._smoothstep(left)-self._smoothstep(right))
        return self.leg_rate*weight

    def phase(self, s):
        s = np.asarray(s, dtype=float)
        offset = s-self.length/2
        front_offset = self._front_integral(s)-self._front_integral(self.length/2)
        return self.leg_rate*(offset+(self.ratio-1)*front_offset)


class MagneticField:
    def __init__(self, parameters, deformation, inputs):
        self.tube = ReferenceTube(parameters)
        deformation.validate()
        self.parameters = dict(parameters)
        self.deformation = Deformation(deformation.coefficients, deformation.anchor_mode)
        self.inputs = inputs
        self.rotation = native_to_hgs(parameters)
        self.turns = inputs.poloidal_flux_mx/inputs.toroidal_flux_mx
        self.twist = 2*np.pi*self.turns/self.tube.length
        if not np.isfinite(self.twist):
            raise ValueError('The supplied flux ratio is too large.')
        # The mean winding also sets the radial flux profile. Angular winding
        # can vary independently while that profile and its flux surfaces persist.
        self.winding = _FrontWinding(self.tube, inputs.front_winding_ratio, self.twist)

    def radius(self, s, flux_label):
        """r(s,lambda); lambda is enclosed toroidal flux / total toroidal flux."""
        a = self.tube.geometry(s)['radius']
        lam = np.broadcast_to(np.asarray(flux_label, dtype=float), a.shape)
        if not np.isfinite(lam).all() or np.any(lam < 0) or np.any(lam > 1):
            raise ValueError('Flux surface labels must be between 0 and 1.')
        k2 = (self.twist*a)**2
        fraction = np.divide(np.expm1(lam*np.log1p(k2)), k2,
                             out=lam.copy(), where=k2 > 0)
        return a*np.sqrt(fraction)

    def reference(self, s, r, theta):
        """Return native positions and B_ref [G] at tube coordinates."""
        s, r, theta = np.broadcast_arrays(np.atleast_1d(s), r, theta)
        g = self.tube.geometry(s)
        a = g['radius']
        if np.any(a <= 0) or not np.isfinite(r).all() or not np.isfinite(theta).all() or np.any(r < 0) or np.any(r > a*(1+1e-9)):
            raise ValueError('Magnetic samples must lie in nondegenerate tube sections.')
        co, si = np.cos(theta), np.sin(theta)
        axis = np.array([1., 0, 0])
        radial = co[:, None]*g['e']+si[:, None]*axis
        point = g['center']+r[:, None]*radial
        k2, r2 = (self.twist*a)**2, (self.twist*r)**2
        logarithm = np.log1p(k2)
        factor = np.divide(k2, logarithm, out=np.ones_like(a), where=k2 > 0)
        bs = self.inputs.toroidal_flux_mx/(np.pi*SOLAR_RADIUS_CM**2*a*a)*factor/(1+r2)
        lam = np.divide(np.log1p(r2), logarithm, out=(r/a)**2, where=k2 > 0)
        radial_motion = np.divide(lam*a*g['radius_s']*(1+r2), r*(1+k2),
                                  out=np.zeros_like(a), where=r > 0)
        h = g['normal']+r*co*g['rotation']
        if np.any(h <= 0):
            raise ValueError('GCS section map folds; no field was generated.')
        omega = self.inputs.helicity_sign*self.winding.rate(s)
        be = bs/h*(g['drift']+radial_motion*co-omega*r*si)
        bx = bs/h*(radial_motion*si+omega*r*co)
        field = bs[:, None]*g['f']+be[:, None]*g['e']+bx[:, None]*axis
        return point, self.inputs.axial_polarity*field

    def push_forward(self, reference, field):
        point, jacobian = self.deformation.evaluate(reference, self.parameters['height'], jacobian=True)
        determinant = np.linalg.det(jacobian)
        if np.any(determinant <= 0):
            raise ValueError('A nonpositive deformation Jacobian cannot carry this field.')
        return point, np.einsum('nij,nj->ni', jacobian, field)/determinant[:, None]

    def evaluate(self, points_hgs_rsun, exclude_solar_interior=True):
        """Cartesian evaluator: (B_HGS [G], inside mask); zero outside the tube.

        The solar interior is excluded by default. Outside-domain zeros define
        membership, not a solenoidal continuation across the physical boundary.
        """
        points = np.asarray(points_hgs_rsun, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Use finite (N,3) HGS Cartesian positions in Rsun.')
        target = points @ self.rotation
        height = self.parameters['height']
        lo, hi = height*np.array([-1., -1., 0]), height*np.ones(3)
        q = np.clip(target, lo, hi)
        for _ in range(200):
            updated = np.clip(q+target-self.deformation.evaluate(q, height), lo, hi)
            if np.max(np.abs(updated-q), initial=0) < 1e-12*height:
                q = updated
                break
            q = updated
        mapped = self.deformation.evaluate(q, height)
        converged = np.max(np.abs(mapped-target), axis=1) <= 2e-10*height
        s, r, theta, inside = self.tube.locate(q)
        inside &= converged
        if exclude_solar_interior:
            inside &= np.linalg.norm(points, axis=1) >= 1
        field = np.zeros_like(points)
        if np.any(inside):
            reference, b = self.reference(s[inside], r[inside], theta[inside])
            _, carried = self.push_forward(reference, b)
            field[inside] = carried @ self.rotation.T
        return field, inside

    def _preview_arclength(self):
        if self.turns > (40000-1)/96:
            raise ValueError('Too many turns for the field-line preview; reduce the flux ratio.')
        count = max(1400, int(np.ceil(96*self.turns))+1)
        lo, hi = self.tube.length*1e-6, self.tube.length*(1-1e-6)
        if self.inputs.front_winding_ratio == 1 or self.turns == 0:
            return np.linspace(lo, hi, count)
        # Resolve geometry throughout the rope and angular motion in the front.
        # Inverting the monotone integrated weight adds equal-phase samples.
        geometry = np.linspace(lo, hi, 1400)
        phase_count = min(max(2, int(np.ceil(96*self.turns))+1), 40000-len(geometry)+2)
        targets = np.linspace(self.winding.integral(lo), self.winding.integral(hi), phase_count)
        lower, upper = np.full(phase_count, lo), np.full(phase_count, hi)
        for _ in range(48):
            middle = (lower+upper)/2
            below = self.winding.integral(middle) < targets
            lower = np.where(below, middle, lower)
            upper = np.where(below, upper, middle)
        angular = (lower+upper)/2
        angular[0], angular[-1] = lo, hi
        return np.unique(np.r_[geometry, angular])

    def preview(self, cancelled=None):
        """Exact mapped integral curves, sampled adaptively in total turn count.

        The plotted curves are analytic reference field lines carried through
        F, rather than unconstrained streamlines fitted to a displayed mesh.
        """
        s = self._preview_arclength()
        lines, fields, labels = [], [], []
        seeds = [(0., 0.)]+[(lam, theta) for lam in (.15, .45, .8, .98)
                              for theta in np.linspace(0, 2*np.pi, 6, endpoint=False)]
        for lam, angle in seeds:
            if cancelled is not None and cancelled.is_set():
                return None
            theta = angle+self.inputs.helicity_sign*self.winding.phase(s)
            reference, field = self.reference(s, self.radius(s, lam), theta)
            point, carried = self.push_forward(reference, field)
            point, carried = point @ self.rotation.T, carried @ self.rotation.T
            outside_sun = np.linalg.norm(point, axis=1) >= 1
            point[~outside_sun], carried[~outside_sun] = np.nan, np.nan
            lines.append(point)
            fields.append(carried)
            labels.append(lam)
        visible = np.isfinite(lines).all(axis=2)
        if not np.any(visible[:, :-1] & visible[:, 1:]):
            raise ValueError('The current rope has no resolved field-line segments above the solar surface.')
        return dict(points_hgs_rsun=np.asarray(lines), field_hgs_gauss=np.asarray(fields),
                    flux_labels=np.asarray(labels), arclength_rsun=s,
                    turns=self.turns, reference_length_rsun=self.tube.length,
                    front_winding_ratio=float(self.inputs.front_winding_ratio))

    def definition(self, date):
        uniform = self.inputs.front_winding_ratio == 1
        return dict(format=FIELD_FORMAT if uniform else VARIABLE_FIELD_FORMAT,
            model=MODEL if uniform else VARIABLE_MODEL, epoch_utc=normalize_epoch(date),
            inputs=self.inputs.to_dict(), reference_gcs=self.parameters,
            deformation=self.deformation.to_dict(), native_to_hgs=self.rotation.tolist(),
            solar_radius_cm=SOLAR_RADIUS_CM, coordinate_frame='HeliographicStonyhurst',
            field_unit='gauss', position_unit='Rsun', flux_unit='Mx',
            reference_length_rsun=self.tube.length, reference_twist_rsun_inverse=self.twist,
            reference_turns=self.turns,
            winding_profile=dict(front_to_legs_ratio=float(self.inputs.front_winding_ratio),
                front_interval_rsun=[self.winding.front_start, self.winding.front_end],
                transition_half_width_rsun=self.winding.half_width,
                transition='6*t^5-15*t^4+10*t^3, t clipped to [0,1], centred on each join',
                weight_integral_rsun=self.winding.weight_integral,
                leg_winding_rate_rsun_inverse=self.winding.leg_rate,
                front_winding_rate_rsun_inverse=self.winding.leg_rate*self.winding.ratio,
                phase_origin_arclength_rsun=self.tube.length/2,
                definition='w=1+(ratio-1)*(S((s-front_start+delta)/(2*delta))-S((s-front_end+delta)/(2*delta))); winding_rate(s)=2*pi*turns*w/integral(w*ds)',
                radial_profile_twist_rsun_inverse=self.twist),
            flux_convention='Unsigned magnitudes: toroidal flux through each complete material section; poloidal flux through a fixed-angle material ribbon over the complete mathematical reference rope. Fluxes are preserved on their deformed images.',
            sign_convention='s runs from native negative-Y leg over the apex to positive-Y leg. Axial polarity +1 follows increasing s. Helicity sign +1 is right-handed: dtheta/ds=+winding_rate(s) for basis e x g along the positive section normal. Reversing polarity reverses B, preserving handedness.',
            field_definition='B(F(q)) = DF(q) B_reference(q) / det(DF(q)); then rotate vectors and positions to HGS.',
            reference_definition='Bs=Phi_t*b0^2/[pi*Rsun_cm^2*log(1+b0^2*a(s)^2)*(1+b0^2*r^2)], with its b0=0 limit; lambda=log(1+b0^2*r^2)/log(1+b0^2*a(s)^2); b0=2*pi*reference_turns/reference_length_rsun; B_ref=polarity*Bs/h*(X_s|r + dr/ds|lambda*X_r + helicity*winding_rate(s)*X_theta).',
            limits=['No force-free or MHD equilibrium is asserted.',
                    'Twist per deformed arclength is generally nonuniform.',
                    'Helicity sign is handedness, not a computed relative helicity in Mx^2.',
                    'Classic GCS cone/front derivative jumps are retained; normal flux is continuous, but tangential field can jump.',
                    'Sun-center roots are singular. Visualization excludes r_heliocentric<1 Rsun.',
                    'Whole-rope poloidal flux differs from HelioCubed computational-domain clipped flux; domain normalization and injection require separate integration.'],
            reference='Vandas & Romashets (2017), A&A 608 A118, https://doi.org/10.1051/0004-6361/201731412')


def export_magnetic(folder, model, preview, date):
    """Self-contained field definition plus field-line samples for ParaView."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    definition = model.definition(date)
    definition['files'] = dict(samples='field_lines.npz', field_lines='field_lines.vtk')
    np.savez_compressed(str(folder/'field_lines.npz'), **preview)
    points, fields = preview['points_hgs_rsun'], preview['field_hgs_gauss']
    segments, vectors, connectivity = [], [], []
    # Keep disconnected visible pieces separate across the excluded Sun.
    for line, field in zip(points, fields):
        mask = np.isfinite(line).all(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for start, end in edges.reshape(-1, 2):
            if end-start < 2:
                continue
            offset = sum(len(part) for part in segments)
            segments.append(line[start:end]*SOLAR_RADIUS_CM)
            vectors.append(field[start:end])
            connectivity.append(np.arange(offset, offset+end-start))
    xyz, b = np.concatenate(segments), np.concatenate(vectors)
    with (folder/'field_lines.vtk').open('w') as stream:
        stream.write('# vtk DataFile Version 3.0\nDeformed GCS field; HGS cm, gauss\nASCII\nDATASET POLYDATA\n')
        stream.write('POINTS {} double\n'.format(len(xyz)))
        np.savetxt(stream, xyz, fmt='%.15g')
        stream.write('LINES {} {}\n'.format(len(connectivity), sum(len(c)+1 for c in connectivity)))
        for indices in connectivity:
            stream.write('{} {}\n'.format(len(indices), ' '.join(map(str, indices))))
        stream.write('POINT_DATA {}\nVECTORS B_gauss double\n'.format(len(xyz)))
        np.savetxt(stream, b, fmt='%.15g')
    write_json(folder/'magnetic_field.json', definition)
    return folder/'magnetic_field.json'
