# Shape and export model

This page specifies the saved representation and export interface.

The authoritative CME shape is a reference GCS volume plus a smooth tensor
Bernstein displacement over that volume. Surface meshes are sampled previews.
Cone mode instead uses the SWPC/PyCAT reference volume described below; the
same displacement family and certified invertibility condition apply.
The Sun-center displacement is fixed; the base plane can deform. The GUI keeps
the six starting GCS parameters fixed for each member. Joint GCS/deformation
fitting remains available in the fitting backend.

A derivative bound, evaluated by exact Bernstein subdivision, certifies the
volume map as one-to-one. Its conservative 0.85 safety limit can reject otherwise
valid maps. Controls define a finite smooth family, rather than arbitrary
geometry or changes of topology. Sparse image views still leave depth ambiguity.

## Export files

| File | Contents |
| --- | --- |
| `shape.json` | GCS reference, complete deformation coefficients, epoch, coordinates, validity certificate and fit provenance |
| `shape.npz` | Reference/deformed surface samples, Jacobians, orientation and triangle connectivity |
| `surface.vtk` | ParaView-readable surface in HGS Cartesian cm |
| `magnetic_field.json` | Optional complete magnetic prescription |
| `field_lines.npz`, `field_lines.vtk` | Optional field-line samples and B vectors |

The GUI offers shapes only, magnetic fields only, or both. Each checked member
gets its own data. `member_0000` is Seed and `member_0001`, `member_0002`, … follow
the table. `ensemble.json` and `members.csv` retain member identity and fit
metadata; `export_summary.json` records requested products, completed members and
cancellation. Unchecked members are omitted without renumbering the rest.
Legacy/headless ensembles with no manual Seed start at `member_0001`.

## Magnetic winding distribution

Event magnetic inputs use `gcs-deformable-magnetic-inputs-v2` and include
`front_winding_ratio`. A value of 1 gives uniform reference winding. Larger
values set the front-to-leg winding-rate ratio away from the smooth transitions.
Older v1 inputs load with a ratio of 1. The current supported ratio is 1–1000.

The total number of turns, and so the prescribed toroidal and poloidal fluxes, is the
same for every ratio.

Uniform magnetic exports retain `gcs-deformable-magnetic-field-v1`. Front-weighted
exports use `gcs-deformable-magnetic-field-v2` and model
`front_weighted_reference_with_piola_deformation`. Their `inputs` contain the
ratio, and `winding_profile` records the transition width, front interval,
normalization, angular rates, phase origin and radial-profile parameter.
The JSON is sufficient to reconstruct the field. Line previews combine geometric
arclength samples with equal-phase samples to resolve the more concentrated turns.

## Cone reference and exports

Select `model: "cone"` in an event configuration (or choose Cone in Event setup).
The four physical parameters are `lat`, `lon`, `height` and `half_angle`, with
angles in degrees and axial height in solar radii. `half_angle` is the root's
half opening angle ψ; its full opening is 2ψ. No tilt or GCS aspect ratio is fitted.

This implementation follows the **Bernoulli lemniscate** in
[NOAA's public PyCAT prototype](https://github.com/NOAA-SWPC/pycat-ui/blob/f4169a00b509bc7378b97fc849f81973010c53dc/cat-proto.js).
Let H be axial height, p = z/H, and β the nonnegative root of

$$
\beta^2+(1+2p^2)\beta+p^2(p^2-1)=0,\qquad 0\leq p\leq1.
$$

Each native circular section has radius ρ = H tan(ψ) √β. Its filled disk supplies
the reference volume. H corresponds to √2 times the prototype's length parameter
`a`. In this app, orientation uses the same HGS latitude/longitude convention as
GCS. The root is at Sun center and the axial tip is at z = H.

The deformation scale is S = H max(1, tan(ψ)/(2√2)). The maximum unit-profile
radius is 1/(2√2), so the entire cone lies inside [-S,S]² × [0,S]. All map
evaluations, control derivatives, volume Jacobians, previews and exports use S.
For GCS, S remains H. This distinction keeps the whole-volume certificate valid
for cones wide enough to extend beyond the original GCS box.

Cone `shape.json` uses `dgcs-cone-shape-v1`, `model: "cone"`, `reference_cone`
(the four physical parameters), `deformation_scale_rsun`, the geometry policy,
source URL, map coefficients and coordinate matrix. It omits `reference_gcs`.
`shape.npz` and `surface.vtk` use the same physical coordinate and connectivity
conventions as GCS exports. `read_shape` validates both formats. Cone mode rejects
magnetic construction/export; these files contain geometry only.

Internal session/search arrays retain the existing six-column order for backward
compatibility, with unused cone tilt/κ columns fixed to zero. Every cone parameter
dictionary carries an explicit model tag. User-facing parameter histograms and
CSV summaries use the four cone parameters. Existing GCS session formats and
geometry remain supported. Model changes cannot silently reuse another model's
saved fits; the app chooses a separate default cone folder and checks explicit
folder conflicts.

Bulk measurements use physical volume weights above one solar radius. A circular
cone reference has undefined tilt. For cone widths with an unresolved transverse
axis (eigenvalue gap below 5%), the measurement uses the plane containing the bulk
direction and local Stonyhurst-longitude direction. A symmetric cone has the same
width in every such plane. Resolved deformed shapes use the principal transverse
axis. At a heliographic pole, the unresolved-axis fallback uses the HGS X plane.
The solar-interior cut can make measured angular width smaller than the
full root opening, and a very wide cone can have leading radius greater than H.

## Coordinates

- `epoch_utc` is the reconstruction time in canonical UTC. Actual per-view
  exposure times remain in provenance.
- GCS angles are degrees; height is in nominal solar radii; κ is dimensionless.
- `solar_radius_cm = 69570000000`. Use the exported value when converting units.
- Native Z is the propagation direction, Y spans the legs, and X is out of the
  reference axis plane. `native_to_hgs` rotates these coordinates into
  heliographic Stonyhurst Cartesian coordinates at the export epoch.
- The deformation is evaluated in native coordinates before rotation.
- NPZ surface positions ending in `_hgs_cm` and VTK positions are physical cm.
  Magnetic line NPZ positions are explicitly in Rsun; field vectors are gauss.

The classic cone/front joins and singular Sun-center leg roots are retained.
Physical applications must exclude the solar interior and choose their own inner
boundary. A CME volume export is not a solar-wind boundary-condition file, MHD
state, or tetrahedral simulation mesh.

## Evaluate the volume map

```python
from src.shape_io import read_shape

payload, deformation = read_shape('member_0000/shape.json')
height = payload['reference_gcs']['height']
x_native, jacobian = deformation.evaluate(q_native, height, jacobian=True)
q_back = deformation.inverse(x_native, height)
```

Here `q_native` is an N×3 array of reference points in solar radii. Jacobians
are analytic and dimensionless. If both reference and deformed coordinates
are expressed in HGS, the Jacobian is

$$
\mathbf A_{\mathrm{HGS}}=\mathbf R\mathbf A_{\mathrm{native}}\mathbf R^{\mathsf T}.
$$

Here $\mathbf R$ is the exported `native_to_hgs` proper rotation. Coefficients
have layout `[nx][ny][nz][3]` and scale with reference height. Grids support
at least two nodes per axis, with no fixed upper limit on movable vector
controls. Requested counts select the nearest supported count from a grid
search that grows with the request. Larger grids require more memory and
computation. The serialized grid and coefficients define the complete polynomial map.

The shape format remains `gcs-deformable-shape-v1`. Current free-base maps use
`gcs-deformation-v2` with `anchor_mode: sun_center`; the reader also supports
older fixed-plane maps. Display settings are separate from scientific geometry.

## Outlines and fit errors

Current spline annotations preserve their anchors, parameters and tangents in
`gcs-outlines-v5`; insertion without dragging does not move the fitted curve.
Older linear annotations remain linear until explicitly converted with
**Edit spline**. Changing outlines invalidates corresponding cached fits.

Deformation minimizes mean squared physical outline RMS with equal weight per
traced view/tier. The final fine-resolution scores and optimizer stop reason
remain in fit metadata. A finished fit need not exactly reproduce every trace.
Fixed-reference fits automatically refine through nested grids to the selected
control count. Exact Bernstein degree elevation carries each shape between
stages. Certificate-aware local steps can redistribute controls to release
constraint slack; every retained shape still passes the same independent volume
certificate and exact outline score. A common fine verification mesh selects
the best result across stages and any retained starting shape. One trial budget
covers the whole sequence. Cancelled checkpoints retain both the best shape on
the selected grid and the current stage, so resuming preserves completed work.
Ensembles depend on the proposal/search settings and traced boundaries; they are
not calibrated posterior samples or confidence intervals.
