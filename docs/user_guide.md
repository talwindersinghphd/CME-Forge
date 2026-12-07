# CME-Forge user guide

Detailed reference for every step of the workflow. The [README](../README.md) gives the overview,
installation and an illustrated walkthrough of the 2010-08-31 event.

## 1. Set up an event

Enter an event name and one or more observation times in UTC. Choose spacecraft
and instruments, base/running difference or raw images, and an output folder.
Click **Open event** to load the observations. Local FITS files and folders are
also supported. Running `python launch.py` fills the form with the last event
you opened or saved. On an existing installation without that record, it uses
the most recently saved event in `sessions/`. The bundled
**2012-07-12 STA/STB COR2** example is available on a fresh installation and
works offline.

Choose **CME model → GCS** or **Cone** in Event setup.
The walkthrough below shows GCS; cone mode uses the same outline editor,
member table, ensemble search, deformation, histograms and session/export controls.

In cone mode, adjust **latitude, longitude, axial height and half opening angle**.
The full opening is twice that half angle. The rounded, Sun-rooted volume follows
the Bernoulli lemniscate in [NOAA's public PyCAT prototype](https://github.com/NOAA-SWPC/pycat-ui/blob/f4169a00b509bc7378b97fc849f81973010c53dc/cat-proto.js).
Search ranges are editable; historical GCS fit differences are not used for cones.
Deformation keeps each cone's four parameters fixed. Cone mode has no magnetic
field. Its default output folder ends in `_cone`, keeping GCS sessions separate.
You can load an outline file from the other mode when its images match: the
curves are reused, while the current model parameters and search ranges are kept.

Cone bulk histograms compare bulk latitude, bulk longitude, leading height and
full angular width for the original and deformed volumes. Tilt is not shown.
The information icon explains how width is measured when the transverse
direction is unresolved. Axial height is the tip's
distance along the reference axis; the measured leading height is the greatest
surface radius, which can be larger for very wide cones.

### Add WISPR, Metis, SoloHI, ASPIICS and STEREO HI

Choose spacecraft **PSP** (WISPR-I, WISPR-O), **SOLO** (Metis, SoloHI), **PROBA3**
(ASPIICS), or **STA**/**STB** (HI1, HI2) in Event setup. Images download automatically
from the public archives, without a login: WISPR L3 (L2 before its release), Metis L2 total
brightness, SoloHI L2 tiles, ASPIICS L3 merged total brightness, and HI L2
background-subtracted images. Local FITS files and folders work as for the other
instruments. Each panel uses the exposure whose midpoint is nearest the event UTC. SoloHI
tiles exposed within 30 min of each other are mosaicked. A base or running difference
registers the earlier image to the target through the WCS, so pointing and roll changes
cancel.

Each panel is shown with an elongation-graded filter, so faint outer structure is visible
next to the bright inner field. The panel title names the product (e.g. **WISPR-I L3 · base difference**). Every view
keeps its own detector WCS and observer position, so the model is projected exactly into
PSP's 10 R☉ perspective as well as into 1 au images. Fields that reach beyond 60°
elongation (WISPR-O, HI-2) measure outline distances in elongation instead of the Sun
plane. See [mission instruments](mission_instruments.md) for products, selection rules,
the display filter and the limits of fitting views taken from inside the CME.

### Switch STEREO COR2 image sources

Choose **COR2** for STEREO-A or STEREO-B in Event setup. A new event opens
with **Science**. The controls above each COR2 panel switch that panel and time
between **Science**, **Enhanced Science**, **Beacon**, and **Enhanced Beacon** while
preserving zoom, outlines, and the fitted geometry. Beacon and Enhanced Beacon images are
padded to the model's full-field grid (COR1 ±5.25, COR2 ±18.4 R☉), beyond the observed field.
The home button and an unzoomed source change therefore show the observed field, at the Science
scale, rather than the padding. **Image appearance** beside **Page zoom**
shows the settings for the displayed source. Each COR2 panel keeps separate Science and
Beacon brightness and contrast. Science and Enhanced Science share their edits, as do
Beacon and Enhanced Beacon, and Save Session remembers both sets for that time.

**Science** for STEREO COR1 and COR2 comes straight from the STEREO archives (NRL, then the
STEREO Science Center). For COR2, it is the full-resolution total-brightness exposure (`d4`)
nearest the event, calibrated like Beacon at 1024 pixels. For COR1, it is the 512-pixel
polarizer triplet (`s4c1` or `n4c1`). Each component has SECCHI's monthly-minimum background
subtracted, as SolarSoft's COR1 calibration does, and the three are combined into total
brightness. An earlier exposure in the same mode at the configured background time is
subtracted on the full-field grid; a Raw event shows the calibrated brightness instead.
Helioviewer is used only when the archives have nothing within 90 minutes, and a Helioviewer
image more than 6 h from the request is refused rather than shown.

**Beacon** loads a qualified SECCHI total-brightness exposure near the event
time and an earlier exposure taken in the same mode. CME-Forge calibrates
both exposures and aligns them to form a signed base difference in mean solar
brightness. Beacon and Enhanced Beacon cover each frame's full calibrated field
(about 2.5–15.2 solar radii on STEREO-A and 3–17.3 on STEREO-B), not a fixed 3–15
annulus. **Enhanced Beacon** uses the bundled full-field FluxFlow 4× model in one pass
to generate a 1216 × 1216 image for a 256 × 256 beacon. The panel labels the image as
a model estimate and shows the actual beacon time. The base difference uses the
configured background UTC, or a reference near one hour before the event
when the event is set to Raw. A local Science FITS override applies to the
Science and Enhanced Science selections.

**Enhanced Science** applies the same full-field model to the displayed Science image
in one pass and returns it on the Science pixel grid with the Science display stretch.
Pixels outside the model's field (COR2 2.5–17.5, COR1 1.4–5.15 solar radii) are left
empty rather than filled with unprocessed Science pixels, so the image has no seam.
The Science input is the displayed Science image (calibrated archive data, or a local file);
treat the result as a cleaned-up view, not a measurement.
See [full-field enhancement](full_field_enhancement.md).

In **Event setup → Image sources and background override**, use
**Image enhancement model** to browse for a different full-field checkpoint. Leave it blank
to use the bundled `models/cor2_fullfov_fluxflow_4x/best.pt`.
CME-Forge handles archive retrieval, calibration, and CPU inference with its
normal Python environment. The [COR2 calibration notes](cor2_calibration.md)
describe the supported data and the comparison with SolarSoft.

### Align LASCO images with the event time

Each **SOHO C2/C3** frame has **Nearest**, **Lower**, **Upper**, and **Interpolated**
buttons at its top. Lower selects the latest qualified exposure at or before the
event UTC; Upper selects the earliest at or after it. Interpolated uses those two
exposures to predict the image at the event/STEREO schedule time. Selection and
fractions use corrected exposure midpoints in every mode, including Nearest.
Panel titles, timing warnings, caches and exported observation times follow this
same UTC convention. An exact observed time stays an
observed anchor; missing bracketing images produce an error without extrapolation.
The selected mode follows that instrument through the event's remaining times.
The other C2/C3 image choices and their rendered overlays are prepared ahead of
selection and kept in bounded memory caches. A ready selection updates only its
image panel at the current zoom; the other images, fitting controls, members and
3D field remain in place. Saving runs off the click path. Zoom, outline or field
changes refresh the prepared displays. Initial preparation can still take time.
Retained members keep their original input provenance; changing the displayed
image does not rerun their fits or claim updated diagnostics. **Deform GCS shape**
or **Deform Cone shape** remains available after a source change. It starts a fresh
deformation of the retained reference members against the current images and
outlines, records their original inputs, and saves the new run separately from
previous checkpoints. This also applies when switching COR2 between Science,
Beacon and Enhanced Beacon.

The default models are `c2_speed800_v1_joint/best.pt` and
`c3_speed800_v1_joint/best.pt` under this repository's `models/` directory.
Both checkpoints contain the exact selected inference tensors, with optimizer
state and duplicate training weight sets omitted. Required calibration tables and
inference code are bundled too. Install `requirements.txt`; the app uses its own
Python environment, with MPS when available and CPU otherwise. Choose an optional
compatible checkpoint under **Event setup → Image sources and background override → LASCO model**.
The [model manifest](../models/manifest.json) records original and exported hashes;
[models/README.md](../models/README.md) describes provenance and verification.

The models consume signed, calibrated MSB base differences on their original
periodic polar grids, using one shared observed reference and reference-only
normalization. Set **Background UTC** to a suitable pre-CME time. Raw mode defaults
to a reference one hour earlier and adds it back after predicting the difference;
difference mode displays the physical base difference. These reference choices
are not automatically verified as quiet. Qualified archive FITS, optional local
FITS folders, masks, corrected times, source hashes, reference identity and model
hash are retained in the local cache and observation metadata. Available calibration
and source quality gates determine which exposures can be used. All four modes
use the bundled calibration code and tables. The current view stays open if
qualified inputs cannot be loaded.

Raw Level-0.5 exposures use NRL's median stellar pointing tables (SolarSoft, June 2025).
C3 is accepted through NRL's last certified day, 2024-11-20. C2 is accepted through the
last published table row, 2024-12-31, beyond NRL's certified 2024-05-15. Those rows are NRL's
`c2_240516_241231` adjusted supplement. Gaps of up to 24 h in a pointing table are
interpolated only when the rows on both sides agree within 0.5 pixels and 0.1° roll.
Gaps up to 2 h are interpolated as before. Either extension is noted in the panel title
(**Pointing past NRL LAST_DAY**, **12.4 h pointing gap interpolated**) and recorded in the
saved provenance.

**Recent events.** NRL publishes its corrections with a delay: definitive raw files after
2–3 weeks, daily exposure factors after about a month, and pointing and clock tables
irregularly (pointing through 2024, clock through 2025-04-07). Nearest and Interpolated
still work for recent times, using a provisional calibration for whatever is missing:

- **Raw data:** the quicklook Level-0.5 stream (`sohoftp.nascom.nasa.gov/qkl`), available
  within hours. Its pixels are identical to the definitive files, and its times are moved
  2.000 s earlier, the offset found in every matched exposure. While NRL's exposure table
  covers the day, a quicklook exposure uses its definitive row, and the result is identical
  to the definitive calibration.
- **Exposure factor and bias:** the median of the latest published day. Daily medians varied by
  ≤0.001 in factor and ~1 DN in bias during 2025.
- **Clock:** the 2023–2025 median correction, 72.4 s. Measured against NRL's table, the
  remaining error had a median of 42 s and a 95th percentile of 146 s.
- **Pointing:** the image header's Sun centre and roll. Against star fits over 2024 these were
  within 0.72 px for C2, a median of 0.31 px for C3, and 0.034° in roll.

Definitive inputs are always used when published. Panels say **PROVISIONAL** and list the
estimated items, and each source's estimates and their measured accuracy are saved with the
session.

NRL's current pointing tables also contain implausible rows: 8,834 C3 rows with C2's pointing
(mostly 2024-05-10 to 06-17) and 20 C2 rows with C3's (2024-01-27). They are about 27 px and
0.7° from the camera's own pointing. A row more than 3 px from its camera's 1998–2024 centre is
not used; those exposures use header pointing instead, marked **PROVISIONAL**.

Generated frames say **MODEL PREDICTION** and retain an explicit generated flag;
they are not additional observations or independent physical constraints. These
checkpoints were developed for the speed-above-800-km/s cohort; use on other CMEs
does not establish scientific accuracy. Changing mode saves the current session
and preserves current outlines, spline handles, tier allowances, image zoom and
3D reference geometry across all views. A change in pixel grid maps the curves and
visible region through Sun-plane solar-radius coordinates, including spline
derivatives; unchanged views keep their exact native coordinates. The current
edits take precedence over an older saved trace set for the destination mode.
Fits against each image remain under `frames/<UTC>/image_variants/`, and saved
diagnostics are checked against the new inputs. On the first open after the time
convention update, compatible saved outlines and geometry are recovered from the
earlier session while the original files are retained. New event times still
start with fresh outlines.

### Merge C2+C3 or COR1+COR2 into one panel

In Event setup, choose **C2+C3** for SOHO or **COR1+COR2** for STEREO-A or STEREO-B to show
both cameras in one panel. You trace outlines and fit the shape on that one merged image.
Each camera loads as it would on its own: the LASCO time choices and the COR
Science/Beacon sources above the panel apply to both cameras. The two images are then
resampled onto a shared Sun-centred grid that covers the outer field. The grid uses the inner
camera's pixel scale, up to 2048 pixels, so C2 is shown at about 28″ per pixel instead of 12″.
Each camera keeps its own contrast, so the merged pixel values are display levels, not
calibrated brightness. **Image appearance** has brightness and contrast for each camera of
a merged panel, saved with the session (for COR1+COR2, separately for Science and Beacon).
The tabs below the panel choose which camera is drawn where the fields overlap (the inner
camera by default). Changing them keeps your outlines, zoom and shape. The cameras' exposure
times can differ by a few minutes, so a fast CME can look offset at the seam. Merged views use
automatic downloads or local folders and each camera's bundled model. To use your own
checkpoint, add the cameras as separate views.

## 2. Trace the outlines and fit GCS

In **Fit & outlines**, draw clear and uncertain boundary segments. **Edit spline**
lets you add a point on the curve and drag it onto the CME edge. Click
**Find best-fit GCS** (or **Find best-fit Cone**) in **Fit & outlines** to search
for model parameters that match all traced views. The search estimates starting
latitude and longitude from the outline directions and spacecraft viewpoints,
then searches broadly and refines several promising fits. GCS varies all six
parameters; Cone varies latitude, longitude, axial height and half opening angle.
The green wireframe shows the fitted reference. You can also adjust its parameters
using the manual fit controls below the outline editor.

Choose **CPUs** beside the best-fit controls (default up to four available CPUs).
Global candidates are evaluated in parallel. During local refinement, the same
worker pool projects the current candidate across traced views; useful parallelism
in that phase is limited by the number of views. Choose one CPU to run without
child processes. The evaluation budget covers the entire search, regardless of
CPU count. The selected CPU count and budget are saved with the session.

As the search improves, a **live green shell** updates on every coronagraph panel,
including views without outlines. Each panel shows the current best RMS and marks
the preview as **provisional** during coarse search or **checked** during final
refinement. The existing zoom and traced outlines are preserved. Use **View → GCS**
(**Cone** in cone mode) to hide or show the live shell. Previewing leaves the saved
Seed unchanged until the checked result is applied at the end. On cancellation,
the best checked result is applied and the temporary overlay is removed.

**Maximum evaluations** controls the total search budget (default 4,000), including
a final check and refinement with a denser surface and image raster. The best
checked result becomes **Seed**, ready for uncertainty searches and deformation.
The original reference is checked at the same density and retained if it fits
better. **Cancel best-fit search** stops optimization and retains the best checked
result so far. Existing saved member files remain available; the current workspace
starts from the new undeformed Seed. **Save Session** saves its parameters, fit
report and your outlines.

The objective minimizes mean squared outline RMS in projected solar radii across
the traced view/tier components, with arclength weighting within each component.
Partial arcs and gaps are preserved; uncertainty allowances are used in the later
ensemble search. The displayed RMS is the square root of this objective. A finite
search finds the best checked candidate it encounters, without guaranteeing a
global optimum. Multiple spacecraft views help resolve direction and depth; one
view or short partial arcs can admit several geometries.

### Tie points

Turn on **Tie point** beside **Image appearance**, then click a feature in one
coronagraph view. A cross marks the point, and its line of sight is drawn in magenta
in every other view: the same feature lies somewhere along that line. A view from the
same spacecraft shows a circle instead, because the whole ray falls on one pixel.
The line is straight in coronagraph images and curved in wide-angle imagers. Right-click
clears it, and a new click replaces it. Tie point turns off Image zoom and outline
editing, and turning either back on ends it. The line clears when the images change.

## 3. Create an ensemble

Open **CME members → Get GCS ensembles…**. Choose the member count, parameter
ranges and outline allowances, then **Start search**. Members appear as they
are found; **Cancel** keeps the results so far. **Show ensemble histogram** opens
the GCS parameter distributions and lets you save the figure.

The histogram window also compares measured properties of the original and
deformed volumes. Choose **Bulk shape parameters** for bulk latitude/longitude,
leading height, shape tilt and full angular width along the tilt axis. Overlaid
and side-by-side plots share their axes. For a regular GCS, outer angular
width includes its tube thickness and equals 2 × (half-angle + arcsin(κ)).
The circled information icon explains the definitions. Calculations run in the
background and are cached for reuse.

## 4. Deform the shapes

Click **Deform GCS shape**, choose the number of shape controls and CPUs, then
start. Each member keeps its GCS parameters while its volume is deformed.
The fit automatically works from a coarse grid up to your requested control
count, carrying the shape forward and keeping the best independently checked
result. A retained shape is also kept if the new stages do not improve it.
Select a row to watch its progress or inspect its result. Green shows GCS;
orange shows the deformation. **Restore GCS shape** removes the deformation.

## 5. Explore the magnetic field

Set poloidal/toroidal flux, helicity sign and axial polarity in **Event setup**.
Defaults are **25 × 10²¹ Mx**, **7 × 10²¹ Mx**, **+1**, **+1**, respectively.
**Front/legs winding ratio** defaults to **1** for uniform reference winding.
Set it to **3** for three times the leg winding rate per unit reference-axis
length in the curved front, with smooth transitions into the legs. The fluxes
set total turns.
Use **View → Field lines on images** in Coronagraphs, or
**View → Magnetic field lines** in **3D CME**. View also controls visible layers
and shell opacity. Changing magnetic inputs updates the visible field.

## Save and export

**Save Session** keeps the fits, outlines, members and display settings for
reopening. **Export** offers shapes, magnetic fields, or both, in JSON/NPZ/VTK.
`member_0000` is Seed; `member_0001`, `member_0002`, … match the ensemble table.
**Clear ensemble** returns to Seed only. Event settings can be saved as JSON and
reopened with `python launch.py --config event.json --setup`.

Magnetic fluxes are user-supplied prescriptions. Ensemble members describe the selected
search and outlines. Calibrated confidence intervals require an additional
statistical model.

## Reference

See the [export format](shape_format.md), [attribution](../NOTICE) and
[MIT license](../LICENSE).

## COR1 Beacon enhancement

STEREO-A/B COR1 views offer **Science**, **Enhanced Science**, **Beacon**, and
**Enhanced Beacon** above each image. Both enhanced modes use the bundled full-field
COR1 model (`models/cor1_fullfov_fluxflow_4x`), fine-tuned from the original 23,000-update
checkpoint on each frame's whole calibrated field: about 1.45–4.45 solar radii on
STEREO-A and 1.57–5.0 on STEREO-B, a circular field stop clipped by the square detector.
Leave the model path blank; the application locates its own weights, calibration tables,
and inference code.

The complete COR1 runtime is included: archive sequence selection, native Python
calibration, separate current/reference preparation, and 640 × 640 full-field enhancement.
No research database, separate project checkout, or IDL/GDL installation is
required. Standard event beacon FITS retrieval uses the public STEREO archives.
Enhanced products retain source clocks and hashes and are labelled model
estimates rather than independent observations.

See [COR1 calibration, model details, and offline verification](cor1_calibration.md).
Run `python -m src.cor1.selftest` to validate the bundled beacon-only examples.
