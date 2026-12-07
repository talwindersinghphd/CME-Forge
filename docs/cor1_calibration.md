# COR1 Beacon enhancement

For STEREO-A or STEREO-B, select **COR1**, then use **Science**, **Beacon**, or
**Enhanced Beacon** above the image. Enhanced Beacon automatically uses the
bundled COR1 model. The model path can remain blank. A background UTC override
chooses the pre-event reference; otherwise the normal background settings apply,
with a one-hour default when raw mode supplies no reference.

The application includes the weights, Python inference and preprocessing,
calibration tables, and offline validation examples. Install the repository's
requirements in the environment used to launch CME-Forge. No research checkout,
training database, parent COR2 checkpoint, or IDL/GDL/SolarSoft installation is
needed. Event-specific beacon FITS files are retrieved from the normal public
STEREO archives and cached within CME-Forge.

## Observed beacon preparation

The runtime merges the sequence and image catalogues from the official level-0.5
and beacon archives. Selection uses FITS exposure clocks. A COR1 total-brightness
sequence requires all three polarizer angles, 0/120/240 degrees, one OBS_ID,
chronological IMGSEQ 0/1/2, and a duration no greater than 90 seconds. Repeated
angles, missing components and command restarts cannot bridge sequences.
Onboard total-brightness frames with POLAR=1001 are also recognized.

Current and reference sequences must use the same observing mode, binning and
polarizers, with matching exposure durations. The complete reference must
precede the current sequence. Full-detector, rectified, unsaturated DN exposures
at 128, 256 or 512 pixels are supported; incomplete telemetry is rejected.

Python calibration follows the pinned SECCHI_PREP/COR1_CALIBRATE recipe: undo
SEB image processing, subtract the summing-corrected bias, normalize exposure,
apply the camera flat field, and apply the time-dependent COR1 sensitivity
factor and summing correction. The optional onboard-total factor follows
GET_CALFAC. The detector mask, missing support, archive pointing and actual
clocks are retained. The COR2 optical warp is not applied to COR1. Beacon keeps the
observed brightness (no monthly background), as its models were trained; Science
subtracts the monthly background (below).

Each component is calibrated and reprojected independently before the 2/3
polarizer sum; onboard total brightness uses weight 1. Current and observed
reference brightness are then subtracted on the same 160x160 north-up/east-left
helioprojective grid, covering +/-5.25 solar radii at the original 128 px / +/-4.2
solar-radius pixel scale. All calibrated support is kept (about 1.45–4.45 solar radii
on STEREO-A and 1.57–5.0 on STEREO-B, a circular field stop clipped by the square
detector). Brightness normalization still uses 1.5–4 solar radii. Signed MSB values and
common valid support are preserved.

## Science sequences

Science mode applies the same calibration to the 512-pixel science polarizer triplets
(`x4c1`) in the L0 `seq` listings. Through at least 2012 these are SERIES triplets that share
one OBS_ID with IMGSEQ 0, 1, 2. By 2024, STEREO-A also takes NORMAL triplets: three separate
exposures 18 s apart, each IMGSEQ 0, with increasing OBS_IDs. A NORMAL triplet is accepted only
when the exposure times agree within 0.5%. The beacon limits still apply: gaps of at most 45 s
and a span of at most 90 s. Components are combined as 2/3 of their sum on a 640 × 640
full-field grid (±5.25 R☉) and differenced against an earlier compatible triplet. A Raw event
keeps the total brightness.

Verification:

* **2012-07-12, science against beacon.** The 17:00 science triplet against the 17:05 beacon
  triplet, compared on the beacon grid, gave median brightness ratios of 0.9999 on STEREO-A
  and 0.9996 on STEREO-B (5th–95th percentile within about 1.5%).
* **2024-01-15, NORMAL against SERIES.** The NORMAL triplet at 00:11 against the SERIES
  triplet at 00:12 gave a median ratio of 1.014. The SERIES exposures last 0.1 s and the
  NORMAL ones 1.4 s.

### Monthly background

As in COR1_CALIBRATE, each Science component has the SECCHI monthly-minimum background for
its polarizer (`mc1{A,B}_p000/p120/p240_YYMMDD.fts`; `pTBr` for onboard total brightness)
subtracted in DN/s. This happens after exposure normalization and before the flat field
and calibration factor. The files come from the SECCHI background archive at the STEREO
Science Center (`secchi_backgrounds/{a,b}/monthly_min/`, dated the 7th, 17th and 27th).

Selection follows SCC_GETBKGIMG (`scc_getbkgimg.pro` revision 1.109, SHA-256
`b02fd21b2eaac621739c7b2f845dc180b61b8c8b4e2fdc4749911dee01b896da`) as COR1_CALIBRATE calls
it, without interpolation or roll matching:

* The file for the image's day is used if it exists.
* Otherwise days 1–30 before and after are searched together, and the closer file by
  DATE-AVG is taken.
* The search never crosses a listed COR1 event (repoints, dust events, exposure changes,
  the 2015 and 2023 conjunction flips).
* The background is averaged to the image size and scaled by 4^(IPSUM difference). It is
  skipped, and the skip recorded, when CCDSUM differs.

Each component's lineage records the file, URL and SHA-256.

Subtracting the background removes the instrumental stray-light ring from Raw images and
leaves the corona above its monthly minimum. For E21 (STEREO-A, 2024-09-30), the result
matches Helioviewer's background-subtracted COR1 image of the same exposure, including a
residual arc and streak below the occulter that were brighter in the 09-27 background. A
base difference changes little, because both exposures usually take the same background
file.

## Selected model

`models/cor1_fullfov_fluxflow_4x/best.pt` is the bundled full calibrated-field COR1
model, fine-tuned from the earlier 23,000-update 1.5–4 solar-radius checkpoint:

- Selected update: 60,000 (normalized MAE on 278 validation event pairs).
- Frozen split: 9,054 training, 353 validation and 339 test pairs (unchanged).
- Test (339 pairs), asinh MAE against calibrated science: 1.5–4 R☉ 0.624 (earlier
  model 0.644, lower on every pair); beyond 4 R☉ 0.420 (beacon only 0.449).

The 4x FluxFlow model uses a 72x384 polar beacon grid from 1.40 to 5.15 solar radii
and a periodic bicubic anchor. The outermost beacon pixel is dropped before inference.
The 80th percentile of absolute valid beacon brightness inside 1.5–4 solar radii
supplies the normalization. The ordered current/reference **beacon** FITS hashes seed the
eight-step, three-draw sampler; its aggregate is a median in signed asinh units.
Science pixels, science identities and catalogue/event labels are not inference
inputs. Output is a 640x640 generated MSB base difference with beacon-derived
valid support. Generated images are labelled model estimates and are never
recorded as independent observations or physical constraints.

Training coverage was 2007–2022. Event-window CME visibility and pre-event quiet
labels remain unreviewed. The parent checkpoint is provenance metadata only.

## Bundled calibration and verification

`src/cor1/secchi_cor1_tables.npz` contains lossless float32 flat fields and Boolean
detector masks exported from the official GET_CALIMG and GET_SMASK routines for
each supported binning, including STEREO-A's conjunction flip. The calibration
manifest records its checksum, the original COR1-A/B flat-field and mask hashes,
and the exact SolarSoft source hashes used for the export.

The upstream calibration data and routines are available from the
[SolarSoft SECCHI calibration directory](https://soho.nascom.nasa.gov/solarsoft/stereo/secchi/calibration/)
and [SolarSoft preparation routines](https://soho.nascom.nasa.gov/solarsoft/stereo/secchi/idl/prep/).

Run the included offline checks from the repository root:

```sh
python -m src.cor1.selftest
```

The three frozen examples cover STEREO-A before/after the orientation flip and
STEREO-B, with 18 raw beacon exposures in total. Checks compare native calibration
and WCS, the original 1.5–4 solar-radius preparation (central crop of the full-field
product), complete sequence selection, raw-to-enhanced products with the bundled
full-field model, and generated-product provenance. Test transport is supplied by the
packaged fixtures in `src/cor1/fixtures/`; no network or science frames are required.
CPU results are compared with the saved full-field reference outputs with explicit
floating-point tolerances.

Weights, tables and fixtures use ordinary Git binary files. Keep `src/cor1/` and
`models/cor1_fullfov_fluxflow_4x/` when distributing the app.
