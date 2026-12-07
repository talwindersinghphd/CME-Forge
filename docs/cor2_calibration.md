# COR2 Beacon calibration and enhancement

CME-Forge selects STEREO-A or STEREO-B level-0.5 COR2 `d7` total-brightness
exposures near the requested UTC. The FITS exposure midpoint sets the
observation time. The reference must precede the current exposure and use
the same observing mode. The supported data are rectified full-detector
images with known binning, complete telemetry, and digital-number units.
Images with insufficient calibrated support in the 3–15 solar-radius annulus
are rejected.

The built-in Python calibration follows the COR2 procedures documented by the
[SECCHI_PREP users guide](https://soho.nascom.nasa.gov/solarsoft/stereo/secchi/doc/cor_prep.html).
It reverses the onboard processing, removes the bias, accounts for summing
and exposure duration, applies the instrument-specific radiometric factor
and vignetting correction, and corrects optical distortion. It preserves
guide-corrected archive pointing or applies the SECCHI guide-table and
spacecraft roll correction without telemetry jitter. The detector and
saturation masks propagate through the calibrated geometry. CME-Forge projects
both exposures onto the current observer's solar-north-up grid before
subtraction, retaining signed mean solar brightness and the common support.

Enhanced Beacon uses the same observed base difference as the Beacon display, which
covers the frame's full calibrated field. The bundled full-field FluxFlow 4× model
estimates a residual around a periodic, smoothed bicubic estimate. It runs eight Euler
steps for each of three draws on the 2.5–17.5 solar-radius polar grid and projects their
median back to a 1216 × 1216 image (for a 256 × 256 beacon). The target and reference
Beacon FITS hashes provide a reproducible seed at inference. The result is labelled a
model estimate. Products store input times, source URLs and FITS SHA-256 hashes, plus the
checkpoint hash and training metadata. See [full-field enhancement](full_field_enhancement.md).

## Science exposures

Science mode uses the full-resolution `d4` total-brightness exposures from the same archive
listings (NRL postflight L0, then the STEREO Science Center). A 2048-pixel exposure is
calibrated per pixel through the onboard-processing reversal and bias removal, then each
2×2 block is averaged. The 1024-pixel vignetting, mask and distortion tables then apply,
and saturation is masked for any block that contains a saturated pixel. The product is the
base difference against an earlier `d4` exposure in the same mode on a 1216 × 1216 grid
(±18.4 R☉, 29.4″ pixels). For a Raw event, the product is the calibrated brightness itself.

On STEREO-A, the `d4` exposure 2024-01-15 11:23:30 and the `d7` beacon written 24 s later
were both calibrated and compared on a common grid. Brightness agreed with a median ratio
of 1.005 (5th–95th percentile 0.999–1.017) over 3–15 R☉, and the best alignment shift was
0 within the 0.25 beacon-pixel search step. Before the reduction was changed from a sum to
a mean, the ratio was 4.02, as expected for summed pixels.

## Bundled calibration tables

`src/cor2/secchi_cor2_tables.npz` has SHA-256
`6141ab0390527c9298a809239998194048446693110f2360917d40616f0d905d`. It
contains the 128, 256, 512 and 1024 pixel vignetting and detector support
arrays derived from SolarSoft `GET_CALIMG` and `GET_SMASK`. Vignetting is
stored in float32 and support as Boolean pixels, including the
post-conjunction STEREO-A mask. The vignette rotates 180 degrees for those
exposures. Guide arrays retain the valid calibration changes from the
`FLG=1` entries, with times in seconds since 1979-01-01 and the raw
`CG2` and `CG4` calibration values. The optical distortion table records
the lattice diagonals used by the GDL reference warp.

The original vignetting and detector masks are from the
[SECCHI SolarSoft calibration directory](https://soho.nascom.nasa.gov/solarsoft/stereo/secchi/calibration/).
Guide calibration is from the
[SECCHI SolarSoft guide telescope directory](https://soho.nascom.nasa.gov/solarsoft/stereo/secchi/data/gt/).

| Source file | SHA-256 |
| --- | --- |
| `20060929_vignet_vCc2A.fts` | `18a4e2dc06bcb65c40a1ba79e65fbf9a60522c04b91bd1226209783aa503afa6` |
| `20140723_vignet_vCc2B.fts` | `3236223ca7240e4aa84ac2870fc36413fa6c1810fb8a4028175f0c4c1a80b9af` |
| `cor2A_mask.fts` | `7cde9474fa9d1fe93d9a6ff08464598d5d2250b423b00be449ca24b2ec7ca606` |
| `cor2B_mask.fts` | `3550beeda12e52baefc1fe6d2eed33a5ba6383fb6524a215287762df346e802f` |
| `secchi_gtdbase.geny` | `9dee81dd3c00380f35fa81ca391d682d68af1a0e754e13b4883f049e6b4e9c07` |

## Calibration verification

Archived SolarSoft/GDL base differences for STEREO-A and STEREO-B, including
STEREO-A after the conjunction flip, had identical validity masks in the
comparison. RMS differences were below 0.5% of the per-image brightness
scale (80th percentile of absolute valid difference brightness). For older
STEREO-A exposures that needed guide-table pointing, the tested WCS positions
were within 0.063 arcseconds of the reference. These results measure
agreement with the previous app calibration, including numerical differences
from reprojection and interpolation.
