# Full-field STEREO enhancement

Enhanced Beacon and Enhanced Science for STEREO-A/B COR1 and COR2 use models fine-tuned on
each frame's **whole calibrated field**. The earlier models only saw a fixed annulus
(COR1 1.5–4, COR2 3–15 solar radii). There is one model pass per image: no second outer pass,
no blending and no seam.

## Calibrated field

SECCHI calibration is valid inside a fixed angular aperture, measured on calibrated frames:

| | inner edge | outer edge |
|---|---|---|
| COR2-A | ~2.5 R☉ | ~15.2 R☉ |
| COR2-B | ~3.0 R☉ | ~17.3 R☉ (B was farther from the Sun) |
| COR1-A | ~1.45 R☉ | 3.75–4.45 R☉ by position angle |
| COR1-B | ~1.57 R☉ | 4.0–5.0 R☉ by position angle |

The COR1 outer edge is the circular field stop clipped by the square detector. Helioviewer
images extend farther, but there is no calibrated signal there to train on.

## Models

| | polar grid | beacon → enhanced | fine-tuning | selected |
|---|---|---|---|---|
| `models/cor2_fullfov_fluxflow_4x` | 2.5–17.5 R☉, 120 × 768 | 304 → 1216 px over ±18.4 R☉ | 38,241 pairs from the 420,000-update COR2 model | update 28,000 |
| `models/cor1_fullfov_fluxflow_4x` | 1.40–5.15 R☉, 72 × 384 | 160 → 640 px over ±5.25 R☉ | 9,054 pairs from the 23,000-update COR1 model | update 60,000 |

The models keep the original pixel scale, polar row spacing, network, loss and sampler.
The sampler takes 8 Euler steps and 3 seeded draws, combined by their median. Brightness
normalization still uses the original annulus, and each frame's validity mask decides
which pixels are used. The outermost beacon footprint pixel is dropped before inference.
Edge pixels are outliers that the capped model residual cannot correct; in an earlier
version they produced striped rims.
`src/fullfov.py` holds the geometry (no PyTorch), and `src/fullfov_model.py` holds the
inference.

## Held-out test results

Error is asinh MAE against the calibrated science difference.

| | core annulus: previous model → full-field | outside the old annulus: beacon-only → full-field |
|---|---|---|
| COR2 (528 pairs) | 0.359 → 0.355 | B outer 0.329 → 0.234 |
| COR1 (339 pairs) | 0.644 → 0.624 (better on every pair) | outer 0.449 → 0.420 |

Inside the occulter edge (COR2 < 3, COR1 < 1.5 R☉), beacon and science disagree for every
method, so this region has no skill.

## Enhanced Science

The selected Science image is processed in four steps:

1. It is resampled onto the model's training science grid: COR2 1216 px, COR1 640 px.
2. It is normalized by its own 80th-percentile |value|.
3. It is enhanced at its own resolution.
4. The 4× output is averaged 4×4 and registered back onto the original Science pixels.

Pixels outside the model radius range, and large constant regions inside the occulter
edge, are left empty. They are never filled with unprocessed Science pixels. Constant
regions elsewhere are kept, such as Helioviewer's clipped COR1 background.

The input is the displayed Science image: a calibrated archive image, a Helioviewer
JPEG2000 when the archives have none, or a local file. Accuracy against calibrated science was measured only for
calibrated inputs, so treat Enhanced Science as a cleaned-up view, not a measurement.

## Compatibility

Product and frame cache versions changed (`packaged-secchi-fullfov-v2`,
`packaged-cor1-secchi-fluxflow-fullfov-v2`, `science-fullfov-v4`), so older cropped products
are not reused; restart CME-Forge after updating. The earlier 3–15 / 1.5–4 solar-radius
models are no longer bundled or supported. `python -B -m src.cor1.selftest` checks that the
central crop of the full-field COR1 preparation reproduces the original preparation, and
that the full-field model reproduces its reference outputs.
