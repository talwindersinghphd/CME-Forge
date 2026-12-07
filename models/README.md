# Bundled inference models

The repository contains both trained camera-specific models, all runtime
inference/calibration code in `src/lasco/`, and the pinned calibration tables in
`lasco_calibration/`. No separate interpolation project, training database,
pretrained checkpoint download, or external Python environment is needed.
Install the repository's `requirements.txt` in the environment used to launch
CME-Forge. PyTorch 2.15 is included in those requirements.

| Camera | Checkpoint | Selected step | Exported contents |
| --- | --- | --- | --- |
| C2 | `c2_speed800_v1_joint/best.pt` | 6000 | Exact selected raw model state |
| C3 | `c3_speed800_v1_joint/best.pt` | 60000 | Exact selected EMA model state |

Each inference export retains all 204 selected tensors in their original dtype,
including the complete checkpoint-compatible module layout. Only optimizer
state, alternate raw/EMA state dictionaries and training bookkeeping are omitted.
No quantization or precision conversion is applied. Each file is approximately
42 MiB. `manifest.json` records the original full-checkpoint SHA-256, exported
file SHA-256 and a canonical hash of tensor names, dtypes, shapes and bytes.

The C2 and C3 training snapshots use identical inference architecture/math; their
weights are distinct. The package retains the periodic-angle/nonperiodic-radius
operators, symmetric inference, reference-only radial asinh normalization,
physical MSB brightness transport and support masks. Teacher and synthesis heads
remain in the strict checkpoint layout and are not called during prediction.
The RIFE MIT license is retained in `src/lasco/rife_signed/LICENSE`.

Calibration assets are stored as lossless gzip files. On first use of raw LASCO
data they are verified and expanded into `data/cache/lasco_calibration/`.
`lasco_calibration/manifest.json` records both compressed and original checksums,
sizes and source URLs. Archive images, daily exposure-factor files and SOHO
ephemerides are still retrieved from their normal online sources as required;
these are event inputs, rather than an external local project dependency.

The existing calibration scope/quality gates remain in force, including the
pinned stellar-pointing availability dates. These checkpoints were developed
for the speed-above-800-km/s cohort. Generated frames are labelled predictions,
and are not additional observations or independent physical constraints.

Ordinary Git stores the bundled files; Git LFS is not required. Keep the complete
`models/` directory when cloning or copying the application.

## STEREO COR1/COR2 enhancement

| Camera | Checkpoint | Selected update | Field |
| --- | --- | --- | --- |
| COR2 | `cor2_fullfov_fluxflow_4x/best.pt` | 28,000 | 2.5–17.5 R☉ polar, 304 → 1216 px |
| COR1 | `cor1_fullfov_fluxflow_4x/best.pt` | 60,000 | 1.40–5.15 R☉ polar, 160 → 640 px |

These full calibrated-field FluxFlow 4× models serve Enhanced Beacon and Enhanced Science.
They were fine-tuned on each frame's whole calibrated field from the earlier 3–15 / 1.5–4
solar-radius models, which are no longer bundled. Each `manifest.json` records the
checkpoint hash, geometry, training configuration, validation selection and held-out test
results. Native calibration and inference live in `src/cor1/`, `src/cor2/`, `src/fullfov.py`
and `src/fullfov_model.py`. Three offline COR1 fixtures (raw beacon FITS, their calibration,
the original preparation and full-field reference outputs) are in `src/cor1/fixtures/`.

Leave the model path blank in CME-Forge to use the bundled checkpoints. See
[full-field enhancement](../docs/full_field_enhancement.md) and
[COR1 calibration](../docs/cor1_calibration.md), and run `python -m src.cor1.selftest`
for the offline checks.
