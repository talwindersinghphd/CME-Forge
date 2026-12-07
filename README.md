# CME-Forge

**Multi-view 3D reconstruction of coronal mass ejections, from raw coronagraph images to
ensembles of deformed CME shapes with magnetic fields.**

CME-Forge is a desktop application for heliophysics research. It downloads and calibrates
coronagraph images from several spacecraft. You trace the CME in each view, and it fits a
3D model to those outlines. It then measures the fit's uncertainty, deforms each shape
beyond the GCS model to match the outlines, and fills the volume with a magnetic flux rope.

![CME-Forge fitting the 2010-08-31 CME in merged STEREO-A COR1+COR2, STEREO-B COR1+COR2 and SOHO C2+C3 views](docs/images/deformed-members.png)

<sub>Every figure below shows the CME of 2010-08-31 at 22:24 UTC, seen by STEREO-A,
STEREO-B and SOHO. Green shows the fitted GCS model, orange the deformed CME and
cyan the traced outlines.</sub>

## Capabilities

- **Multi-mission image access**: SOHO/LASCO, STEREO COR1, COR2, HI-1 and HI-2,
  PSP/WISPR, Solar Orbiter Metis and SoloHI, and Proba-3/ASPIICS. Images download from the
  public archives automatically, or load from local FITS files.
- **Machine-learning image enhancement**: low-resolution STEREO Beacon and Science images
  are restored with bundled full-field models.
- **Image appearance**: brightness and contrast for every panel, set separately for each
  camera of a merged panel and for STEREO Science and Beacon.
- **LASCO time interpolation**: predicts C2 and C3 frames at the exact event time from
  the exposures before and after it.
- **Merged cameras**: shows C2+C3 or COR1+COR2 as one panel on a shared grid.
- **Tie points**: draws the line of sight of a clicked feature in every other view.
- **GCS and cone models**, with **automatic best-fit search** against traced outlines.
- **Uncertainty ensembles** with parameter histograms.
- **Shape deformation** beyond the GCS model, with **bulk properties** measured before and
  after deformation.
- **Magnetic flux-rope fields** inside the deformed volume, drawn on the images and in 3D.
- **Export** of shapes and fields as JSON, NPZ and ParaView-ready VTK.

## Install and launch

Runs on Windows, macOS and Ubuntu. Python 3.11 and Conda are recommended.

```sh
git clone https://github.com/talwindersinghphd/CME-Forge.git
cd CME-Forge
conda env create -f environment.yml
conda activate CME-Forge
python launch.py
```

With an existing Python environment, run `python -m pip install -r requirements.txt` instead.
The bundled **2012-07-12 STA/STB COR2** example works offline on a fresh installation.

## Supported instruments

| Spacecraft | Instrument | Images |
| --- | --- | --- |
| SOHO | LASCO C2, C3, merged C2+C3 | NRL Level-0.5, calibrated by CME-Forge, with **Nearest / Lower / Upper / Interpolated** time selection. Recent dates use the quicklook stream. |
| STEREO-A, STEREO-B | SECCHI COR1, COR2, merged COR1+COR2 | **Science**, **Enhanced Science**, **Beacon**, **Enhanced Beacon** |
| STEREO-A, STEREO-B | SECCHI HI-1, HI-2 | L2 background-subtracted |
| Parker Solar Probe | WISPR-I, WISPR-O | L3 (L2 before L3 release) |
| Solar Orbiter | Metis, SoloHI | Metis L2 total brightness; SoloHI L2 tiles, mosaicked |
| Proba-3 | ASPIICS | L3 merged total brightness |
| Any | Local FITS files or folders | Used in place of the downloads |

Every view keeps its own detector WCS and observer position. The model is therefore
projected exactly into each view, from PSP's perspective near the Sun as well as from 1 au.
See [mission instruments](docs/mission_instruments.md) for each product and its
selection rules.

## Walkthrough: the 2010-08-31 CME

### 1. Set up an event

Enter one or more UTC times, add a view for each spacecraft and instrument, and choose the
CME model (**GCS** or **Cone**) and the image difference. Here, STEREO-A and STEREO-B use
merged **COR1+COR2** and SOHO uses merged **C2+C3**, so each spacecraft gets a single panel
that spans both cameras.

<img src="docs/images/event-setup.png" alt="Event setup with merged COR1+COR2 views for STEREO-A and STEREO-B and C2+C3 for SOHO" width="70%">

### 2. Enhance STEREO Beacon and Science images

Each STEREO COR panel switches between four sources without losing your outlines, zoom or
fit:

- **Beacon**: the low-resolution real-time stream.
- **Enhanced Beacon**: Beacon restored with a bundled full-field model. COR2 goes from
  256 × 256 to 1216 × 1216 pixels.
- **Science**: the calibrated image from the STEREO archives.
- **Enhanced Science**: Science with the same model applied, which reduces noise.

Enhanced images are labelled **MODEL ESTIMATE**. They are cleaned-up views, not
measurements.

![STEREO-B COR1+COR2: Beacon, Enhanced Beacon, Science and Enhanced Science](docs/images/enhancement.png)

In this event the Beacon background is 42 minutes late, and the panel title flags it in
red. See [full-field enhancement](docs/full_field_enhancement.md), and the
[COR1](docs/cor1_calibration.md) and [COR2](docs/cor2_calibration.md) calibration notes.

### 3. Adjust brightness and contrast

A faint CME often needs more contrast before you can trace it. **Image appearance** gives
every panel its own brightness and contrast sliders, with contrast from 10% to 500%.

- A merged panel has a separate pair for each camera, because COR1 and COR2 (or C2 and C3)
  need different stretches.
- STEREO panels keep separate settings for Science and for Beacon. Enhanced Science uses
  the Science settings, and Enhanced Beacon uses the Beacon settings.

The settings are saved with the session, and **Reset this image** restores the defaults.
For this event, both Beacon and Science needed more contrast. The panels in this README
use the settings below.

![Default and raised contrast: STEREO-B Science (COR1 445%, COR2 159%) and STEREO-A Beacon (COR1 463%, COR2 315%)](docs/images/contrast.png)

<sub>Left to right: STEREO-B Science at default contrast, then raised; STEREO-A Beacon at
default contrast, then raised.</sub>

<img src="docs/images/image-appearance.png" alt="Image appearance dialog with COR1 and COR2 sliders for the STEREO-A Beacon and STEREO-B Science panels" width="40%">

### 4. Interpolate LASCO frames to the event time

LASCO exposures rarely match the STEREO times. **Interpolated** uses the bracketing
exposures to predict the C2 and C3 images at the event UTC. Here, C2 22:21→22:33 and
C3 22:15→22:27 give a frame at 22:24, the STEREO time. Predicted frames are labelled
**MODEL PREDICTION** and are not used as independent observations.

![SOHO C2+C3: Lower observed, Interpolated at 22:24 UTC, and Upper observed](docs/images/interpolation.png)

The bundled models were trained on CMEs faster than 800 km/s. Accuracy on other CMEs has
not been established.

### 5. Tie points across views

Turn on **Tie point** and click a feature in one view. Its line of sight appears in magenta
in every other view, and the same feature must lie somewhere along that line. Here, a point
on the STEREO-A leading edge gives lines that cross the traced front in both STEREO-B and
SOHO, so the three outlines follow the same structure.

![Tie point: a click on the STEREO-A front draws its line of sight in STEREO-B and SOHO](docs/images/tie-point.png)

### 6. GCS and cone models

Choose the model in Event setup:

- **GCS** (graduated cylindrical shell): a flux-rope shell with six parameters: latitude,
  longitude, tilt, apex height, half-angle and aspect ratio.
- **Cone**: the rounded, Sun-rooted volume of
  [NOAA SWPC's PyCAT](https://github.com/NOAA-SWPC/pycat-ui), with four parameters:
  latitude, longitude, axial height and half opening angle.

Both models share the outline editor, ensembles, deformation, histograms and export. Only
GCS has a magnetic field.

![The 2010-08-31 CME fitted with GCS (left) and with a cone (right)](docs/images/models-3d.png)

### 7. Automatic fitting

Trace the visible CME edge in each view, marking clear and uncertain segments, then click
**Find best-fit GCS** (or **Find best-fit Cone**). The search:

- estimates a starting direction from the outlines and the spacecraft positions;
- searches globally on several CPUs, then refines the most promising fits;
- shows a live green preview on every panel while it runs.

The best checked fit becomes **Seed**, the reference for the steps that follow.

![Traced outlines (cyan) and the best-fit GCS (green) in all three views](docs/images/fit-outlines.png)

### 8. Uncertainty ensembles and histograms

**Get GCS ensembles…** searches the parameter ranges for shapes whose projections stay
within the outline allowances, until it has the number of members you asked for. For this
event, 100 members were accepted out of 73,931 candidates. The green band shows the spread of their projected outlines. **Show ensemble
histogram** gives each parameter's distribution, with the Seed fit marked as a dashed line.

![The GCS ensemble of 100 members over the traced outlines](docs/images/ensemble.png)

<img src="docs/images/histograms.png" alt="Histograms of the six GCS parameters across the ensemble" width="70%">

### 9. Deform the shapes

**Deform GCS shape** fits a smooth deformation of each member's volume to the outlines,
keeping its GCS parameters fixed. The deformation works from coarse to fine controls, and
the map is certified one-to-one, so the volume never folds over itself. The orange shape
(top of this page) follows the traced edges where the regular GCS shell (green) cannot.

### 10. Bulk properties after deformation

Choosing **Bulk shape parameters** in the histogram window compares measured properties of
the original and deformed volumes: bulk latitude and longitude, leading height, tilt and
full angular width. Here, deformation narrows each distribution. It widens the CME from
about 61° to about 73° and reduces its tilt from about 62° to about 47°.

<img src="docs/images/bulk-histograms.png" alt="Bulk shape parameters of 100 original GCS and 100 deformed members" width="70%">

### 11. Magnetic field

Set the poloidal and toroidal flux, helicity sign, axial polarity and front-to-legs winding
ratio in Event setup. Here they are 9 × 10²¹ Mx, 3 × 10²¹ Mx, +1, +1 and 3. CME-Forge then
fills the deformed volume with a flux-preserving field. Field lines, coloured by |B|, can
be shown on the coronagraph images (**View → Field lines on images**) and in **3D CME**.

<img src="docs/images/magnetic-coronagraphs.png" alt="Field lines of the deformed CME projected onto the three coronagraph views" width="57%"> <img src="docs/images/magnetic-3d.png" alt="The deformed CME and its magnetic field lines in 3D" width="41%">

The fluxes are prescribed by the user, not inferred from the images.

### 12. Save and export

**Save Session** keeps the outlines, fits, members and display settings, ready to
reopen. **Export** writes **shapes only**, **magnetic fields only**, or **both** for every
checked member:

| File | Contents |
| --- | --- |
| `shape.json` | Reference model, deformation coefficients, validity certificate and fit provenance |
| `shape.npz` | Reference and deformed surface samples, with triangle connectivity |
| `surface.vtk` | Surface readable by ParaView, in HGS Cartesian cm |
| `magnetic_field.json`, `field_lines.npz`, `field_lines.vtk` | Field prescription, field-line samples and B vectors |

`member_0000` is Seed. `ensemble.json` and `members.csv` record member identity and fit
metadata. Event settings save as JSON and reopen with
`python launch.py --config event.json --setup`.

## Documentation

- [User guide](docs/user_guide.md): every control and option in detail, including LASCO
  calibration and pointing, the STEREO sources, CPUs and search budgets.
- [Export format](docs/shape_format.md), [mission instruments](docs/mission_instruments.md)
  and [bundled models](models/README.md).

Ensembles describe the outlines and search settings you chose. Calibrated confidence
intervals would require an additional statistical model.

## License

[MIT](LICENSE). See [NOTICE](NOTICE) for attribution.
