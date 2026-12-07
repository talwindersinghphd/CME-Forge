# WISPR, Metis, SoloHI, ASPIICS and STEREO HI

CME-Forge fits GCS and cone models to these instruments in the same way as to LASCO and
STEREO COR. Every image keeps its own detector WCS and observer position, and the model is
projected through that WCS. The views need no common pointing, Sun centring or distance:
PSP at 10 R☉, Solar Orbiter at 0.3 au and STEREO-A at 1 au can be fitted together.

| Spacecraft code | Instrument codes | Product used | Archive |
|---|---|---|---|
| `PSP` | `WISPR-I`, `WISPR-O` | NRL L3 (background subtracted) when released for the date, otherwise L2 | [wispr.nrl.navy.mil](https://wispr.nrl.navy.mil/data/rel/fits/) |
| `SOLO` | `METIS` | L2 visible-light total brightness (`metis-vl-tb`) | [ESA SOAR](https://soar.esac.esa.int/) |
| `SOLO` | `SOLOHI` | L2 tiles 1–4 (`solohi-Nft`), mosaicked | ESA SOAR |
| `PROBA3` | `ASPIICS` | L3 merged wideband total brightness (`aspiics_bt_l3`) | [ROB P3SC](https://p3sc.oma.be/P3SC_archive/) |
| `STA`, `STB` | `HI1`, `HI2` | L2 background-subtracted MSB (`2bh1*_br01`, `2bh2*_br03`; longer windows if absent) | [STEREO Science Center](https://stereo-ssc.nascom.nasa.gov/data/ins_data/secchi/secchi_hi/L2/) |

None of the archives needs a login. Downloads and day listings are cached in
`data/cache/missions/`. Listings for days more than three days old are kept; recent days
are refreshed after 15 minutes. A transfer is cached only when the file is a complete FITS
file. The ASPIICS archive can be slow (about 100 kB/s; a 17 MB L3 file takes 2–3 minutes).

Older configurations that use `HISTA`/`HISTB` with `HI` still open. They mean HI-1 on
STEREO-A/B and use the same loader.

## Choosing images

* **Time.** The exposure whose midpoint is nearest the event UTC, within ±12 h. Archive
  listings give exposure starts, so a nominal half exposure is added: about 15 min for
  HI-1 and 50 min for HI-2, whose images sum many exposures. Seconds for the other
  instruments. In local FITS, `DATE-AVG` is used when present. The map date is set to
  `DATE-AVG`, so titles, time warnings and the model epoch use the exposure midpoint.
* **Background.** With a fixed or running background, the exposure nearest the requested
  background UTC that precedes the target. For WISPR, the background uses the same level
  (L3 or L2) as the target.
* **SoloHI tiles.** The tile nearest the event time defines the grid. Other tiles are
  added when their nearest exposure is within 30 min of it. Each tile is interpolated onto
  the joint grid through world coordinates, and the title lists the tiles used.
* **Local FITS.** Image folder, file and `{time:...}` template sources work as for the
  other instruments. Headers identify the instrument (`INSTRUME`, `DETECTOR`, `BTYPE`,
  `FILTER`, `POLAR`). Metis UV and polarized products and ASPIICS Fe XIV/He I images are
  not used for a total-brightness view. Metis quality and error extensions are skipped.

## Image preparation

1. **Registration.** The background (and each SoloHI tile) is interpolated bilinearly onto
   the target grid through its WCS. A background taken at a different roll or pointing
   (PSP slews, Solar Orbiter rolls) therefore still registers with the Sun. Off-field
   pixels are masked: NaN, or Metis's zero fill.
2. **Binning.** Grids larger than 1100 pixels (ASPIICS 2048², large SoloHI mosaics) are
   averaged 2×2. CRPIX and CDELT are updated, so the WCS stays exact.
3. **Display filter.** Brightness falls by orders of magnitude with elongation. Each image
   is therefore shown with an elongation-graded filter: within each of 180 elongation
   rings, subtract the median and divide by half the 16th–84th percentile spread. This is
   the normalizing radial graded filter of Morgan, Habbal & Woo (2006), applied in
   elongation, so that it works for off-pointed heliospheric imagers too. Difference
   images are shown within ±3–6 ring spreads, and observed images between their 1st and
   99.7th percentiles. Brightness and contrast still adjust the display.

The filtered values are for viewing only. Outlines, distances and fits use only the WCS.

## Distances and fitting

Outline errors are measured in projected solar radii, as for the coronagraphs. Most
fields use the plane through the Sun centre normal to the observer–Sun line. A field
that reaches beyond 60° elongation (WISPR-O, HI-2) uses azimuthal equidistant
coordinates instead, `D/R☉ × elongation` along the position angle. Near the Sun these
equal the Sun-plane coordinates to first order, and they stay finite out to 180°.
Session files record which projection each view used.

The WISPR and SoloHI lens models (ZPN) and the HI projection (AZP) are undefined far
from the boresight. Model vertices outside the field or behind the camera would
otherwise have no pixel position and invalidate the silhouette. Those vertices alone use
the same pointing with an equidistant (ARC) projection, which places them outside the
field. Within the field, the silhouette is identical with or without them; this was
checked against densely sampled, exactly projected shells. Coronagraph images (TAN) are
projected exactly as before.

## Limits

* GCS and cone shells are optically thin silhouettes. When PSP is inside or beside the
  CME, WISPR sees the structure from within, and the outline may not be a silhouette edge.
* SoloHI tiles can be up to 30 min apart. The panel time is the reference tile's
  midpoint, and the exposure list in the session records every tile.
* HI-2 sums about 100 minutes of exposures, so a fast CME moves several solar radii
  during one image.
* L2 WISPR and SoloHI images contain the F-corona. Use a base or running difference.
