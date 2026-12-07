# Bundled 2012-07-12 example

STEREO-A and STEREO-B SECCHI/COR2 observations around 17:54 UTC, with pre-event
backgrounds around 16:24 UTC. The images were retrieved through Helioviewer
(STEREO/SECCHI COR2, NRL).

`manifest.json` retains source IDs, exposure times, filenames and checksums.
`data/` contains the original JPEG2000 images and `maps.npz`, a non-pickled cache
of decoded pixels, normalization coefficients and observer metadata. The cache
allows the example to open offline without decoding JPEG2000.

`manual_fit.json` and `manual_traces.json` provide an illustrative starting fit
and outlines. They are not a ground-truth reconstruction. Older linear outlines
can be converted through **Edit spline**. The GUI converts their older additive
outline allowances into the current percentage settings.

Launch `python launch.py` from the repository root and open the default event.
Your edits are saved under the ignored `sessions/` directory, leaving the bundled
observations unchanged.
