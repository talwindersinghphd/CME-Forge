"""LASCO optical distortion with explicit source tables and validity domains.

This stage does not correct acquisition time, solar pointing, or spacecraft roll.
"""
from datetime import date
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
from .imagery import observation_time
from .lasco_calibration import LascoCalibrationError


def warp_geometry(header, shape):
    if header.get("INSTRUME") != "LASCO" or header.get("DETECTOR") not in ("C2", "C3"):
        raise LascoCalibrationError("Require LASCO C2/C3 geometry")
    if (tuple(int(header[k]) for k in ("R1COL", "R2COL", "R1ROW", "R2ROW")) != (20, 1043, 1, 1024)
            or int(header["SUMCOL"]) != 0 or int(header["SUMROW"]) != 0):
        raise LascoCalibrationError("Subfields/on-chip summing require separate spatial verification")
    sx, sy = int(header["LEBXSUM"]), int(header["LEBYSUM"])
    if sx != sy or sx not in (1, 2) or tuple(shape) != (1024//sy, 1024//sx):
        raise LascoCalibrationError("Require full-field isotropic native or 2x2 LEB sampling")
    if str(header.get("DISTCORR", "F")).strip().upper() in ("T", "TRUE", "1"):
        raise LascoCalibrationError("Optical distortion already applied")
    return sx


def occulter_center(header, c2_table, c3_table):
    """Original OCCLTR_CNTR table rules, without its undocumented fallback.

    The C2 table has two fixed-position slots per camera/filter; blank slots
    must be retained. C3 uses the nearest listed day, even after its last row.
    These centers describe the optical occultor, not the Sun's image location.
    """
    day = observation_time(header).date()
    detector = header["DETECTOR"]
    if detector == "C2":
        if str(header.get("FILTER", "")).strip().upper() != "ORANGE":
            raise LascoCalibrationError("Only the C2 Orange table slot is verified")
        lines = c2_table.decode("ascii").splitlines()[1:]
        # The preserved source supplies 19 of the 20 camera/filter entries;
        # READ_OCC_DAT leaves the unused final slot at its initialized zero.
        if len(lines) not in (38, 40):
            raise LascoCalibrationError("Unexpected fixed-slot occulter-center table")
        candidates = []
        # Camera index 1, filter index 3; two epochs per table entry.
        for slot in (16, 17):
            line = lines[slot]
            if not line.strip():
                continue
            try:
                epoch = date.fromisoformat(line[16:26].replace("/", "-"))
                center = [float(line[:7]), float(line[8:15])]
            except ValueError as error:
                raise LascoCalibrationError("Malformed C2 occulter row") from error
            if epoch <= day:
                candidates.append((epoch, center, slot+2))
        if not candidates:
            raise LascoCalibrationError("No dated C2 occulter row; source default not accepted")
        epoch, center, number = candidates[-1]
        body, rule = c2_table, "last dated C2 Orange slot not later than observation"
    elif detector == "C3":
        if str(header.get("FILTER", "")).strip().upper() != "CLEAR":
            raise LascoCalibrationError("Only C3 Clear geometry is verified")
        candidates = []
        for number, line in enumerate(c3_table.decode("ascii").splitlines()[2:], 3):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 3:
                raise LascoCalibrationError("Malformed C3 occulter row")
            epoch = date.fromisoformat(parts[0].replace("/", "-"))
            candidates.append((epoch, [float(v) for v in parts[1:]], number))
        if not candidates:
            raise LascoCalibrationError("Empty C3 occulter table")
        distances = [abs((epoch-day).days) for epoch, _, _ in candidates]
        if distances.count(min(distances)) != 1:
            raise LascoCalibrationError("Equidistant C3 epochs require source tie-rule verification")
        epoch, center, number = candidates[int(np.argmin(distances))]
        body, rule = c3_table, "nearest listed C3 day (original FIND_CLOSEST rule)"
    else:
        raise LascoCalibrationError("Unknown LASCO detector")
    center = np.asarray(center, dtype=float)
    if not np.isfinite(center).all() or np.any(center < 0) or np.any(center >= 1024):
        raise LascoCalibrationError("Invalid native occulter center")
    return center, {"center_native_zero_based_xy": center.tolist(), "selection_rule": rule,
                    "table_epoch": epoch.isoformat(), "observation_minus_table_days": (day-epoch).days,
                    "table_line_number": number, "table_sha256": hashlib.sha256(body).hexdigest(),
                    "solar_center": False, "source_default_used": False}


def distortion_radius(radius_native, detector):
    """Source DISTORTION_COEFFS with 0.021 mm/native pixel, in pixel units."""
    radius = np.asarray(radius_native, dtype=float)
    if not np.isfinite(radius).all() or np.any(radius < 0):
        raise LascoCalibrationError("Require finite nonnegative optical radii")
    if detector == "C2":
        coefficients = (0.0051344125, -0.00012233862, 1.0978595e-7)
    elif detector == "C3":
        coefficients = (-0.0151657, 0.000165455, 0.)
    else:
        raise LascoCalibrationError("Unknown LASCO distortion coefficients")
    mm2 = (radius*.021)**2
    return radius*(1+coefficients[0]+coefficients[1]*mm2+coefficients[2]*mm2**2)


@lru_cache(maxsize=1)
def _reference_diagonals():
    path = Path(__file__).parent/"data/lasco_warp_lattice.json"
    record = json.loads(path.read_text())
    bits = record["diagonal_bits_yx"]
    if (record["cells_per_axis"] != 32 or len(bits) != 1024 or set(bits)-{"0", "1"}
            or hashlib.sha256(bits.encode()).hexdigest() != record["diagonal_bits_sha256"]):
        raise LascoCalibrationError("Invalid LASCO reference lattice")
    return (np.frombuffer(bits.encode(), dtype=np.uint8) == ord("1")).reshape(32, 32), hashlib.sha256(path.read_bytes()).hexdigest()


def warp_control_points(header, shape, center_native):
    factor = warp_geometry(header, shape)
    center = np.asarray(center_native, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all() or np.any(center < 0) or np.any(center >= 1024):
        raise LascoCalibrationError("Require a finite native occulter center inside the detector")
    x, y = np.meshgrid(np.arange(0, 1025, 32, dtype=float)/factor,
                       np.arange(0, 1025, 32, dtype=float)/factor)
    points = np.column_stack([x.ravel(), y.ravel()])
    delta = points-center/factor
    radius = np.linalg.norm(delta, axis=1)*factor
    corrected = distortion_radius(radius, header["DETECTOR"])
    scale = np.divide(corrected, radius, out=np.ones_like(radius), where=radius > 0)
    return points, center/factor+delta*scale[:, None]


def _coordinate_mapper(header, shape, center_native):
    factor = warp_geometry(header, shape)
    _, source = warp_control_points(header, shape, center_native)
    diagonal, _ = _reference_diagonals()
    grid, spacing = source.reshape(33, 33, 2), 32./factor

    def interpolate(query):
        query = np.asarray(query, dtype=float)
        if query.ndim != 2 or query.shape[1] != 2:
            raise LascoCalibrationError("Require Nx2 output coordinates")
        normalized = query/spacing
        finite = np.isfinite(normalized).all(axis=1) & (normalized >= 0).all(axis=1) & (normalized <= 32).all(axis=1)
        safe = np.clip(np.where(np.isfinite(normalized), normalized, 0.), 0., 32.)
        cells = np.clip(np.floor(safe), 0, 31).astype(int)
        u, v = (safe-cells).T
        ix, iy = cells.T
        a, b, c, d = grid[iy, ix], grid[iy, ix+1], grid[iy+1, ix], grid[iy+1, ix+1]
        main = diagonal[iy, ix]
        w00 = np.where(main, np.where(v <= u, 1-u, 1-v), np.maximum(1-u-v, 0))
        w10 = np.where(main, np.maximum(u-v, 0), np.where(u+v <= 1, u, 1-v))
        w01 = np.where(main, np.maximum(v-u, 0), np.where(u+v <= 1, v, 1-u))
        w11 = np.where(main, np.minimum(u, v), np.maximum(u+v-1, 0))
        result = w00[:, None]*a+w10[:, None]*b+w01[:, None]*c+w11[:, None]*d
        return np.where(finite[:, None], result, np.nan)
    return interpolate


def warp_sampling_coordinates(header, shape, center_native, query_xy):
    """Regular output grid to input samples, matching source WARP_TRI order."""
    return _coordinate_mapper(header, shape, center_native)(query_xy)


def warp_lasco(image, header, valid_mask, center_native, *, output_mask=None, chunk_rows=128):
    image = np.asarray(image)
    factor = warp_geometry(header, image.shape)
    valid_mask = np.asarray(valid_mask)
    if valid_mask.dtype != bool or valid_mask.shape != image.shape:
        raise LascoCalibrationError("Require an explicit matching boolean input validity mask")
    if output_mask is not None and (np.asarray(output_mask).dtype != bool or np.shape(output_mask) != image.shape):
        raise LascoCalibrationError("Require a matching boolean output-domain instrument mask")
    if not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise LascoCalibrationError("Require a positive row chunk")
    mapper = _coordinate_mapper(header, image.shape, center_native)
    valid_input = valid_mask & np.isfinite(image)
    filled = np.where(valid_input, image, 0.).astype(float)
    output = np.full(image.shape, np.nan, dtype=np.float32)
    output_valid = np.zeros(image.shape, dtype=bool)
    ny, nx = image.shape
    edge_count = footprint_count = instrument_count = 0
    maximum = 0.
    for first in range(0, ny, chunk_rows):
        y, x = np.meshgrid(np.arange(first, min(ny, first+chunk_rows)), np.arange(nx), indexing="ij")
        query = np.column_stack([x.ravel(), y.ravel()])
        source = mapper(query)
        finite = np.isfinite(source).all(axis=1)
        maximum = max(maximum, float(np.linalg.norm(source[finite]-query[finite], axis=1).max(initial=0.)))
        interior = finite & (source[:, 0] >= 0) & (source[:, 0] <= nx-1) & (source[:, 1] >= 0) & (source[:, 1] <= ny-1)
        safe = np.clip(np.where(np.isfinite(source), source, 0.), [0., 0.], [nx-1, ny-1])
        x0, y0 = np.floor(safe).astype(int).T
        x1, y1 = np.minimum(x0+1, nx-1), np.minimum(y0+1, ny-1)
        u, v = (safe-np.column_stack([x0, y0])).T
        # Require all four neighbors, even arbitrarily small positive weights.
        footprint = valid_input[y0, x0] & valid_input[y0, x1] & valid_input[y1, x0] & valid_input[y1, x1]
        values = ((1-u)*(1-v)*filled[y0, x0]+u*(1-v)*filled[y0, x1]
                  +(1-u)*v*filled[y1, x0]+u*v*filled[y1, x1])
        instrument = np.ones(len(query), dtype=bool) if output_mask is None else output_mask[first:first+len(y)].ravel()
        accepted = interior & footprint & instrument
        output[first:first+len(y)] = np.where(accepted, values, np.nan).reshape(y.shape)
        output_valid[first:first+len(y)] = accepted.reshape(y.shape)
        edge_count += int(np.sum(~interior))
        footprint_count += int(np.sum(interior & ~footprint))
        instrument_count += int(np.sum(interior & footprint & ~instrument))
    metadata = {"method": "lasco_source_optical_warp_gdl_lattice_v1",
                "resampling": "piecewise linear 33x33 control field then bilinear image",
                "control_spacing_native_pixels": 32, "reference_lattice_sha256": _reference_diagonals()[1],
                "binning_factor": factor, "occulter_center_native_zero_based_xy": np.asarray(center_native).tolist(),
                "max_displacement_output_pixels": maximum, "pixels_attempted": image.size,
                "pixels_valid": int(output_valid.sum()), "out_of_input_domain_pixels": edge_count,
                "invalid_input_footprint_pixels": footprint_count, "output_instrument_mask_pixels": instrument_count,
                "validity_rule": "all four bilinear input neighbors valid; no edge clipping; optional output-domain mask",
                "gap_filling_applied": False, "time_or_pointing_updated": False,
                "complete_level_1_calibration": False}
    return output, output_valid, metadata
