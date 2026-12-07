"""Process-isolated Enhanced Science inference with the bundled full-field models."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from filelock import FileLock
import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, label, map_coordinates, maximum_filter, minimum_filter

FLAT_REGION_PIXELS = 64


def content_mask(image, valid, radius, core):
    """Model input support and Science padding.

    JPEG2000 Science maps fill the occulter and the corners outside the field of view with a
    constant. Real data can also be flat: small quantization plateaus, and Helioviewer COR1 clips
    faint background to one value. Flat regions are constant 3x3 neighbourhoods forming a connected
    area of at least FLAT_REGION_PIXELS pixels (no intensity threshold).
      input   : valid pixels except flat regions inside the annulus's inner edge (occulter fill);
                other flat regions stay as model input so clipped background keeps its context.
      padding : occulter fill plus flat regions touching the image border (outside the field of view).
                The output shows padding exactly as Science does, so both share one field of view."""
    high = maximum_filter(np.where(valid, image, -np.inf), size=3, mode='nearest')
    low = minimum_filter(np.where(valid, image, np.inf), size=3, mode='nearest')
    flat = valid & (high == low)
    labels, _ = label(flat, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    large = (labels > 0) & (sizes[labels] >= FLAT_REGION_PIXELS)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    touching = large & np.isin(labels, border[border > 0])
    occulter = large & (radius < core[0])
    return valid & ~occulter, occulter | touching


def resample(image, valid, sx, sy, ratio):
    """Mask-normalized sampling at (sx, sy); Gaussian anti-aliasing when the target grid is coarser."""
    values, weights = np.where(valid, image, 0.).astype(np.float64), valid.astype(np.float32)
    if ratio > 1.2:
        sigma = .5 * math.sqrt(ratio**2 - 1)
        values = gaussian_filter(values, sigma, mode='constant')
        weights = gaussian_filter(weights, sigma, mode='constant')
    support = map_coordinates(weights, (sy, sx), order=1, mode='constant')
    signal = map_coordinates(values, (sy, sx), order=1, mode='constant')
    good = (support >= .995) & np.isfinite(signal)
    return np.divide(signal, support, out=np.zeros_like(signal), where=good), good


def enhance(image, valid, header, request, observation):
    from . import fullfov as G
    from .fullfov_model import enhance_working, load, seed_from, working_width
    camera, side = request['camera'], request['side']
    metadata = {key.upper(): value for key, value in header.items()}
    distance = float(metadata.get('DSUN_OBS', 'nan'))
    if not np.isfinite(distance) or distance <= G.R_SUN_M:
        raise ValueError('Enhanced Science requires a valid DSUN_OBS and helioprojective WCS.')
    source = WCS(request['science_wcs_header'], naxis=2)
    if not (source.wcs.ctype[0].startswith('HPLN') and source.wcs.ctype[1].startswith('HPLT')):
        raise ValueError('Enhanced Science requires a helioprojective Science image.')
    model, meta = load(request['checkpoint'], camera)
    size = working_width(camera)
    work, world, footprint, radius = G.wide_grid(distance, size, camera)
    c = G.CONFIG[camera]
    y, x = np.indices(image.shape, dtype=float)
    lon, lat = source.pixel_to_world_values(x, y)
    lon = (np.asarray(lon) + 180) % 360 - 180
    r = np.hypot(lon, lat) / math.degrees(math.asin(G.R_SUN_M / distance))
    usable, padding = content_mask(image, valid & np.isfinite(image), r, c['core'])
    # Science -> model working grid (the training science grid for this camera).
    sx, sy = source.world_to_pixel_values(*world)
    ratio = abs(work.wcs.cdelt[0]) / math.sqrt(abs(np.linalg.det(source.pixel_scale_matrix)))
    values, good = resample(image, usable, sx, sy, ratio)
    good &= (radius >= c['rmin']) & (radius <= c['rmax'])
    identities = [request['input_identity'], camera, side]
    seed = seed_from(['science-fullfov-v1'] + identities)
    enhanced, scale = enhance_working(values, good, side, camera, model, seed, meta['device'])
    # Working grid -> original Science pixels. Model output only inside the Science field of view;
    # padding is shown exactly as in Science, and remaining data pixels outside the model's radius
    # range take the padding value, so they read as "outside" instead of as raw Science pixels.
    wx, wy = work.world_to_pixel_values(*source.pixel_to_world_values(x, y))
    supported = np.isfinite(enhanced)
    back, covered = resample(enhanced, supported, wx, wy, 1.)
    covered &= usable & ~padding
    fill = float(np.median(image[padding])) if padding.any() else None
    if fill is None:
        result, shown = np.where(covered, back, 0.), covered
    else:
        result = np.where(covered, back, np.where(padding, image, fill))
        shown = valid
    return result.astype(np.float32), shown, dict(
        product_type=f'model_enhanced_{camera.lower()}_science', **{camera.lower() + '_source': 'enhanced_science'},
        is_observation=False, independent_physical_constraint=False, experimental=True,
        science_processing_version=request['version'], science_input_identity=request['input_identity'],
        science_input_shape=list(image.shape), science_working_shape=[size, size],
        science_input_kind='base_difference' if observation.get('background_time') else 'science_source_map',
        input_calibration='Inherited from the selected Science image; no recalibration',
        scale_science_units=scale, model_radius_rsun=[c['rmin'], c['rmax']],
        model_valid_pixels=int(covered.sum()), science_valid_pixels=int(valid.sum()),
        science_pixels_outside_model_radius=int((valid & ((r < c['rmin']) | (r > c['rmax']))).sum()),
        padding_pixels=int(padding.sum()), padding_value=fill,
        outside_model_support=('Science padding shown unchanged; other pixels outside the model field take the '
                               'padding value (masked when the Science image has no padding); never filled '
                               'with unprocessed Science data'),
        sampling_seed=seed, sampling_steps=8, sampling_draws=3, measurement_correction=False,
        output_sampling='Science-resolution input on the training science grid; 4x generation, 4x4 area '
                        'reduction, registered to the original Science pixels', **meta)


def run(config):
    request = json.loads(Path(config).read_text())
    from .event_config import SCIENCE_ENHANCEMENT_VERSION
    if request.get('version') != SCIENCE_ENHANCEMENT_VERSION:
        raise ValueError('Science processing was updated. Restart CME-Forge to use Enhanced Science.')
    source, output = Path(request['input']), Path(request['output'])
    with FileLock(str(output) + '.lock'):
        if output.is_file():
            return
        if sha256(source.read_bytes()).hexdigest() != request['input_file_sha256']:
            raise ValueError('The selected Science image changed before inference.')
        checkpoint = Path(request['checkpoint'])
        stat = checkpoint.stat()
        if (sha256(checkpoint.read_bytes()).hexdigest() != request['checkpoint_sha256']
                or [stat.st_size, stat.st_mtime_ns] != request['checkpoint_version']):
            raise ValueError('The checkpoint changed. Select Enhanced Science again.')
        with np.load(source, allow_pickle=False) as stored:
            image, valid = stored['data'], stored['valid']
            header, observation = (json.loads(str(stored[key])) for key in ('header', 'provenance'))
        data, mask, provenance = enhance(image, valid, header, request, observation)
        from .cor2_beacon_worker import write_product
        write_product(output, data, mask, header, provenance)


if __name__ == '__main__':
    try:
        run(sys.argv[1])
    except Exception as error:
        print('ERROR ' + str(error), flush=True)
        raise
