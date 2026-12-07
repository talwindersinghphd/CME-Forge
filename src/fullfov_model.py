"""PyTorch inference for the full calibrated-field COR1/COR2 models (worker processes only)."""
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import fullfov as G
from .cor1.network import FluxFlow4x
from .paths import MODEL_ROOT


def is_fullfov(checkpoint):
    """True for a bundled-format full-field checkpoint (kind fluxflow_4x_fullfov)."""
    try:
        selected = torch.load(checkpoint, map_location='cpu', weights_only=True)
    except Exception:
        return False
    return isinstance(selected, dict) and selected.get('kind') == 'fluxflow_4x_fullfov'


def load(checkpoint, camera, device='auto'):
    payload = Path(checkpoint).read_bytes()
    digest = sha256(payload).hexdigest()
    selected = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    if selected.get('kind') != 'fluxflow_4x_fullfov' or selected.get('camera') != camera:
        raise ValueError(f'Choose the bundled {camera} full-field FluxFlow 4x checkpoint.')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(4)
    model = FluxFlow4x().to(device).eval().requires_grad_(False)
    model.load_state_dict(selected['state'], strict=True)
    card_path = MODEL_ROOT / G.CONFIG[camera]['model'] / 'manifest.json'
    card = json.loads(card_path.read_text()) if card_path.is_file() else {}
    return model, dict(checkpoint=str(checkpoint), checkpoint_sha256=digest, checkpoint_kind=selected['kind'],
                       checkpoint_update=selected.get('iteration'), training_manifest_sha256=selected.get('manifest_sha256'),
                       bundled_checkpoint=digest == card.get('checkpoint_sha256'), device=str(device))


@torch.inference_mode()
def sample(model, features, anchor, seed, device):
    """8 Euler steps x 3 seeded draws, median in signed asinh units; returns the 4x polar image."""
    f = torch.from_numpy(features[None]).to(device)
    a = torch.from_numpy(anchor[None]).to(device)
    condition = torch.cat((f, a), dim=1)
    noise = torch.randn((3, *anchor.shape), generator=torch.Generator().manual_seed(seed))
    draws = []
    for i in range(3):
        state = noise[i:i + 1].to(device)
        for step in range(8):
            velocity = model(state, condition, a.new_full((1,), 1 - step / 8))
            state = state + velocity / 8
        draws.append((a + state.clamp(-2, 2)).clamp(-8, 8).cpu())
    packed = torch.cat(draws).median(dim=0, keepdim=True).values
    output = torch.sinh(F.pixel_shuffle(packed, G.SCALE))[0, 0].numpy()
    if not np.isfinite(output).all():
        raise ValueError('The enhancement model produced non-finite values.')
    return output


def enhance_beacon(data, valid, scale, side, camera, model, seed, device):
    """Full-field beacon difference (MSB, wide grid) -> enhanced difference on the 4x wide grid."""
    valid = G.erode(valid & np.isfinite(data))
    polar, coverage = G.project(np.where(valid, data, 0.), valid, 1, camera)
    features, anchor = G.features_for(polar / scale, coverage, side, camera)
    output = sample(model, features, anchor, seed, device)
    support = coverage.repeat(G.SCALE, 0).repeat(G.SCALE, 1)
    return G.inverse_polar(np.where(support, output, 0.), support, data.shape[0] * G.SCALE, camera) * scale


def enhance_working(image, valid, side, camera, model, seed, device):
    """A Science-resolution image on the 4x working grid, treated like a beacon at its own resolution.

    Normalized by its own 80th-percentile |value|; polar input at the 4x level; the 4x output is
    area-averaged 4x4 back onto the working grid (exactly the research science-input method)."""
    valid = G.erode(valid & np.isfinite(image))
    if not valid.any():
        raise ValueError('The Science image has no supported pixels inside the model field.')
    scale = float(np.percentile(abs(image[valid]), 80))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('The Science image needs a finite, positive intensity scale.')
    polar, coverage = G.project(np.where(valid, image / scale, 0.), valid, G.SCALE, camera)
    if coverage.mean() < .2:
        raise ValueError('Insufficient Science coverage inside the model field.')
    features, anchor = G.features_for(polar, coverage, side, camera)
    output = sample(model, features, anchor, seed, device)
    del features, anchor
    if str(device) == 'mps':
        torch.mps.empty_cache()
    support = coverage.repeat(G.SCALE, 0).repeat(G.SCALE, 1)
    fine = G.inverse_polar(np.where(support, output, 0.), support, image.shape[0] * G.SCALE, camera)
    return G.area_reduce(fine) * scale, scale


def seed_from(identities):
    return int(sha256('|'.join(identities).encode()).hexdigest()[:12], 16)


def working_width(camera):
    """Science working grid: the training science grid (COR2 1216 px, COR1 640 px)."""
    return 1216 if camera == 'COR2' else 640


def science_geometry(camera, distance_m):
    size = working_width(camera)
    wcs, coords, footprint, r = G.wide_grid(distance_m, size, camera)
    return size, wcs, r

