"""The COR2 4x FluxFlow network, loss and sampler, pinned for COR1."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
SCALE=4
CHANNELS=SCALE**2
RESIDUAL_CAP=2.
SCIENCE_MARGIN=40
DEVICE="mps"
DRAWS=3
STEPS=8

def seed_for(row):
    import hashlib
    # Registered source IDs alternate beacon/science across the current and
    # reference products. An application can supply just beacon_source_ids.
    beacon_ids = row.get("beacon_source_ids")
    if beacon_ids is None:
        beacon_ids = row["source_ids"][::2]
    if not beacon_ids:
        raise ValueError("Beacon source identities are required for reproducible inference")
    identity = "cor1-beacon-inference-v1|" + "|".join(beacon_ids)
    return int(hashlib.sha256(identity.encode()).hexdigest()[:12],16)

class AngularConv(nn.Conv2d):

    def forward(self, x):
        (dy, dx) = self.padding
        if dx:
            x = torch.cat((x[..., -dx:], x, x[..., :dx]), dim=-1)
        return F.conv2d(x, self.weight, self.bias, self.stride, (dy, 0), self.dilation, self.groups)

class Block(nn.Module):

    def __init__(self, in_channels, width, dilation=1):
        super().__init__()
        self.conv = AngularConv(in_channels, width, 3, padding=1)
        self.norm = nn.GroupNorm(8, width)
        self.second = AngularConv(width, width, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, width)
        self.time = nn.Linear(96, 2 * width)
        self.skip = nn.Conv2d(in_channels, width, 1) if in_channels != width else nn.Identity()

    def forward(self, x, t):
        z = self.norm(self.conv(x))
        (gain, bias) = self.time(t).chunk(2, dim=1)
        z = F.silu(z * (1 + gain[:, :, None, None]) + bias[:, :, None, None])
        z = self.norm2(self.second(z))
        return F.silu(z + self.skip(x))

class ConditionalUNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.register_buffer('frequencies', torch.exp(torch.linspace(0, math.log(1024), 24)))
        self.embedding = nn.Sequential(nn.Linear(48, 96), nn.SiLU(), nn.Linear(96, 96))
        self.enc = Block(14, 32)
        self.down1 = AngularConv(32, 48, 3, stride=2, padding=1)
        self.mid = Block(48, 48)
        self.down2 = AngularConv(48, 72, 3, stride=2, padding=1)
        self.bottle1 = Block(72, 72, dilation=2)
        self.bottle2 = Block(72, 72)
        self.up1 = Block(72 + 48, 48)
        self.up2 = Block(48 + 32, 32)
        self.out = nn.Conv2d(32, 4, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def up(x):
        return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)

    def forward(self, state, condition, t):
        phase = t[:, None] * self.frequencies[None]
        t = self.embedding(torch.cat((phase.sin(), phase.cos()), dim=1))
        a = self.enc(torch.cat((state, condition), dim=1), t)
        b = self.mid(self.down1(a), t)
        c = self.bottle2(self.bottle1(self.down2(b), t), t)
        d = self.up1(torch.cat((self.up(c), b), dim=1), t)
        e = self.up2(torch.cat((self.up(d), a), dim=1), t)
        return self.out(e)

def smooth_valid(z, mask):

    def average(x):
        x = torch.cat((x[..., -1:], x, x[..., :1]), dim=-1)
        x = F.pad(x, (0, 0, 1, 1), mode='replicate')
        return F.avg_pool2d(x, 3, stride=1)
    w = average(mask)
    return (average(z * mask) / w.clamp_min(0.15), w >= 0.999)

def masked_mean(x, w):
    return (x * w).sum() / w.sum().clamp_min(1)

class FluxFlow4x(ConditionalUNet):

    def __init__(self):
        super().__init__()
        self.enc = Block(6 + 2 * CHANNELS, 32)
        self.out = nn.Conv2d(32, CHANNELS, 1)

def rebin(packed):
    """Area average to the observed beacon grid with periodic angular phases."""
    (batch, _, rows, cols) = packed.shape
    angular = packed.reshape(batch, SCALE, SCALE, rows, cols).mean(dim=1)
    (first, second, third, fourth) = angular.split(1, dim=1)
    return 0.25 * first + 0.1875 * (second + torch.roll(fourth, 1, -1)) + 0.125 * (third + torch.roll(third, 1, -1)) + 0.0625 * (fourth + torch.roll(second, 1, -1))

def objective(model, batch):
    (features, anchor, truth, valid) = (batch[k] for k in ('features', 'anchor', 'truth', 'valid'))
    t = torch.rand((len(truth), 1, 1, 1), device=DEVICE)
    noise = torch.randn_like(truth)
    target = truth * valid
    state = (1 - t) * noise + t * target
    velocity = model(state, torch.cat((features, anchor), dim=1), 1 - t[:, 0, 0, 0])
    endpoint = (state + (1 - t) * velocity).clamp(-RESIDUAL_CAP, RESIDUAL_CAP)
    science = F.pixel_shuffle(anchor + target, SCALE)
    support = F.pixel_shuffle(valid, SCALE)
    radial = torch.diff(science, dim=-2).abs() * support[..., 1:, :] * support[..., :-1, :]
    importance = F.pixel_unshuffle(F.pad(2 * radial, (0, 0, 0, 1), mode='replicate'), SCALE).clamp(0, 0.6)
    reliability = 0.35 + 0.65 / (1 + (features[:, 2:3] / 0.2).square())
    inner = slice(10, -10)
    weights = (valid * reliability * (1 + importance))[..., inner]
    velocity_loss = masked_mean((velocity - (target - noise))[..., inner].square(), weights)
    science = F.pixel_shuffle(anchor + truth, SCALE)[..., SCIENCE_MARGIN:-SCIENCE_MARGIN]
    predicted = F.pixel_shuffle(anchor + endpoint, SCALE)[..., SCIENCE_MARGIN:-SCIENCE_MARGIN]
    area = valid * (1 + 0.45 * features[:, 4:5])
    area = F.pixel_shuffle(area, SCALE)[..., SCIENCE_MARGIN:-SCIENCE_MARGIN]
    brightness = masked_mean(torch.sqrt((predicted - science).square() + 1e-05), area)
    radial_error = (torch.diff(predicted, dim=-2) - torch.diff(science, dim=-2)).abs()
    angular_error = (torch.diff(predicted, dim=-1) - torch.diff(science, dim=-1)).abs()
    radial_loss = masked_mean(2 * radial_error, area[..., 1:, :] * (area[..., :-1, :] > 0))
    angular_loss = masked_mean(2 * angular_error, area[..., 1:] * (area[..., :-1] > 0))
    mask = features[:, 3:4]
    (coarse, _) = smooth_valid(rebin(torch.sinh((anchor + endpoint).clamp(-8, 8))), mask)
    (observed, usable) = smooth_valid(torch.sinh(features[:, :1]), mask)
    gap = (torch.asinh(coarse) - torch.asinh(observed)).abs()
    budget = 0.1 + 2.5 * features[:, 2:3]
    common = usable & (valid.amin(dim=1, keepdim=True) > 0)
    excess = masked_mean(F.relu(gap - budget)[..., inner], common[..., inner])
    return velocity_loss + 0.75 * (brightness + 0.55 * (radial_loss + 0.4 * angular_loss) + 0.23 * excess)

@torch.no_grad()
def predict(model, rows, examples, gain=0.0):
    assert gain == 0., "COR1 uses the archived gain=0 sampler"
    features = torch.from_numpy(np.stack([x['features'] for x in examples])).to(DEVICE)
    anchors = torch.from_numpy(np.stack([x['anchor'] for x in examples])).to(DEVICE)
    features = features.repeat_interleave(DRAWS, dim=0)
    anchors = anchors.repeat_interleave(DRAWS, dim=0)
    noise_shape = (DRAWS, *anchors.shape[1:])
    state = torch.cat([torch.randn(noise_shape, generator=torch.Generator().manual_seed(seed_for(r))) for r in rows]).to(DEVICE)
    condition = torch.cat((features, anchors), dim=1)
    bounds = observation_bounds(features) if gain else None
    for step in range(STEPS):
        time = step / STEPS
        next_time = (step + 1) / STEPS
        velocity = model(state, condition, anchors.new_full((len(state),), 1 - time))
        proposal = state + velocity / STEPS
        if bounds is not None:
            estimated = (anchors + state + (1 - time) * velocity).clamp(-8, 8)
            proposal = proposal + gain * next_time * (1 - 0.75 * next_time) * correction(estimated, bounds)
        state = proposal
    packed = (anchors + state.clamp(-RESIDUAL_CAP, RESIDUAL_CAP)).clamp(-8, 8)
    packed = packed.reshape(len(rows), DRAWS, *packed.shape[1:]).median(dim=1).values
    return torch.sinh(F.pixel_shuffle(packed, SCALE))[:, 0].cpu().numpy()
