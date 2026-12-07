"""Inference-only module layout for the exact selected RIFE transport weights."""
import torch

from .rife_signed.IFNet_m import IFNet_m

GAIN = .125


class SignedRIFE(torch.nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        if pretrained:
            raise ValueError('dGCS loads its bundled trained checkpoint explicitly.')
        # Retain the complete checkpoint-compatible module layout. Inference
        # uses only the student motion blocks and the flow/blend refiner.
        self.net = IFNet_m()
        for parameter in self.net.block_tea.parameters():
            parameter.requires_grad_(False)
