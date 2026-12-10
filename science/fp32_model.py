"""Conventional FP32 local cross-scale attention, with signed input bypass.

Input B,C,H,W includes a three-pixel real spatial halo. Output B,C,H-6,W-6
is the valid core (38x38 -> 32x32). No padding at internal tile boundaries.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SpectralTaps(nn.Module):
    """Shared wavelength taps; zero outside support and never cross mask gaps."""
    def __init__(self, width):
        super().__init__()
        if width not in (3, 5):
            raise ValueError('only 3/5-tap branches are specified')
        self.radius = width // 2
        self.weight = nn.Parameter(torch.zeros(width))
        with torch.no_grad():
            self.weight[self.radius] = 1.

    def forward(self, x, valid):
        p, bands = self.radius, x.shape[1]
        xp = F.pad(x, (0, 0, 0, 0, p, p))
        mp = F.pad(valid, (0, 0, 0, 0, p, p), value=False)
        out = torch.zeros_like(x)
        for i, offset in enumerate(range(-p, p + 1)):
            support = valid
            for step in range(min(0, offset), max(0, offset) + 1):
                support = support & mp[:, p + step:p + step + bands]
            out = out + self.weight[i] * torch.where(support, xp[:, i:i + bands], 0.)
        return out


class SignedResidualFP32(nn.Module):
    """Two spectral branches, fine/coarse spatial DW, local cross-attention.

    The default learned weights (excluding biases) total 11,816. A mask is
    either (bands,) or exactly input shaped; invalid input slots must be finite
    placeholders. Invalid output slots are copied from the original input,
    and their corrections are exactly zero; downstream must retain the mask.
    """
    halo = 3

    def __init__(self, bands=224, features=16, attention=8):
        super().__init__()
        if min(bands, features, attention) < 1:
            raise ValueError('positive channel dimensions required')
        self.bands, self.features, self.attention = bands, features, attention
        self.spectral_fine, self.spectral_coarse = SpectralTaps(3), SpectralTaps(5)
        self.project_fine = nn.Conv2d(bands, features, 1)
        self.project_coarse = nn.Conv2d(bands, features, 1)
        self.spatial_fine = nn.Conv2d(features, features, 3, groups=features)
        self.spatial_coarse = nn.Conv2d(features, features, 5, groups=features)
        self.q = nn.Conv2d(features, attention, 1)
        self.k = nn.Conv2d(features, attention, 1)
        self.v = nn.Conv2d(features, attention, 1)
        self.attention_out = nn.Conv2d(attention, features, 1)
        self.decoder = nn.Conv2d(features, bands, 1)
        # Identity at initialization; the learned correction remains signed.
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def _mask(self, x, valid):
        if x.ndim != 4 or x.shape[1] != self.bands or min(x.shape[-2:]) < 7:
            raise ValueError('expected B,C,H,W with configured bands and >=7 spatial dimensions')
        if x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError('finite FP32 input required; sanitize invalid slots explicitly')
        if valid is None:
            return torch.ones_like(x, dtype=torch.bool)
        if valid.dtype != torch.bool or valid.device != x.device:
            raise ValueError('boolean mask on input device required')
        if valid.shape == (self.bands,):
            return valid[None, :, None, None].expand_as(x)
        if valid.shape != x.shape:
            raise ValueError('mask must be per-band or input shaped')
        return valid

    def forward(self, x, valid=None, *, return_correction=False):
        mask = self._mask(x, valid)
        pixel_valid = mask.any(dim=1, keepdim=True)
        clean = torch.where(mask, x, 0.)
        fine = F.relu(self.project_fine(self.spectral_fine(clean, mask))) * pixel_valid
        coarse = F.relu(self.project_coarse(self.spectral_coarse(clean, mask))) * pixel_valid
        fine = F.relu(self.spatial_fine(fine))[:, :, 2:-2, 2:-2]
        coarse = F.relu(self.spatial_coarse(coarse))
        fine_valid = pixel_valid[:, :, 3:-3, 3:-3]
        coarse_valid = pixel_valid[:, :, 2:-2, 2:-2]
        fine = fine * fine_valid
        coarse = coarse * coarse_valid
        b, _, h, w = fine.shape
        d = self.attention
        query = self.q(fine)
        keys = F.unfold(self.k(coarse), 3).reshape(b, d, 9, h, w)
        values = F.unfold(self.v(coarse), 3).reshape(b, d, 9, h, w)
        neighbors = F.unfold(coarse_valid.float(), 3).reshape(b, 9, h, w).bool()
        any_neighbor = neighbors.any(dim=1, keepdim=True)
        logits = (query.unsqueeze(2) * keys).sum(dim=1) / math.sqrt(d)
        logits = logits.masked_fill(~neighbors, -torch.inf)
        # Avoid softmax(-inf,...,-inf) at a fully invalid neighborhood.
        logits = torch.where(any_neighbor, logits, torch.zeros_like(logits))
        probabilities = torch.softmax(logits, dim=1) * neighbors
        mixed = (values * probabilities.unsqueeze(1)).sum(dim=2)
        fused = fine + self.attention_out(mixed) * any_neighbor
        core = x[:, :, 3:-3, 3:-3]
        core_mask = mask[:, :, 3:-3, 3:-3]
        correction = torch.where(core_mask, self.decoder(fused), 0.)
        restored = torch.where(core_mask, core + correction, core)
        if return_correction:
            return restored, correction
        return restored
