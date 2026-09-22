"""Neural receiver architectures.

NeuralRx  : full neural receiver (the standard design in the literature, similar
            to Sionna's OFDM SIMO tutorial and DeepRx). Replaces channel
            estimation, equalization, and demapping.
HybridRx  : our proposal. Keeps the classical LS + LMMSE receiver and learns a
            residual correction of its LLRs over the whole time-frequency grid.
            The last layer is zero-initialized, so before training it reproduces
            the classical receiver exactly and training can only start from there.

Both output LLRs [B, T, F, bits] with the Sionna sign convention.
"""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn

from .classical import classical_features
from .system import PUSCHSystem


# ------------------------------------------------------------------ building blocks
class SeparableConv2d(nn.Module):
    """Depthwise 3x3 (optionally dilated) followed by pointwise 1x1."""
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ResBlock(nn.Module):
    """Pre-activation residual block. GroupNorm(1, C) normalizes each example
    independently, which behaves well when SNR varies within a batch."""
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(1, channels), nn.ReLU(), SeparableConv2d(channels, dilation),
            nn.GroupNorm(1, channels), nn.ReLU(), SeparableConv2d(channels, dilation),
        )

    def forward(self, x):
        return x + self.body(x)


class Trunk(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, width: int, dilations: Sequence[int]):
        super().__init__()
        self.inp = nn.Conv2d(in_ch, width, 3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(width, d) for d in dilations])
        self.out = nn.Sequential(nn.GroupNorm(1, width), nn.ReLU(), nn.Conv2d(width, out_ch, 1))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


def _complex_planes(z: torch.Tensor) -> torch.Tensor:
    """[B, R, T, F] complex -> [B, 2R, T, F] real."""
    return torch.cat([z.real, z.imag], dim=1)


def _positional_planes(B: int, T: int, F: int, device) -> torch.Tensor:
    t = torch.linspace(-1, 1, T, device=device).view(1, 1, T, 1).expand(B, 1, T, F)
    f = torch.linspace(-1, 1, F, device=device).view(1, 1, 1, F).expand(B, 1, T, F)
    return torch.cat([t, f], dim=1)


# ------------------------------------------------------------------ receivers
class NeuralRx(nn.Module):
    """Inputs: received grid, LS channel estimate, log noise level, pilot mask,
    and positions. Output: LLRs for every resource element."""
    def __init__(self, system: PUSCHSystem, width: int = 64, dilations: Sequence[int] = (1, 2, 3, 2, 1, 1),
                 cfo_compensation: bool = True):
        super().__init__()
        self.system = system
        self.cfo_compensation = cfo_compensation
        R, bps = system.cfg.num_rx_ant, system.bits_per_symbol
        in_ch = 2 * R + 2 * R + 1 + 1 + 2
        self.trunk = Trunk(in_ch, bps, width, dilations)

    def features(self, y, no, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        y = feats["y"]
        B, _, R, T, F = y.shape
        dev = y.device
        yr = _complex_planes(y[:, 0])
        hr = _complex_planes(feats["h_hat"][:, 0, :, 0, 0])
        lno = torch.log10(no).view(B, 1, 1, 1).expand(B, 1, T, F)
        pm = self.system.pilot_mask.view(1, 1, T, F).expand(B, 1, T, F)
        return torch.cat([yr, hr, lno, pm, _positional_planes(B, T, F, dev)], dim=1).float()

    def forward(self, y, no, feats=None):
        if feats is None:
            feats = classical_features(self.system, y, no, self.cfo_compensation)
        out = self.trunk(self.features(y, no, feats))      # [B, bits, T, F]
        return out.permute(0, 2, 3, 1)                      # [B, T, F, bits]


class HybridRx(nn.Module):
    """Classical receiver + learned residual LLR correction.

    llr_out = scale * llr_classical + delta

    `delta` comes from a small CNN that sees the classical LLRs, equalized
    symbols, effective noise, received grid, LS estimates, noise level, pilot
    mask, and positions. `scale` is a learnable per-bit calibration factor.
    """
    def __init__(self, system: PUSCHSystem, width: int = 32, dilations: Sequence[int] = (1, 2, 3, 1),
                 cfo_compensation: bool = True):
        super().__init__()
        self.system = system
        self.cfo_compensation = cfo_compensation
        R, bps = system.cfg.num_rx_ant, system.bits_per_symbol
        in_ch = bps + 2 + 1 + 2 * R + 2 * R + 1 + 1 + 2
        self.trunk = Trunk(in_ch, bps, width, dilations)
        nn.init.zeros_(self.trunk.out[-1].weight)
        nn.init.zeros_(self.trunk.out[-1].bias)
        self.scale = nn.Parameter(torch.ones(bps))
        self.llr_clip = 50.0

    def features(self, y, no, feats):
        y = feats["y"]
        B, _, R, T, F = y.shape
        dev = y.device
        llr = feats["llr"].clamp(-self.llr_clip, self.llr_clip)
        llr_feat = (llr / (1.0 + llr.abs() / 10.0)).permute(0, 3, 1, 2)     # soft-compressed
        xh = torch.stack([feats["x_hat"].real, feats["x_hat"].imag], dim=1).clamp(-4, 4)
        lne = torch.log10(feats["no_eff"] + 1e-6)[:, None]
        yr = _complex_planes(y[:, 0])
        hr = _complex_planes(feats["h_hat"][:, 0, :, 0, 0])
        lno = torch.log10(no).view(B, 1, 1, 1).expand(B, 1, T, F)
        pm = self.system.pilot_mask.view(1, 1, T, F).expand(B, 1, T, F)
        return torch.cat([llr_feat, xh, lne, yr, hr, lno, pm, _positional_planes(B, T, F, dev)], dim=1).float()

    def forward(self, y, no, feats=None):
        if feats is None:
            feats = classical_features(self.system, y, no, self.cfo_compensation)
        llr = feats["llr"].clamp(-self.llr_clip, self.llr_clip).float()
        delta = self.trunk(self.features(y, no, feats)).permute(0, 2, 3, 1)
        return self.scale * llr + delta


def build_model(name: str, system: PUSCHSystem, width: int, dilations: Sequence[int],
                cfo_compensation: bool = True) -> nn.Module:
    if name == "neural":
        return NeuralRx(system, width, dilations, cfo_compensation)
    if name == "hybrid":
        return HybridRx(system, width, dilations, cfo_compensation)
    raise ValueError(f"Unknown model '{name}'")
