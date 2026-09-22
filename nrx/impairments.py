"""Hardware impairments applied to frequency-domain OFDM resource grids.

The simulation works on post-FFT resource grids (Sionna's frequency-domain
channel). To model impairments that act on the time-domain waveform, each OFDM
symbol is converted to the time domain, distorted, and converted back.

Conventions (match Sionna): grids are [..., num_ofdm_symbols, fft_size] with
subcarrier 0 at the lowest frequency (centered ordering), so we ifftshift before
the inverse FFT, exactly like Sionna's OFDMModulator. Orthonormal FFTs keep the
average power unchanged.

Modeling assumptions (state these in a paper):
- The channel is constant within each OFDM symbol (Sionna OFDMChannel).
- The cyclic prefix is modeled only through the phase that CFO and phase noise
  accumulate across it.
"""
from __future__ import annotations

import math
import torch

from .config import ImpairmentConfig


def _fft_safe(z: torch.Tensor):
    """Some CPU builds of PyTorch fail on single-precision complex FFTs.
    On CPU we compute in double precision and cast back; GPUs are unaffected."""
    return z.to(torch.complex128) if z.device.type == "cpu" else z


def grid_to_time(grid: torch.Tensor) -> torch.Tensor:
    out = torch.fft.ifft(torch.fft.ifftshift(_fft_safe(grid), dim=-1), dim=-1, norm="ortho")
    return out.to(grid.dtype)


def time_to_grid(time: torch.Tensor) -> torch.Tensor:
    out = torch.fft.fftshift(torch.fft.fft(_fft_safe(time), dim=-1, norm="ortho"), dim=-1)
    return out.to(time.dtype)


def _per_example(values: torch.Tensor, ndim: int) -> torch.Tensor:
    """Reshape a [batch] tensor so it broadcasts over a tensor with `ndim` dims."""
    return values.view(-1, *([1] * (ndim - 1)))


def _random_strength(batch: int, prob: float, max_value: float, device, symmetric: bool) -> torch.Tensor:
    """Strength per example: zero with probability 1-prob, else uniform."""
    active = (torch.rand(batch, device=device) < prob).float()
    u = torch.rand(batch, device=device)
    strength = (2.0 * u - 1.0) * max_value if symmetric else u * max_value
    return active * strength


def pa_clipping(x_grid: torch.Tensor, cfg: ImpairmentConfig) -> torch.Tensor:
    """Transmitter power-amplifier clipping: limit the time-domain amplitude to
    `clip_ratio` times the RMS of each OFDM symbol, keeping the phase."""
    if cfg.p_clip <= 0.0:
        return x_grid
    batch = x_grid.shape[0]
    device = x_grid.device
    t = grid_to_time(x_grid)
    rms = torch.sqrt(torch.mean(torch.abs(t) ** 2, dim=-1, keepdim=True) + 1e-12)
    lo, hi = cfg.clip_ratio_db_range
    ratio_db = lo + (hi - lo) * torch.rand(batch, device=device)
    level = _per_example(10.0 ** (ratio_db / 20.0), t.ndim) * rms
    mag = torch.abs(t)
    scale = torch.where(mag > level, level / (mag + 1e-12), torch.ones_like(mag))
    active = _per_example((torch.rand(batch, device=device) < cfg.p_clip).float(), t.ndim)
    t_clipped = t * (active * scale + (1.0 - active))
    return time_to_grid(t_clipped)


def apply_cfo(y_grid: torch.Tensor, eps: torch.Tensor, cp_length: int) -> torch.Tensor:
    """Apply (or, with -eps, remove) a known normalized CFO per example.
    y_grid: [B, ..., T, N]; eps: [B]."""
    num_symbols, fft_size = y_grid.shape[-2], y_grid.shape[-1]
    device = y_grid.device
    n = torch.arange(fft_size, device=device, dtype=torch.float32)
    m = torch.arange(num_symbols, device=device, dtype=torch.float32)
    n_abs = m[:, None] * (fft_size + cp_length) + cp_length + n[None, :]
    phase = 2.0 * math.pi * _per_example(eps.float(), y_grid.ndim) * n_abs / fft_size
    return time_to_grid(grid_to_time(y_grid) * torch.exp(1j * phase)).to(y_grid.dtype)


def receiver_impairments(y_grid: torch.Tensor, cfg: ImpairmentConfig, cp_length: int) -> torch.Tensor:
    """Receiver-side CFO, phase noise, and IQ imbalance on [batch, ..., T, N] grids."""
    use_cfo = cfg.p_cfo > 0.0 and cfg.cfo_max > 0.0
    use_pn = cfg.p_phase_noise > 0.0 and cfg.phase_noise_std_deg > 0.0
    use_iq = cfg.p_iq > 0.0 and (cfg.iq_gain_db_max > 0.0 or cfg.iq_phase_deg_max > 0.0)
    if not (use_cfo or use_pn or use_iq):
        return y_grid

    batch = y_grid.shape[0]
    device = y_grid.device
    num_symbols, fft_size = y_grid.shape[-2], y_grid.shape[-1]
    t = grid_to_time(y_grid)  # [batch, ..., T, N]
    sample_idx = torch.arange(fft_size, device=device, dtype=torch.float32)
    symbol_idx = torch.arange(num_symbols, device=device, dtype=torch.float32)
    # Absolute sample time of each kept sample (skipping each symbol's CP).
    n_abs = symbol_idx[:, None] * (fft_size + cp_length) + cp_length + sample_idx[None, :]  # [T, N]

    phase = torch.zeros((batch,) + (1,) * (t.ndim - 3) + (num_symbols, fft_size), device=device)
    if use_cfo:
        eps = _random_strength(batch, cfg.p_cfo, cfg.cfo_max, device, symmetric=True)
        phase = phase + 2.0 * math.pi * _per_example(eps, phase.ndim) * n_abs / fft_size
    if use_pn:
        active = (torch.rand(batch, device=device) < cfg.p_phase_noise).float()
        step = math.radians(cfg.phase_noise_std_deg)
        increments = torch.randn(batch, num_symbols * (fft_size + cp_length), device=device) * step
        walk = torch.cumsum(increments, dim=1)
        idx = n_abs.flatten().long()
        pn = walk[:, idx].view(batch, num_symbols, fft_size) * active[:, None, None]
        phase = phase + pn.view((batch,) + (1,) * (t.ndim - 3) + (num_symbols, fft_size))
    t = t * torch.exp(1j * phase)

    if use_iq:
        g_db = _random_strength(batch, cfg.p_iq, cfg.iq_gain_db_max, device, symmetric=True)
        active = (g_db != 0).float()
        phi = torch.deg2rad((2 * torch.rand(batch, device=device) - 1) * cfg.iq_phase_deg_max) * active
        g = 10.0 ** (g_db / 20.0)
        # Standard receiver IQ imbalance: r = mu * y + nu * conj(y)
        mu = 0.5 * (1.0 + g * torch.exp(-1j * phi))
        nu = 0.5 * (1.0 - g * torch.exp(1j * phi))
        mu = _per_example(mu, t.ndim)
        nu = _per_example(nu, t.ndim)
        t = mu * t + nu * torch.conj(t)

    return time_to_grid(t).to(y_grid.dtype)
