"""Classical per-resource-element detection on the full grid, plus helpers that
turn grid LLRs into the inputs of the 5G decoding chain.

Why re-implement detection instead of only calling Sionna's PUSCHReceiver?
The hybrid receiver needs the classical intermediate results (equalized symbols,
effective noise, LLRs) at every resource element as input features. The sanity
checks confirm this path matches Sionna's own receiver.
"""
from __future__ import annotations

import copy
import math

import torch

from .config import ImpairmentConfig
from .impairments import apply_cfo
from .system import PUSCHSystem


def lmmse_simo_grid(y: torch.Tensor, no: torch.Tensor, h_hat: torch.Tensor, err_var: torch.Tensor):
    """Single-stream LMMSE (noise-normalized MRC) detection at every resource element.

    y:       [B, 1, R, T, F]      received grid
    no:      [B]                  noise variance
    h_hat:   [B, 1, R, 1, 1, T, F] channel estimate
    err_var: broadcastable to h_hat, channel-estimation error variance

    Returns unbiased symbol estimates x_hat [B, T, F] and effective noise
    variance no_eff [B, T, F]. Each antenna is weighted by its channel divided by
    its total noise (thermal noise plus estimation error), which is the optimal
    linear combiner for one stream.
    """
    y = y[:, 0]                                   # [B, R, T, F]
    h = h_hat[:, 0, :, 0, 0]                      # [B, R, T, F]
    ev = torch.broadcast_to(err_var, h_hat.shape)[:, 0, :, 0, 0].real
    n_tot = no.view(-1, 1, 1, 1) + ev             # [B, R, T, F]
    gain = torch.sum(torch.abs(h) ** 2 / n_tot, dim=1)            # [B, T, F]
    x_hat = torch.sum(torch.conj(h) * y / n_tot, dim=1) / (gain + 1e-12)
    no_eff = 1.0 / (gain + 1e-12)
    return x_hat, no_eff


def demap_grid(system: PUSCHSystem, x_hat: torch.Tensor, no_eff: torch.Tensor) -> torch.Tensor:
    """Max-log LLRs for every resource element: [B, T, F] -> [B, T, F, bits].
    Sionna convention: LLR = log(P(bit=1) / P(bit=0))."""
    B, T, F = x_hat.shape
    llr = system.demapper(x_hat.reshape(B, T * F), no_eff.reshape(B, T * F))
    return llr.reshape(B, T, F, system.bits_per_symbol)


def grid_llr_to_coded(system: PUSCHSystem, llr_grid: torch.Tensor) -> torch.Tensor:
    """Keep only data resource elements, in the order the decoder expects.
    [B, T, F, bits] -> [B, 1, num_coded_bits]"""
    B = llr_grid.shape[0]
    llr = system.rg_demapper(llr_grid[:, None, None])              # [B, 1, 1, num_data, bits]
    llr = llr.reshape(B, 1, 1, -1)
    return system.layer_demapper(llr)                              # [B, 1, num_coded_bits]


def decode(system: PUSCHSystem, llr_coded: torch.Tensor):
    """LDPC decoding + CRC. Returns estimated info bits and CRC status."""
    return system.tb_decoder(llr_coded)


@torch.no_grad()
def classical_features(system: PUSCHSystem, y: torch.Tensor, no: torch.Tensor, cfo_compensation: bool = False):
    """Classical front end whose results feed the neural receivers.
    With `cfo_compensation`, the CFO is estimated from the DMRS and removed first,
    and the corrected grid is returned as feats["y"]."""
    if cfo_compensation:
        y = estimate_and_remove_cfo(system, y, no)
    h_hat, err_var = system.ls_estimator(y, no)
    x_hat, no_eff = lmmse_simo_grid(y, no, h_hat, err_var)
    llr = demap_grid(system, x_hat, no_eff)
    return {"y": y, "h_hat": h_hat, "err_var": err_var, "x_hat": x_hat, "no_eff": no_eff, "llr": llr}


@torch.no_grad()
def estimate_cfo(system: PUSCHSystem, y: torch.Tensor) -> torch.Tensor:
    """Classical CFO estimate from the DMRS, normalized to the subcarrier spacing.

    The phase of the LS channel estimates advances between the first and last
    DMRS OFDM symbols by 2*pi*eps*(symbol gap)*(N+CP)/N. Averaging the phase
    difference over all pilot subcarriers and antennas gives eps. Unambiguous
    while that phase advance stays below 180 degrees. Note: a dominant
    line-of-sight path's Doppler shift is indistinguishable from CFO here, so it
    is estimated (and later removed) too.
    Returns [B]; zeros if fewer than two DMRS symbols exist.
    """
    mask = system.pilot_mask                                   # [T, F]
    dmrs_symbols = torch.nonzero(mask.sum(-1)).flatten()
    if dmrs_symbols.numel() < 2:
        return torch.zeros(y.shape[0], device=y.device)
    s0, s1 = int(dmrs_symbols[0]), int(dmrs_symbols[-1])
    pilots = system.rg.pilot_pattern.pilots[0, 0].to(y.device)  # ordered by (symbol, subcarrier)
    pilot_pos = torch.nonzero(mask)                            # [num_pilots, 2]
    grid = torch.zeros(mask.shape, dtype=y.dtype, device=y.device)
    grid[pilot_pos[:, 0], pilot_pos[:, 1]] = pilots.to(y.dtype)
    active = (mask[s0] > 0) & (mask[s1] > 0) & (grid[s0].abs() > 0) & (grid[s1].abs() > 0)
    h0 = y[:, 0, :, s0, active] / grid[s0, active]             # [B, R, P]
    h1 = y[:, 0, :, s1, active] / grid[s1, active]
    corr = torch.sum(h1 * torch.conj(h0), dim=(1, 2))          # [B]
    gap = (s1 - s0) * (system.fft_size + system.cp_length) / system.fft_size
    return torch.angle(corr) / (2.0 * math.pi * gap)


@torch.no_grad()
def estimate_and_remove_cfo(system: PUSCHSystem, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
    """Estimate the CFO from the DMRS and remove it in the time domain."""
    return apply_cfo(y, -estimate_cfo(system, y), system.cp_length)


@torch.no_grad()
def empirical_channel_covariances(system: PUSCHSystem, scenario, cfo_compensation: bool,
                                  num_batches: int = 50, batch_size: int = 128):
    """Time and frequency correlation matrices estimated from simulated channels.

    With `cfo_compensation`, each channel is first rotated exactly as the
    classical CFO compensation would rotate it: the estimator is run on an
    impairment-free received signal, so what it removes is the part of the
    channel that looks like a frequency offset (for example a line-of-sight
    Doppler shift). The statistics then describe the channel the LMMSE
    estimator actually sees after compensation.

    Returns (cov_time [T, T], cov_freq [F, F]) as complex64, normalized so the
    diagonal is 1 (the convention of Sionna's tdl_*_cov_mat), with entry (i, j)
    equal to E[h_i conj(h_j)].
    """
    clean = copy.deepcopy(scenario)
    clean.impairments = ImpairmentConfig()
    T, F = system.num_ofdm_symbols, system.fft_size
    cov_t = torch.zeros(T, T, dtype=torch.complex128, device=system.device)
    cov_f = torch.zeros(F, F, dtype=torch.complex128, device=system.device)
    for _ in range(num_batches):
        batch = system.generate(batch_size, torch.full((batch_size,), 40.0), clean)
        h = batch.h[:, 0, :, 0, 0]                              # [B, R, T, F]
        if cfo_compensation:
            h = apply_cfo(h, -estimate_cfo(system, batch.y), system.cp_length)
        h = h.to(torch.complex128)
        cov_t += torch.einsum("brtf,brsf->ts", h, h.conj()) / (h.shape[0] * h.shape[1] * F)
        cov_f += torch.einsum("brtf,brtg->fg", h, h.conj()) / (h.shape[0] * h.shape[1] * T)
    cov_t /= torch.diagonal(cov_t).real.mean()
    cov_f /= torch.diagonal(cov_f).real.mean()
    return cov_t, cov_f
