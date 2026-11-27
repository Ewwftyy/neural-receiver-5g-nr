"""Exact joint (two-dimensional) LMMSE channel estimation from the DMRS, and the receiver using it.

Why not Sionna's PUSCHLMMSEChannelEstimator? That estimator interpolates in separate steps
(frequency, then time). In our checks (results/revision3) it reached an error floor at long
delay spreads: with the true statistics of TDL-C at 1500 ns its estimate had a normalized MSE of
-11.6 dB at both 6 and 10 dB Eb/N0, while the exact joint LMMSE with the same statistics reached
-16.6 and -19.3 dB. A "genie LMMSE" baseline must be the exact estimator, so we use this one.

Estimator, for each example and receive antenna:
    h_hat = R[:, P] (R[P, P] + D)^-1 h_ls[P]
    error variance = diag(R) - diag(R[:, P] (R[P, P] + D)^-1 R[P, :])
where R = kron(R_time, R_freq) over the whole slot (Sionna's normalization: unit diagonal),
P are the resource elements that carry a non-zero DMRS symbol, h_ls = y / pilot there, and
D = diag(N0 / |pilot|^2). DMRS resource elements of the empty CDM group carry nothing and are
not used.
"""
from __future__ import annotations

import torch

from .classical import decode, demap_grid, grid_llr_to_coded, lmmse_simo_grid


class JointLMMSEEstimator:
    def __init__(self, system, cov_t: torch.Tensor, cov_f: torch.Tensor):
        dev = system.device
        self.T, self.F = system.num_ofdm_symbols, system.fft_size
        mask = system.pilot_mask.to(dev)
        pilots = torch.zeros(self.T * self.F, dtype=torch.complex64, device=dev)
        pos = torch.nonzero(mask)
        pilots[pos[:, 0] * self.F + pos[:, 1]] = system.rg.pilot_pattern.pilots[0, 0].to(dev).to(torch.complex64)
        P = torch.nonzero(pilots.abs() > 0).flatten()
        self.P = P
        self.p = pilots[P]                                     # pilot symbols at P
        R = torch.kron(cov_t.to(dev).to(torch.complex64), cov_f.to(dev).to(torch.complex64))
        self.R_pp = R[P][:, P]
        self.R_ap = R[:, P]
        self.diagR = torch.diagonal(R).real

    @torch.no_grad()
    def __call__(self, y: torch.Tensor, no: torch.Tensor):
        """y [B, 1, R, T, F], no [B] -> h_hat [B, 1, R, 1, 1, T, F], err_var [B, 1, 1, 1, 1, T, F]."""
        B, Rn = y.shape[0], y.shape[2]
        TF = self.T * self.F
        h_ls = y[:, 0].reshape(B, Rn, TF)[:, :, self.P] / self.p           # [B, R, n]
        d = no.real.float().view(B, 1) / self.p.abs().square().view(1, -1)  # [B, n]
        A = self.R_pp[None] + torch.diag_embed(d.to(torch.complex64))      # [B, n, n]
        sol = torch.linalg.solve(A, h_ls.transpose(1, 2).to(torch.complex64))  # [B, n, R]
        h = torch.einsum("an,bnr->bra", self.R_ap, sol)                    # [B, R, TF]
        W = torch.linalg.solve(A, self.R_ap.T.conj()[None].expand(B, -1, -1))   # [B, n, TF]
        ev = (self.diagR[None] - torch.einsum("an,bna->ba", self.R_ap, W).real).clamp_min(0.0)
        return (h.reshape(B, 1, Rn, 1, 1, self.T, self.F),
                ev.reshape(B, 1, 1, 1, 1, self.T, self.F))


class JointLMMSEReceiver:
    """Joint LMMSE estimation, LMMSE (noise-normalized MRC) combining, max-log demapping, decoding."""

    def __init__(self, system, cov_t, cov_f):
        self.system = system
        self.est = JointLMMSEEstimator(system, cov_t, cov_f)

    @torch.no_grad()
    def __call__(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        h, ev = self.est(y, no)
        x_hat, no_eff = lmmse_simo_grid(y, no, h, ev)
        llr = demap_grid(self.system, x_hat, no_eff)
        return decode(self.system, grid_llr_to_coded(self.system, llr))[0]
