"""Decision-directed (data-aided) classical receiver.

A strong classical baseline that, like a neural receiver, uses the data
resource elements to refine the channel estimate, not just the pilots:

  1. Exact joint LMMSE channel estimate from the DMRS (given time/frequency statistics),
     LMMSE equalization, demapping, LDPC decoding.
  2. Re-encode and re-modulate the decoded transport block (whether or not the
     CRC passed) to get a reference symbol on every occupied resource element.
  3. Re-estimate the channel by 2D LMMSE using ALL occupied resource elements
     as pilots: h_hat = R[:, O] (R[O, O] + D)^-1 h_raw[O], where
     R = kron(R_time, R_freq), h_raw = y / x_ref on the occupied set O, and
     D = diag(noise / |x_ref|^2). The posterior error variance is passed to
     the equalizer.
  4. Equalize and decode again; repeat for `iterations` rounds. Blocks whose CRC
     already passed keep their result.

Wrong decisions in step 2 are treated as correct (no soft symbols); this is
the standard hard-decision variant.
"""
from __future__ import annotations

import torch

from .classical import decode, demap_grid, grid_llr_to_coded, lmmse_simo_grid
from .lmmse2d import JointLMMSEEstimator


class DecisionDirectedRx:
    def __init__(self, system, cov_t: torch.Tensor, cov_f: torch.Tensor, iterations: int = 2, chunk: int = 32):
        self.system = system
        self.iterations = iterations
        self.chunk = chunk
        dev = system.device
        # first pass: exact joint LMMSE from the DMRS (nrx/lmmse2d.py)
        self.est = JointLMMSEEstimator(system, cov_t, cov_f)
        R = torch.kron(cov_t.to(torch.complex64), cov_f.to(torch.complex64)).to(dev)   # [TF, TF]
        self.R = R
        self.T, self.F = system.num_ofdm_symbols, system.fft_size

    def _modulate(self, b_hat: torch.Tensor) -> torch.Tensor:
        tx = self.system.tx
        c = tx._tb_encoder(b_hat)
        x = tx._resource_grid_mapper(tx._layer_mapper(tx._mapper(c)))   # [B, 1, 1, T, F]
        return x[:, 0, 0]

    def _decode_with(self, y, no, h_hat, err_var):
        x_hat, no_eff = lmmse_simo_grid(y, no, h_hat, err_var)
        llr = demap_grid(self.system, x_hat, no_eff)
        return decode(self.system, grid_llr_to_coded(self.system, llr))

    @torch.no_grad()
    def _reestimate(self, y, no, x_ref):
        """y [B, 1, R, T, F]; x_ref [B, T, F] -> h_hat [B, 1, R, 1, 1, T, F], err_var [B, 1, 1, 1, 1, T, F]."""
        B, R = y.shape[0], y.shape[2]
        TF = self.T * self.F
        xf = x_ref.reshape(B, TF)
        occ = (xf.abs() > 0)[0]                         # same pattern in every example
        O = torch.nonzero(occ).flatten()
        x_o = xf[:, O]                                  # [B, n]
        y_o = y[:, 0].reshape(B, R, TF)[:, :, O]        # [B, R, n]
        h_raw = y_o / x_o[:, None, :]                   # [B, R, n]
        d = no[:, None].real.float() / x_o.abs().square()          # [B, n]
        R_oo = self.R[O][:, O]                          # [n, n]
        R_ao = self.R[:, O]                             # [TF, n]
        diagR = torch.diagonal(self.R).real
        h_out = torch.empty(B, R, TF, dtype=torch.complex64, device=y.device)
        ev_out = torch.empty(B, TF, device=y.device)
        for s in range(0, B, self.chunk):
            e = slice(s, min(B, s + self.chunk))
            A = R_oo[None] + torch.diag_embed(d[e].to(torch.complex64))           # [b, n, n]
            sol = torch.linalg.solve(A, h_raw[e].transpose(1, 2).to(torch.complex64))  # [b, n, R]
            h_out[e] = torch.einsum("an,bnr->bra", R_ao, sol)
            W = torch.linalg.solve(A, R_ao.T.conj()[None].expand(A.shape[0], -1, -1))  # [b, n, TF]
            ev_out[e] = (diagR[None] - torch.einsum("an,bna->ba", R_ao, W).real).clamp_min(0.0)
        h_hat = h_out.reshape(B, 1, R, 1, 1, self.T, self.F)
        err_var = ev_out.reshape(B, 1, 1, 1, 1, self.T, self.F)
        return h_hat, err_var

    @torch.no_grad()
    def oracle(self, y: torch.Tensor, no: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
        """Known-answer test: re-estimate the channel from the TRUE transmitted grid
        (x_true [B, 1, 1, T, F] or [B, T, F]) instead of decoded decisions, then decode once.
        With correct statistics this should come close to a receiver that knows the channel."""
        if x_true.dim() == 5:
            x_true = x_true[:, 0, 0]
        h2, ev2 = self._reestimate(y, no, x_true.to(y.dtype))
        return self._decode_with(y, no, h2, ev2)[0]

    @torch.no_grad()
    def estimates(self, y: torch.Tensor, no: torch.Tensor, x_true=None):
        """Channel estimates for diagnostics: pilot-only LMMSE, one decision-directed round,
        and (if x_true is given) the oracle re-estimate. Returns a dict of [B, 1, R, 1, 1, T, F]."""
        out = {}
        h0, ev0 = self.est(y, no)
        out["pilot_lmmse"] = h0
        b0, _ = self._decode_with(y, no, h0, ev0)
        out["dd_round1"] = self._reestimate(y, no, self._modulate(b0))[0]
        if x_true is not None:
            xt = x_true[:, 0, 0] if x_true.dim() == 5 else x_true
            out["dd_oracle"] = self._reestimate(y, no, xt.to(y.dtype))[0]
        return out

    @torch.no_grad()
    def __call__(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        h_hat, err_var = self.est(y, no)
        b_hat, crc = self._decode_with(y, no, h_hat, err_var)
        ok = (crc.reshape(y.shape[0], -1) > 0.5).all(-1)
        for _ in range(self.iterations):
            idx = torch.nonzero(~ok).flatten()          # only blocks that still fail
            if idx.numel() == 0:
                break
            ys, ns = y[idx], no[idx]
            x_ref = self._modulate(b_hat[idx])
            h2, ev2 = self._reestimate(ys, ns, x_ref)
            b2, crc2 = self._decode_with(ys, ns, h2, ev2)
            b_hat = b_hat.clone()
            b_hat[idx] = b2.to(b_hat.dtype)
            ok = ok.clone()
            ok[idx] = (crc2.reshape(idx.numel(), -1) > 0.5).all(-1)
        return b_hat
