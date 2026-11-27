"""Time-domain TDL channel with the standard NR cyclic prefix.

Why this exists
---------------
The default simulator (Sionna OFDMChannel) multiplies each resource element by
the channel frequency response. That model is exact only while every echo
arrives within the cyclic prefix (CP). When the channel is longer than the CP,
the tail of one OFDM symbol leaks into the next (inter-symbol interference, ISI)
and the subcarriers are no longer orthogonal (inter-carrier interference, ICI).
This module simulates the waveform instead, so both effects are present.

What it does, per slot
----------------------
1. Draw the same TDL channel impulse response (CIR) as the frequency-domain
   simulator: Sionna TDL, sampled once per OFDM symbol.
2. Build the transmitted waveform at an oversampled rate of N * 30 kHz
   (N = 512 -> 15.36 MHz): each OFDM symbol is the inverse FFT of the 48 used
   subcarriers placed at the center of N bins, preceded by the NR CP
   (36 samples = 2.34 us; 44 samples = 2.86 us for the first symbol of every
   0.5 ms, i.e. symbol 0 of each slot at 30 kHz). The previous slot's last
   symbol and the next slot's first symbol carry random 16QAM data, so the
   slot edges see realistic interference from back-to-back transmission.
3. Convolve with the CIR. Path delays are not multiples of the sample time, so
   each path is spread over neighbouring samples with a raised-cosine
   interpolation kernel (roll-off 0.5). Its frequency response is exactly flat
   over the central 7.7 MHz, far wider than the 1.44 MHz signal, and its tails
   decay as 1/t^3, so truncating it at +-16 samples changes the response at the
   used subcarriers by less than -50 dB (a plain sinc truncated at +-6 samples,
   Sionna's default, leaves about -15 dB).
   The CIR is held constant within each receive window (symbol m uses the CIR
   drawn for symbol m). This keeps memory small and leaves Doppler-induced ICI
   out, exactly as in the frequency-domain model, so the comparison between the
   two isolates the effect of the CP.
4. Remove the CP, FFT, keep the 48 used subcarriers.

The returned "true channel" h is the frequency response at each subcarrier and
symbol, normalized exactly like Sionna's OFDMChannel (unit average energy per
resource element for each example). With no ISI, y = h * x exactly; the
check script verifies this before any result is trusted.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch

from sionna.phy.channel.tr38901 import TDL


def nr_cp_lengths(n_fft: int, num_symbols: int = 14, scs_khz: int = 30) -> list:
    """NR normal-CP lengths in samples at sample rate n_fft * scs.
    TS 38.211 5.3.1: N_CP = 144 kappa 2^-mu, plus 16 kappa for the first
    symbol of every 0.5 ms. Basic time unit: N_u = 2048 kappa 2^-mu samples."""
    mu = int(round(math.log2(scs_khz / 15)))
    kappa = 64
    n_u = 2048 * kappa * 2 ** -mu          # useful symbol length in Tc
    cp = 144 * kappa * 2 ** -mu
    extra = 16 * kappa
    scale = n_fft / n_u                    # samples per Tc
    if abs(cp * scale - round(cp * scale)) > 1e-9 or abs(extra * scale - round(extra * scale)) > 1e-9:
        raise ValueError(f"n_fft={n_fft} does not give an integer CP length; use a power of two >= 128")
    lengths = [int(round(cp * scale))] * num_symbols
    # with mu = 1 each slot is exactly 0.5 ms, so symbol 0 of every slot has the longer CP
    symbols_per_half_ms = int(round(0.5e-3 / ((n_u + cp) / (n_u * scs_khz * 1e3))))
    for m in range(0, num_symbols, max(symbols_per_half_ms, 1)):
        lengths[m] += int(round(extra * scale))
    return lengths


def raised_cosine(x: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """Raised-cosine pulse at normalized time x (in samples)."""
    den = 1.0 - (2.0 * beta * x) ** 2
    near = den.abs() < 1e-6
    safe = torch.where(near, torch.ones_like(den), den)
    val = torch.sinc(x) * torch.cos(math.pi * beta * x) / safe
    limit = (math.pi / 4.0) * torch.sinc(torch.full_like(x, 1.0 / (2.0 * beta)))
    return torch.where(near, limit, val)


class TimeDomainTDL:
    """Callable like the (tdl, OFDMChannel) pair: returns (y, h) on the resource grid."""

    MARGIN = 16   # kernel half-length in samples beyond the first and last path

    def __init__(self, system, model: str, speed_mps: Tuple[float, float], n_fft: int = 512,
                 neighbour_data: bool = True):
        self.system = system
        self.device = system.device
        self.T = system.num_ofdm_symbols
        self.F = system.fft_size                     # 48 used subcarriers
        self.R = system.cfg.num_rx_ant
        self.scs = system.cfg.subcarrier_spacing * 1e3
        self.N = n_fft
        self.fs = n_fft * self.scs
        self.neighbour_data = neighbour_data
        self.cp = nr_cp_lengths(n_fft, self.T, system.cfg.subcarrier_spacing)
        self.symbol_duration = (n_fft + self.cp[1]) / self.fs   # CIR sampling period (normal symbol)
        self.tdl = TDL(model, delay_spread=100e-9, carrier_frequency=system.cfg.carrier_frequency,
                       min_speed=speed_mps[0], max_speed=speed_mps[1],
                       num_rx_ant=self.R, num_tx_ant=1, device=self.device)

        # subcarrier k of the grid sits at frequency (k - F/2) * scs (Sionna's centered ordering)
        k = torch.arange(self.F, device=self.device)
        self.freqs = (k - self.F // 2).float() * self.scs                      # [F]
        self.bins = torch.remainder(k - self.F // 2, n_fft)                    # FFT bin of each subcarrier

        # transmitted sequence = [previous slot's last symbol, T symbols, next slot's first symbol]
        cps = [self.cp[1]] + self.cp + [self.cp[0]]
        starts, pos = [], 0
        for c in cps:
            pos += c
            starts.append(pos)          # first sample after the CP
            pos += n_fft
        self.seq_cps = cps
        self.seq_starts = starts        # len T + 2
        self.seq_len = pos

    # ----------------------------------------------------------------- helpers
    def _ofdm_modulate(self, grid: torch.Tensor) -> torch.Tensor:
        """grid [B, S, F] (S symbols, matching self.seq_cps) -> waveform [B, seq_len]."""
        B, S, _ = grid.shape
        full = torch.zeros(B, S, self.N, dtype=torch.complex64, device=self.device)
        full[:, :, self.bins] = grid.to(torch.complex64)
        t = torch.fft.ifft(full, dim=-1, norm="ortho")
        pieces = []
        for s in range(S):
            c = self.seq_cps[s]
            pieces.append(t[:, s, self.N - c:])
            pieces.append(t[:, s])
        return torch.cat(pieces, dim=-1)

    def _random_16qam(self, B: int) -> torch.Tensor:
        lv = torch.tensor([-3.0, -1.0, 1.0, 3.0], device=self.device) / math.sqrt(10.0)
        re = lv[torch.randint(0, 4, (B, self.F), device=self.device)]
        im = lv[torch.randint(0, 4, (B, self.F), device=self.device)]
        return torch.complex(re, im)

    # -------------------------------------------------------------------- call
    @torch.no_grad()
    def __call__(self, x: torch.Tensor, delay_spread_s: float):
        """x: [B, 1, 1, T, F] transmitted grid. Returns y [B, 1, R, T, F], h [B, 1, R, 1, 1, T, F]."""
        B = x.shape[0]
        self.tdl.delay_spread = delay_spread_s
        a, tau = self.tdl(B, self.T, 1.0 / self.symbol_duration)
        # a: [B, 1, R, 1, 1, P, T]; tau: [B, 1, 1, P]
        return self.apply(a[:, 0, :, 0, 0].to(torch.complex64), tau[:, 0, 0].float(), x)

    @torch.no_grad()
    def apply(self, a: torch.Tensor, tau: torch.Tensor, x: torch.Tensor, prev=None, nxt=None):
        """Apply a given channel. a: path gains [B, R, P, T] (one value per OFDM symbol),
        tau: path delays in seconds [B, P], x: grid [B, 1, 1, T, F]. prev / nxt: grids [B, F] of
        the neighbouring symbols (random 16QAM, or zeros if neighbour_data is False, when None).
        Separated from __call__ so the tests can apply channels with known paths."""
        B = x.shape[0]

        # frequency response on the grid and Sionna's normalization (per example)
        e = torch.exp(-2j * math.pi * self.freqs[None, None, :] * tau[:, :, None])   # [B, P, F]
        h = torch.einsum("brpt,bpf->brtf", a, e.to(torch.complex64))                 # [B, R, T, F]
        c = h.abs().square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        c = torch.where(c > 0, c, torch.ones_like(c))
        h = h / c
        a = a / c                                                                    # same scale on taps

        # discrete-time taps per symbol: raised-cosine kernel, lags l_min..l_max
        l_min = -self.MARGIN
        l_max = int(math.ceil(float(tau.max()) * self.fs)) + self.MARGIN
        lags = torch.arange(l_min, l_max + 1, device=self.device, dtype=torch.float32)  # [L]
        L = lags.numel()
        kern = raised_cosine(lags[None, None, :] - tau[:, :, None] * self.fs)         # [B, P, L]
        taps = torch.einsum("brpt,bpl->brtl", a, kern.to(torch.complex64))           # [B, R, T, L]

        # waveform with neighbour symbols
        grid = x[:, 0, 0].to(torch.complex64)                                        # [B, T, F]
        if prev is None or nxt is None:
            if self.neighbour_data:
                prev, nxt = self._random_16qam(B), self._random_16qam(B)
            else:
                prev = nxt = torch.zeros(B, self.F, dtype=torch.complex64, device=self.device)
        seq = torch.cat([prev[:, None], grid, nxt[:, None]], dim=1)                  # [B, T+2, F]
        s = self._ofdm_modulate(seq)                                                 # [B, seq_len]
        pad_lo, pad_hi = l_max, -l_min
        s = torch.nn.functional.pad(s, (pad_lo, pad_hi))

        # for receive window of symbol m (sequence index m+1): segment of length N + L - 1
        starts = torch.tensor(self.seq_starts[1:1 + self.T], device=self.device)     # [T]
        idx = starts[:, None] + torch.arange(self.N + L - 1, device=self.device)[None, :]
        # padded index: original sample (start - l_max + k) -> padded position (start + k)
        seg = s[:, idx]                                                              # [B, T, N+L-1]

        nfft = 1 << int(math.ceil(math.log2(self.N + 2 * L - 2)))
        S = torch.fft.fft(seg, n=nfft, dim=-1)                                       # [B, T, nfft]
        Ht = torch.fft.fft(taps, n=nfft, dim=-1)                                     # [B, R, T, nfft]
        conv = torch.fft.ifft(S[:, None] * Ht, dim=-1)                               # [B, R, T, nfft]
        r = conv[..., L - 1:L - 1 + self.N]                                          # [B, R, T, N]
        Y = torch.fft.fft(r, dim=-1, norm="ortho")[..., self.bins]                   # [B, R, T, F]

        y = Y[:, None].to(x.dtype)
        h = h[:, None, :, None, None].to(x.dtype)
        return y, h
