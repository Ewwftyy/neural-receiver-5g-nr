"""Time-correlated TDL channels: consecutive slots of one user share one continuously
evolving fading process, instead of an independent draw per slot.

The same Sionna TDL model as the main simulator is sampled once per OFDM symbol (CP
included) over the whole stream, turned into a frequency response per subcarrier, and cut
into slots. Each slot is normalised to unit average power over antennas, symbols and
subcarriers, as OFDMChannel(normalize_channel=True) does for the independent draws, so the
per-slot statistics match the training and evaluation channels and only the slot-to-slot
correlation is new. check_marginals() verifies that.
"""
from __future__ import annotations

import math

import torch

from sionna.phy.channel.tr38901 import TDL

from nrx.impairments import pa_clipping, receiver_impairments
from nrx.system import Batch


class CorrelatedTDL:
    def __init__(self, system, scenario, model="C"):
        self.system = system
        self.scenario = scenario
        speed = scenario.speed_mps
        self.tdl = TDL(model, delay_spread=scenario.delay_spread_ns[0] * 1e-9,
                       carrier_frequency=system.cfg.carrier_frequency,
                       min_speed=speed[0], max_speed=speed[1],
                       num_rx_ant=system.cfg.num_rx_ant, num_tx_ant=1, device=system.device)
        F = system.fft_size
        k = torch.arange(F, device=system.device, dtype=torch.float32) - F // 2
        self.freqs = k * system.cfg.subcarrier_spacing * 1e3
        self.t_sym = float(system.rg.ofdm_symbol_duration)
        self.h = None
        self.pos = 0

    @torch.no_grad()
    def draw(self, n_slots):
        """Fading for n_slots consecutive slots of one user (and of the interferer, if set)."""
        self.h = self._draw_h(n_slots)
        self.hi = self._draw_h(n_slots) if getattr(self, "sir_db", None) is not None else None
        self.pos = 0

    @torch.no_grad()
    def _draw_h(self, n_slots):
        """[n_slots, R, T, F] complex, each slot normalised to unit average power."""
        T = self.system.num_ofdm_symbols
        a, tau = self.tdl(1, n_slots * T, 1.0 / self.t_sym)
        a = a.reshape(a.shape[2], a.shape[-2], a.shape[-1])            # [R, P, time]
        tau = tau.reshape(-1)[: a.shape[1]].to(torch.float32)          # [P]
        ph = torch.exp(-2j * math.pi * tau[:, None] * self.freqs[None, :]).to(a.dtype)  # [P, F]
        h = torch.einsum("rpt,pf->rtf", a, ph)                         # [R, time, F]
        h = h.reshape(h.shape[0], n_slots, T, -1).permute(1, 0, 2, 3)  # [n_slots, R, T, F]
        power = (h.abs() ** 2).mean(dim=(1, 2, 3), keepdim=True)
        return h / torch.sqrt(power.clamp_min(1e-30))

    @torch.no_grad()
    def next_batch(self, n, ebno_db):
        """The next n consecutive slots: same Batch fields as PUSCHSystem.generate."""
        s = self.system
        h = self.h[self.pos:self.pos + n]
        if h.shape[0] < n:
            raise RuntimeError("stream exhausted; call draw() with more slots")
        self.pos += n
        ebno = torch.full((n,), float(ebno_db), device=s.device)
        no = s.ebno_to_no(ebno)
        b = s.binary_source([n, 1, s.tb_size])
        c = s.tx._tb_encoder(b)
        x = s.tx._resource_grid_mapper(s.tx._layer_mapper(s.tx._mapper(c)))
        x = pa_clipping(x, self.scenario.impairments)
        y = h[:, None] * x[:, :, 0:1]                                  # [n, 1, R, T, F]
        if getattr(self, "hi", None) is not None:                      # co-channel interferer
            hi = self.hi[self.pos - n:self.pos]
            ci = s.tx._tb_encoder(s.binary_source([n, 1, s.tb_size]))
            xi = s.tx._resource_grid_mapper(s.tx._layer_mapper(s.tx._mapper(ci)))
            if getattr(self, "interf_data_only", False):                # no pilot contamination
                xi = xi * (1.0 - s.pilot_mask)
            y = y + 10.0 ** (-self.sir_db / 20.0) * hi[:, None] * xi[:, :, 0:1]
        noise = torch.complex(torch.randn_like(y.real), torch.randn_like(y.real))
        y = y + noise * torch.sqrt(no / 2.0).view(-1, 1, 1, 1, 1)
        y = receiver_impairments(y, self.scenario.impairments, s.cp_length)
        return Batch(y=y, no=no, h=h[:, None, :, None, None], b=b, c=c, ebno_db=ebno)


@torch.no_grad()
def slot_correlation(gen_batches):
    """Average normalised correlation of the channel between consecutive slots."""
    # complex average over all slot pairs, magnitude taken last: independent draws have random
    # relative phase and average to ~0; taking |.| per pair first (the earlier version) leaves a
    # positive bias of about 1/sqrt(independent components per slot)
    num, den, pairs = 0.0 + 0.0j, 0.0, 0
    for h in gen_batches:
        h = h.reshape(h.shape[0], -1)
        num += complex((h[1:] * h[:-1].conj()).sum().item())
        den += float((h[:-1].abs() ** 2).sum().item())
        pairs += h.shape[0] - 1
    return abs(num) / max(den, 1e-30)


def jakes_correlation(speed_mps, carrier_hz, lag_s):
    """Clarke/Jakes slot-to-slot correlation J0(2 pi fD lag), by its power series."""
    x = 2 * math.pi * speed_mps * carrier_hz / 299792458.0 * lag_s
    return sum((-1) ** k * (x / 2) ** (2 * k) / math.factorial(k) ** 2 for k in range(30))


class SequentialNPZ(CorrelatedTDL):
    """Measured channels (NPZ, static over a slot) played in measurement-time order, from a random
    start, wrapping at the end. Same interface as CorrelatedTDL."""

    def __init__(self, system, scenario, path):
        import numpy as np
        self.system, self.scenario = system, scenario
        z = np.load(path)
        h = z["h"][np.argsort(z["time_s"])]                            # [N, R, F]
        h = np.repeat(h[:, :, None, :], system.num_ofdm_symbols, axis=2)
        p = np.mean(np.abs(h) ** 2, axis=(1, 2, 3), keepdims=True)
        self.all_h = torch.as_tensor((h / np.sqrt(np.maximum(p, 1e-30))).astype(np.complex64), device=system.device)
        self.sir_db, self.hi, self.pos = None, None, 0

    def _draw_h(self, n_slots):
        N = self.all_h.shape[0]
        start = int(torch.randint(0, N, (1,)).item())
        idx = (start + torch.arange(n_slots, device=self.all_h.device)) % N
        return self.all_h[idx]
