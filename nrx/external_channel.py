"""Use externally generated channels (measured or ray-traced) in the link.

Expected file: a NumPy .npz archive with one complex array named "h" of shape
    [num_samples, num_rx_ant, num_ofdm_symbols, fft_size]   (time-varying), or
    [num_samples, num_rx_ant, fft_size]                     (static over the slot)
holding channel frequency responses on the simulated subcarrier grid
(subcarrier 0 = lowest frequency). Convert DICHASUS, DeepMIMO, Sionna RT, or
QuaDRiGa outputs to this format first (resample to the simulated subcarrier
spacing and pick `fft_size` contiguous subcarriers).

Channels are normalized so the average power per element is 1, matching
`normalize_channel=True` for the TDL channels. The noise level therefore sets the
average SNR, and per-location path loss is removed.
"""
from __future__ import annotations

import numpy as np
import torch


class NPZChannel:
    def __init__(self, path: str, num_rx_ant: int, num_ofdm_symbols: int, fft_size: int, device: str):
        h = np.load(path)["h"]
        if h.ndim == 3:
            h = np.repeat(h[:, :, None, :], num_ofdm_symbols, axis=2)
        if h.shape[1:] != (num_rx_ant, num_ofdm_symbols, fft_size):
            raise ValueError(f"Channel file has shape {h.shape}, expected [N, {num_rx_ant}, "
                             f"{num_ofdm_symbols}, {fft_size}] or [N, {num_rx_ant}, {fft_size}].")
        h = h / np.sqrt(np.mean(np.abs(h) ** 2))
        self.h = torch.as_tensor(h.astype(np.complex64), device=device)
        self.device = device

    def __call__(self, x: torch.Tensor):
        """x: [B, 1, 1, T, F] -> y [B, 1, R, T, F], h [B, 1, R, 1, 1, T, F]"""
        idx = torch.randint(0, self.h.shape[0], (x.shape[0],), device=self.device)
        h = self.h[idx]                                  # [B, R, T, F]
        y = h[:, None] * x[:, :, 0:1, :, :]              # [B, 1, R, T, F]
        return y, h[:, None, :, None, None, :, :]
