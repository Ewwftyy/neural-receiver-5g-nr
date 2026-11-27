"""Conversion maths for DICHASUS measurements -> the simulator's subcarrier grid.

Kept free of TensorFlow so it can be unit-tested anywhere; `dichasus_to_npz.py`
reads the TFRecords and calls into here.

DICHASUS measures 1024 subcarriers over 50.056 MHz (about 48.88 kHz spacing) at
3.44 GHz. The simulator uses 48 subcarriers at 30 kHz spacing. Resampling is done
through the delay domain: the measured frequency response is transformed to a
channel impulse response, truncated to suppress noise beyond the physical delay
range, and evaluated at the target subcarrier frequencies.
"""
from __future__ import annotations

import numpy as np

MEASURED_BANDWIDTH_HZ = 50.056e6
MEASURED_SUBCARRIERS = 1024


def to_impulse_response(csi: np.ndarray, num_taps: int) -> np.ndarray:
    """csi: [..., S] complex frequency response -> [..., num_taps] impulse response.
    The inverse FFT gives taps spaced by 1 / bandwidth; keeping only the first
    `num_taps` removes noise at delays longer than the environment can produce."""
    cir = np.fft.ifft(csi, axis=-1)
    return cir[..., :num_taps]


def evaluate_on_grid(cir: np.ndarray, tap_spacing_s: float, freqs_hz: np.ndarray) -> np.ndarray:
    """Evaluate the channel at arbitrary frequencies (relative to the band centre).
    cir: [..., L]; freqs_hz: [F] -> [..., F] complex."""
    delays = np.arange(cir.shape[-1]) * tap_spacing_s                      # [L]
    phases = np.exp(-2j * np.pi * np.outer(freqs_hz, delays))              # [F, L]
    return cir @ phases.T


def target_frequencies(num_subcarriers: int, spacing_hz: float, offset_hz: float = 0.0) -> np.ndarray:
    """Subcarrier frequencies of the simulated grid, centred on `offset_hz`
    relative to the measurement's band centre (Sionna's centred ordering)."""
    k = np.arange(num_subcarriers) - num_subcarriers // 2
    return k * spacing_hz + offset_hz


def align_bulk_delay(csi: np.ndarray, guard_taps: int = 16) -> np.ndarray:
    """Remove each antenna's bulk delay, keeping its multipath structure.

    Antennas in different arrays have their own sampling-time offsets (documented
    for these datasets), which appear as a large common delay and push the impulse
    response outside any sensible truncation window; a real receiver removes them
    during synchronization. The strongest tap is moved to `guard_taps`, by a whole
    number of taps so the shift is exact in the DFT, with the guard leaving room for
    energy that arrives slightly before the peak instead of wrapping it to the end
    of the window. csi: [N, R, S] in FFT order -> same shape, bulk delays removed.
    """
    csi = np.asarray(csi)
    num_sc = csi.shape[-1]
    cir = np.fft.ifft(csi, axis=-1)
    shift = np.argmax(np.abs(cir), axis=-1, keepdims=True) - guard_taps
    k = np.arange(num_sc)
    return csi * np.exp(2j * np.pi * shift * k / num_sc)


def convert_csi(csi: np.ndarray, antennas, num_subcarriers: int, spacing_hz: float,
                max_delay_s: float = 4e-6, band_offset_hz: float = 0.0,
                align_delays: bool = True) -> np.ndarray:
    """csi: [N, 64, S] complex measurements -> [N, R, F] complex on the target grid."""
    csi = np.asarray(csi)[:, list(antennas), :]
    if align_delays:
        csi = align_bulk_delay(csi)
    tap_spacing = 1.0 / MEASURED_BANDWIDTH_HZ
    num_taps = max(1, int(round(max_delay_s / tap_spacing)))
    cir = to_impulse_response(csi, num_taps)
    return evaluate_on_grid(cir, tap_spacing, target_frequencies(num_subcarriers, spacing_hz, band_offset_hz))


def normalize(h: np.ndarray) -> np.ndarray:
    """Average power per element becomes 1, matching normalize_channel=True."""
    return h / np.sqrt(np.mean(np.abs(h) ** 2))


def power_delay_profile(csi: np.ndarray, num_taps: int = 512, align_delays: bool = True) -> np.ndarray:
    """Average power delay profile per measurement. csi: [N, R, S] -> [N, num_taps]."""
    csi = align_bulk_delay(csi) if align_delays else np.asarray(csi)
    cir = to_impulse_response(csi, num_taps)
    return np.mean(np.abs(cir) ** 2, axis=-2)


def rms_delay_spread(csi: np.ndarray, num_taps: int = 512, threshold_db: float = 20.0,
                     noise_tail_fraction: float = 0.25, align_delays: bool = True) -> np.ndarray:
    """RMS delay spread per measurement, in seconds, robust to measurement noise.

    Measured impulse responses have a noise floor that extends over the whole
    delay window. Including it inflates the delay spread badly, so the noise
    power is estimated from the last `noise_tail_fraction` of taps, subtracted,
    and taps more than `threshold_db` below the peak are discarded before the
    moments are computed. csi: [N, R, S] -> [N].
    """
    pdp = power_delay_profile(csi, num_taps, align_delays)         # [N, L]
    tail = int(num_taps * (1.0 - noise_tail_fraction))
    noise = np.median(pdp[:, tail:], axis=-1, keepdims=True)
    clean = np.maximum(pdp - noise, 0.0)
    peak = np.max(clean, axis=-1, keepdims=True)
    clean = np.where(clean >= peak * 10 ** (-threshold_db / 10.0), clean, 0.0)

    delays = np.arange(num_taps) / MEASURED_BANDWIDTH_HZ
    total = np.sum(clean, axis=-1, keepdims=True)
    total = np.where(total > 0, total, 1.0)
    mean_delay = np.sum(clean * delays, axis=-1, keepdims=True) / total
    second = np.sum(clean * delays ** 2, axis=-1, keepdims=True) / total
    return np.sqrt(np.maximum(second - mean_delay ** 2, 0.0))[..., 0]


def effective_delay_window(csi: np.ndarray, num_taps: int = 512, threshold_db: float = 20.0,
                           noise_tail_fraction: float = 0.25, align_delays: bool = True) -> np.ndarray:
    """Largest delay (seconds) still above the threshold, per measurement.
    Useful for choosing the impulse-response truncation of the conversion."""
    pdp = power_delay_profile(csi, num_taps, align_delays)
    tail = int(num_taps * (1.0 - noise_tail_fraction))
    noise = np.median(pdp[:, tail:], axis=-1, keepdims=True)
    clean = np.maximum(pdp - noise, 0.0)
    peak = np.max(clean, axis=-1, keepdims=True)
    mask = clean >= peak * 10 ** (-threshold_db / 10.0)
    last = np.where(mask.any(axis=-1), mask.shape[-1] - 1 - np.argmax(mask[:, ::-1], axis=-1), 0)
    return last / MEASURED_BANDWIDTH_HZ
