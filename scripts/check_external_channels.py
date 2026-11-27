"""Sanity-check a converted .npz channel file before using it for evaluation.

    python check_external_channels.py --npz ../data/dichasus_ad25.npz --outdir ../figures/dichasus

Reports the delay spread and coherence bandwidth of the converted channels and plots
their distribution against the training range, so you can see whether the measured
channels fall inside or outside what the receivers were trained on. No console noise
beyond the summary lines.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--train-range-ns", type=float, nargs=2, default=[30.0, 1000.0])
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    data = np.load(args.npz, allow_pickle=True)
    h = data["h"]                                            # [N, R, F]
    n, r, f = h.shape

    # Frequency correlation of the converted channels: how fast they decorrelate across subcarriers.
    hc = h - h.mean()
    corr = np.array([np.abs(np.mean(np.conj(hc[..., : f - lag]) * hc[..., lag:]))
                     for lag in range(f)])
    corr /= corr[0]
    below = np.where(corr < 0.5)[0]
    coherence_subcarriers = int(below[0]) if below.size else f

    print(f"measurements: {n}, antennas: {r}, subcarriers: {f}")
    power_db = 10 * np.log10(np.mean(np.abs(h) ** 2, axis=(1, 2)))
    print(f"mean power per element: {np.mean(np.abs(h)**2):.3f}")
    print(f"per-measurement power spread: {np.percentile(power_db,5):.1f} to "
          f"{np.percentile(power_db,95):.1f} dB (path loss; removed by per-measurement normalization)")
    print(f"frequency correlation drops below 0.5 after {coherence_subcarriers} subcarriers")

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    if "rms_delay_spread_s" in data:
        ds_ns = data["rms_delay_spread_s"] * 1e9
        print(f"RMS delay spread: median {np.median(ds_ns):.0f} ns, "
              f"5th-95th percentile {np.percentile(ds_ns,5):.0f}-{np.percentile(ds_ns,95):.0f} ns")
        ax[0].hist(ds_ns, bins=40, color="tab:blue", alpha=0.85)
        ax[0].axvspan(args.train_range_ns[0], args.train_range_ns[1], color="tab:gray", alpha=0.15,
                      label="training range")
        ax[0].set_xlabel("RMS delay spread (ns)")
        ax[0].set_ylabel("measurements")
        ax[0].legend(fontsize=8)
    ax[1].plot(np.arange(f) * 30e-3, corr, color="tab:red")
    ax[1].axhline(0.5, linestyle=":", color="tab:gray")
    ax[1].set_xlabel("frequency separation (MHz)")
    ax[1].set_ylabel("channel correlation")
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "channel_statistics.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
