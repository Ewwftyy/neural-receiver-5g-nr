"""How hard is the channel to estimate, as a function of delay spread?

    python scripts/check_selectivity.py --config configs/eval_extreme.json \
        --out results/selectivity.csv

Motivation. Paper 1 explains the learned receivers' advantage at 1500-2000 ns by
saying the pilot comb cannot follow the channel's variation across frequency.
That explanation does not survive arithmetic: the comb samples every second
subcarrier (60 kHz) while the coherence bandwidth at 2000 ns is about 500 kHz,
so the comb oversamples the ripples by roughly eight times.

A cyclic-prefix overflow explanation does not survive either, for a different
reason: the simulator applies the channel as a per-subcarrier frequency response
(sionna OFDMChannel), which assumes the cyclic prefix is sufficient. Inter-symbol
interference is therefore not modelled at all, whatever the delay spread.

What is left, and what this script measures, is degrees of freedom. The number of
resolvable channel taps grows with delay spread, while the number of pilots is
fixed. Pilot-only estimation must fit more unknowns from the same observations,
so its noise grows - which is a limit on ANY linear pilot-only estimator,
including the genie, and is exactly the limit a receiver that also reads the
data-bearing resource elements can get past.

Reported per delay spread:
  eff_taps        effective number of resolvable taps (inverse participation
                  ratio of the delay-domain power profile)
  pilot_obs       pilot observations available per slot
  obs_per_tap     pilot_obs / eff_taps - the quantity that should collapse
  coh_bw_sc       coherence bandwidth in subcarriers (1 / delay spread)
  energy_past_cp  fraction of delay-domain energy later than the cyclic prefix,
                  for the record only: NOT modelled as interference here
"""
from __future__ import annotations

import argparse
import csv
import os
import warnings

warnings.filterwarnings("ignore")

from dataclasses import replace

import numpy as np
import torch

from _common import pick_device, set_seed

from nrx.config import load_config
from nrx.system import PUSCHSystem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.json")
    p.add_argument("--delay-spreads", type=float, nargs="+",
                   default=[100, 300, 600, 1000, 1500, 2000])
    p.add_argument("--tdl", default="C")
    p.add_argument("--speed", type=float, default=3.0)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", default="results/selectivity.csv")
    p.add_argument("--figure", default="figures/selectivity.png")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=4242)
    args = p.parse_args()

    device = pick_device(args.device)
    set_seed(args.seed)
    cfg = load_config(args.config)
    system = PUSCHSystem(cfg.system, device)

    fft = system.fft_size
    cp = system.cp_length
    scs_hz = system.cfg.subcarrier_spacing * 1e3
    sample_ns = 1e9 / (fft * scs_hz)

    # Pilots per slot. DMRS config type 1 with 2 CDM groups puts pilots on every
    # second subcarrier of each DMRS symbol.
    n_dmrs = system.cfg.dmrs_additional_position + 1
    pilot_obs = (fft // 2) * n_dmrs

    base = cfg.eval_scenarios[0]      # inherit this config's impairment settings
    rows, profiles = [], {}

    print(f"fft={fft}  cyclic prefix={cp} samples ({cp * sample_ns:.0f} ns)  "
          f"sample={sample_ns:.0f} ns  pilot observations/slot={pilot_obs}")
    print(f"{'ds_ns':>7} {'eff_taps':>9} {'obs_per_tap':>12} {'coh_bw_sc':>10} {'energy_past_cp':>15}")

    for ds in args.delay_spreads:
        scenario = replace(base, name=f"ds{int(ds)}", kind="tdl", tdl_models=[args.tdl],
                           delay_spread_ns=(float(ds), float(ds)),
                           speed_mps=(args.speed, args.speed))
        acc = np.zeros(fft)
        for _ in range(args.batches):
            b = system.generate(args.batch_size,
                                torch.full((args.batch_size,), 10.0), scenario)
            h = b.h.detach().cpu().numpy()
            h = h.reshape(-1, h.shape[-1])              # [..., subcarriers]
            taps = np.fft.ifft(h, axis=-1)
            acc += (np.abs(taps) ** 2).mean(axis=0)
        prof = acc / acc.sum()
        profiles[ds] = prof

        eff_taps = 1.0 / np.sum(prof ** 2)              # inverse participation ratio
        past_cp = float(prof[cp:].sum())
        coh_bw_sc = (1e9 / ds) / scs_hz
        rows.append({"delay_spread_ns": ds, "eff_taps": eff_taps,
                     "pilot_obs": pilot_obs, "obs_per_tap": pilot_obs / eff_taps,
                     "coh_bw_subcarriers": coh_bw_sc, "energy_past_cp": past_cp,
                     "cp_samples": cp, "cp_ns": cp * sample_ns})
        print(f"{ds:7.0f} {eff_taps:9.2f} {pilot_obs / eff_taps:12.1f} "
              f"{coh_bw_sc:10.1f} {past_cp:15.3f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        delays = np.arange(fft) * sample_ns
        for ds in args.delay_spreads:
            ax[0].semilogy(delays, np.maximum(profiles[ds], 1e-8), label=f"{int(ds)} ns")
        ax[0].axvline(cp * sample_ns, color="0.3", linestyle="--", linewidth=1)
        ax[0].annotate("cyclic prefix", xy=(cp * sample_ns, 0.5), xytext=(4, 0),
                       textcoords="offset points", fontsize=8, color="0.3")
        ax[0].set_xlabel("delay [ns]")
        ax[0].set_ylabel("normalised power")
        ax[0].set_title("Delay-domain power profile")
        ax[0].legend(title="RMS delay spread", fontsize=8, title_fontsize=8, frameon=False)
        ax[0].grid(alpha=0.3)

        ds_arr = np.array(args.delay_spreads)
        ax[1].plot(ds_arr, [r["obs_per_tap"] for r in rows], "o-")
        ax[1].set_xlabel("RMS delay spread [ns]")
        ax[1].set_ylabel("pilot observations per resolvable tap")
        ax[1].set_title("Pilot budget per degree of freedom")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        os.makedirs(os.path.dirname(args.figure) or ".", exist_ok=True)
        fig.savefig(args.figure, dpi=160)
        print(f"wrote {args.figure}")
    except Exception as exc:                            # plotting is optional
        print(f"(figure skipped: {exc})")


if __name__ == "__main__":
    main()
