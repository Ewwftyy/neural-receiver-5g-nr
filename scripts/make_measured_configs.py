"""Split a converted measured-channel file by delay spread and write the evaluation config.

    python make_measured_configs.py --npz ../data/dichasus_ad25.npz --split-ns 1000

Creates, next to the input file:
  *_inrange.npz    measurements whose RMS delay spread is below the split point
  *_beyond.npz     measurements above it (outside the training range)
and ../configs/eval_measured.json with one scenario per subset, clean and impaired.

Why split: the learned receivers were trained on delay spreads up to 1000 ns, so the
two subsets answer different questions. The first asks whether simulation-trained
receivers transfer to real channels of the kind they saw; the second asks what happens
beyond that.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

IMPAIRED = {"p_cfo": 1.0, "cfo_max": 0.02, "p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}
RECEIVERS = ["ls_lin_cfo", "lmmse_empirical_cfo", "lmmse_practical_cfo", "perfect_csi", "neural", "hybrid"]


def write_subset(data, mask, path):
    """Save the selected measurements, each normalized to average power 1 (per
    measurement, as Sionna normalizes each channel realization)."""
    h = data["h"][mask]
    power = np.mean(np.abs(h) ** 2, axis=tuple(range(1, h.ndim)), keepdims=True)
    h = (h / np.sqrt(np.maximum(power, 1e-30))).astype(np.complex64)
    extras = {k: data[k][mask] for k in ("rms_delay_spread_s", "delay_window_s", "snr_db", "position_m", "time_s")
              if k in data and np.shape(data[k])[:1] == np.shape(data["h"])[:1]}
    np.savez_compressed(path, h=h, **extras)
    return h.shape[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--split-ns", type=float, default=1000.0, help="training-range upper limit")
    p.add_argument("--config-out", default="../configs/eval_measured.json")
    p.add_argument("--base-config", default="../configs/base.json")
    p.add_argument("--ebno-max", type=float, default=20.0, help="highest Eb/N0 to evaluate")
    p.add_argument("--tag", default="", help="suffix for scenario names, e.g. distributed")
    args = p.parse_args()

    data = np.load(args.npz, allow_pickle=True)
    if "rms_delay_spread_s" not in data:
        raise SystemExit("This file has no delay-spread information; re-run the converter.")
    ds_ns = data["rms_delay_spread_s"] * 1e9
    inrange = ds_ns <= args.split_ns
    stem = os.path.splitext(os.path.abspath(args.npz))[0]
    paths = {"inrange": stem + "_inrange.npz", "beyond": stem + "_beyond.npz"}

    counts = {}
    for name, mask in (("inrange", inrange), ("beyond", ~inrange)):
        counts[name] = int(mask.sum())
        if counts[name] > 0:
            write_subset(data, mask, paths[name])

    cfg = json.load(open(args.base_config))
    scenarios = []
    for name in ("inrange", "beyond"):
        if counts[name] == 0:
            continue
        rel = os.path.relpath(paths[name], os.path.dirname(os.path.abspath(args.config_out)))
        rel = rel.replace(os.sep, "/")
        tag = f"_{args.tag}" if args.tag else ""
        scenarios.append({"name": f"measured{tag}_{name}_clean", "kind": "npz", "npz_path": rel,
                          "impairments": {}})
        scenarios.append({"name": f"measured{tag}_{name}_impaired", "kind": "npz", "npz_path": rel,
                          "impairments": IMPAIRED})
    cfg["eval_scenarios"] = scenarios
    cfg["eval"] = {"ebno_db": [x * 0.5 for x in range(0, int(args.ebno_max * 2) + 1)], "batch_size": 128,
                   "min_block_errors": 100, "max_blocks": 10000, "receivers": RECEIVERS}
    os.makedirs(os.path.dirname(os.path.abspath(args.config_out)), exist_ok=True)
    json.dump(cfg, open(args.config_out, "w"), indent=2)

    print(f"delay spread: median {np.median(ds_ns):.0f} ns")
    print(f"within {args.split_ns:.0f} ns (training range): {counts['inrange']} measurements")
    print(f"beyond {args.split_ns:.0f} ns: {counts['beyond']} measurements")
    print(f"wrote {args.config_out} with {len(scenarios)} scenarios")


if __name__ == "__main__":
    main()
