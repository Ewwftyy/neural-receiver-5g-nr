"""Required Eb/N0 (10 % BLER) versus user speed and versus delay spread.

    python plot_sweep.py --csv ../results/eval_sweep.csv --outdir ../figures/sweep

Expects scenario names like speed_tdlC_30mps and delay_tdlC_600ns (as created by
make_configs.py). Shaded regions mark conditions outside the training range.
Writes speed_sweep.png and delay_spread_sweep.png. No console output.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_results import LABELS, STYLES, required_ebno

ORDER = ["ls_lin_cfo", "lmmse_practical_cfo", "lmmse_empirical_cfo", "neural", "hybrid"]

# Short labels for the narrow IEEE column format, where the full legend does not fit.
SHORT = {
    "ls_lin": "LS + LMMSE",
    "ls_lin_cfo": "LS + LMMSE",
    "lmmse_nominal": "LMMSE (nominal)",
    "lmmse_nominal_cfo": "LMMSE (nominal)",
    "lmmse_empirical_cfo": "LMMSE (genie)",
    "lmmse_practical_cfo": "LMMSE (practical)",
    "neural": "Neural",
    "hybrid": "Hybrid (ours)",
    "perfect_csi": "Perfect CSI",
}

IEEE_RC = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
           "ytick.labelsize": 7, "legend.fontsize": 6.5, "lines.linewidth": 1.2,
           "lines.markersize": 4, "savefig.dpi": 600, "figure.dpi": 600}


def sweep_plot(curves, xlabel, title, train_max, path, ieee=False):
    labels = SHORT if ieee else LABELS
    fig, ax = plt.subplots(figsize=(3.45, 2.7) if ieee else (9.5, 4.4))
    all_x = sorted({x for pts in curves.values() for x, _ in pts})
    if not all_x:
        plt.close(fig)
        return
    failures = []
    for rx in ORDER + [r for r in curves if r not in ORDER]:
        if rx not in curves:
            continue
        pts = sorted(p for p in curves[rx] if not math.isnan(p[1]))
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=labels.get(rx, rx), **STYLES.get(rx, {}))
        failures += [(x, rx) for x, y in curves[rx] if math.isnan(y)]
    if failures:
        # Receivers that never reached 10 % BLER at a condition: marked with an x above the curves
        top = ax.get_ylim()[1]
        span = (all_x[-1] - all_x[0]) or 1.0
        for i, (x, rx) in enumerate(failures):
            # stagger horizontally so overlapping failures stay visible
            offset = (ORDER.index(rx) - 2) * 0.012 * span if rx in ORDER else 0.0
            ax.plot(x + offset, top, marker="x", markersize=7 if ieee else 9, linestyle="none",
                    color=STYLES.get(rx, {}).get("color", "black"), clip_on=False,
                    label=("did not reach 10 %" if ieee else "Did not reach 10 % BLER") if i == 0 else None)
    if train_max is not None and all_x[-1] > train_max:
        ax.axvspan(train_max, all_x[-1], color="tab:gray", alpha=0.12,
                   label="outside training" if ieee else "Outside training range")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("$E_b/N_0$ at 10 % BLER (dB)" if ieee else "Eb/N0 for 10 % BLER (dB)")
    if not ieee:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if ieee:
        ax.legend(loc="best", framealpha=0.9, handlelength=1.6, borderpad=0.3,
                  labelspacing=0.25, borderaxespad=0.3)
    else:
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout(pad=0.2 if ieee else 1.08)
    fig.savefig(path, bbox_inches="tight")
    if ieee:  # vector version for the manuscript
        fig.savefig(os.path.splitext(path)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, nargs="+", help="one or more evaluation CSVs (merged)")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--train-max-speed", type=float, default=15.0)
    parser.add_argument("--train-max-delay", type=float, default=300.0)
    parser.add_argument("--ieee", action="store_true",
                        help="IEEE single-column format: 3.45 in wide, legend inside, PNG + PDF")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    points = defaultdict(lambda: defaultdict(list))
    for path in args.csv:
        with open(path) as f:
            for row in csv.DictReader(f):
                points[row["scenario"]][row["receiver"]].append((float(row["ebno_db"]), float(row["bler"])))

    speed, delay = defaultdict(list), defaultdict(list)
    for scenario, receivers in points.items():
        m_speed = re.match(r"speed_.*?_(\d+(?:\.\d+)?)mps$", scenario)
        m_delay = re.match(r"delay_.*?_(\d+(?:\.\d+)?)ns$", scenario)
        for rx, pts in receivers.items():
            value = required_ebno(pts)
            if m_speed:
                speed[rx].append((float(m_speed.group(1)), value))
            if m_delay:
                delay[rx].append((float(m_delay.group(1)), value))

    if args.ieee:
        matplotlib.rcParams.update(IEEE_RC)
    sweep_plot(speed, "User speed (m/s)", "Robustness to mobility (TDL-C, impaired)",
               args.train_max_speed, os.path.join(args.outdir, "speed_sweep.png"), args.ieee)
    sweep_plot(delay, "RMS delay spread (ns)", "Robustness to delay spread (TDL-C, impaired)",
               args.train_max_delay, os.path.join(args.outdir, "delay_spread_sweep.png"), args.ieee)


if __name__ == "__main__":
    main()
