"""Plot BLER curves and compute the Eb/N0 required for 10 % BLER.

    python scripts/plot_results.py --csv results/eval.csv --outdir figures

Writes one PNG per scenario plus required_ebno_at_10pct_bler.csv. No console output.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "ls_lin": "LS + linear interp. + LMMSE",
    "ls_lin_cfo": "LS + LMMSE, with CFO compensation",
    "lmmse_nominal": "LMMSE channel est. (nominal stats)",
    "lmmse_nominal_cfo": "LMMSE channel est., with CFO compensation",
    "lmmse_empirical_cfo": "LMMSE, CFO comp., matched empirical stats (genie)",
    "lmmse_practical_cfo": "LMMSE, CFO comp., fixed training-mix stats (practical)",
    "perfect_csi": "Genie propagation CSI (no impairment knowledge)",
    "neural": "Full neural receiver",
    "hybrid": "Hybrid receiver (ours)",
}
STYLES = {
    "ls_lin": dict(color="tab:gray", marker="o", linestyle="-"),
    "ls_lin_cfo": dict(color="tab:gray", marker="o", linestyle="--"),
    "lmmse_nominal": dict(color="tab:blue", marker="s", linestyle="-"),
    "lmmse_nominal_cfo": dict(color="tab:blue", marker="s", linestyle="--"),
    "lmmse_empirical_cfo": dict(color="tab:purple", marker="v", linestyle="-"),
    "lmmse_practical_cfo": dict(color="tab:green", marker="P", linestyle="-"),
    "perfect_csi": dict(color="black", marker="", linestyle="--"),
    "neural": dict(color="tab:orange", marker="^", linestyle="-"),
    "hybrid": dict(color="tab:red", marker="D", linestyle="-"),
}


def required_ebno(points, target=0.1):
    """Log-linear interpolation of the Eb/N0 where BLER crosses the target."""
    points = sorted(points)
    for (e0, b0), (e1, b1) in zip(points, points[1:]):
        if b0 >= target > b1 and b1 > 0:
            l0, l1, lt = math.log10(b0), math.log10(b1), math.log10(target)
            return e0 + (lt - l0) * (e1 - e0) / (l1 - l0)
        if b0 >= target and b1 == 0:
            return e1  # upper bound: crossed between points, next point had no errors
    return float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/eval.csv")
    parser.add_argument("--outdir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    data = defaultdict(lambda: defaultdict(list))
    ci = defaultdict(dict)
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            e, b = float(row["ebno_db"]), float(row["bler"])
            data[row["scenario"]][row["receiver"]].append((e, b))
            if row.get("bler_ci_low") not in (None, ""):
                ci[(row["scenario"], row["receiver"])][e] = (float(row["bler_ci_low"]), float(row["bler_ci_high"]))

    summary = []
    for scenario, receivers in data.items():
        fig, ax = plt.subplots(figsize=(10.0, 4.6))
        for rx in ["ls_lin", "ls_lin_cfo", "lmmse_nominal", "lmmse_nominal_cfo", "lmmse_empirical_cfo",
                   "lmmse_practical_cfo", "neural", "hybrid", "perfect_csi"]:
            if rx not in receivers:
                continue
            pts = sorted(p for p in receivers[rx] if p[1] > 0)
            if pts:
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ax.semilogy(xs, ys, label=LABELS.get(rx, rx), **STYLES.get(rx, {}))
                bounds = ci.get((scenario, rx), {})
                if bounds:
                    lo = [max(y - bounds[x][0], 0.0) for x, y in zip(xs, ys)]
                    hi = [max(bounds[x][1] - y, 0.0) for x, y in zip(xs, ys)]
                    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", capsize=2, linewidth=0.8,
                                color=STYLES.get(rx, {}).get("color", "black"))
            summary.append([scenario, rx, required_ebno(receivers[rx])])
        ax.axhline(0.1, color="tab:green", linewidth=0.8, linestyle=":", label="10 % BLER")
        ax.set_xlabel("Eb/N0 (dB)")
        ax.set_ylabel("Block error rate (BLER)")
        ax.set_title(f"5G NR PUSCH, scenario: {scenario}")
        ax.set_ylim(1e-3, 1.0)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, f"{scenario}_bler.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    with open(os.path.join(args.outdir, "required_ebno_at_10pct_bler.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "receiver", "ebno_db_at_10pct_bler"])
        w.writerows([[s, r, f"{v:.2f}"] for s, r, v in summary])


if __name__ == "__main__":
    main()
