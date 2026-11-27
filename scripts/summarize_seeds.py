"""Seed spread for paper 1: gap to the genie LMMSE at 10% BLER, per training range and seed.

    python summarize_seeds.py --dir ../results/seeds --out ../results/seeds/seed_summary.csv --figdir ../figures/seeds

Reads eval_<range>_seed<s>.csv files written by run_seeds.ps1. Writes
  <out>                    mean, std, min, max and per-seed gaps (dB, positive = worse than genie)
  <out stem>_per_seed.csv  every individual value
  <out stem>_widening.csv  cost/benefit of widening coverage (wide minus narrow), mean +- standard error
  <figdir>/seed_gaps.png/.pdf
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict

import numpy as np

from plot_results import required_ebno

GENIE = "lmmse_empirical_cfo"
LEARNED = ("neural", "hybrid")
TARGET = 0.1


def ds_of(scenario: str) -> int:
    m = re.search(r"(\d+)ns", scenario)
    return int(m.group(1)) if m else -1


def load(path):
    pts = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for row in csv.DictReader(f):
            pts[row["scenario"]][row["receiver"]].append((float(row["ebno_db"]), float(row["bler"])))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figdir", required=True)
    args = ap.parse_args()

    req = {}  # (range, seed, scenario, receiver) -> Eb/N0 at 10% BLER
    for path in sorted(glob.glob(os.path.join(args.dir, "eval_*_seed*.csv"))):
        m = re.match(r"eval_(\w+?)_seed(\d+)\.csv$", os.path.basename(path))
        if not m or not os.path.exists(path + ".done"):
            continue  # unfinished evaluations are ignored
        rng, seed = m.group(1), int(m.group(2))
        for scen, rxs in load(path).items():
            for rx, pts in rxs.items():
                req[(rng, seed, scen, rx)] = required_ebno(pts, TARGET)
    if not req:
        raise SystemExit("no finished evaluations found in " + args.dir)

    stem = os.path.splitext(args.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # per-seed gaps to the genie (each seed has its own genie run on identical slots)
    gaps = defaultdict(dict)  # (range, scenario, rx) -> {seed: gap or nan}
    with open(stem + "_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["range", "seed", "scenario", "receiver", "ebno_db_at_10pct", "gap_vs_genie_db"])
        for (rng, seed, scen, rx), v in sorted(req.items()):
            g = req.get((rng, seed, scen, GENIE), float("nan"))
            gap = v - g if not (math.isnan(v) or math.isnan(g)) else float("nan")
            w.writerow([rng, seed, scen, rx, f"{v:.2f}", f"{gap:.2f}"])
            if rx in LEARNED:
                gaps[(rng, scen, rx)][seed] = gap

    def stats(vals):
        a = np.array([v for v in vals if not math.isnan(v)])
        n_bad = sum(math.isnan(v) for v in vals)
        if a.size == 0:
            return dict(n=0, never=n_bad, mean=float("nan"), std=float("nan"), lo=float("nan"), hi=float("nan"))
        return dict(n=a.size, never=n_bad, mean=a.mean(), std=a.std(ddof=1) if a.size > 1 else float("nan"),
                    lo=a.min(), hi=a.max())

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["range", "scenario", "receiver", "seeds_used", "never_reached", "mean_gap_db",
                    "std_db", "min_db", "max_db", "per_seed_db"])
        for (rng, scen, rx), d in sorted(gaps.items(), key=lambda k: (k[0][0], ds_of(k[0][1]), k[0][2])):
            s = stats(list(d.values()))
            per = "; ".join(f"s{k}={v:.2f}" for k, v in sorted(d.items()))
            w.writerow([rng, scen, rx, s["n"], s["never"]] +
                       [f"{s[k]:.2f}" for k in ("mean", "std", "lo", "hi")] + [per])

    # widening: wide minus narrow, on the learned receiver's own Eb/N0 (negative = wide needs less power)
    with open(stem + "_widening.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "receiver", "narrow_mean_db", "wide_mean_db", "wide_minus_narrow_db", "std_error_db"])
        scens = sorted({k[2] for k in req}, key=ds_of)
        for scen in scens:
            for rx in LEARNED:
                nv = np.array([v for (r, s, sc, x), v in req.items() if r == "narrow" and sc == scen and x == rx and not math.isnan(v)])
                wv = np.array([v for (r, s, sc, x), v in req.items() if r == "wide" and sc == scen and x == rx and not math.isnan(v)])
                if nv.size == 0 or wv.size == 0:
                    continue
                se = math.sqrt((nv.var(ddof=1) / nv.size if nv.size > 1 else 0) + (wv.var(ddof=1) / wv.size if wv.size > 1 else 0))
                w.writerow([scen, rx, f"{nv.mean():.2f}", f"{wv.mean():.2f}", f"{wv.mean() - nv.mean():.2f}", f"{se:.2f}"])

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
    colors = {"narrow": "#eb6834", "wide": "#2a78d6"}
    labels = {"narrow": "trained 30-300 ns", "wide": "trained 30-1000 ns"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, rx in zip(axes, LEARNED):
        for k, rng in enumerate(("narrow", "wide")):
            xs, ms, top = [], [], []
            for (r, scen, x), d in gaps.items():
                if r != rng or x != rx:
                    continue
                ds = ds_of(scen) / 1000 + (k - 0.5) * 0.04
                vals = [v for v in d.values() if not math.isnan(v)]
                ax.scatter([ds] * len(vals), vals, s=12, color=colors[rng], alpha=0.6, linewidths=0)
                n_bad = sum(math.isnan(v) for v in d.values())
                if n_bad:
                    top.append((ds, n_bad))
                if vals:
                    xs.append(ds); ms.append(np.mean(vals))
            order = np.argsort(xs)
            ax.plot(np.array(xs)[order], np.array(ms)[order], "o-", color=colors[rng], ms=4, lw=1.2, label=labels[rng])
            for j, (ds, n_bad) in enumerate(top):
                ax.text(0.97, 0.62 - 0.08 * (2 * k + j), f"{rng}, {round(ds, 1)} µs: {n_bad} seed{'s' if n_bad > 1 else ''} never reached 10%",
                        transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=colors[rng])
        ax.axhline(0, color="0.4", lw=0.8, ls=":")
        ax.set_title(f"{rx} receiver", fontsize=9)
        ax.set_xlabel("test delay spread (µs)")
        ax.set_xticks([0.1, 1.0, 1.5, 2.0])
    axes[0].set_ylabel("gap to genie LMMSE at 10% BLER (dB)\n(below 0 = better than genie)")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    os.makedirs(args.figdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"seed_gaps.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
