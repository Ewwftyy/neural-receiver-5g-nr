"""Summarize the revision evaluation (results/revision/PLAN.md).

    python summarize_revision.py --dir ../results/revision/eval --outdir ../results/revision --figdir ../figures/revision

Inputs: eval_<scenario>_<fd|td>.csv written by run_revision.ps1 (only files with a .done marker).
Receiver names: classical (ls_lin_cfo, lmmse_practical_cfo, lmmse_empirical_cfo = genie,
dd_practical_cfo, dd_genie_cfo) and learned  <family>_<range>_s<seed>, family in
{nn100, hy, nn50}, range in {narrow, wide}.

The Eb/N0 at 10% BLER is found by log-linear interpolation between the two grid points
(0.5 dB apart) where the BLER curve crosses 10% (plot_results.required_ebno). A receiver that
never reaches 10% in the 0-20 dB range is reported as "not reached".

Outputs (outdir):
  thresholds.csv     every receiver, scenario and domain
  learned.csv        per family/range/domain/delay spread: mean, std, 95% CI over seeds of the
                     threshold and of its gap to LS, practical LMMSE, genie LMMSE and genie DD
  matched.csv        hybrid minus neural (both 100k steps), paired by seed, mean and 95% CI
  domain_shift.csv   time-domain minus frequency-domain threshold for every receiver
  lost_check.csv     LS pass rate minus narrow-neural pass rate at the detector operating points
Figure (figdir): thresholds_vs_ds.png/.pdf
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

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
CLASSICAL = {"ls_lin_cfo": "LS", "lmmse_practical_cfo": "practical LMMSE", "lmmse_empirical_cfo": "genie LMMSE",
             "dd_practical_cfo": "practical DD", "dd_genie_cfo": "genie DD"}
LEARNED_RE = re.compile(r"^(nn100|hy|nn50)_(narrow|wide)_s(\d+)$")
DETECTOR_POINTS = {1000: [6.0], 1500: [8.0], 2000: [11.0, 12.0, 13.0]}


def ds_of(name):
    m = re.search(r"(\d+)ns", name)
    return int(m.group(1)) if m else -1


def ci(vals):
    a = np.array([v for v in vals if not math.isnan(v)])
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    if a.size == 1:
        return float(a[0]), float("nan"), float("nan"), 1
    sd = float(a.std(ddof=1))
    return float(a.mean()), sd, T95.get(a.size - 1, 1.96) * sd / math.sqrt(a.size), int(a.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../results/revision/eval")
    ap.add_argument("--outdir", default="../results/revision")
    ap.add_argument("--figdir", default="../figures/revision")
    args = ap.parse_args()

    curves = {}   # (ds, dom, rx) -> [(ebno, bler)]
    for path in sorted(glob.glob(os.path.join(args.dir, "eval_*_*.csv"))):
        if not os.path.exists(path + ".done"):
            continue
        m = re.match(r"eval_(.+)_(fd|td)\.csv$", os.path.basename(path))
        dom = m.group(2)
        with open(path) as f:
            for r in csv.DictReader(f):
                curves.setdefault((ds_of(r["scenario"]), dom, r["receiver"]), []).append(
                    (float(r["ebno_db"]), float(r["bler"])))
    if not curves:
        raise SystemExit("no finished evaluations in " + args.dir)
    thr = {k: required_ebno(v, 0.1) for k, v in curves.items()}
    os.makedirs(args.outdir, exist_ok=True)

    with open(os.path.join(args.outdir, "thresholds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delay_spread_ns", "domain", "receiver", "ebno_db_at_10pct_bler"])
        for (ds, dom, rx), v in sorted(thr.items()):
            w.writerow([ds, dom, rx, "not reached" if math.isnan(v) else f"{v:.2f}"])

    # ---- learned receivers over seeds
    groups = defaultdict(dict)   # (family, range, dom, ds) -> {seed: threshold}
    for (ds, dom, rx), v in thr.items():
        m = LEARNED_RE.match(rx)
        if m:
            groups[(m.group(1), m.group(2), dom, ds)][int(m.group(3))] = v
    refs = ["ls_lin_cfo", "lmmse_practical_cfo", "lmmse_empirical_cfo", "dd_genie_cfo"]
    with open(os.path.join(args.outdir, "learned.csv"), "w", newline="") as f:
        w = csv.writer(f)
        head = ["family", "range", "domain", "delay_spread_ns", "seeds", "mean_db", "std_db", "ci95_db", "not_reached"]
        for r in refs:
            head += [f"gap_to_{CLASSICAL[r].replace(' ', '_')}_mean_db", f"gap_to_{CLASSICAL[r].replace(' ', '_')}_ci95_db"]
        w.writerow(head)
        for key in sorted(groups):
            fam, rng, dom, ds = key
            seeds = groups[key]
            mean, sd, half, n = ci(list(seeds.values()))
            row = [fam, rng, dom, ds, n, f"{mean:.2f}", f"{sd:.2f}", f"{half:.2f}",
                   sum(math.isnan(v) for v in seeds.values())]
            for r in refs:
                ref = thr.get((ds, dom, r), float("nan"))
                gm, _, gh, _ = ci([v - ref for v in seeds.values()])
                row += [f"{gm:.2f}", f"{gh:.2f}"]
            w.writerow(row)

    # ---- matched training: hybrid minus neural, both 100k steps, paired by seed
    with open(os.path.join(args.outdir, "matched.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["range", "domain", "delay_spread_ns", "pairs", "hybrid_minus_neural_mean_db", "ci95_db",
                    "per_seed"])
        for (fam, rng, dom, ds), seeds in sorted(groups.items()):
            if fam != "hy":
                continue
            nn = groups.get(("nn100", rng, dom, ds), {})
            diffs = {s: seeds[s] - nn[s] for s in seeds if s in nn}
            m_, _, h_, n_ = ci(list(diffs.values()))
            w.writerow([rng, dom, ds, n_, f"{m_:.2f}", f"{h_:.2f}",
                        " ".join(f"s{s}:{d:+.2f}" for s, d in sorted(diffs.items()))])

    # ---- frequency vs time domain
    with open(os.path.join(args.outdir, "domain_shift.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delay_spread_ns", "receiver", "fd_db", "td_db", "td_minus_fd_db"])
        for (ds, dom, rx), v in sorted(thr.items()):
            if dom != "fd":
                continue
            t = thr.get((ds, "td", rx), float("nan"))
            w.writerow([ds, rx, f"{v:.2f}", f"{t:.2f}", f"{t - v:.2f}"])

    # ---- is the narrow neural receiver still worse than LS where the detector streams operate?
    def bler_at(ds, dom, rx, e):
        for x, b in curves.get((ds, dom, rx), []):
            if abs(x - e) < 1e-6:
                return b
        return float("nan")

    with open(os.path.join(args.outdir, "lost_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "delay_spread_ns", "ebno_db", "domain", "ls_pass", "seed_pass_rates",
                    "ls_minus_learned_points_mean", "label_by_2pt_rule"])
        for fam in ("nn100", "nn50"):
            for ds, pts in DETECTOR_POINTS.items():
                for e in pts:
                    for dom in ("fd", "td"):
                        ls = 1 - bler_at(ds, dom, "ls_lin_cfo", e)
                        seeds = {int(LEARNED_RE.match(rx).group(3)): 1 - bler_at(ds, dom, rx, e)
                                 for (d2, dm, rx) in curves if d2 == ds and dm == dom
                                 and LEARNED_RE.match(rx) and rx.startswith(f"{fam}_narrow_")}
                        if not seeds or math.isnan(ls):
                            continue
                        diff = 100 * (ls - np.nanmean(list(seeds.values())))
                        lab = "lost" if diff > 2 else ("fine" if diff < -2 else "tie")
                        w.writerow([fam, ds, e, dom, f"{ls:.3f}",
                                    " ".join(f"s{s}:{p:.3f}" for s, p in sorted(seeds.items())),
                                    f"{diff:+.1f}", lab])

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
    dss = sorted({k[0] for k in thr})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    lines = [("ls_lin_cfo", "LS", "0.6", "o"), ("lmmse_practical_cfo", "practical LMMSE", "0.4", "s"),
             ("lmmse_empirical_cfo", "genie LMMSE", "black", "D"), ("dd_genie_cfo", "genie DD", "black", "x")]
    for ax, dom, title in ((axes[0], "fd", "frequency-domain channel"), (axes[1], "td", "time-domain, NR cyclic prefix")):
        for rx, lab, col, mk in lines:
            ys = [thr.get((d, dom, rx), float("nan")) for d in dss]
            ax.plot(dss, ys, ls="--", color=col, marker=mk, ms=3.5, lw=0.9, label=lab)
        for fam, rng, col, mk, lab in (("nn100", "narrow", "#c0392b", "o", "neural, narrow"),
                                       ("nn100", "wide", "#c0392b", "^", "neural, wide"),
                                       ("hy", "narrow", "#2471a3", "o", "hybrid, narrow"),
                                       ("hy", "wide", "#2471a3", "^", "hybrid, wide")):
            ms, hs = [], []
            for d in dss:
                m_, _, h_, _ = ci(list(groups.get((fam, rng, dom, d), {}).values()))
                ms.append(m_)
                hs.append(0 if math.isnan(h_) else h_)
            ax.errorbar(dss, ms, yerr=hs, color=col, marker=mk, ms=3.5, lw=1.1, capsize=2,
                        ls="-" if rng == "narrow" else ":", label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("RMS delay spread (ns)")
        ax.set_title(title)
    axes[0].set_ylabel("Eb/N0 at 10% BLER (dB)")
    axes[1].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    os.makedirs(args.figdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"thresholds_vs_ds.{ext}"), dpi=200)
    print("wrote summaries to", args.outdir)


if __name__ == "__main__":
    main()
