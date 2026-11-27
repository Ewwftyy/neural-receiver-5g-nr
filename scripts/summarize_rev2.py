"""Summarize any set of evaluation CSVs: thresholds per scenario, learned receivers over seeds.

    python summarize_rev2.py --dir ../results/revision2/eval --out ../results/revision2/summary.csv

Reads every <name>.csv in --dir that has a <name>.csv.done marker. Learned receivers are named
<family>_<range>_s<seed> (e.g. nn100_narrow_s42, hy1d_onedmrs_s3); everything else is classical.
For each scenario and learned group it reports the mean Eb/N0 at 10% BLER over seeds with a 95%
t-interval, the range over seeds, and the gap (with interval) to LS, genie LMMSE, genie DD and to
the best receiver that needs no scenario statistics (min of LS, practical LMMSE, practical DD).
A receiver that never reaches 10% BLER in the tested range counts as "not reached" and is left
out of means; the count is reported.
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

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
LEARNED = re.compile(r"^(?P<fam>[a-z0-9]+)_(?P<rng>[a-z0-9]+)_s(?P<seed>\d+)$")
PRACTICAL = ["ls_lin_cfo", "lmmse_practical_cfo", "dd_practical_cfo"]


def stats(vals):
    a = np.array([v for v in vals if not math.isnan(v)])
    if a.size == 0:
        return dict(mean=math.nan, ci=math.nan, lo=math.nan, hi=math.nan, n=0)
    ci = T95.get(a.size - 1, 1.96) * a.std(ddof=1) / math.sqrt(a.size) if a.size > 1 else math.nan
    return dict(mean=float(a.mean()), ci=float(ci), lo=float(a.min()), hi=float(a.max()), n=int(a.size))


def fmt(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    curves = defaultdict(list)            # (scenario, receiver) -> points
    for path in sorted(glob.glob(os.path.join(args.dir, "*.csv"))):
        if not os.path.exists(path + ".done"):
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                curves[(r["scenario"], r["receiver"])].append((float(r["ebno_db"]), float(r["bler"])))
    thr = {k: required_ebno(v, 0.1) for k, v in curves.items()}
    scenarios = sorted({s for s, _ in thr})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    base = os.path.splitext(args.out)[0]
    with open(base + "_thresholds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "receiver", "ebno_db_at_10pct_bler"])
        for (s, r), v in sorted(thr.items()):
            w.writerow([s, r, "not reached" if math.isnan(v) else f"{v:.2f}"])

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        head = ["scenario", "group", "seeds_reached", "seeds_total", "mean_db", "ci95_db", "min_db", "max_db"]
        refs = [("LS", ["ls_lin_cfo"]), ("genie_LMMSE", ["lmmse_empirical_cfo"]), ("genie_DD", ["dd_genie_cfo"]),
                ("best_practical", PRACTICAL)]
        for name, _ in refs:
            head += [f"gap_to_{name}_mean_db", f"gap_to_{name}_ci95_db"]
        w.writerow(head)
        for s in scenarios:
            # classical rows
            for (s2, r), v in sorted(thr.items()):
                if s2 == s and not LEARNED.match(r):
                    w.writerow([s, r, int(not math.isnan(v)), 1, fmt(v), "", "", ""] + [""] * (2 * len(refs)))
            groups = defaultdict(dict)
            for (s2, r), v in thr.items():
                m = LEARNED.match(r)
                if s2 == s and m:
                    groups[f"{m['fam']}_{m['rng']}"][int(m["seed"])] = v
            for g in sorted(groups):
                seeds = groups[g]
                st = stats(list(seeds.values()))
                row = [s, g, st["n"], len(seeds), fmt(st["mean"]), fmt(st["ci"]), fmt(st["lo"]), fmt(st["hi"])]
                for _, rx in refs:
                    vals = [thr.get((s, r), math.nan) for r in rx]
                    vals = [v for v in vals if not math.isnan(v)]
                    ref = min(vals) if vals else math.nan
                    gs = stats([v - ref for v in seeds.values()])
                    row += [fmt(gs["mean"]), fmt(gs["ci"])]
                w.writerow(row)
    print("wrote", args.out, "and", base + "_thresholds.csv")


if __name__ == "__main__":
    main()
