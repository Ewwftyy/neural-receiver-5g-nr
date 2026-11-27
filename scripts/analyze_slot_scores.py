"""Stage two: treat each confidence score as a detector and measure how well it works.

For every slot we logged a score and whether the neural receiver was worse than the
practical LMMSE receiver on that slot (it failed where LMMSE succeeded). A score is
useful if it separates those slots from the rest, measured by AUROC: the probability
that a randomly chosen "neural is worse" slot is flagged more strongly than a randomly
chosen slot where it is not.

Each score is oriented so that a higher value means "trust the network less"; the
orientation used is printed, because a score that has to be flipped is telling us
something (confidence that rises when the receiver is wrong is worse than useless).

    python analyze_slot_scores.py --csv ../results/slot_scores.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

SCORES = ["mean_abs_llr", "mean_entropy", "disagree_frontend", "disagree_decoded", "mahalanobis"]
# A high value of these means "confident", so they are negated to mean "untrustworthy".
NEGATE = {"mean_abs_llr"}


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a positive slot outranks a negative one; 0.5 is guessing."""
    pos, neg = label.sum(), (~label).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(score.size, dtype=float)
    ranks[order] = np.arange(1, score.size + 1)
    # average ranks over ties, so a score with many identical values is not flattered
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def load(path):
    rows = list(csv.DictReader(open(path)))
    data = {k: np.array([float(r[k]) for r in rows]) for k in SCORES + ["ebno_db"]}
    for k in ["neural_ok", "lmmse_practical_ok", "ls_ok", "neural_worse"]:
        data[k] = np.array([int(r[k]) for r in rows], dtype=bool)
    data["hybrid_ok"] = np.array([int(r["hybrid_ok"]) if r["hybrid_ok"] != "" else 0 for r in rows], dtype=bool)
    data["group"] = np.array([r["group"] for r in rows])
    data["scenario"] = np.array([r["scenario"] for r in rows])
    return data


def oriented(data, name):
    return -data[name] if name in NEGATE else data[name]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="../results/slot_scores.csv")
    p.add_argument("--out", default="../results/score_auroc.csv")
    args = p.parse_args()
    d = load(args.csv)
    n = d["neural_ok"].size

    print(f"{n:,} slots\n")
    print("=== per group: how often each receiver fails, and how often neural is the worse choice ===")
    print(f"{'group':>8} {'slots':>7} {'neural BLER':>12} {'LMMSE BLER':>11} {'hybrid BLER':>12} "
          f"{'LS BLER':>8} {'neural worse':>13} {'LMMSE worse':>12}")
    for g in ["incov", "edge", "out"]:
        m = d["group"] == g
        lmmse_worse = (~d["lmmse_practical_ok"] & d["neural_ok"])[m].mean()
        print(f"{g:>8} {m.sum():>7,} {1 - d['neural_ok'][m].mean():>12.3f} "
              f"{1 - d['lmmse_practical_ok'][m].mean():>11.3f} {1 - d['hybrid_ok'][m].mean():>12.3f} "
              f"{1 - d['ls_ok'][m].mean():>8.3f} {d['neural_worse'][m].mean():>13.3f} {lmmse_worse:>12.3f}")

    print("\n=== AUROC for predicting 'neural is worse than LMMSE on this slot' ===")
    print(f"{'score':>18} " + " ".join(f"{g:>9}" for g in ["incov", "edge", "out", "all"]))
    results = []
    for s in SCORES:
        line, row = [], {"score": s}
        for g in ["incov", "edge", "out", "all"]:
            m = np.ones(n, dtype=bool) if g == "all" else (d["group"] == g)
            a = auroc(oriented(d, s)[m], d["neural_worse"][m])
            row[g] = a
            line.append("      nan" if np.isnan(a) else f"{a:>9.3f}")
        results.append(row)
        flag = "  (negated)" if s in NEGATE else ""
        print(f"{s:>18} " + " ".join(line) + flag)

    print("\n=== AUROC for the easier question: 'does the neural receiver fail at all?' ===")
    print(f"{'score':>18} " + " ".join(f"{g:>9}" for g in ["incov", "edge", "out", "all"]))
    for s in SCORES:
        line = []
        for g in ["incov", "edge", "out", "all"]:
            m = np.ones(n, dtype=bool) if g == "all" else (d["group"] == g)
            a = auroc(oriented(d, s)[m], ~d["neural_ok"][m])
            line.append("      nan" if np.isnan(a) else f"{a:>9.3f}")
        print(f"{s:>18} " + " ".join(line))

    print("\n=== mean score by group (does the score move at all when coverage is left?) ===")
    print(f"{'score':>18} " + " ".join(f"{g:>12}" for g in ["incov", "edge", "out"]))
    for s in SCORES:
        vals = [d[s][d["group"] == g].mean() for g in ["incov", "edge", "out"]]
        print(f"{s:>18} " + " ".join(f"{v:>12.3f}" for v in vals))

    print("\n=== per scenario: neural vs LMMSE, and the best score's AUROC ===")
    best = max(results, key=lambda r: (0 if np.isnan(r["out"]) else r["out"]))["score"]
    print(f"(best score on out-of-coverage data: {best})")
    print(f"{'scenario':>30} {'neural':>8} {'LMMSE':>8} {'worse':>7} {'AUROC':>7}")
    for sc in sorted(set(d["scenario"])):
        m = d["scenario"] == sc
        a = auroc(oriented(d, best)[m], d["neural_worse"][m])
        print(f"{sc:>30} {1 - d['neural_ok'][m].mean():>8.3f} {1 - d['lmmse_practical_ok'][m].mean():>8.3f} "
              f"{d['neural_worse'][m].mean():>7.3f} " + ("    nan" if np.isnan(a) else f"{a:>7.3f}"))

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score", "auroc_incov", "auroc_edge", "auroc_out", "auroc_all"])
        for r in results:
            w.writerow([r["score"], r["incov"], r["edge"], r["out"], r["all"]])
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
