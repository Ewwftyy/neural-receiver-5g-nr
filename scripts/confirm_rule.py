"""Apply the frozen shadow-LS rule (results/detect_confirm/RULE.md) to new data.

    python confirm_rule.py --dir ../results/detect_confirm --figdir ../figures/detect_confirm

Writes confirm_summary.csv (pass/fail per criterion), confirm_per_stream.csv, and the
mechanism figure ls_only_rate.png/.pdf (share of slots that only LS decodes, per stream).
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

import analyze_detectors_v2 as A

K, M, BMIN = 10, 100, 3


def pois_sf(kmin, lam):
    if lam <= 0:
        return 0.0 if kmin > 0 else 1.0
    cdf = sum(math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1)) for i in range(kmin))
    return max(0.0, 1.0 - cdf)


def upper95(events, n):
    lo, hi = 0.0, 10.0 * (events + 10)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - pois_sf(events + 1, mid) > 0.025:
            lo = mid
        else:
            hi = mid
    return hi / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../results/detect_confirm")
    ap.add_argument("--figdir", default="../figures/detect_confirm")
    args = ap.parse_args()
    runs, _ = A.load(args.dir)
    labels = A.make_labels(runs)

    per = {}
    ev = n_in = 0
    det = n_lost = early = fa = n_fine = tie_al = n_tie = 0
    delays = []
    for key, d in runs.items():
        lab = labels[(key[0], key[1])]["label"]
        ch = int(np.argmax(d["after_change"])) if d["after_change"].any() else len(d["after_change"])
        ls_only = (d["ls_ok"] == 1) & (d["neural_ok"] == 0)
        seg = slice(None) if lab == "fine" else slice(0, ch)
        ev += int(ls_only[seg].sum()); n_in += ls_only[seg].size
        idx = np.arange(0, len(ls_only), K)
        bs = A.trailing_sum_partial(ls_only[idx].astype(float), M)
        live = idx >= A.WARMUP
        pre_alarm = bool(np.any(bs[live & (idx < ch)] >= BMIN))
        post_hits = np.flatnonzero((bs >= BMIN) & (idx >= ch) & live)
        p = per.setdefault((key[0], key[1]), dict(label=lab, alarms=0, runs=0, ls_only=0, slots=0))
        p["runs"] += 1
        post = d["after_change"] == 1
        p["ls_only"] += int(ls_only[post].sum()) if post.any() else int(ls_only.sum())
        p["slots"] += int(post.sum()) if post.any() else ls_only.size
        if lab == "lost":
            n_lost += 1
            if pre_alarm:
                early += 1; p["alarms"] += 1
            elif post_hits.size and idx[post_hits[0]] - ch <= 2000:
                det += 1; delays.append(idx[post_hits[0]] - ch); p["alarms"] += 1
        elif lab == "fine":
            n_fine += 1
            if pre_alarm or post_hits.size:
                fa += 1; p["alarms"] += 1
        else:
            n_tie += 1
            if pre_alarm or post_hits.size:
                tie_al += 1; p["alarms"] += 1

    rate_up = upper95(ev, max(n_in, 1))
    window_p = pois_sf(BMIN, rate_up * M)
    fa_per_hour = window_p * 7.2e6 / K
    det_rate = det / max(n_lost, 1)
    crit = [
        ("detection within 1 s >= 95%, none early", det_rate >= 0.95 and early == 0, f"{det}/{n_lost} caught, {early} early"),
        ("no alarm in any fine stream", fa == 0, f"{fa}/{n_fine} fine runs alarmed"),
        ("in-competence LS-only rate <= 1e-4 (95% upper)", rate_up <= 1e-4, f"{ev} events in {n_in} slots, upper {rate_up:.2e}"),
    ]
    with open(os.path.join(args.dir, "confirm_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["criterion", "passed", "evidence"])
        for c in crit:
            w.writerow([c[0], "yes" if c[1] else "NO", c[2]])
        w.writerow(["median delay (ms)", "", f"{np.median(delays) * A.SLOT_MS:.0f}" if delays else ""])
        w.writerow(["90th percentile delay (ms)", "", f"{np.percentile(delays, 90) * A.SLOT_MS:.0f}" if delays else ""])
        w.writerow(["tie runs alarmed (fallback roughly neutral)", "", f"{tie_al}/{n_tie}"])
        w.writerow(["projected false alarms per hour (upper bound, independent slots)", "", f"{fa_per_hour:.4f}"])

    order = {"fine": 0, "tie": 1, "lost": 2}
    rows = sorted(per.items(), key=lambda kv: (order[kv[1]["label"]], kv[0]))
    with open(os.path.join(args.dir, "confirm_per_stream.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "model", "label", "runs_alarmed", "ls_only_pass_percent_after_change"])
        for (s, m), p in rows:
            w.writerow([s, m, p["label"], f"{p['alarms']}/{p['runs']}", f"{100 * p['ls_only'] / max(p['slots'], 1):.3f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
    from matplotlib.patches import Patch
    col = {"fine": "#2a78d6", "tie": "#9a9a9a", "lost": "#eb6834"}
    names = [s for (s, m), _ in rows]
    vals = np.array([100 * p["ls_only"] / max(p["slots"], 1) for _, p in rows])
    fig, ax = plt.subplots(figsize=(4.6, 0.2 * len(rows) + 1.0))
    y = np.arange(len(rows))
    ax.barh(y, np.where(vals > 0, vals - 1e-4, 0.0), left=1e-4, color=[col[p["label"]] for _, p in rows])
    for yi, v in zip(y, vals):
        if v == 0:
            ax.text(1.3e-4, yi, "none observed", va="center", fontsize=6, color="0.3")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 20)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("LS-only decoded slots (% of slots, log scale)")
    ax.legend(handles=[Patch(color=col["fine"], label="neural better (fine)"),
                       Patch(color=col["tie"], label="about equal (tie)"),
                       Patch(color=col["lost"], label="LS better (lost)")],
              loc="upper right", fontsize=6.5, frameon=False)
    fig.tight_layout()
    os.makedirs(args.figdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"ls_only_rate.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(args.dir, "confirm_summary.csv"))


if __name__ == "__main__":
    main()
