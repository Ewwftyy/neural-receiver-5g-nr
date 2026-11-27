"""v4 analysis (plan: results/detect_v4/PLAN.md).

    python analyze_v4.py --dir ../results/detect_v4 --figdir ../figures/detect_v4

Writes v4_rule.csv (frozen shadow rule against the pass criteria, overall and per suite),
v4_per_stream.csv, v4_policies.csv (pass rates of always-neural, always-LS, Elnashar R5 and R5c,
the shadow rule, and the per-slot oracle) and figures policies.png and ls_only_rate.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np

K, M, BMIN, WARMUP, TIE, SLOT_MS, TAU = 10, 100, 3, 500, 0.02, 0.5, 0.05


def trailing_sum(x, w):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(i - w, 0)]


def pois_sf(kmin, lam):
    if lam <= 0:
        return 0.0 if kmin > 0 else 1.0
    return max(0.0, 1.0 - sum(math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1)) for i in range(kmin)))


def upper95(ev, n):
    lo, hi = 0.0, 10.0 * (ev + 10)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if 1.0 - pois_sf(ev + 1, mid) > 0.025 else (lo, mid)
    return hi / n


def load(d):
    runs = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(d, "streams_*.csv"))):
        suite = os.path.basename(path)[len("streams_"):-4]
        with open(path) as f:
            for r in csv.DictReader(f):
                key = (r["stream"], suite, int(r["rep"]))
                for c in ("after_change", "neural_ok", "ls_ok", "r1_ok"):
                    runs[key][c].append(int(r[c]))
                runs[key]["r5_disagree"].append(float(r["r5_disagree"]))
                runs[key]["r5c_vote"].append(float(r["r5c_vote"]) if r["r5c_vote"] else np.nan)
    return {k: {c: np.array(v) for c, v in d.items()} for k, d in runs.items()}


def label(runs):
    acc = defaultdict(lambda: [0, 0, 0])
    for (s, suite, _), d in runs.items():
        post = d["after_change"] == 1
        a = acc[(s, suite)]
        a[0] += d["neural_ok"][post].sum(); a[1] += d["ls_ok"][post].sum(); a[2] += post.sum()
    out = {}
    for k, (n_ok, l_ok, n) in acc.items():
        pn, pl = n_ok / n, l_ok / n
        lab = "fine" if "nochange" in k[0] else ("lost" if pl - pn > TIE else ("fine" if pn - pl > TIE else "tie"))
        out[k] = dict(label=lab, neural=pn, ls=pl)
    return out


def shadow(d):
    only = (d["ls_ok"] == 1) & (d["neural_ok"] == 0)
    idx = np.arange(0, len(only), K)
    bs = trailing_sum(only[idx].astype(float), M)
    hits = idx[(bs >= BMIN) & (idx >= WARMUP)]
    return only, (int(hits[0]) if hits.size else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../results/detect_v4")
    ap.add_argument("--figdir", default="../figures/detect_v4")
    args = ap.parse_args()
    runs = load(args.dir)
    labels = label(runs)
    os.makedirs(args.figdir, exist_ok=True)

    agg = defaultdict(lambda: defaultdict(float))
    per = {}
    pol_names = ["always neural", "always LS", "Elnashar R5", "Elnashar R5c", "shadow rule", "per-slot oracle"]
    pol = defaultdict(lambda: np.zeros(len(pol_names) + 1))  # (suite group, label) -> sums + slot count
    for key, d in runs.items():
        s, suite, rep = key
        L = labels[(s, suite)]
        lab = L["label"]
        ch = int(np.argmax(d["after_change"])) if d["after_change"].any() else len(d["after_change"])
        only, t = shadow(d)
        seg = slice(None) if lab == "fine" else slice(0, ch)
        for grp in ("all", suite):
            g = agg[grp]
            g["ev"] += only[seg].sum(); g["n_in"] += only[seg].size
            if lab == "lost":
                g["n_lost"] += 1
                if t is not None and t < ch:
                    g["early"] += 1
                elif t is not None:
                    g["det1"] += (t - ch) <= 2000; g["det3"] += (t - ch) <= 6000
                    g.setdefault("delays", 0)
                    agg[grp + "_delays"][len(agg[grp + "_delays"])] = t - ch
            elif lab == "fine":
                g["n_fine"] += 1; g["fa"] += t is not None
            else:
                g["n_tie"] += 1; g["tie_al"] += t is not None
        p = per.setdefault((s, suite), dict(label=lab, neural=L["neural"], ls=L["ls"], alarms=0, runs=0, only=0, n=0))
        p["runs"] += 1; p["alarms"] += t is not None
        post = d["after_change"] == 1
        p["only"] += only[post].sum(); p["n"] += post.sum()
        # policies, judged after the change
        nk, lk, r1 = d["neural_ok"][post], d["ls_ok"][post], d["r1_ok"][post]
        r5 = np.where(d["r5_disagree"][post] > TAU, r1, nk)
        v = d["r5c_vote"][post]
        r5c = np.where(np.isnan(v) | (v > 0.5), nk, r1)
        use_ls = np.zeros(len(d["neural_ok"]), bool)
        if t is not None:
            use_ls[t:] = True
        sh = np.where(use_ls, d["ls_ok"], d["neural_ok"])[post]
        orc = np.maximum(nk, lk)
        row = pol[(suite, lab)]
        row[:-1] += [nk.sum(), lk.sum(), r5.sum(), r5c.sum(), sh.sum(), orc.sum()]
        row[-1] += post.sum()

    with open(os.path.join(args.dir, "v4_rule.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "lost_caught_1s", "lost_caught_3s", "early", "fine_runs_alarmed", "tie_runs_alarmed",
                    "in_competence_ls_only", "upper95_rate", "median_delay_ms", "pass_detection_95pct_3s",
                    "pass_no_false_alarm", "pass_rate_le_1e-4"])
        for grp in ["all"] + sorted({k[1] for k in runs}):
            g = agg[grp]
            dl = list(agg[grp + "_delays"].values())
            nl = int(g["n_lost"]); up = upper95(int(g["ev"]), max(int(g["n_in"]), 1))
            w.writerow([grp, f"{int(g['det1'])}/{nl}", f"{int(g['det3'])}/{nl}", int(g["early"]),
                        f"{int(g['fa'])}/{int(g['n_fine'])}", f"{int(g['tie_al'])}/{int(g['n_tie'])}",
                        f"{int(g['ev'])}/{int(g['n_in'])}", f"{up:.2e}",
                        f"{np.median(dl) * SLOT_MS:.0f}" if dl else "",
                        ("yes" if g["det3"] >= 0.95 * nl and g["early"] == 0 else "NO") if nl else "no lost runs",
                        "yes" if g["fa"] == 0 else "NO", "yes" if up <= 1e-4 else "NO"])

    with open(os.path.join(args.dir, "v4_per_stream.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "stream", "label", "neural_pass_after", "ls_pass_after", "ls_only_percent_after", "runs_alarmed"])
        order = {"fine": 0, "tie": 1, "lost": 2}
        for (s, suite), p in sorted(per.items(), key=lambda kv: (kv[0][1], order[kv[1]["label"]], kv[0][0])):
            w.writerow([suite, s, p["label"], f"{p['neural']:.3f}", f"{p['ls']:.3f}",
                        f"{100 * p['only'] / max(p['n'], 1):.3f}", f"{p['alarms']}/{p['runs']}"])

    with open(os.path.join(args.dir, "v4_policies.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "label", "slots_after_change"] + [f"{p} pass rate" for p in pol_names])
        for (suite, lab), row in sorted(pol.items()):
            w.writerow([suite, lab, int(row[-1])] + [f"{v / row[-1]:.4f}" for v in row[:-1]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
    # policy comparison: post-change pass rate, pooled over suites, for lost and fine streams
    tot = defaultdict(lambda: np.zeros(len(pol_names) + 1))
    for (suite, lab), row in pol.items():
        tot[lab] += row
    labs = [l for l in ("lost", "fine") if l in tot]
    fig, axes = plt.subplots(1, len(labs), figsize=(3.4 * len(labs), 2.6), sharey=False)
    axes = np.atleast_1d(axes)
    cols = ["#2a78d6", "#9a9a9a", "#8a5cc2", "#b49ae0", "#eb6834", "#1baf7a"]
    for ax, lab in zip(axes, labs):
        vals = tot[lab][:-1] / tot[lab][-1]
        # dots, not bars: the axis does not start at zero, and bars would exaggerate the gaps
        for i, v in enumerate(vals):
            ax.plot([i], [v], "o", color=cols[i], ms=6)
        lo = max(0.0, vals.min() - 0.05)
        ax.set_ylim(lo, vals.max() + 0.05)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(range(len(pol_names))); ax.set_xticklabels(pol_names, rotation=35, ha="right", fontsize=6.5)
        ax.set_title({"lost": "receiver lost (LS better)", "fine": "receiver fine (neural better)"}[lab], fontsize=8)
        ax.set_ylabel("pass rate after the change")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"policies.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    col = {"fine": "#2a78d6", "tie": "#9a9a9a", "lost": "#eb6834"}
    items = sorted(per.items(), key=lambda kv: (order[kv[1]["label"]], kv[0][1], kv[0][0]))
    vals = np.array([100 * p["only"] / max(p["n"], 1) for _, p in items])
    fig, ax = plt.subplots(figsize=(4.8, 0.17 * len(items) + 1.0))
    y = np.arange(len(items))
    ax.barh(y, np.where(vals > 0, vals - 1e-4, 0.0), left=1e-4, color=[col[p["label"]] for _, p in items])
    for yi, v in zip(y, vals):
        if v == 0:
            ax.text(1.3e-4, yi, "none observed", va="center", fontsize=5.5, color="0.3")
    ax.set_xscale("log"); ax.set_xlim(1e-4, 100)
    ax.set_yticks(y); ax.set_yticklabels([f"{s} [{su}]" for (s, su), _ in items], fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlabel("slots decoded by LS but not by the monitored receiver (%, log scale)")
    ax.legend(handles=[Patch(color=col[k], label=v) for k, v in (("fine", "monitored better (fine)"),
              ("tie", "about equal (tie)"), ("lost", "LS better (lost)"))], loc="upper right", fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"ls_only_rate.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(args.dir, "v4_rule.csv"))


if __name__ == "__main__":
    main()
