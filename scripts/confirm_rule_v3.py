"""Apply the frozen shadow rule (results/detect_confirm/RULE.md) to the v3 robustness data.

    python confirm_rule_v3.py --dir ../results/detect_v3 --figdir ../figures/detect_v3

For each fallback receiver (LS, practical LMMSE) the lost / fine / tie labels are re-derived
with that fallback, using the same 2-point rule, and the frozen rule is applied with that
fallback as the shadow. Writes v3_summary.csv, v3_per_stream.csv, v3_burstiness.csv and
ls_only_rate_<fallback>.png/.pdf.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np

K, M, BMIN, WARMUP, TIE, SLOT_MS = 10, 100, 3, 500, 0.02, 0.5


def trailing_sum(x, w):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(i - w, 0)]


def pois_sf(kmin, lam):
    if lam <= 0:
        return 0.0 if kmin > 0 else 1.0
    cdf = sum(math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1)) for i in range(kmin))
    return max(0.0, 1.0 - cdf)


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
                for c in ("after_change", "neural_ok", "ls_ok", "lmmse_ok"):
                    runs[key][c].append(int(r[c]))
    return {k: {c: np.array(v) for c, v in d.items()} for k, d in runs.items()}


def labels_for(runs, fb):
    acc = defaultdict(lambda: [0, 0, 0])
    for (s, suite, _), d in runs.items():
        post = d["after_change"] == 1
        a = acc[(s, suite)]
        a[0] += d["neural_ok"][post].sum(); a[1] += d[fb][post].sum(); a[2] += post.sum()
    out = {}
    for k, (n_ok, f_ok, n) in acc.items():
        pn, pf = n_ok / n, f_ok / n
        if k[0].startswith("nochange"):
            lab = "fine"
        else:
            lab = "lost" if pf - pn > TIE else ("fine" if pn - pf > TIE else "tie")
        out[k] = dict(label=lab, neural=pn, fallback=pf)
    return out


def evaluate(runs, fb):
    labels = labels_for(runs, fb)
    per = {}
    ev = n_in = det = n_lost = early = fa = n_fine = tie_al = n_tie = 0
    win_counts, delays = [], []
    for key, d in runs.items():
        lab = labels[(key[0], key[1])]["label"]
        ch = int(np.argmax(d["after_change"]))
        only = (d[fb] == 1) & (d["neural_ok"] == 0)
        seg = slice(None) if lab == "fine" else slice(0, ch)
        ev += int(only[seg].sum()); n_in += only[seg].size
        idx = np.arange(0, len(only), K)
        bs = trailing_sum(only[idx].astype(float), M)
        live = idx >= WARMUP
        if lab == "fine":
            win_counts.append(bs[live][M::M])  # non-overlapping windows for the burstiness check
        pre = bool(np.any(bs[live & (idx < ch)] >= BMIN))
        post = np.flatnonzero((bs >= BMIN) & (idx >= ch) & live)
        p = per.setdefault((key[0], key[1]), dict(label=lab, alarms=0, runs=0,
                                                  neural=labels[(key[0], key[1])]["neural"],
                                                  fallback=labels[(key[0], key[1])]["fallback"],
                                                  only=0, slots=0))
        p["runs"] += 1
        pm = d["after_change"] == 1
        p["only"] += int(only[pm].sum()); p["slots"] += int(pm.sum())
        if lab == "lost":
            n_lost += 1
            if pre:
                early += 1; p["alarms"] += 1
            elif post.size and idx[post[0]] - ch <= 2000:
                det += 1; delays.append(idx[post[0]] - ch); p["alarms"] += 1
        elif lab == "fine":
            n_fine += 1
            if pre or post.size:
                fa += 1; p["alarms"] += 1
        else:
            n_tie += 1
            if pre or post.size:
                tie_al += 1; p["alarms"] += 1
    wc = np.concatenate(win_counts) if win_counts else np.array([0.0])
    disp = wc.var() / wc.mean() if wc.mean() > 0 else float("nan")
    emp_exceed = float((wc >= BMIN).mean())
    up = upper95(ev, max(n_in, 1))
    return dict(labels=labels, per=per, ev=ev, n_in=n_in, up=up, det=det, n_lost=n_lost, early=early, fa=fa,
                n_fine=n_fine, tie_al=tie_al, n_tie=n_tie, delays=delays, disp=disp, emp_exceed=emp_exceed,
                n_windows=len(wc), fa_hour=pois_sf(BMIN, up * M) * 7.2e6 / K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../results/detect_v3")
    ap.add_argument("--figdir", default="../figures/detect_v3")
    args = ap.parse_args()
    runs = load(args.dir)
    os.makedirs(args.figdir, exist_ok=True)
    summ = open(os.path.join(args.dir, "v3_summary.csv"), "w", newline="")
    ws = csv.writer(summ)
    ws.writerow(["fallback", "criterion", "passed", "evidence"])
    pst = open(os.path.join(args.dir, "v3_per_stream.csv"), "w", newline="")
    wp = csv.writer(pst)
    wp.writerow(["fallback", "suite", "stream", "label", "neural_pass_after", "fallback_pass_after",
                 "fallback_only_percent_after", "runs_alarmed"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
    col = {"fine": "#2a78d6", "tie": "#9a9a9a", "lost": "#eb6834"}
    for fb, fbname in (("ls_ok", "LS"), ("lmmse_ok", "practical LMMSE")):
        r = evaluate(runs, fb)
        dr = r["det"] / max(r["n_lost"], 1)
        rows = [
            ("lost runs caught within 1 s (>= 95%, none early)", dr >= 0.95 and r["early"] == 0,
             f"{r['det']}/{r['n_lost']} caught, {r['early']} early"),
            ("no alarm in any fine run", r["fa"] == 0, f"{r['fa']}/{r['n_fine']} fine runs alarmed"),
            ("in-competence fallback-only rate <= 1e-4 (95% upper)", r["up"] <= 1e-4,
             f"{r['ev']} in {r['n_in']} slots, upper {r['up']:.2e}"),
        ]
        for c in rows:
            ws.writerow([fbname, c[0], "yes" if c[1] else "NO", c[2]])
        ws.writerow([fbname, "median / 90th pct delay (ms)", "",
                     f"{np.median(r['delays']) * SLOT_MS:.0f} / {np.percentile(r['delays'], 90) * SLOT_MS:.0f}" if r["delays"] else "no lost runs"])
        ws.writerow([fbname, "tie runs alarmed", "", f"{r['tie_al']}/{r['n_tie']}"])
        ws.writerow([fbname, "burstiness: variance/mean of event counts per 100-shadow window (1 = Poisson)", "",
                     f"{r['disp']:.2f} over {r['n_windows']} windows"])
        ws.writerow([fbname, "empirical share of fine windows reaching the alarm count", "", f"{r['emp_exceed']:.2e}"])
        ws.writerow([fbname, "projected false alarms per hour (Poisson upper bound)", "", f"{r['fa_hour']:.4f}"])
        order = {"fine": 0, "tie": 1, "lost": 2}
        items = sorted(r["per"].items(), key=lambda kv: (order[kv[1]["label"]], kv[0][1], kv[0][0]))
        for (s, suite), p in items:
            wp.writerow([fbname, suite, s, p["label"], f"{p['neural']:.3f}", f"{p['fallback']:.3f}",
                         f"{100 * p['only'] / max(p['slots'], 1):.3f}", f"{p['alarms']}/{p['runs']}"])
        vals = np.array([100 * p["only"] / max(p["slots"], 1) for _, p in items])
        fig, ax = plt.subplots(figsize=(4.8, 0.17 * len(items) + 1.0))
        y = np.arange(len(items))
        ax.barh(y, np.where(vals > 0, vals - 1e-4, 0.0), left=1e-4, color=[col[p["label"]] for _, p in items])
        for yi, v in zip(y, vals):
            if v == 0:
                ax.text(1.3e-4, yi, "none observed", va="center", fontsize=5.5, color="0.3")
        ax.set_xscale("log"); ax.set_xlim(1e-4, 100)
        ax.set_yticks(y); ax.set_yticklabels([f"{s} [{suite}]" for (s, suite), _ in items], fontsize=5.5)
        ax.invert_yaxis()
        ax.set_xlabel(f"slots decoded by {fbname} but not by the neural receiver (%, log scale)")
        ax.legend(handles=[Patch(color=col[k], label=v) for k, v in
                           (("fine", "neural better (fine)"), ("tie", "about equal (tie)"), ("lost", f"{fbname} better (lost)"))],
                  loc="upper right", fontsize=6, frameon=False)
        fig.tight_layout()
        tag = "ls" if fb == "ls_ok" else "lmmse"
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.figdir, f"fallback_only_rate_{tag}.{ext}"), dpi=200, bbox_inches="tight")
        plt.close(fig)
    summ.close(); pst.close()
    print("wrote", os.path.join(args.dir, "v3_summary.csv"))


if __name__ == "__main__":
    main()
