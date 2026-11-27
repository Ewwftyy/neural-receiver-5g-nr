"""Score out-of-range detectors on the v2 slot logs (plan: results/detect_v2/PLAN.md).

    python analyze_detectors_v2.py --dir ../results/detect_v2 --figdir ../figures/detect_v2

Outputs in --dir:
  labels.csv           measured post-change pass rates and the lost / fine / tie label of every stream
  summary.csv          each detector's setting tuned on even reps, scored on odd reps
  per_stream.csv       alarms per stream for those settings (odd reps)
  shadow_fraction.csv  shadow-LS detector at 1 slot in 5, 10, 20, 50
  sweep.csv            every setting, scored on odd reps (basis of the ROC figure)
Figures in --figdir: roc.png/.pdf, shadow_fraction.png/.pdf, traces.png/.pdf
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np

WARMUP = 500
SLOT_MS = 0.5
TIE = 0.02
MAX_FA = 0.05


def trailing_mean(x, w):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def trailing_sum_partial(x, w):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(i - w, 0)]


def load(d):
    import glob
    runs = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(d, "streams*.csv"))):
      # long-suite streams reuse main-suite names and rep numbers: keep them as separate runs
      tag = os.path.basename(path)[len("streams"):-len(".csv")]
      with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["stream"] + tag, r["model"], int(r["rep"]))
            for k in ("after_change", "neural_ok", "ls_ok"):
                runs[key][k].append(int(r[k]))
            for k in ("ebno_db", "bit_disagree", "mean_abs_llr"):
                runs[key][k].append(float(r[k]))
    runs = {k: {c: np.array(v) for c, v in v.items()} for k, v in runs.items()}
    calib = defaultdict(lambda: ([], []))
    with open(os.path.join(d, "calibration.csv")) as f:
        for r in csv.DictReader(f):
            calib[r["model"]][0].append(float(r["ebno_db"]))
            calib[r["model"]][1].append(float(r["neural_pass"]))
    return runs, {m: (np.array(e), np.array(p)) for m, (e, p) in calib.items()}


def make_labels(runs):
    acc = defaultdict(lambda: [0.0, 0.0, 0, 0.0, 0.0])
    for (s, m, _), d in runs.items():
        post = d["after_change"] == 1
        a = acc[(s, m)]
        a[0] += d["neural_ok"][post].sum(); a[1] += d["ls_ok"][post].sum(); a[2] += post.sum()
        pre = ~post
        a[3] += d["neural_ok"][pre].mean(); a[4] += 1
    labels = {}
    for (s, m), (n_ok, l_ok, n, pre_sum, reps) in acc.items():
        pn, pl = n_ok / n, l_ok / n
        changed = not s.startswith("nochange")
        if not changed:
            lab = "fine"
        elif pl - pn > TIE:
            lab = "lost"
        elif pn - pl > TIE:
            lab = "fine"
        else:
            lab = "tie"
        labels[(s, m)] = dict(label=lab, neural_post=pn, ls_post=pl, neural_pre=pre_sum / reps)
    return labels


# ---- binomial sign test table: -log10 P(X >= b | X ~ Bin(n, 1/2))
def sign_table(nmax):
    t = np.zeros((nmax + 1, nmax + 1))
    for n in range(nmax + 1):
        tail = 0.0
        for b in range(n, -1, -1):
            tail += math.comb(n, b) / 2.0 ** n
            t[n, b] = -math.log10(min(1.0, tail))
    return t


SIGN = sign_table(200)


def score(det, p, d, model, calib, rng):
    ok = d["neural_ok"]
    if det == "naive":
        s = ok[:WARMUP].mean() - trailing_mean(ok, p["w"])
    elif det == "snr":
        est = d["ebno_db"] + rng.normal(0.0, 0.5, len(ok))
        e, pc = calib[model]
        s = trailing_mean(np.interp(est, e, pc), p["w"]) - trailing_mean(ok, p["w"])
    elif det == "disagree":
        x = d["bit_disagree"]; s = trailing_mean(x, p["w"]) - x[:WARMUP].mean()
    elif det == "llr":
        x = d["mean_abs_llr"]; s = 1.0 - trailing_mean(x, p["w"]) / x[:WARMUP].mean()
    elif det == "shadow":
        k, M = p["k"], p["M"]
        idx = np.arange(0, len(ok), k)
        b = (d["ls_ok"][idx] == 1) & (ok[idx] == 0)
        c = (d["ls_ok"][idx] == 0) & (ok[idx] == 1)
        bs = trailing_sum_partial(b, M).astype(int)
        ns = bs + trailing_sum_partial(c, M).astype(int)
        val = SIGN[ns, bs]
        s = np.full(len(ok), np.nan)
        s[idx] = val
        # hold the last shadow decision until the next shadow slot
        last = np.maximum.accumulate(np.where(~np.isnan(s), np.arange(len(s)), -1))
        s = np.where(last >= 0, s[np.maximum(last, 0)], np.nan)
    else:
        raise ValueError(det)
    s = s.astype(float)
    s[:WARMUP] = np.nan
    return s


SETTINGS = {
    "naive": [dict(w=w) for w in (50, 100, 200, 400)],
    "snr": [dict(w=w) for w in (50, 100, 200, 400)],
    "disagree": [dict(w=w) for w in (50, 100, 200, 400)],
    "llr": [dict(w=w) for w in (50, 100, 200, 400)],
    "shadow": [dict(k=k, M=M) for k in (5, 10, 20, 50) for M in (10, 20, 50, 100)],
}
THRESH = {
    "naive": np.arange(0.01, 0.81, 0.01),
    "snr": np.arange(0.01, 0.81, 0.01),
    "disagree": np.arange(0.0005, 0.05, 0.0005),
    "llr": np.arange(0.01, 0.81, 0.01),
    "shadow": np.arange(0.5, 8.01, 0.25),
}
NAMES = {"naive": "naive pass-rate drop", "snr": "SNR-corrected pass rate", "disagree": "neural-LS disagreement",
         "llr": "LLR confidence drop", "shadow": "shadow LS + sign test"}


def outcomes(scores, runs, labels, thr, reps):
    """Per-run first alarm vs change point -> counts."""
    fa = fa_n = det = det_n = tie_al = tie_n = 0
    delays = []
    per = defaultdict(lambda: [0, 0])
    for key, s in scores.items():
        if key[2] % 2 != reps:
            continue
        d = runs[key]
        lab = labels[(key[0], key[1])]["label"]
        change = int(np.argmax(d["after_change"]))
        hit = np.flatnonzero(np.nan_to_num(s, nan=-np.inf) > thr)
        t = int(hit[0]) if hit.size else None
        per[(key[0], key[1])][1] += 1
        if lab == "lost":
            fa_n += 1; det_n += 1
            if t is not None and t < change:
                fa += 1; per[(key[0], key[1])][0] += 1
            else:
                post = hit[hit >= change]
                if post.size:
                    det += 1; delays.append(int(post[0]) - change); per[(key[0], key[1])][0] += 1
        elif lab == "fine":
            fa_n += 1
            if t is not None:
                fa += 1; per[(key[0], key[1])][0] += 1
        else:
            tie_n += 1
            if t is not None:
                tie_al += 1; per[(key[0], key[1])][0] += 1
    return dict(fa=fa / max(fa_n, 1), det=det / max(det_n, 1), delay=float(np.median(delays)) if delays else float("nan"),
                tie=tie_al / max(tie_n, 1), per=dict(per), n_fa=fa_n, n_det=det_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../results/detect_v2")
    ap.add_argument("--figdir", default="../figures/detect_v2")
    args = ap.parse_args()
    runs, calib = load(args.dir)
    labels = make_labels(runs)
    os.makedirs(args.figdir, exist_ok=True)

    with open(os.path.join(args.dir, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "model", "label", "neural_pass_before", "neural_pass_after", "ls_pass_after", "ls_minus_neural_after"])
        for (s, m), v in sorted(labels.items()):
            w.writerow([s, m, v["label"], f"{v['neural_pre']:.3f}", f"{v['neural_post']:.3f}", f"{v['ls_post']:.3f}",
                        f"{v['ls_post'] - v['neural_post']:+.3f}"])

    best, sweep, rng = {}, [], np.random.default_rng(0)
    shadow_by_k = {}
    for det, settings in SETTINGS.items():
        for p in settings:
            scores = {key: score(det, p, d, key[1], calib, rng) for key, d in runs.items()}
            for thr in THRESH[det]:
                tune = outcomes(scores, runs, labels, thr, reps=0)
                test = outcomes(scores, runs, labels, thr, reps=1)
                sweep.append((det, p, thr, test))
                if tune["fa"] <= MAX_FA:
                    rank = (tune["det"], -np.nan_to_num(tune["delay"], nan=1e9))
                    headline = det != "shadow" or p["k"] == 10  # headline shadow cost fixed at 10% of slots
                    if headline and (det not in best or rank > best[det][0]):
                        best[det] = (rank, p, thr, test)
                    if det == "shadow":
                        k = p["k"]
                        if k not in shadow_by_k or rank > shadow_by_k[k][0]:
                            shadow_by_k[k] = (rank, p, thr, test)

    def ptxt(p):
        return " ".join(f"{a}={b}" for a, b in p.items())

    with open(os.path.join(args.dir, "sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detector", "setting", "threshold", "false_alarm_rate", "detection_rate", "median_delay_slots", "tie_alarm_rate"])
        for det, p, thr, r in sweep:
            w.writerow([det, ptxt(p), f"{thr:.4f}", f"{r['fa']:.3f}", f"{r['det']:.3f}", r["delay"], f"{r['tie']:.3f}"])

    with open(os.path.join(args.dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detector", "setting", "threshold", "false_alarm_rate", "false_alarm_trials", "detection_rate",
                     "detection_trials", "median_delay_ms", "tie_alarm_rate", "ls_cost_fraction_of_slots"])
        for det in SETTINGS:
            if det not in best:
                w.writerow([det, "no setting met the false-alarm budget on the tuning half"] + [""] * 8)
                continue
            _, p, thr, r = best[det]
            cost = 1.0 / p["k"] if det == "shadow" else (1.0 if det == "disagree" else 0.0)
            w.writerow([det, ptxt(p), f"{thr:.4f}", f"{r['fa']:.3f}", r["n_fa"], f"{r['det']:.3f}", r["n_det"],
                        f"{r['delay'] * SLOT_MS:.0f}" if r["delay"] == r["delay"] else "", f"{r['tie']:.3f}", f"{cost:.2f}"])

    streams = sorted(labels, key=lambda k: (["fine", "tie", "lost"].index(labels[k]["label"]), k))
    with open(os.path.join(args.dir, "per_stream.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "model", "label", "ls_minus_neural_after"] + [f"{d}_alarms" for d in SETTINGS])
        for k in streams:
            row = [k[0], k[1], labels[k]["label"], f"{labels[k]['ls_post'] - labels[k]['neural_post']:+.3f}"]
            for det in SETTINGS:
                if det in best:
                    a, n = best[det][3]["per"].get(k, [0, 0]); row.append(f"{a}/{n}")
                else:
                    row.append("")
            w.writerow(row)

    with open(os.path.join(args.dir, "shadow_fraction.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shadow_every_k_slots", "ls_cost_fraction", "window_M_shadow_slots", "threshold_neglog10p",
                    "false_alarm_rate", "detection_rate", "median_delay_ms"])
        for k in sorted(shadow_by_k):
            _, p, thr, r = shadow_by_k[k]
            w.writerow([k, f"{1 / k:.2f}", p["M"], f"{thr:.2f}", f"{r['fa']:.3f}", f"{r['det']:.3f}",
                        f"{r['delay'] * SLOT_MS:.0f}" if r["delay"] == r["delay"] else ""])

    # ---------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
    cols = {"naive": "#9a9a9a", "snr": "#eb6834", "disagree": "#8a5cc2", "llr": "#1baf7a", "shadow": "#2a78d6"}

    # ROC envelope on the test half (shadow at k = 10)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for det in SETTINGS:
        pts = [(r["fa"], r["det"]) for d, p, t, r in sweep if d == det and (det != "shadow" or p["k"] == 10)]
        xs = np.linspace(0, 1, 201)
        env = [max([dt for fa, dt in pts if fa <= x] or [0.0]) for x in xs]
        ax.step(xs, env, where="post", color=cols[det], lw=1.4, ls="--" if det == "disagree" else "-", zorder=3,
                label=NAMES[det] + (" (1 in 10)" if det == "shadow" else ""))
    ax.set_xlabel("false-alarm rate (streams where fallback would not help)")
    ax.set_ylabel("detection rate (lost receiver)")
    ax.set_xlim(-0.01, 1.0); ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"roc.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # shadow cost vs speed
    if shadow_by_k:
        ks = sorted(shadow_by_k)
        fig, ax1 = plt.subplots(figsize=(3.5, 2.5))
        delay = [shadow_by_k[k][3]["delay"] * SLOT_MS for k in ks]
        detr = [shadow_by_k[k][3]["det"] for k in ks]
        ax1.plot([100 / k for k in ks], delay, "o-", color="#2a78d6", label="median detection delay")
        ax1.set_xscale("log")
        ax1.minorticks_off()
        ax1.margins(x=0.08, y=0.18)
        ax1.set_xticks([100 / k for k in ks]); ax1.set_xticklabels([f"{100 / k:g}%" for k in ks])
        ax1.set_xlabel("slots also decoded by LS (cost)")
        ax1.set_ylabel("median delay (ms)")
        for x, y, dr in zip([100 / k for k in ks], delay, detr):
            ax1.annotate(f"{dr:.0%} caught", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.5)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.figdir, f"shadow_fraction.{ext}"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # traces: one test repetition of six streams
    show = [k for k in streams][:]
    pick = []
    for want in ("snrdrop_wide", "wide_2000ns_5dB", "narrow_1000ns_6dB", "narrow_1500ns_8dB",
                 "narrow_2000ns_12dB", "narrow_2000ns_plus_drop"):
        pick += [k for k in show if k[0] == want]
    pick = pick[:6]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True, sharey=True)
    for ax, (s, m) in zip(axes.flat, pick):
        d = runs[(s, m, 1)]
        x = np.arange(len(d["neural_ok"])) * SLOT_MS / 1000
        e, pc = calib[m]
        ax.plot(x, trailing_mean(d["neural_ok"], 100), color="#2a78d6", lw=1.1, label="neural pass rate")
        ax.plot(x, trailing_mean(d["ls_ok"], 100), color="0.45", lw=1.0, ls="--", label="LS fallback pass rate")
        ax.plot(x, trailing_mean(np.interp(d["ebno_db"], e, pc), 100), color="#eb6834", lw=1.0, ls=":",
                label="expected from Eb/N0")
        ax.axvline(x[int(np.argmax(d["after_change"]))], color="0.2", lw=0.8)
        ax.set_title(f"{s} ({labels[(s, m)]['label']})", fontsize=7)
        ax.set_ylim(-0.05, 1.05)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("pass rate (100-slot window)")
    axes[0, 0].legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"traces.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(args.dir, "summary.csv"))


if __name__ == "__main__":
    main()
