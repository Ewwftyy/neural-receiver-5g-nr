"""Score out-of-range detectors on the slot logs written by detect_stream.py.

    python analyze_detectors.py --dir ../results/detect --figdir ../figures/detect

Detectors (all look at a trailing window of W slots):
  naive     neural pass rate drops below its own early average by more than m
  snr       pass rate falls below what the measured Eb/N0 predicts (calibration curve) by more than m
  shadow    LS fallback run on 1 slot in k; alarm when LS passes more of those slots than the neural receiver by more than m
  disagree  decoded-bit disagreement between neural and LS rises above its early average by more than m (LS on every slot)
  llr       mean |LLR| of the neural receiver falls below its early average by a fraction m

An alarm in a stream where the neural receiver is not lost is a false alarm, as is an
alarm before the change. Each detector's (W, m) is chosen as the most sensitive setting
with at most --max-fa false alarms on the tuning half of the repetitions (even reps),
and the reported numbers come from the other half (odd reps), so thresholds are not
scored on the data they were tuned on.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

WARMUP = 500


def trailing_mean(x, w):
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def load(dirpath):
    runs = defaultdict(lambda: defaultdict(list))
    with open(os.path.join(dirpath, "streams.csv")) as f:
        for r in csv.DictReader(f):
            key = (r["stream"], r["model"], int(r["rep"]))
            for k in ("after_change", "lost_truth", "neural_ok", "ls_ok"):
                runs[key][k].append(int(r[k]))
            for k in ("ebno_db", "bit_disagree", "mean_abs_llr"):
                runs[key][k].append(float(r[k]))
    runs = {k: {c: np.array(v) for c, v in d.items()} for k, d in runs.items()}
    calib = defaultdict(lambda: ([], []))
    with open(os.path.join(dirpath, "calibration.csv")) as f:
        for r in csv.DictReader(f):
            calib[r["model"]][0].append(float(r["ebno_db"]))
            calib[r["model"]][1].append(float(r["neural_pass"]))
    return runs, {m: (np.array(e), np.array(p)) for m, (e, p) in calib.items()}


def score(name, d, model, calib, w, m, k, snr_err, rng):
    ok = d["neural_ok"]
    if name == "naive":
        s = ok[:WARMUP].mean() - trailing_mean(ok, w)
    elif name == "snr":
        est = d["ebno_db"] + rng.normal(0.0, snr_err, len(ok)) if snr_err > 0 else d["ebno_db"]
        e, p = calib[model]
        s = trailing_mean(np.interp(est, e, p), w) - trailing_mean(ok, w)
    elif name == "shadow":
        idx = np.zeros(len(ok), bool); idx[::k] = True
        diff = np.where(idx, d["ls_ok"] - ok, 0).astype(float)
        cnt = trailing_mean(idx.astype(float), w) * w
        s = trailing_mean(diff, w) * w / np.maximum(cnt, 1)
    elif name == "disagree":
        x = d["bit_disagree"]
        s = trailing_mean(x, w) - x[:WARMUP].mean()
    elif name == "llr":
        x = d["mean_abs_llr"]
        s = 1.0 - trailing_mean(x, w) / x[:WARMUP].mean()
    else:
        raise ValueError(name)
    s[:WARMUP] = np.nan  # no decisions during warm-up
    return s


def first_alarm(s, m):
    hits = np.flatnonzero(np.nan_to_num(s, nan=-np.inf) > m)
    return int(hits[0]) if hits.size else None


DETECTORS = {
    "naive": dict(margins=np.arange(0.02, 0.61, 0.02)),
    "snr": dict(margins=np.arange(0.02, 0.61, 0.02)),
    "shadow": dict(margins=np.arange(0.02, 0.61, 0.02)),
    "disagree": dict(margins=np.arange(0.0005, 0.03, 0.0005)),
    "llr": dict(margins=np.arange(0.02, 0.61, 0.02)),
}


def evaluate(runs, calib, name, w, m, k, snr_err):
    rng = np.random.default_rng(0)
    fa = n_fa_trials = det = n_lost = 0
    delays, per_stream = [], defaultdict(lambda: [0, 0])
    for (stream, model, rep), d in runs.items():
        s = score(name, d, model, calib, w, m, k, snr_err, rng)
        change = int(np.argmax(d["after_change"]))
        t = first_alarm(s, m)
        lost = bool(d["lost_truth"].max())
        per_stream[(stream, model)][1] += 1
        if lost:
            n_lost += 1
            pre = t is not None and t < change
            n_fa_trials += 1; fa += pre
            per_stream[(stream, model)][0] += pre
            t_post = first_alarm(np.where(np.arange(len(s)) >= change, s, np.nan), m)
            if not pre and t_post is not None:
                det += 1; delays.append(t_post - change)
        else:
            n_fa_trials += 1; fa += t is not None
            per_stream[(stream, model)][0] += t is not None
    return dict(fa=fa / max(n_fa_trials, 1), det=det / max(n_lost, 1),
                delay=float(np.median(delays)) if delays else float("nan"), per_stream=dict(per_stream))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../results/detect")
    ap.add_argument("--figdir", default="../figures/detect")
    ap.add_argument("--max-fa", type=float, default=0.05, help="allowed fraction of streams with a false alarm")
    ap.add_argument("--shadow-every", type=int, default=10, help="LS shadow on 1 slot in k")
    ap.add_argument("--snr-error-db", type=float, default=0.5, help="std of the Eb/N0 estimate error")
    args = ap.parse_args()
    runs_all, calib = load(args.dir)
    tune = {k: v for k, v in runs_all.items() if k[2] % 2 == 0}
    test = {k: v for k, v in runs_all.items() if k[2] % 2 == 1}
    if not test:
        raise SystemExit("need at least 2 repetitions (tuning and test halves)")
    runs = tune

    best, sweep_rows = {}, []
    for name, spec in DETECTORS.items():
        for w in (50, 100, 200, 400):
            for m in spec["margins"]:
                r = evaluate(runs, calib, name, w, m, args.shadow_every, args.snr_error_db)
                sweep_rows.append([name, w, f"{m:.4f}", f"{r['fa']:.3f}", f"{r['det']:.3f}", r["delay"]])
                if r["fa"] <= args.max_fa:
                    key = (r["det"], -np.nan_to_num(r["delay"], nan=1e9))
                    if name not in best or key > best[name][0]:
                        best[name] = (key, w, m, r)
        if name not in best:  # nothing meets the false-alarm budget: report the least-bad setting
            r_all = [(evaluate(runs, calib, name, w, m, args.shadow_every, args.snr_error_db), w, m)
                     for w in (400,) for m in spec["margins"][-1:]]
            r, w, m = r_all[0]
            best[name] = ((r["det"], 0), w, m, r)

    # report every chosen setting on the held-out half
    best = {name: (key, w, m, evaluate(test, calib, name, w, m, args.shadow_every, args.snr_error_db))
            for name, (key, w, m, _) in best.items()}
    runs = runs_all

    with open(os.path.join(args.dir, "detector_sweep.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["detector", "window", "margin", "false_alarm_rate", "detection_rate", "median_delay_slots"])
        wr.writerows(sweep_rows)

    order = ["nochange", "snr_drop", "harder_but_fine", "lost"]
    streams = sorted({(s, mdl) for (s, mdl, _) in runs},
                     key=lambda k: (order.index(k[0]) if k[0] in order else 99, k[1]))
    with open(os.path.join(args.dir, "detector_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["detector", "window", "margin", "false_alarm_rate", "detection_rate", "median_delay_slots",
                     "median_delay_ms"] + [f"{'early_alarms' if s == 'lost' else 'false_alarms'}_{s}_{mdl}" for s, mdl in streams])
        for name, (_, w, m, r) in best.items():
            wr.writerow([name, w, f"{m:.4f}", f"{r['fa']:.3f}", f"{r['det']:.3f}", r["delay"],
                         f"{r['delay'] * 0.5:.1f}" if r["delay"] == r["delay"] else ""] +
                        [f"{r['per_stream'].get(k, [0, 0])[0]}/{r['per_stream'].get(k, [0, 0])[1]}" for k in streams])

    # figure: one repetition of every stream, windowed pass rates and the calibrated expectation
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
    titles = {"nochange": "no change", "snr_drop": "SNR drop of 3 dB", "lost": "receiver lost (100 → 2000 ns)",
              "harder_but_fine": "harder channel, receiver fine"}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True, sharey=True)
    for ax, (s, mdl) in zip(axes.flat, streams):
        d = runs[(s, mdl, 0)]
        w = 100
        x = np.arange(len(d["neural_ok"])) * 0.5e-3
        e, p = calib[mdl]
        ax.plot(x, trailing_mean(d["neural_ok"], w), color="#2a78d6", lw=1.1, label="neural pass rate")
        ax.plot(x, trailing_mean(d["ls_ok"], w), color="0.45", lw=1.0, ls="--", label="LS fallback pass rate")
        ax.plot(x, trailing_mean(np.interp(d["ebno_db"], e, p), w), color="#eb6834", lw=1.0, ls=":",
                label="expected from Eb/N0")
        ax.axvline(x[int(np.argmax(d["after_change"]))], color="0.2", lw=0.8)
        ax.set_title(f"{titles.get(s, s)}\n({mdl}-trained)", fontsize=7.5)
        ax.set_ylim(-0.05, 1.05)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("pass rate (100-slot window)")
    axes[0, 0].legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    os.makedirs(args.figdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"detector_traces.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(args.dir, "detector_summary.csv"))


if __name__ == "__main__":
    main()
