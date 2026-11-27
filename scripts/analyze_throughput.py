"""Turn the DMRS-density BLER sweeps into net throughput, and find the pilot
density each receiver actually wants.

    python scripts/analyze_throughput.py --dmrs 1,2,3,4 --results-dir ../results \
        --out ../results/throughput.csv --figdir ../figures/throughput

Expects, for each density N, a BLER sweep in <results-dir>/eval_dmrs<N>.csv and
the link budget in <results-dir>/sysinfo_dmrs<N>.json (from report_system_info.py).

Definitions used here
---------------------
Goodput per slot          G = tb_size * (1 - BLER)              [information bits]
Spectral efficiency       S = G / (num_ofdm_symbols * fft_size)  [bits per resource element]
Throughput                R = G / slot_duration                 [bit/s]

tb_size already contains the pilot cost: dropping a DMRS symbol frees 48
resource elements, so the transport block grows. Nothing is multiplied by
(1 - overhead) on top of that, which would charge for the pilots twice.

The x axis is the received SNR per resource element, snr_db = ebno_db +
snr_offset_db, so that every density is compared at the same noise level. The
Eb/N0 axis itself is not comparable across densities, because Sionna's Eb/N0
definition already redistributes the transmit energy over a different number of
data resource elements.

Missing rows at high Eb/N0 are treated as BLER = 0, which is how evaluate.py
records a receiver that has stopped making block errors.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

PRIMARY = ["neural", "hybrid", "lmmse_practical_cfo", "lmmse_empirical_cfo", "ls_lin_cfo"]


def load_sweep(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "scenario": r["scenario"],
                "receiver": r["receiver"],
                "ebno_db": float(r["ebno_db"]),
                "bler": float(r["bler"]),
                "bler_ci_low": float(r["bler_ci_low"]),
                "bler_ci_high": float(r["bler_ci_high"]),
                "blocks": int(r["blocks"]),
            })
    return rows


def fill_zero_tail(rows):
    """evaluate.py stops simulating a receiver once it reaches zero block errors
    and writes no further rows. Re-create those points explicitly as BLER = 0."""
    grid = sorted({r["ebno_db"] for r in rows})
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(r["scenario"], r["receiver"])][r["ebno_db"]] = r
    out = []
    for (scenario, receiver), points in by_key.items():
        present = sorted(points)
        last = points[present[-1]]
        for ebno in grid:
            if ebno in points:
                out.append(points[ebno])
            elif ebno > present[-1] and last["bler"] == 0.0:
                out.append({"scenario": scenario, "receiver": receiver, "ebno_db": ebno,
                            "bler": 0.0, "bler_ci_low": 0.0, "bler_ci_high": last["bler_ci_high"],
                            "blocks": last["blocks"]})
    return out


def interp(x_known, y_known, x_query):
    """Linear interpolation, with NaN outside the measured range."""
    order = np.argsort(x_known)
    x_known, y_known = np.asarray(x_known)[order], np.asarray(y_known)[order]
    y = np.interp(x_query, x_known, y_known, left=np.nan, right=np.nan)
    return y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dmrs", default="1,2,3,4", help="DMRS symbol counts to compare")
    p.add_argument("--results-dir", default="../results")
    p.add_argument("--prefix", default="eval_dmrs", help="<prefix><N>.csv inside --results-dir")
    p.add_argument("--sysinfo-prefix", default="sysinfo_dmrs")
    p.add_argument("--out", default="../results/throughput.csv")
    p.add_argument("--summary-out", default=None, help="defaults to <out> with _summary before the extension")
    p.add_argument("--figdir", default=None)
    p.add_argument("--snr-step", type=float, default=0.25, help="common SNR grid resolution, dB")
    args = p.parse_args()

    densities = [int(x) for x in args.dmrs.split(",")]

    records = []       # one row per (dmrs, scenario, receiver, snr)
    sysinfo = {}
    for n in densities:
        csv_path = os.path.join(args.results_dir, f"{args.prefix}{n}.csv")
        info_path = os.path.join(args.results_dir, f"{args.sysinfo_prefix}{n}.json")
        if not os.path.exists(csv_path):
            print(f"skipping DMRS {n}: {csv_path} not found")
            continue
        if not os.path.exists(info_path):
            print(f"skipping DMRS {n}: {info_path} not found (run report_system_info.py)")
            continue
        with open(info_path) as f:
            info = json.load(f)
        sysinfo[n] = info
        tb = info["tb_size"]
        res = info["total_res_per_slot"]
        slot = info["slot_duration_s"]
        offset = info["snr_offset_db"]
        for r in fill_zero_tail(load_sweep(csv_path)):
            records.append({
                "num_dmrs_symbols": n,
                "pilot_overhead": info["pilot_overhead"],
                "tb_size": tb,
                "scenario": r["scenario"],
                "receiver": r["receiver"],
                "ebno_db": r["ebno_db"],
                "snr_db": r["ebno_db"] + offset,
                "bler": r["bler"],
                "goodput_bits_per_slot": tb * (1.0 - r["bler"]),
                "se_bits_per_re": tb * (1.0 - r["bler"]) / res,
                "throughput_mbps": tb * (1.0 - r["bler"]) / slot / 1e6,
                "se_lo": tb * (1.0 - r["bler_ci_high"]) / res,
                "se_hi": tb * (1.0 - r["bler_ci_low"]) / res,
                "blocks": r["blocks"],
            })

    if not records:
        raise SystemExit("no results found")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = list(records[0].keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    print(f"wrote {args.out}  ({len(records)} rows)")

    print("\nlink budget per DMRS density")
    print(f"{'DMRS':>5} {'overhead':>9} {'data RE':>8} {'tb_size':>8} {'SNR offset':>11} {'peak SE':>8}")
    for n in sorted(sysinfo):
        i = sysinfo[n]
        print(f"{n:>5} {i['pilot_overhead'] * 100:>8.1f}% {i['data_res_per_slot']:>8} {i['tb_size']:>8} "
              f"{i['snr_offset_db']:>10.2f}  {i['max_spectral_efficiency_bits_per_re']:>8.3f}")

    # ---------------------------------------------------------------- common SNR grid
    snr_lo = max(min(r["snr_db"] for r in records if r["num_dmrs_symbols"] == n) for n in sysinfo)
    snr_hi = min(max(r["snr_db"] for r in records if r["num_dmrs_symbols"] == n) for n in sysinfo)
    grid = np.arange(np.ceil(snr_lo / args.snr_step) * args.snr_step, snr_hi + 1e-9, args.snr_step)

    curves = defaultdict(lambda: defaultdict(dict))   # scenario -> receiver -> dmrs -> SE on grid
    for r in records:
        curves[r["scenario"]][r["receiver"]].setdefault(r["num_dmrs_symbols"], []).append((r["snr_db"], r["se_bits_per_re"]))
    for scenario in curves:
        for receiver in curves[scenario]:
            for n, pts in curves[scenario][receiver].items():
                x = [a for a, _ in pts]
                y = [b for _, b in pts]
                curves[scenario][receiver][n] = interp(x, y, grid)

    scenarios = sorted(curves)
    receivers = [r for r in PRIMARY if any(r in curves[s] for s in scenarios)]

    summary_rows = []
    for scenario in scenarios:
        print(f"\n=== {scenario} ===")
        print("spectral efficiency, bits per resource element (best DMRS density in brackets)")
        header = "  SNR  " + "".join(f"{r:>24}" for r in receivers)
        print(header)
        for i, snr in enumerate(grid):
            if abs(snr - round(snr)) > 1e-9:
                continue
            cells = ""
            for receiver in receivers:
                best_n, best_se = None, -np.inf
                for n, y in curves[scenario].get(receiver, {}).items():
                    if np.isfinite(y[i]) and y[i] > best_se:
                        best_n, best_se = n, y[i]
                cells += f"{best_se:>19.3f} [{best_n}]" if best_n else f"{'-':>24}"
            print(f"{snr:>6.1f}" + cells)

        for receiver in receivers:
            for n, y in curves[scenario].get(receiver, {}).items():
                if not np.any(np.isfinite(y)):
                    continue
                k = int(np.nanargmax(y))
                summary_rows.append({
                    "scenario": scenario, "receiver": receiver, "num_dmrs_symbols": n,
                    "peak_se_bits_per_re": float(y[k]), "peak_se_snr_db": float(grid[k]),
                    "se_at_4db": float(np.interp(4.0, grid, y, left=np.nan, right=np.nan)),
                    "se_at_8db": float(np.interp(8.0, grid, y, left=np.nan, right=np.nan)),
                    "se_at_12db": float(np.interp(12.0, grid, y, left=np.nan, right=np.nan)),
                })

        # Headline comparison: the best a learned receiver can do at any pilot
        # density, against the best a deployable classical receiver can do.
        print("\nbest-over-DMRS comparison, learned vs practical LMMSE")
        print(f"{'SNR':>6} {'neural SE':>10} {'N':>3} {'LMMSE SE':>10} {'N':>3} {'gain':>8}")
        for i, snr in enumerate(grid):
            if abs(snr - round(snr)) > 1e-9:
                continue
            best = {}
            for receiver in ("neural", "lmmse_practical_cfo"):
                cand = [(y[i], n) for n, y in curves[scenario].get(receiver, {}).items() if np.isfinite(y[i])]
                best[receiver] = max(cand) if cand else None
            a, b = best.get("neural"), best.get("lmmse_practical_cfo")
            if a and b and b[0] > 0:
                print(f"{snr:>6.1f} {a[0]:>10.3f} {a[1]:>3} {b[0]:>10.3f} {b[1]:>3} "
                      f"{100.0 * (a[0] / b[0] - 1.0):>7.1f}%")

    summary_path = args.summary_out
    if summary_path is None:
        root, ext = os.path.splitext(args.out)
        summary_path = f"{root}_summary{ext}"
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nwrote {summary_path}")

    if args.figdir:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:                                  # pragma: no cover
            print("no plots:", exc)
            return
        os.makedirs(args.figdir, exist_ok=True)
        styles = {1: "-", 2: "--", 3: "-.", 4: ":"}
        colors = {"neural": "C0", "hybrid": "C1", "lmmse_practical_cfo": "C2",
                  "lmmse_empirical_cfo": "C3", "ls_lin_cfo": "C4"}
        for scenario in scenarios:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            for receiver in receivers:
                for n, y in sorted(curves[scenario].get(receiver, {}).items()):
                    ax.plot(grid, y, styles.get(n, "-"), color=colors.get(receiver, "k"),
                            label=f"{receiver}, {n} DMRS", linewidth=1.4)
            ax.set_xlabel("SNR per resource element [dB]")
            ax.set_ylabel("spectral efficiency [bits/RE]")
            ax.set_title(scenario)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6, ncol=2)
            fig.tight_layout()
            path = os.path.join(args.figdir, f"throughput_{scenario}.png")
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print("wrote", path)


if __name__ == "__main__":
    main()
