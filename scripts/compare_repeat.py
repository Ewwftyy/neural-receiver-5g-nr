"""Compare learned-receiver thresholds between revision run 1 (seed 12345 slots) and the
independent repeat in revision run 3 (seed 777 slots), TDL-C, time domain.

    python compare_repeat.py --run1 ../results/revision/thresholds.csv \
        --run3 ../results/revision3/tdlc/summary_thresholds.csv --out ../results/revision3/repeat_check.csv

Learned receivers are unchanged between the runs, so differences measure evaluation noise.
Classical receivers changed (exact joint LMMSE in run 3) and are not compared here.
"""
import argparse
import csv
import re

import numpy as np

LEARNED = re.compile(r"^(nn100|hy|nn50)_(narrow|wide)_s(\d+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run1", required=True)
    ap.add_argument("--run3", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r1 = {}
    for r in csv.DictReader(open(args.run1)):
        if r["domain"] == "td" and LEARNED.match(r["receiver"]):
            v = r["ebno_db_at_10pct_bler"]
            r1[(int(r["delay_spread_ns"]), r["receiver"])] = float("nan") if v == "not reached" else float(v)
    r3 = {}
    for r in csv.DictReader(open(args.run3)):
        m = re.search(r"(\d+)ns", r["scenario"])
        if m and LEARNED.match(r["receiver"]):
            v = r["ebno_db_at_10pct_bler"]
            r3[(int(m.group(1)), r["receiver"])] = float("nan") if v == "not reached" else float(v)
    rows = []
    for key in sorted(set(r1) & set(r3)):
        rows.append((key[0], key[1], r1[key], r3[key], r3[key] - r1[key]))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delay_spread_ns", "receiver", "run1_db", "run3_db", "difference_db"])
        for row in rows:
            w.writerow([row[0], row[1], f"{row[2]:.2f}", f"{row[3]:.2f}", f"{row[4]:+.2f}"])
    for ds in sorted({r[0] for r in rows}):
        d = np.array([r[4] for r in rows if r[0] == ds])
        d = d[~np.isnan(d)]
        print(f"{ds:5d} ns: {d.size} receivers, |difference| median {np.median(np.abs(d)):.2f} dB, max {np.max(np.abs(d)):.2f} dB")
    for ds in sorted({r[0] for r in rows}):
        for grp in ("nn100_narrow", "nn100_wide", "hy_narrow", "hy_wide", "nn50_narrow", "nn50_wide"):
            a = [r for r in rows if r[0] == ds and r[1].startswith(grp + "_")]
            if a:
                s1 = max(x[2] for x in a) - min(x[2] for x in a)
                s3 = max(x[3] for x in a) - min(x[3] for x in a)
                print(f"{ds:5d} ns {grp:13s} spread over seeds: run1 {s1:.2f} dB, run3 {s3:.2f} dB")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
