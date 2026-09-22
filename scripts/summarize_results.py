"""Gap table: how much more Eb/N0 each receiver needs than the reference receivers.

    python summarize_results.py --csv ../results/final_eval.csv --out ../results/final_summary.csv

Positive gap = the receiver needs MORE Eb/N0 (worse) than the reference.
Extra power (%) = how much more transmit power that gap corresponds to.
References: genie LMMSE (lmmse_empirical_cfo), practical LMMSE (lmmse_practical_cfo),
LS with CFO compensation (ls_lin_cfo). Missing references are skipped.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict

from plot_results import required_ebno

REFERENCES = {"genie": "lmmse_empirical_cfo", "practical": "lmmse_practical_cfo", "ls": "ls_lin_cfo"}


def extra_power_pct(gap_db: float) -> float:
    return (10.0 ** (gap_db / 10.0) - 1.0) * 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, nargs="+", help="one or more evaluation CSVs (merged)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--target", type=float, default=0.1, help="BLER target (default 10 %%)")
    args = parser.parse_args()

    points = defaultdict(lambda: defaultdict(list))
    for path in args.csv:
        with open(path) as f:
            for row in csv.DictReader(f):
                points[row["scenario"]][row["receiver"]].append((float(row["ebno_db"]), float(row["bler"])))

    rows = []
    worst = defaultdict(lambda: defaultdict(lambda: -float("inf")))
    for scenario, receivers in points.items():
        req = {rx: required_ebno(pts, args.target) for rx, pts in receivers.items()}
        for rx, value in req.items():
            pts = sorted(receivers[rx])
            if not math.isnan(value):
                status = "ok"
            elif pts and pts[0][1] < args.target:
                status = "below target already at lowest Eb/N0 (extend grid lower)"
            else:
                status = "never reached target in tested range"
            row = {"scenario": scenario, "receiver": rx, "ebno_db_at_target": value, "status": status}
            for ref_name, ref_rx in REFERENCES.items():
                ref = req.get(ref_rx, float("nan"))
                gap = value - ref if not (math.isnan(value) or math.isnan(ref)) else float("nan")
                row[f"gap_vs_{ref_name}_db"] = gap
                row[f"extra_power_vs_{ref_name}_pct"] = extra_power_pct(gap) if not math.isnan(gap) else float("nan")
                if not math.isnan(gap):
                    worst[rx][ref_name] = max(worst[rx][ref_name], gap)
                elif status.startswith("never") and not math.isnan(ref):
                    worst[rx][ref_name] = float("inf")  # never reached the target where the reference did
            rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fields = ["scenario", "receiver", "ebno_db_at_target", "status"] + [
        f"{k}_vs_{r}_{u}" for r in REFERENCES for k, u in (("gap", "db"), ("extra_power", "pct"))]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in row.items()})

    worst_path = os.path.splitext(args.out)[0] + "_worst_case.csv"
    with open(worst_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["receiver"] + [f"worst_gap_vs_{r}_db" for r in REFERENCES])
        for rx, gaps in sorted(worst.items()):
            w.writerow([rx] + [("never reached" if gaps.get(r) == float("inf") else
                                (f"{gaps[r]:.2f}" if r in gaps else "")) for r in REFERENCES])


if __name__ == "__main__":
    main()
