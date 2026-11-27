"""Summarise the v5 screen: which conditions make the monitored receiver worse than LS.

    python screen_v5.py --raw ../results/detect_v5/screen_raw.csv --out ../results/detect_v5/screen_summary.csv

Lost = LS beats the monitored receiver by more than 2 points and by more than 2 standard errors
(a lenient screen; stage 2 re-labels every condition on new data).
The standard error is paired (per-slot difference) and assumes only 1 in 20 slots is independent,
because consecutive slots share a slowly changing channel (coherence about 24 slots at 3 m/s).
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="../results/detect_v5/screen_raw.csv")
ap.add_argument("--out", default="../results/detect_v5/screen_summary.csv")
args = ap.parse_args()

acc = defaultdict(lambda: [0, 0, 0, 0.0, None])  # neural ok, ls ok, n, sum of squared diffs, model
with open(args.raw) as f:
    for r in csv.DictReader(f):
        a = acc[r["stream"]]
        n_ok, l_ok = int(r["neural_ok"]), int(r["ls_ok"])
        a[0] += n_ok; a[1] += l_ok; a[2] += 1; a[3] += (l_ok - n_ok) ** 2; a[4] = r["model"]

rows = []
for cond, (n_ok, l_ok, n, sq, model) in acc.items():
    pn, pl = n_ok / n, l_ok / n
    diff = pl - pn
    var = max(sq / n - diff ** 2, 1e-12)
    se = math.sqrt(var / max(n / 20.0, 1.0))
    ebno = cond.rsplit("_", 1)[1].replace("dB", "")
    cause = cond[len(model) + 1:].rsplit("_", 1)[0]
    rows.append(dict(condition=cond, model=model, cause=cause, ebno_db=ebno, neural_pass=f"{pn:.4f}",
                     ls_pass=f"{pl:.4f}", ls_minus_neural=f"{diff:+.4f}", std_error=f"{se:.4f}",
                     lost="yes" if diff > 0.02 and diff > 2 * se else "no"))
rows.sort(key=lambda r: -float(r["ls_minus_neural"]))
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{sum(r['lost'] == 'yes' for r in rows)} of {len(rows)} conditions lost; wrote {args.out}", flush=True)
