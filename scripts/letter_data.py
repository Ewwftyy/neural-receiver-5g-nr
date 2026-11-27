"""Collect per-stream numbers and detection delays for the detector letter.

    python letter_data.py

Reads the logged streams of the confirmation run, v3, v4 and v5 (nothing is re-simulated)
and writes results/letter/per_stream.csv and results/letter/delays.csv.
Labels use the 2-point rule against LS on post-change slots (all slots if no change).
The shadow rule is the frozen one: K=10, M=100, alarm at 3, no decisions in first 500 slots.
"""
import os
import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(__file__), "..", "results")
K, M, BMIN, WARMUP, TIE, SLOT_MS = 10, 100, 3, 500, 0.02, 0.5
FILES = [
    ("confirm", "detect_confirm/streams.csv"), ("confirm", "detect_confirm/streams_close.csv"),
    ("confirm", "detect_confirm/streams_long.csv"),
    ("v3", "detect_v3/streams_corr_main.csv"), ("v3", "detect_v3/streams_corr_close.csv"),
    ("v3", "detect_v3/streams_corr_long.csv"), ("v3", "detect_v3/streams_mismatch.csv"),
    ("v4", "detect_v4/streams_after3s.csv"), ("v4", "detect_v4/streams_hybrid.csv"),
    ("v4", "detect_v4/streams_impair.csv"), ("v4", "detect_v4/streams_dichasus.csv"),
    ("v5", "detect_v5/screen_raw.csv"),
]
COLS = ["stream", "model", "rep", "slot", "after_change", "neural_ok", "ls_ok"]


def trailing(x, w):
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(i - w, 0)]


rows, delays = [], []
for suite, rel in FILES:
    df = pd.read_csv(os.path.join(R, rel), usecols=COLS)
    tag = os.path.basename(rel).replace(".csv", "")
    for (s, m), g in df.groupby(["stream", "model"], sort=False):
        has_change = g["after_change"].any()
        post = g[g["after_change"] == 1] if has_change else g
        npass, lpass = post["neural_ok"].mean(), post["ls_ok"].mean()
        diff = lpass - npass
        lab = "lost" if diff > TIE else ("fine" if diff < -TIE or not has_change else "tie")
        ls_only = ((post["ls_ok"] == 1) & (post["neural_ok"] == 0)).mean()
        n_only = ((post["ls_ok"] == 0) & (post["neural_ok"] == 1)).mean()
        alarmed = 0
        for rep, r in g.groupby("rep"):
            r = r.sort_values("slot")
            lo = ((r["ls_ok"].values == 1) & (r["neural_ok"].values == 0))
            ac = r["after_change"].values
            ch = int(np.argmax(ac)) if ac.any() else len(ac)
            idx = np.arange(0, len(lo), K)
            bs = trailing(lo[idx], M)
            hit = np.flatnonzero((bs >= BMIN) & (idx >= WARMUP))
            if hit.size:
                alarmed += 1
            if lab == "lost":
                first = idx[hit[0]] if hit.size else None
                delays.append(dict(suite=suite, file=tag, stream=s, model=m, rep=rep,
                                   window_ms=(len(lo) - ch) * SLOT_MS,
                                   early=int(first is not None and first < ch),
                                   delay_ms=(first - ch) * SLOT_MS if first is not None and first >= ch else np.nan))
        rows.append(dict(suite=suite, file=tag, stream=s, model=m, label=lab, slots=len(post),
                         runs=g["rep"].nunique(), runs_alarmed=alarmed,
                         neural_pass=round(npass, 4), ls_pass=round(lpass, 4),
                         ls_minus_neural=round(diff, 4), ls_only_pct=round(100 * ls_only, 4),
                         neural_only_pct=round(100 * n_only, 4)))
    print("done", rel, flush=True)

os.makedirs(os.path.join(R, "letter"), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(R, "letter", "per_stream.csv"), index=False)
pd.DataFrame(delays).to_csv(os.path.join(R, "letter", "delays.csv"), index=False)
print("wrote results/letter/per_stream.csv and delays.csv")
