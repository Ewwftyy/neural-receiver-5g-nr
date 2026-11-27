"""In-range validation score of several trained receivers on one large, shared validation set.

    python val_bmd.py --models name=ckpt ... --out ../results/revision4/val_bmd.csv

The training script's validation uses 8 batches (512 slots). This uses --batches batches of 64
slots from the same training channel mix (frequency domain, as in training), with Eb/N0 spread
evenly over the training range and a fixed seed, so all receivers see the same slots. Reported:
BMD rate (higher is better). All receivers see the same slots, so their differences are paired. Also copies the best validation
score from each run's train_log.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch

from _common import load_checkpoint, pick_device, set_seed

from nrx.classical import classical_features, grid_llr_to_coded
from nrx.config import load_config
from nrx.metrics import bmd_rate
from nrx.system import PUSCHSystem


def log_best(ckpt_path):
    log = os.path.join(os.path.dirname(ckpt_path), "train_log.csv")
    if not os.path.exists(log):
        return float("nan")
    with open(log) as f:
        return max(float(r["val_bmd_rate"]) for r in csv.DictReader(f))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="../configs/base.json")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--batches", type=int, default=256)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    cfg = load_config(a.config)
    dev = pick_device(a.device)
    system = PUSCHSystem(cfg.system, dev)
    models = {}
    for spec in a.models:
        n, path = spec.split("=", 1)
        models[n] = (load_checkpoint(path, system, dev), path)
    set_seed(a.seed)
    lo, hi = cfg.train.ebno_db_range
    rates = {n: [] for n in models}
    for i in range(a.batches):
        ebno = torch.full((64,), lo + (hi - lo) * (i + 0.5) / a.batches)
        batch = system.generate(64, ebno, cfg.train_scenario)
        cache = {}
        for n, (m, _) in models.items():
            if m.cfo_compensation not in cache:
                cache[m.cfo_compensation] = classical_features(system, batch.y, batch.no, m.cfo_compensation)
            llr = grid_llr_to_coded(system, m(batch.y, batch.no, cache[m.cfo_compensation]).float())
            rates[n].append(bmd_rate(llr, batch.c))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["receiver", "bmd_rate", "train_log_best_val", "batches"])
        for n, (_, path) in models.items():
            r = np.array(rates[n])
            w.writerow([n, f"{r.mean():.6f}", f"{log_best(path):.5f}", len(r)])
            print(f"{n:>20s}  BMD {r.mean():.5f}   (train log best {log_best(path):.5f})")


if __name__ == "__main__":
    main()
