"""Channel-estimation diagnostics: how accurate is each estimate, and does accuracy match BLER?

    python diag_estimation.py --config ../configs/eval_rev3_diag_1dmrs.json --scenario diag_onedmrs_30mps_clean \
        --domain time --out ../results/revision3/diag/onedmrs_30mps.csv

Use on scenarios WITHOUT hardware impairments (no CFO stage is applied, so the true channel is
the reference). For each Eb/N0 it reports, for practical (training-mix) and genie (scenario)
statistics:
  nmse_db  normalized mean squared error of the channel estimate, 10 log10(E|h_hat-h|^2 / E|h|^2)
  bler     block error rate when decoding with that estimate
for three estimates: pilot-only LMMSE, one decision-directed round, and the oracle re-estimate
from the true transmitted grid (genie statistics only). LS is included as a reference.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import warnings

warnings.filterwarnings("ignore")

import torch

from _common import pick_device, set_seed

from nrx.classical import decode, demap_grid, empirical_channel_covariances, grid_llr_to_coded, lmmse_simo_grid
from nrx.config import load_config
from nrx.dd import DecisionDirectedRx
from nrx.system import PUSCHSystem


def nmse_db(h_hat, h):
    h_hat = h_hat.to(h.dtype)
    return float((h_hat - h).abs().square().sum() / h.abs().square().sum())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--domain", choices=["freq", "time"], default="time")
    ap.add_argument("--ebno", type=float, nargs="+", default=[4.0, 6.0, 8.0, 10.0, 12.0])
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(args.seed)
    system = PUSCHSystem(cfg.system, device)
    scen = next(s for s in cfg.eval_scenarios if s.name == args.scenario)
    scen = copy.deepcopy(scen)
    scen.domain = args.domain
    train = copy.deepcopy(cfg.train_scenario)
    train.domain = args.domain

    stats = {"practical": empirical_channel_covariances(system, train, cfo_compensation=False),
             "genie": empirical_channel_covariances(system, scen, cfo_compensation=False)}
    rx = {k: DecisionDirectedRx(system, *v) for k, v in stats.items()}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "domain", "ebno_db", "statistics", "estimate", "nmse_db", "bler", "blocks"])
        for e in args.ebno:
            acc = {}
            for _ in range(args.batches):
                batch = system.generate(args.batch_size, torch.full((args.batch_size,), float(e)), scen)
                h = batch.h

                def account(key, h_hat, err_var):
                    x_hat, no_eff = lmmse_simo_grid(batch.y, batch.no, h_hat, err_var)
                    b_hat, _ = decode(system, grid_llr_to_coded(system, demap_grid(system, x_hat, no_eff)))
                    errs = int((b_hat != batch.b).reshape(args.batch_size, -1).any(-1).sum())
                    num = float((h_hat.to(h.dtype) - h).abs().square().sum())
                    den = float(h.abs().square().sum())
                    a = acc.setdefault(key, [0.0, 0.0, 0, 0])
                    a[0] += num; a[1] += den; a[2] += errs; a[3] += args.batch_size

                h_ls, ev_ls = system.ls_estimator(batch.y, batch.no)
                account(("-", "ls"), h_ls, ev_ls)
                for k, r in rx.items():
                    h0, ev0 = r.est(batch.y, batch.no)
                    account((k, "pilot_lmmse"), h0, ev0)
                    x_ref = r._modulate(r._decode_with(batch.y, batch.no, h0, ev0)[0])
                    h1, ev1 = r._reestimate(batch.y, batch.no, x_ref)
                    account((k, "dd_round1"), h1, ev1)
                    if k == "genie":
                        h2, ev2 = r._reestimate(batch.y, batch.no, batch.x[:, 0, 0])
                        account((k, "dd_oracle"), h2, ev2)
                h_perf = batch.h
                account(("-", "true_channel"), h_perf, torch.zeros(1, device=device))
            for (k, name), (num, den, errs, n) in acc.items():
                w.writerow([args.scenario, args.domain, e, k, name, f"{10 * math.log10(max(num / den, 1e-12)):.2f}",
                            f"{errs / n:.4f}", n])
            f.flush()
            print(f"{args.scenario} Eb/N0 {e:5.1f} | " + "  ".join(
                f"{k}/{n}: nmse {10 * math.log10(max(v[0] / v[1], 1e-12)):6.1f} dB bler {v[2] / v[3]:.3f}"
                for (k, n), v in acc.items()), flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
