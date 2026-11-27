"""Detector robustness test v3 (plan: results/detect_v3/PLAN.md).

    python detect_stream_v3.py --suite sanity   --outdir ../results/detect_v3
    python detect_stream_v3.py --suite corr_main --outdir ../results/detect_v3 --reps 20
    (suites: sanity, corr_main, corr_close, mismatch, corr_long)

New in v3: time-correlated channels (corr_channel.CorrelatedTDL), two new kinds of mismatch
(Doppler far beyond training, and a pilot-layout change from 2 to 1 DMRS symbols with the
same trained weights), and a second fallback receiver (practical LMMSE, statistics from the
training channel mix) logged on every slot next to LS.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import sys
import warnings
from dataclasses import replace

warnings.filterwarnings("ignore")

import numpy as np
import torch

from _common import load_checkpoint, pick_device, set_seed
from corr_channel import CorrelatedTDL, jakes_correlation, slot_correlation
from evaluate import lmmse_receiver_from_covariances

from nrx.classical import classical_features, decode, empirical_channel_covariances, grid_llr_to_coded
from nrx.config import load_config
from nrx.system import PUSCHSystem

FIELDS = ["stream", "model", "rep", "slot", "after_change", "lost_truth", "ebno_db", "delay_spread_ns",
          "speed_mps", "dmrs", "neural_ok", "neural_crc", "ls_ok", "lmmse_ok", "bit_disagree", "mean_abs_llr"]

CKPT = {"narrow": "../runs/neural/best.pt", "wide": "../runs/neural_wide_ds/best.pt",
        "matched1": "../runs/neural_1dmrs/best.pt"}


def scen(base, ds, speed):
    s = copy.deepcopy(base)
    return replace(s, name=f"tdlC_{int(ds)}ns_{int(speed)}mps", delay_spread_ns=(float(ds), float(ds)),
                   speed_mps=(float(speed), float(speed)))


@torch.no_grad()
def run_batch(system, model, lmmse, batch):
    n = batch.y.shape[0]
    feats = classical_features(system, batch.y, batch.no, True)
    mfeats = feats if model.cfo_compensation else classical_features(system, batch.y, batch.no, False)
    llr = grid_llr_to_coded(system, model(batch.y, batch.no, mfeats).float())
    b_n, crc = decode(system, llr)
    b_ls = system.rx_ls(feats["y"], batch.no)
    b_lm = lmmse(feats["y"], batch.no)
    b = batch.b
    ok = lambda bh: ~(b != bh).reshape(n, -1).any(-1)
    return [t.cpu().numpy() for t in (ok(b_n), (crc.reshape(n, -1) > 0.5).all(-1), ok(b_ls), ok(b_lm),
                                       (b_n != b_ls).reshape(n, -1).float().mean(-1),
                                       llr.abs().reshape(n, -1).mean(-1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../configs/eval_seeds.json")
    ap.add_argument("--suite", required=True, choices=["sanity", "corr_main", "corr_close", "mismatch", "corr_long"])
    ap.add_argument("--outdir", default="../results/detect_v3")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--slots", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=3001)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    systems = {2: PUSCHSystem(cfg.system, device),
               1: PUSCHSystem(replace(cfg.system, dmrs_additional_position=0), device)}
    lmmse = {}
    for k, s in systems.items():
        cov_t, cov_f = empirical_channel_covariances(s, cfg.train_scenario, cfo_compensation=True)
        lmmse[k] = lmmse_receiver_from_covariances(s, cov_t, cov_f)
    models = {}

    def model(name, dm):
        if (name, dm) not in models:
            models[(name, dm)] = load_checkpoint(CKPT[name], systems[dm], device)
        return models[(name, dm)]

    base = next(s for s in cfg.eval_scenarios if s.name == "delay_tdlC_100ns")

    # ------------------------------------------------------------ sanity
    if args.suite == "sanity":
        sysm, m = systems[2], model("narrow", 2)
        sc = scen(base, 300, 3)
        ebno, users, per_user = 3.0, 40, 100
        res = {}
        hs_ind, hs_cor = [], []
        for mode in ("independent", "correlated"):
            tot = np.zeros(2); n = 0
            for u in range(users):
                if mode == "independent":
                    batch = sysm.generate(per_user, torch.full((per_user,), ebno), sc)
                else:
                    gen = CorrelatedTDL(sysm, sc); gen.draw(per_user); batch = gen.next_batch(per_user, ebno)
                (hs_ind if mode == "independent" else hs_cor).append(batch.h[:, 0, :, 0, 0])
                cols = run_batch(sysm, m, lmmse[2], batch)
                tot += [cols[0].sum(), cols[2].sum()]; n += per_user
            res[mode] = tot / n
        rho_ind, rho_cor = slot_correlation(hs_ind), slot_correlation(hs_cor)
        se = [math.sqrt(p * (1 - p) / n) for p in res["independent"]]
        # correlated slots are not independent: allow for an effective sample size ~20x smaller
        tol = [4 * math.sqrt(2) * s * math.sqrt(20) + 0.005 for s in se]
        rho_theory = jakes_correlation(3.0, cfg.system.carrier_frequency, 14 * float(sysm.rg.ofdm_symbol_duration))
        ok = (all(abs(res["correlated"][i] - res["independent"][i]) <= tol[i] for i in range(2))
              and rho_ind < 0.1 and abs(rho_cor - rho_theory) < 0.05)
        with open(os.path.join(args.outdir, "sanity.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["channel", "neural_pass", "ls_pass", "slot_to_slot_correlation"])
            w.writerow(["independent", f"{res['independent'][0]:.4f}", f"{res['independent'][1]:.4f}", f"{rho_ind:.3f}"])
            w.writerow(["correlated", f"{res['correlated'][0]:.4f}", f"{res['correlated'][1]:.4f}", f"{rho_cor:.3f}"])
            w.writerow(["theory (Jakes, 3 m/s, one slot apart)", "", "", f"{rho_theory:.3f}"])
            w.writerow(["check_passed", "yes" if ok else "NO", "", ""])
        print(f"sanity: independent {res['independent']}, correlated {res['correlated']}, "
              f"slot correlation {rho_ind:.3f} vs {rho_cor:.3f} (theory {rho_theory:.3f}) -> {'PASS' if ok else 'FAIL'}", flush=True)
        sys.exit(0 if ok else 2)

    # ------------------------------------------------------------ streams
    # a phase = (model, dmrs symbols, delay spread ns, speed m/s, Eb/N0 dB)
    op = 3.0
    if args.suite in ("corr_main", "corr_close", "corr_long"):
        S = {
            "nochange_narrow": [("narrow", 2, 100, 3, op), ("narrow", 2, 100, 3, op)],
            "nochange_wide": [("wide", 2, 100, 3, op), ("wide", 2, 100, 3, op)],
            "snrdrop_narrow": [("narrow", 2, 100, 3, op + 2), ("narrow", 2, 100, 3, op - 1)],
            "snrdrop_wide": [("wide", 2, 100, 3, op + 2), ("wide", 2, 100, 3, op - 1)],
            "wide_2000ns_5dB": [("wide", 2, 100, 3, 5.0), ("wide", 2, 2000, 3, 5.0)],
            "wide_2000ns_6dB": [("wide", 2, 100, 3, 6.0), ("wide", 2, 2000, 3, 6.0)],
            "narrow_2000ns_11dB": [("narrow", 2, 100, 3, 11.0), ("narrow", 2, 2000, 3, 11.0)],
            "narrow_2000ns_12dB": [("narrow", 2, 100, 3, 12.0), ("narrow", 2, 2000, 3, 12.0)],
            "narrow_2000ns_13dB": [("narrow", 2, 100, 3, 13.0), ("narrow", 2, 2000, 3, 13.0)],
            "narrow_1500ns_8dB": [("narrow", 2, 100, 3, 8.0), ("narrow", 2, 1500, 3, 8.0)],
            "narrow_1000ns_6dB": [("narrow", 2, 100, 3, 6.0), ("narrow", 2, 1000, 3, 6.0)],
            "narrow_2000ns_plus_drop": [("narrow", 2, 100, 3, 13.0), ("narrow", 2, 2000, 3, 11.0)],
        }
        if args.suite == "corr_close":
            S = {f"narrow_{ds}ns_{e:g}dB": [("narrow", 2, 100, 3, e), ("narrow", 2, ds, 3, e)]
                 for ds, e in ((500, 4.5), (500, 5.0), (700, 5.0), (700, 5.5))}
            S["nochange_wide_3.5dB"] = [("wide", 2, 100, 3, 3.5), ("wide", 2, 100, 3, 3.5)]
        if args.suite == "corr_long":
            S = {k: S[k] for k in ("nochange_narrow", "nochange_wide", "snrdrop_wide", "wide_2000ns_5dB", "wide_2000ns_6dB")}
            S["nochange_wide_3.5dB"] = [("wide", 2, 100, 3, 3.5), ("wide", 2, 100, 3, 3.5)]
    else:  # mismatch
        S = {}
        for e in (4.0, 6.0):
            for m in ("narrow", "wide"):
                S[f"{m}_speed_150mps_{e:g}dB"] = [(m, 2, 100, 3, e), (m, 2, 100, 150, e)]
            S[f"narrow_speed_100mps_{e:g}dB"] = [("narrow", 2, 100, 3, e), ("narrow", 2, 100, 100, e)]
        for e in (3.5, 5.0):
            for m in ("narrow", "wide"):
                S[f"{m}_pilots_2to1_{e:g}dB"] = [(m, 2, 100, 3, e), (m, 1, 100, 3, e)]
            # control: the base station also switches to the receiver trained for 1 DMRS
            S[f"matched_pilots_2to1_{e:g}dB"] = [("narrow", 2, 100, 3, e), ("matched1", 1, 100, 3, e)]
        S["narrow_pilots_2to1_30mps_8dB"] = [("narrow", 2, 100, 3, 8.0), ("narrow", 1, 100, 30, 8.0)]

    out = os.path.join(args.outdir, f"streams_{args.suite}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for rep in range(args.reps):
            for name, phases in S.items():
                slot = 0
                for phase, (mname, dm, ds, speed, ebno) in enumerate(phases):
                    sysm, m = systems[dm], model(mname, dm)
                    gen = CorrelatedTDL(sysm, scen(base, ds, speed))
                    gen.draw(args.slots)
                    done = 0
                    while done < args.slots:
                        n = min(args.batch, args.slots - done)
                        cols = run_batch(sysm, m, lmmse[dm], gen.next_batch(n, ebno))
                        for i in range(n):
                            w.writerow([name, phases[0][0], rep, slot, phase, -1, ebno, ds, speed, dm,
                                        int(cols[0][i]), int(cols[1][i]), int(cols[2][i]), int(cols[3][i]),
                                        f"{cols[4][i]:.5f}", f"{cols[5][i]:.3f}"])
                            slot += 1
                        done += n
            f.flush()
            print(f"{args.suite}: rep {rep + 1}/{args.reps} done", flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
