"""Slot streams with a known change point, for testing out-of-range detectors.

    python detect_stream.py --narrow ../runs/neural/best.pt --wide ../runs/neural_wide_ds/best.pt \
        --config ../configs/eval_seeds.json --outdir ../results/detect

For every slot it logs whether the neural receiver and the LS fallback decoded the
block, the true Eb/N0, the neural CRC flag, how often the two receivers disagree on
the decoded bits, and the mean |LLR| of the neural receiver. Detectors are then
evaluated offline on these logs by analyze_detectors.py, so one run serves every
detector and threshold.

Ground truth: the neural receiver is "lost" after the change only in the stream where
it does worse than the LS fallback on the new channel (narrow model, 100 -> 2000 ns).
An SNR drop, or a harder channel that the neural receiver still handles better than
LS, must not raise an alarm.

Calibration: each model's in-range BLER vs Eb/N0 (TDL-C, 100 ns) is measured first and
saved, so detectors can compare the observed pass rate with what that Eb/N0 predicts.

Limitation: slots are independent channel draws (block fading); real channels are
correlated from slot to slot. Block correctness is judged against the true bits, which
matches the CRC except for the ~1 in 65,000 errors a 16-bit CRC misses; the CRC flag is
logged too so the two can be compared.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import warnings
from dataclasses import replace

warnings.filterwarnings("ignore")

import numpy as np
import torch

from _common import load_checkpoint, pick_device, set_seed

from nrx.classical import classical_features, decode, grid_llr_to_coded
from nrx.config import load_config
from nrx.system import PUSCHSystem

FIELDS = ["stream", "model", "rep", "slot", "after_change", "lost_truth", "ebno_db", "delay_spread_ns",
          "neural_ok", "neural_crc", "ls_ok", "bit_disagree", "mean_abs_llr"]


def at_ds(scenario, ds):
    s = copy.deepcopy(scenario)
    return replace(s, name=f"tdlC_{int(ds)}ns", delay_spread_ns=(float(ds), float(ds)))


@torch.no_grad()
def run_slots(system, model, scenario, ebno, n):
    batch = system.generate(n, torch.full((n,), float(ebno)), scenario)
    feats = classical_features(system, batch.y, batch.no, model.cfo_compensation)
    llr = grid_llr_to_coded(system, model(batch.y, batch.no, feats).float())
    b_n, crc = decode(system, llr)
    ls_feats = feats if model.cfo_compensation else classical_features(system, batch.y, batch.no, True)
    b_ls = system.rx_ls(ls_feats["y"], batch.no)
    b = batch.b
    neural_ok = ~(b != b_n).reshape(n, -1).any(-1)
    ls_ok = ~(b != b_ls).reshape(n, -1).any(-1)
    crc_ok = (crc.reshape(n, -1) > 0.5).all(-1)
    disagree = (b_n != b_ls).reshape(n, -1).float().mean(-1)
    mabs = llr.abs().reshape(n, -1).mean(-1)
    return [t.cpu().numpy() for t in (neural_ok, crc_ok, ls_ok, disagree, mabs)]


def calibrate(system, model, scenario, grid, blocks, batch):
    rows = []
    for e in grid:
        ok_n = ok_l = done = 0
        while done < blocks:
            m = min(batch, blocks - done)
            n_ok, _, l_ok, _, _ = run_slots(system, model, scenario, e, m)
            ok_n += int(n_ok.sum()); ok_l += int(l_ok.sum()); done += m
        rows.append((e, ok_n / blocks, ok_l / blocks))
    return rows


def op_point(calib, target_pass=0.9):
    """Lowest Eb/N0 on the grid where the neural pass rate reaches the target."""
    for e, p, _ in calib:
        if p >= target_pass:
            return e
    return calib[-1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../configs/eval_seeds.json")
    ap.add_argument("--narrow", required=True, help="checkpoint trained on 30-300 ns")
    ap.add_argument("--wide", required=True, help="checkpoint trained on 30-1000 ns")
    ap.add_argument("--outdir", default="../results/detect")
    ap.add_argument("--reps", type=int, default=10, help="independent repetitions of every stream")
    ap.add_argument("--slots", type=int, default=2000, help="slots before and after the change")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--calib-blocks", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(args.seed)
    system = PUSCHSystem(cfg.system, device)
    base = next(s for s in cfg.eval_scenarios if s.name == "delay_tdlC_100ns")
    s100, s2000 = at_ds(base, 100), at_ds(base, 2000)
    models = {"narrow": load_checkpoint(args.narrow, system, device),
              "wide": load_checkpoint(args.wide, system, device)}
    os.makedirs(args.outdir, exist_ok=True)

    # 1. calibration: in-range pass rate vs Eb/N0
    grid = [x / 2 for x in range(0, 29)]  # 0 to 14 dB
    ops = {}
    with open(os.path.join(args.outdir, "calibration.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "ebno_db", "neural_pass", "ls_pass"])
        for name, model in models.items():
            calib = calibrate(system, model, s100, grid, args.calib_blocks, args.batch)
            for e, pn, pl in calib:
                w.writerow([name, e, f"{pn:.4f}", f"{pl:.4f}"])
            ops[name] = op_point(calib)
            print(f"calibrated {name}: 90% pass at {ops[name]} dB")

    # 2. streams: (name, model, before (scenario, Eb/N0), after (scenario, Eb/N0), lost after change?)
    streams = []
    for m in ("narrow", "wide"):
        op = ops[m]
        streams.append(("nochange", m, (s100, op), (s100, op), False))
        streams.append(("snr_drop", m, (s100, op + 2.0), (s100, op - 1.0), False))
    streams.append(("lost", "narrow", (s100, 11.0), (s2000, 11.0), True))
    streams.append(("harder_but_fine", "wide", (s100, 5.0), (s2000, 5.0), False))

    out = os.path.join(args.outdir, "streams.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for rep in range(args.reps):
            for name, m, before, after, lost in streams:
                slot = 0
                for phase, (scen, ebno) in enumerate((before, after)):
                    done = 0
                    while done < args.slots:
                        n = min(args.batch, args.slots - done)
                        cols = run_slots(system, models[m], scen, ebno, n)
                        for i in range(n):
                            w.writerow([name, m, rep, slot, phase, int(lost and phase == 1), ebno,
                                        int(scen.delay_spread_ns[0]), int(cols[0][i]), int(cols[1][i]),
                                        int(cols[2][i]), f"{cols[3][i]:.5f}", f"{cols[4][i]:.3f}"])
                            slot += 1
                        done += n
            f.flush()
            print(f"rep {rep + 1}/{args.reps} done")
    print("wrote", out)


if __name__ == "__main__":
    main()
