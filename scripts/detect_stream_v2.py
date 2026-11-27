"""Detector experiment v2: more streams, 20 repetitions, severity sweep (see results/detect_v2/PLAN.md).

    python detect_stream_v2.py --narrow ../runs/neural/best.pt --wide ../runs/neural_wide_ds/best.pt \
        --config ../configs/eval_seeds.json --outdir ../results/detect_v2

Same per-slot log format as detect_stream.py. Ground-truth labels are NOT written here;
analyze_detectors_v2.py derives them from the measured pass rates.
"""
from __future__ import annotations

import argparse
import csv
import os
import warnings

warnings.filterwarnings("ignore")

from _common import load_checkpoint, pick_device, set_seed
from detect_stream import FIELDS, at_ds, calibrate, op_point, run_slots

from nrx.config import load_config
from nrx.system import PUSCHSystem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../configs/eval_seeds.json")
    ap.add_argument("--narrow", required=True)
    ap.add_argument("--wide", required=True)
    ap.add_argument("--outdir", default="../results/detect_v2")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--slots", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--calib-blocks", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--domain", choices=["freq", "time"], default="freq",
                    help="time = waveform simulation with the NR cyclic prefix (nrx/time_channel.py)")
    ap.add_argument("--suite", choices=["main", "close", "long"], default="main",
                    help="close = extra streams where the neural receiver is only slightly better than LS")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(args.seed)
    system = PUSCHSystem(cfg.system, device)
    base = next(s for s in cfg.eval_scenarios if s.name == "delay_tdlC_100ns")
    base.domain = args.domain
    sc = {ds: at_ds(base, ds) for ds in (100, 500, 700, 1000, 1500, 2000)}
    models = {"narrow": load_checkpoint(args.narrow, system, device),
              "wide": load_checkpoint(args.wide, system, device)}
    os.makedirs(args.outdir, exist_ok=True)

    grid = [x / 2 for x in range(0, 29)]
    ops = {}
    calib_path = os.path.join(args.outdir, "calibration.csv" if args.suite == "main" else f"calibration_{args.suite}.csv")
    with open(calib_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "ebno_db", "neural_pass", "ls_pass"])
        for name, model in models.items():
            calib = calibrate(system, model, sc[100], grid, args.calib_blocks, args.batch)
            for e, pn, pl in calib:
                w.writerow([name, e, f"{pn:.4f}", f"{pl:.4f}"])
            ops[name] = op_point(calib)
            print(f"calibrated {name}: 90% pass at {ops[name]} dB", flush=True)

    # (stream id, model, (ds before, Eb/N0 before), (ds after, Eb/N0 after))
    streams = []
    for m in ("narrow", "wide"):
        streams.append((f"nochange_{m}", m, (100, ops[m]), (100, ops[m])))
        streams.append((f"snrdrop_{m}", m, (100, ops[m] + 2.0), (100, ops[m] - 1.0)))
    for e in (5.0, 6.0):
        streams.append((f"wide_2000ns_{e:g}dB", "wide", (100, e), (2000, e)))
    for e in (11.0, 12.0, 13.0):
        streams.append((f"narrow_2000ns_{e:g}dB", "narrow", (100, e), (2000, e)))
    streams.append(("narrow_1500ns_8dB", "narrow", (100, 8.0), (1500, 8.0)))
    streams.append(("narrow_1000ns_6dB", "narrow", (100, 6.0), (1000, 6.0)))
    streams.append(("narrow_2000ns_plus_drop", "narrow", (100, 13.0), (2000, 11.0)))

    if args.suite == "close":
        # adversarial negatives: small neural advantage, where a lenient alarm would misfire
        streams = [(f"narrow_{ds}ns_{e:g}dB", "narrow", (100, e), (ds, e))
                   for ds, e in ((500, 4.5), (500, 5.0), (700, 5.0), (700, 5.5))]
        streams.append(("nochange_wide_3.5dB", "wide", (100, 3.5), (100, 3.5)))
    if args.suite == "long":
        # long streams where the neural receiver is competent: estimates the in-range rate of
        # slots that LS decodes but the neural receiver does not (the false-alarm driver)
        streams = [("nochange_narrow", "narrow", (100, ops["narrow"]), (100, ops["narrow"])),
                   ("nochange_wide", "wide", (100, ops["wide"]), (100, ops["wide"])),
                   ("nochange_wide_3.5dB", "wide", (100, 3.5), (100, 3.5)),
                   ("snrdrop_wide", "wide", (100, ops["wide"] + 2.0), (100, ops["wide"] - 1.0)),
                   ("wide_2000ns_5dB", "wide", (100, 5.0), (2000, 5.0)),
                   ("wide_2000ns_6dB", "wide", (100, 6.0), (2000, 6.0))]
    out = os.path.join(args.outdir, {"main": "streams.csv", "close": "streams_close.csv",
                                     "long": "streams_long.csv"}[args.suite])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for rep in range(args.reps):
            for name, m, before, after in streams:
                slot = 0
                for phase, (ds, ebno) in enumerate((before, after)):
                    done = 0
                    while done < args.slots:
                        n = min(args.batch, args.slots - done)
                        cols = run_slots(system, models[m], sc[ds], ebno, n)
                        for i in range(n):
                            w.writerow([name, m, rep, slot, phase, -1, ebno, ds, int(cols[0][i]), int(cols[1][i]),
                                        int(cols[2][i]), f"{cols[3][i]:.5f}", f"{cols[4][i]:.3f}"])
                            slot += 1
                        done += n
            f.flush()
            print(f"rep {rep + 1}/{args.reps} done", flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
