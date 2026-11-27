"""Check the time-domain channel and measure how much interference echoes beyond the CP cause.

    python check_time_domain.py --out ../results/revision/td_check.csv --figdir ../figures/revision

1. Verification: with a 1 ns delay spread every echo is inside the CP, so the waveform
   simulation must reproduce the frequency-domain model y = h x. The script stops with an
   error if the residual is not at least 60 dB below the signal.
2. For TDL-A/B/C/D and delay spreads 30-2000 ns, it reports the signal-to-interference ratio
   (SIR) caused by the CP being too short: power of h x divided by the power of y - h x, with
   no noise. Low SIR means the frequency-domain model is optimistic at that delay spread.
   Both neighbour settings are reported: back-to-back data slots and idle neighbours.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import warnings

warnings.filterwarnings("ignore")

import torch

from _common import pick_device, set_seed

from nrx.config import SystemConfig
from nrx.system import PUSCHSystem
from nrx.time_channel import TimeDomainTDL, nr_cp_lengths

DS_NS = [1, 30, 100, 300, 600, 1000, 1500, 2000]
MODELS = ["A", "B", "C", "D"]


@torch.no_grad()
def sir_db(system, td, ds_ns, batches, batch_size):
    sig = err = 0.0
    for _ in range(batches):
        b = system.binary_source([batch_size, 1, system.tb_size])
        c = system.tx._tb_encoder(b)
        x = system.tx._resource_grid_mapper(system.tx._layer_mapper(system.tx._mapper(c)))
        y, h = td(x, ds_ns * 1e-9)
        hx = h[:, :, :, 0, 0] * x[:, :, 0][:, :, None]
        sig += float(hx.abs().square().sum())
        err += float((y - hx).abs().square().sum())
    return 10 * math.log10(sig / max(err, 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/revision/td_check.csv")
    ap.add_argument("--figdir", default="../figures/revision")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    set_seed(7)
    system = PUSCHSystem(SystemConfig(), device)
    cp = nr_cp_lengths(512)
    print(f"NR CP at 15.36 MHz: {cp[0]} samples (symbol 0) = {cp[0] / 15.36:.2f} us, "
          f"{cp[1]} samples = {cp[1] / 15.36:.2f} us; simulator's frequency-domain grid assumed "
          f"{system.cp_length} samples at {system.fft_size * 30} kHz = "
          f"{system.cp_length / (system.fft_size * 30e3) * 1e6:.2f} us", flush=True)

    rows = []
    for neighbour in (True, False):
        for m in MODELS:
            td = TimeDomainTDL(system, m, (3.0, 3.0), neighbour_data=neighbour)
            for ds in DS_NS:
                v = sir_db(system, td, ds, args.batches, args.batch_size)
                rows.append((m, ds, "data" if neighbour else "idle", v))
                print(f"TDL-{m} {ds:5d} ns neighbours={'data' if neighbour else 'idle'}: SIR {v:6.1f} dB", flush=True)

    worst_inside = min(v for m, ds, n, v in rows if ds == 1)
    if worst_inside < 60.0:
        raise SystemExit(f"VERIFICATION FAILED: residual only {worst_inside:.1f} dB below signal at 1 ns")
    print(f"verification passed: residual >= {worst_inside:.1f} dB below the signal when echoes fit in the CP")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tdl_model", "delay_spread_ns", "neighbour_slots", "sir_db"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.2f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    styles = {"A": "-o", "B": "-s", "C": "-^", "D": "-d"}
    for m in MODELS:
        pts = [(ds, v) for mm, ds, n, v in rows if mm == m and n == "data" and ds > 1]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], styles[m], ms=4, label=f"TDL-{m}")
    ax.set_xscale("log")
    ax.set_xlabel("RMS delay spread (ns)")
    ax.set_ylabel("signal-to-interference ratio (dB)")
    ax.set_title("Interference from echoes beyond the NR cyclic prefix (no noise)")
    ax.axvspan(30, 300, color="0.9", zorder=0, label="narrow training range")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(args.figdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"td_sir.{ext}"), dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
