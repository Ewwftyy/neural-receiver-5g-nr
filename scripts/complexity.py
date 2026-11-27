"""Parameters, FLOPs, and latency of trained receivers (one slot, batch size 1).

    python scripts/complexity.py --config configs/base.json --neural runs/neural/best.pt --hybrid runs/hybrid/best.pt

Reported per receiver:
  network_flops      FLOPs of the neural network (PyTorch FlopCounterMode)
  front_end_flops    FLOPs of the classical front end the receiver runs before its network
                     (CFO estimation and removal, LS estimation, interpolation, LMMSE
                     combining, max-log demapping), counted analytically because these are
                     elementwise operations that FlopCounterMode does not see. The hybrid
                     receiver uses all of it; the full neural receiver uses only the CFO steps.
  total_flops        network_flops + front_end_flops
  latency_ms_median  network only; front_end_latency_ms_median is measured separately
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import warnings

warnings.filterwarnings("ignore")

import torch
from torch.utils.flop_counter import FlopCounterMode

from _common import load_checkpoint, pick_device, set_seed

from nrx.classical import classical_features
from nrx.config import ScenarioConfig, load_config
from nrx.system import PUSCHSystem


def front_end_flops(system, full: bool) -> dict:
    """Real FLOPs of the classical front end for one slot (complex mult = 6, complex add = 2).
    full=False counts only the CFO estimation and removal used by both receivers."""
    T, F, R = system.num_ofdm_symbols, system.fft_size, system.cfg.num_rx_ant
    mask = system.pilot_mask
    n_pilot = int(mask.sum())
    n_re = T * F
    fft = 5 * F * math.log2(F)                     # radix-2 estimate for one F-point FFT
    parts = {
        "cfo_estimation": R * (n_pilot // 2) * (6 + 6 + 2),           # two divisions by pilots, conj-mult, sum
        "cfo_removal": R * T * (2 * fft) + R * n_re * 6,               # IFFT, phase rotation, FFT
    }
    if full:
        parts.update({
            "ls_estimation": R * n_pilot * 6,                          # y / pilot
            "interpolation": R * n_re * (2 * 6 + 2),                   # two weighted neighbours per RE
            "lmmse_combining": n_re * (R * (4 + 2 + 6 + 2 + 2) + 2 + 2),  # |h|^2/n, conj(h) y / n, sums, divide
            "maxlog_demapping": n_re * (16 * 3 + 4 * 2 * 7 + 4),       # 16 distances, 4 bits x 2 minima, scale
        })
    parts["total"] = sum(parts.values())
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--neural", default=None)
    parser.add_argument("--hybrid", default=None)
    parser.add_argument("--out", default="results/complexity.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(0)
    system = PUSCHSystem(cfg.system, device)
    batch = system.generate(1, torch.full((1,), 8.0), ScenarioConfig())
    report = {}
    for name, path in (("neural", args.neural), ("hybrid", args.hybrid)):
        if not path:
            continue
        model = load_checkpoint(path, system, device)
        feats = classical_features(system, batch.y, batch.no, model.cfo_compensation)
        params = sum(p.numel() for p in model.parameters())
        with FlopCounterMode(display=False) as counter:
            with torch.no_grad():
                model(batch.y, batch.no, feats)
        flops = counter.get_total_flops()
        times = []
        with torch.no_grad():
            for i in range(args.runs + 20):
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t = time.perf_counter()
                model(batch.y, batch.no, feats)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                if i >= 20:
                    times.append((time.perf_counter() - t) * 1e3)
        fe = front_end_flops(system, full=(name == "hybrid"))
        fe_times = []
        with torch.no_grad():
            for i in range(args.runs + 20):
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t = time.perf_counter()
                classical_features(system, batch.y, batch.no, model.cfo_compensation)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                if i >= 20:
                    fe_times.append((time.perf_counter() - t) * 1e3)
        report[name] = {"parameters": params, "network_flops": flops, "front_end_flops": fe["total"],
                        "front_end_breakdown": fe, "total_flops": flops + fe["total"],
                        "latency_ms_median": statistics.median(times),
                        "front_end_latency_ms_median": statistics.median(fe_times), "device": device}

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
