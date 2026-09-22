"""Parameters, FLOPs, and latency of trained receivers (one slot, batch size 1).

    python scripts/complexity.py --config configs/base.json --neural runs/neural/best.pt --hybrid runs/hybrid/best.pt

Note: the hybrid's FLOPs/latency cover only its network; add the classical LS +
LMMSE front end it reuses when comparing end-to-end cost.
"""
from __future__ import annotations

import argparse
import json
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
        report[name] = {"parameters": params, "flops": flops,
                        "latency_ms_median": statistics.median(times), "device": device}

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
