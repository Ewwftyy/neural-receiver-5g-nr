"""Train a neural or hybrid receiver.

    python scripts/train.py --config configs/base.json --model hybrid --out runs/hybrid
    python scripts/train.py --config configs/base.json --model neural --out runs/neural

Outputs in --out: best.pt (best validation BMD rate), last.pt, train_log.csv, config.json
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import time
import warnings
from dataclasses import asdict

warnings.filterwarnings("ignore")

import torch

from _common import pick_device, set_seed

from nrx.classical import classical_features, grid_llr_to_coded
from nrx.config import load_config, save_config
from nrx.metrics import bce_loss, bmd_rate
from nrx.models import build_model
from nrx.system import PUSCHSystem


def make_validation_set(system, cfg):
    """Fixed validation batches spread evenly over the training Eb/N0 range."""
    set_seed(1042)  # fixed, independent of the training seed, so runs with different seeds are comparable
    lo, hi = cfg.train.ebno_db_range
    batches = []
    for i in range(cfg.train.val_batches):
        ebno = torch.full((cfg.train.batch_size,), lo + (hi - lo) * (i + 0.5) / cfg.train.val_batches)
        batch = system.generate(cfg.train.batch_size, ebno, cfg.train_scenario)
        feats = classical_features(system, batch.y, batch.no, cfg.model.cfo_compensation)
        batches.append((batch, feats))
    return batches


@torch.no_grad()
def validate(model, system, val_set):
    model.eval()
    rates, rates_classical = [], []
    for batch, feats in val_set:
        llr = grid_llr_to_coded(system, model(batch.y, batch.no, feats).float())
        rates.append(bmd_rate(llr, batch.c))
        rates_classical.append(bmd_rate(grid_llr_to_coded(system, feats["llr"]), batch.c))  # classical front end
    model.train()
    return sum(rates) / len(rates), sum(rates_classical) / len(rates_classical)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--model", choices=["neural", "hybrid"], default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--width", type=int, default=None, help="override model width")
    parser.add_argument("--dilations", type=str, default=None, help="override, e.g. 1,2,3,2,1,1")
    parser.add_argument("--seed", type=int, default=None, help="override the training seed (validation set stays fixed)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg.model.name = args.model
    if args.steps:
        cfg.train.steps = args.steps
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.width:
        cfg.model.width = args.width
    if args.dilations:
        cfg.model.dilations = tuple(int(d) for d in args.dilations.split(","))
    out = args.out or os.path.join("runs", cfg.model.name)
    os.makedirs(out, exist_ok=True)
    save_config(cfg, os.path.join(out, "config.json"))

    device = pick_device(args.device)
    set_seed(cfg.train.seed)
    system = PUSCHSystem(cfg.system, device)
    model = build_model(cfg.model.name, system, cfg.model.width, cfg.model.dilations,
                        cfg.model.cfo_compensation).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg.model.name} receiver | {n_params:,} parameters | device {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    warmup = max(1, cfg.train.steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.train.steps))))

    use_amp = cfg.train.amp and device.startswith("cuda")
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    val_set = make_validation_set(system, cfg)
    set_seed(cfg.train.seed)
    best = -float("inf")
    log_path = os.path.join(out, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "lr", "val_bmd_rate", "val_bmd_rate_classical", "elapsed_s"])

    lo, hi = cfg.train.ebno_db_range
    t0 = time.time()
    running = 0.0
    for step in range(1, cfg.train.steps + 1):
        ebno = lo + (hi - lo) * torch.rand(cfg.train.batch_size)
        batch = system.generate(cfg.train.batch_size, ebno, cfg.train_scenario)
        feats = classical_features(system, batch.y, batch.no, cfg.model.cfo_compensation)

        ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
        with ctx:
            llr_grid = model(batch.y, batch.no, feats)
        llr = grid_llr_to_coded(system, llr_grid.float())
        loss = bce_loss(llr, batch.c)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += loss.item()

        if step % cfg.train.val_every == 0 or step == cfg.train.steps:
            val_rate, val_classical = validate(model, system, val_set)
            n = cfg.train.val_every if step % cfg.train.val_every == 0 else step % cfg.train.val_every
            avg_loss = running / n
            running = 0.0
            elapsed = time.time() - t0
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{avg_loss:.5f}", f"{sched.get_last_lr()[0]:.2e}",
                                        f"{val_rate:.5f}", f"{val_classical:.5f}", f"{elapsed:.0f}"])
            print(f"step {step:6d} | loss {avg_loss:.4f} | val BMD rate {val_rate:.4f} "
                  f"(classical {val_classical:.4f}) | {elapsed/60:.1f} min")
            ckpt = {"state_dict": model.state_dict(), "model_name": cfg.model.name, "width": cfg.model.width,
                    "dilations": tuple(cfg.model.dilations),
                    "cfo_compensation": cfg.model.cfo_compensation, "step": step, "val_bmd_rate": val_rate,
                    "config": asdict(cfg)}
            torch.save(ckpt, os.path.join(out, "last.pt"))
            if val_rate > best:
                best = val_rate
                torch.save(ckpt, os.path.join(out, "best.pt"))


if __name__ == "__main__":
    main()
