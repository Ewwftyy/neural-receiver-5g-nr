"""Log a per-slot confidence score and a per-slot outcome for every receiver.

This is the first stage of the coverage-aware fallback study: before building a
hybrid that switches between the neural receiver and LMMSE, we need a number the
receiver can compute at run time that tells it whether to trust itself.

Five candidate scores are logged for every slot, all computed from quantities a
real receiver already has:

  mean_abs_llr    average |LLR| over the slot's coded bits. Cheapest. High means
                  the network is confident, which is not the same as being right.
  mean_entropy    average bit entropy from the same LLRs: the same idea on a
                  bounded 0-1 scale, dominated by the uncertain bits rather than
                  by a few very large LLRs.
  disagree_frontend   fraction of coded bits where the neural receiver's hard
                  decision differs from the classical LS+LMMSE front end's. Needs
                  no extra receiver, since the front end already runs to build the
                  network's input features.
  disagree_decoded    fraction of information bits where the neural receiver's
                  DECODED output differs from the practical LMMSE receiver's.
                  Stronger signal, but it requires running LMMSE in parallel, so
                  its cost must be reported honestly.
  mahalanobis     distance of the network's penultimate features from the
                  distribution they take on training-like data. The standard
                  out-of-distribution detector, and the only score that looks
                  inside the network.

Outcomes logged per slot: whether each receiver's transport block was decoded
correctly. The label the next stage needs is `neural_worse`, true when the neural
receiver fails on a slot that the practical LMMSE receiver decodes correctly.

    python score_slots.py --config ../configs/eval_coverage.json \
        --neural ../runs/neural_wide_ds/best.pt --hybrid ../runs/hybrid_wide_ds/best.pt \
        --out ../results/slot_scores.csv --slots 512
"""
from __future__ import annotations

import argparse
import csv
import os
import warnings

warnings.filterwarnings("ignore")

import torch

from _common import load_checkpoint, pick_device, set_seed

from nrx.classical import (classical_features, decode, empirical_channel_covariances,
                           grid_llr_to_coded)
from nrx.config import load_config
from nrx.system import PUSCHSystem
from evaluate import lmmse_receiver_from_covariances

FIELDS = ["scenario", "group", "ebno_db", "slot",
          "mean_abs_llr", "mean_entropy", "disagree_frontend", "disagree_decoded", "mahalanobis",
          "neural_ok", "hybrid_ok", "lmmse_practical_ok", "ls_ok", "neural_worse"]


def block_ok(b: torch.Tensor, b_hat: torch.Tensor) -> torch.Tensor:
    """[B, 1, bits] pair -> [B] bool: was the transport block decoded correctly?"""
    return ~(b != b_hat).any(dim=-1).squeeze(-1)


class PenultimateFeatures:
    """Captures the trunk's representation just before the output convolution,
    averaged over the resource grid, which gives one vector per slot."""

    def __init__(self, model):
        self.value = None
        self.handle = model.trunk.blocks.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.value = output.mean(dim=(2, 3)).detach().float()      # [B, width]

    def close(self):
        self.handle.remove()


@torch.no_grad()
def fit_feature_statistics(system, cfg, model, taps, device, batches: int, batch_size: int):
    """Mean and inverse covariance of the penultimate features on training-like data.

    The fallback rule must be built without ever looking at out-of-coverage data, so
    these statistics come from the training scenario only.
    """
    lo, hi = min(cfg.eval.ebno_db), max(cfg.eval.ebno_db)
    collected = []
    for _ in range(batches):
        ebno = torch.empty(batch_size).uniform_(lo, hi)
        batch = system.generate(batch_size, ebno, cfg.train_scenario)
        feats = classical_features(system, batch.y, batch.no, model.cfo_compensation)
        model(batch.y, batch.no, feats)
        collected.append(taps.value)
    x = torch.cat(collected)                                       # [N, width]
    mean = x.mean(dim=0, keepdim=True)
    centred = x - mean
    cov = centred.T @ centred / (x.shape[0] - 1)
    cov += 1e-3 * torch.eye(cov.shape[0], device=cov.device) * cov.diagonal().mean()
    return mean, torch.linalg.inv(cov)


def mahalanobis(x, mean, inv_cov):
    d = x - mean
    return torch.sqrt(torch.clamp((d @ inv_cov * d).sum(dim=1), min=0.0))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="../configs/eval_coverage.json")
    p.add_argument("--neural", required=True)
    p.add_argument("--hybrid", default=None)
    p.add_argument("--out", default="../results/slot_scores.csv")
    p.add_argument("--slots", type=int, default=512, help="slots per scenario and Eb/N0 point")
    p.add_argument("--fit-batches", type=int, default=8, help="batches used for the feature statistics")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(2027)
    system = PUSCHSystem(cfg.system, device)

    neural = load_checkpoint(args.neural, system, device)
    hybrid = load_checkpoint(args.hybrid, system, device) if args.hybrid else None
    taps = PenultimateFeatures(neural)

    # The realizable classical competitor: one fixed set of statistics from the
    # training mix, exactly as in the WCL paper.
    cov_t, cov_f = empirical_channel_covariances(system, cfg.train_scenario, cfo_compensation=True)
    lmmse_practical = lmmse_receiver_from_covariances(system, cov_t, cov_f)

    print("fitting penultimate-feature statistics on training-like data...")
    mean, inv_cov = fit_feature_statistics(system, cfg, neural, taps, device,
                                           args.fit_batches, cfg.eval.batch_size)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerow(FIELDS)

    B = cfg.eval.batch_size
    for scenario in cfg.eval_scenarios:
        group = scenario.name.split("_")[0]
        for ebno in cfg.eval.ebno_db:
            rows, done = [], 0
            while done < args.slots:
                batch = system.generate(B, torch.full((B,), float(ebno)), scenario)
                feats = classical_features(system, batch.y, batch.no, neural.cfo_compensation)

                llr_neural = grid_llr_to_coded(system, neural(batch.y, batch.no, feats).float())
                features = taps.value
                b_neural = decode(system, llr_neural)[0]
                llr_front = grid_llr_to_coded(system, feats["llr"].float())

                b_lmmse = lmmse_practical(feats["y"], batch.no)
                b_ls = system.rx_ls(feats["y"], batch.no)
                b_hybrid = (decode(system, grid_llr_to_coded(
                    system, hybrid(batch.y, batch.no,
                                   classical_features(system, batch.y, batch.no, hybrid.cfo_compensation)
                                   if hybrid.cfo_compensation != neural.cfo_compensation else feats).float()))[0]
                    if hybrid is not None else None)

                flat = llr_neural.reshape(B, -1)
                prob = torch.sigmoid(flat)
                entropy = -(prob * torch.log2(prob.clamp_min(1e-12))
                            + (1 - prob) * torch.log2((1 - prob).clamp_min(1e-12)))
                disagree_front = (torch.sign(flat) != torch.sign(llr_front.reshape(B, -1))).float().mean(dim=1)
                disagree_dec = (b_neural != b_lmmse).float().reshape(B, -1).mean(dim=1)

                ok_neural = block_ok(batch.b, b_neural)
                ok_lmmse = block_ok(batch.b, b_lmmse)
                ok_ls = block_ok(batch.b, b_ls)
                ok_hybrid = block_ok(batch.b, b_hybrid) if hybrid is not None else torch.zeros_like(ok_neural)
                maha = mahalanobis(features, mean, inv_cov)

                for i in range(min(B, args.slots - done)):
                    rows.append([scenario.name, group, ebno, done + i,
                                 f"{flat[i].abs().mean().item():.4f}",
                                 f"{entropy[i].mean().item():.4f}",
                                 f"{disagree_front[i].item():.4f}",
                                 f"{disagree_dec[i].item():.4f}",
                                 f"{maha[i].item():.3f}",
                                 int(ok_neural[i]), int(ok_hybrid[i]) if hybrid is not None else "",
                                 int(ok_lmmse[i]), int(ok_ls[i]),
                                 int((~ok_neural[i]) & ok_lmmse[i])])
                done += B

            with open(args.out, "a", newline="") as f:
                csv.writer(f).writerows(rows)
            worse = sum(r[-1] for r in rows) / len(rows)
            nf = 1 - sum(r[9] for r in rows) / len(rows)
            lf = 1 - sum(r[11] for r in rows) / len(rows)
            print(f"{scenario.name:>28s} | {ebno:5.1f} dB | neural BLER {nf:.3f}  "
                  f"LMMSE BLER {lf:.3f}  neural-worse slots {worse:.3f}")

    taps.close()
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
