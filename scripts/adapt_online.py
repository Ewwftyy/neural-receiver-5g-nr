"""Can a learned receiver repair itself in the field, using only its own CRC?

    python scripts/adapt_online.py --config ../configs/adapt_out_of_coverage.json \
        --checkpoint ../runs/neural/best.pt --mode crc --out ../results/adapt_crc.csv

The setting: a receiver trained on delay spreads of 30-300 ns is deployed on a
channel well outside that range. It has no labels, but every decoded transport
block comes with a CRC, so it knows which of its own outputs are almost
certainly correct. Those blocks can be re-encoded to recover the coded bits that
were transmitted, which are exactly the labels used in offline training. The
receiver can then fine-tune on itself.

The modes exist to bracket the result:

    none    frozen; the baseline the adaptation has to beat
    crc     fine-tune only on blocks whose CRC passed (the deployable scheme)
    all     fine-tune on every block, using its own decoded bits as labels,
            CRC ignored; shows what the CRC gate is buying
    oracle  fine-tune on the true transmitted bits; the upper bound that a
            perfectly labelled online scheme could reach

The hazard this is built to measure: CRC passes are not a random sample of the
channel. They concentrate on the easy slots, so the receiver trains on the part
of the distribution it had already mastered. The run therefore sweeps the delay
spread within the adaptation mixture, records the acceptance rate separately for
each value, and evaluates per value, so a gain confined to the easy end is
visible rather than hidden in an average. It also re-evaluates a reference
in-coverage scenario every round, to catch the receiver forgetting the
conditions it was trained for.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import warnings
from dataclasses import replace

warnings.filterwarnings("ignore")

import torch

from _common import load_checkpoint, pick_device, set_seed
from evaluate import lmmse_receiver_from_covariances

from nrx.classical import (classical_features, decode, empirical_channel_covariances,
                           grid_llr_to_coded)
from nrx.config import load_config
from nrx.metrics import bce_loss, count_errors
from nrx.system import PUSCHSystem

# One single NaN object, used as the "no delay-spread sweep" key. A fresh
# float("nan") would never match an existing dict key, because NaN compares
# unequal to itself and dict lookup falls back from identity to equality.
NO_DS = float("nan")

EVAL_FIELDS = ["mode", "round", "slots_adapted", "scenario", "delay_spread_ns", "receiver",
               "ebno_db", "bler", "ber", "block_errors", "blocks"]
DIAG_FIELDS = ["mode", "round", "slots_adapted", "delay_spread_ns", "steps", "slots_seen",
               "slots_used", "accept_rate", "label_ber_used", "label_bler_used",
               "decode_bler_used", "loss"]


def fixed_ds(scenario, ds_ns):
    """The scenario with its delay spread pinned to a single value."""
    s = copy.deepcopy(scenario)
    return replace(s, name=f"{scenario.name}_{int(ds_ns)}ns", delay_spread_ns=(float(ds_ns), float(ds_ns)))


def ds_label(ds) -> str:
    """"all" when the delay spread is not being swept."""
    return "all" if ds != ds else f"{int(ds)}ns"


def crc_pass(crc) -> torch.Tensor:
    """Sionna's transport block decoder returns a CRC status per block; shape
    varies with the number of layers, so flatten and require all of it."""
    flat = crc.reshape(crc.shape[0], -1)
    return (flat > 0.5).all(dim=-1)


@torch.no_grad()
def measure(model, system, scenario, ebno, blocks, batch_size):
    """BLER and BER of a model on one scenario at one Eb/N0."""
    model.eval()
    totals = [0, 0, 0, 0]
    done = 0
    while done < blocks:
        n = min(batch_size, blocks - done)
        batch = system.generate(n, torch.full((n,), float(ebno)), scenario)
        feats = classical_features(system, batch.y, batch.no, model.cfo_compensation)
        llr = grid_llr_to_coded(system, model(batch.y, batch.no, feats).float())
        b_hat = decode(system, llr)[0]
        for i, v in enumerate(count_errors(batch.b, b_hat)):
            totals[i] += v
        done += n
    return totals


@torch.no_grad()
def measure_classical(receiver, system, scenario, ebno, blocks, batch_size, cfo=True):
    totals = [0, 0, 0, 0]
    done = 0
    while done < blocks:
        n = min(batch_size, blocks - done)
        batch = system.generate(n, torch.full((n,), float(ebno)), scenario)
        y = classical_features(system, batch.y, batch.no, cfo)["y"] if cfo else batch.y
        b_hat = receiver(y, batch.no)
        for i, v in enumerate(count_errors(batch.b, b_hat)):
            totals[i] += v
        done += n
    return totals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True,
                   help="config whose system block matches the checkpoint; eval_scenarios[0] is the target")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", choices=["none", "crc", "all", "oracle"], default="crc")
    p.add_argument("--target", default=None, help="name of the target scenario (default: the first one)")
    p.add_argument("--reference", default=None,
                   help="name of an in-coverage scenario to re-check every round (forgetting test)")
    p.add_argument("--adapt-ds", default="1000,1500,2000",
                   help="delay spreads in ns making up the deployment mixture; adaptation draws one per step "
                        "and evaluation reports each separately. 'none' uses the target scenario as configured, "
                        "which is what a mixture over some other variable (speed, say) needs")
    p.add_argument("--ebno", type=float, default=8.0)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--steps-per-round", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--eval-blocks", type=int, default=1024, help="per delay spread, per round")
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--classical-blocks", type=int, default=4096,
                   help="blocks for the one-off classical reference measurement")
    p.add_argument("--out", default="../results/adapt.csv")
    p.add_argument("--diag-out", default=None, help="defaults to <out> with _diag before the extension")
    p.add_argument("--save", default=None, help="directory to write the adapted weights into")
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(args.seed)
    system = PUSCHSystem(cfg.system, device)
    model = load_checkpoint(args.checkpoint, system, device)

    by_name = {s.name: s for s in cfg.eval_scenarios}
    if not by_name:
        raise SystemExit("the config has no eval_scenarios")
    target = by_name[args.target] if args.target else cfg.eval_scenarios[0]
    reference = by_name[args.reference] if args.reference else None

    ds_arg = (args.adapt_ds or "").strip().lower()
    ds_list = [] if ds_arg in ("", "none") else [float(x) for x in args.adapt_ds.split(",")]
    adapt_scenarios = [fixed_ds(target, ds) for ds in ds_list] or [target]
    eval_targets = list(zip(ds_list, adapt_scenarios)) if ds_list else [(NO_DS, target)]
    rounds = 0 if args.mode == "none" else args.rounds

    print(f"checkpoint {args.checkpoint}")
    print(f"mode {args.mode} | target {target.name} | delay spreads {ds_list or 'as configured'} ns "
          f"| Eb/N0 {args.ebno} dB | device {device}")
    print(f"{rounds} rounds x {args.steps_per_round} steps x {args.batch_size} slots "
          f"= {rounds * args.steps_per_round * args.batch_size} slots of adaptation")

    diag_path = args.diag_out
    if diag_path is None:
        root, ext = os.path.splitext(args.out)
        diag_path = f"{root}_diag{ext}"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerow(EVAL_FIELDS)
    with open(diag_path, "w", newline="") as f:
        csv.writer(f).writerow(DIAG_FIELDS)

    def write_eval(rows):
        with open(args.out, "a", newline="") as f:
            csv.writer(f).writerows(rows)

    # ---------------------------------------------------- classical references, once
    set_seed(991)
    cov_t, cov_f = empirical_channel_covariances(system, cfg.train_scenario, cfo_compensation=True)
    refs = {"ls_lin_cfo": system.rx_ls,
            "lmmse_practical_cfo": lmmse_receiver_from_covariances(system, cov_t, cov_f)}
    rows = []
    for ds, scenario in eval_targets:
        for name, rx in refs.items():
            be, bits, ble, blocks = measure_classical(rx, system, scenario, args.ebno,
                                                      args.classical_blocks, args.eval_batch_size)
            rows.append([args.mode, -1, 0, scenario.name, ds, name, args.ebno,
                         ble / blocks, be / bits, ble, blocks])
            print(f"  reference {name:>20s} ds {ds:>7.0f} ns  BLER {ble / blocks:.4f}")
    write_eval(rows)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    slots_adapted = 0

    for rnd in range(rounds + 1):
        # ------------------------------------------------------------------ evaluate
        # Re-seeded every round, so every round and every mode sees the same
        # evaluation channels: differences are the model, not the draw.
        set_seed(777_000 + rnd)
        rows = []
        for ds, scenario in eval_targets:
            be, bits, ble, blocks = measure(model, system, scenario, args.ebno,
                                            args.eval_blocks, args.eval_batch_size)
            rows.append([args.mode, rnd, slots_adapted, scenario.name, ds, "adapted",
                         args.ebno, ble / blocks, be / bits, ble, blocks])
        if reference is not None:
            be, bits, ble, blocks = measure(model, system, reference, args.ebno,
                                            args.eval_blocks, args.eval_batch_size)
            rows.append([args.mode, rnd, slots_adapted, reference.name, "reference", "adapted",
                         args.ebno, ble / blocks, be / bits, ble, blocks])
        write_eval(rows)
        shown = "  ".join(f"{(r[4] if isinstance(r[4], str) else ds_label(r[4]))}={r[7]:.4f}" for r in rows)
        print(f"round {rnd:>3d} | {slots_adapted:>7d} slots adapted | BLER {shown}")

        if rnd == rounds:
            break

        # -------------------------------------------------------------------- adapt
        set_seed(10_000 + 1_000 * rnd)
        model.train()
        def fresh():
            return {"steps": 0, "seen": 0, "used": 0, "label_bit_err": 0, "label_bits": 0,
                    "label_blk_err": 0, "decode_blk_err": 0, "loss": 0.0}

        per_ds = {ds: fresh() for ds in ds_list} or {NO_DS: fresh()}
        for _ in range(args.steps_per_round):
            idx = random.randrange(len(adapt_scenarios))
            scenario = adapt_scenarios[idx]
            ds_key = ds_list[idx] if ds_list else NO_DS
            bs = args.batch_size
            batch = system.generate(bs, torch.full((bs,), float(args.ebno)), scenario)
            feats = classical_features(system, batch.y, batch.no, model.cfo_compensation)
            llr = grid_llr_to_coded(system, model(batch.y, batch.no, feats).float())

            with torch.no_grad():
                b_hat, crc = decode(system, llr.detach())
                if args.mode == "oracle":
                    labels = batch.c
                    keep = torch.ones(bs, dtype=torch.bool, device=llr.device)
                else:
                    labels = system.tx._tb_encoder(b_hat)
                    keep = crc_pass(crc) if args.mode == "crc" else \
                        torch.ones(bs, dtype=torch.bool, device=llr.device)
                # Diagnostic. Two distinct quantities, previously conflated into one:
                #   label_*  : how wrong the LABELS trained on actually are, measured
                #              against the true transmitted coded bits. Zero by
                #              construction in oracle mode, ~0 in crc mode (only the
                #              CRC false-pass rate), and equal to the decoder's own
                #              error rate in all mode.
                #   decode_* : how wrong the decoder was on those same slots. This is
                #              what the old label_* columns were really reporting.
                used_labels = labels[keep]
                used_true_c = batch.c[keep]
                if used_labels.numel():
                    bit_err, bits_n, blk_err, _ = count_errors(used_true_c, used_labels)
                    _, _, dec_blk_err, _ = count_errors(batch.b[keep], b_hat[keep])
                else:
                    bit_err = bits_n = blk_err = dec_blk_err = 0

            stats = per_ds[ds_key]
            stats["steps"] += 1
            stats["seen"] += bs
            stats["used"] += int(keep.sum().item())
            stats["label_bit_err"] += bit_err
            stats["label_bits"] += bits_n
            stats["label_blk_err"] += blk_err
            stats["decode_blk_err"] += dec_blk_err

            if int(keep.sum().item()) == 0:
                continue
            loss = bce_loss(llr[keep], labels[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            stats["loss"] += float(loss.item())
            slots_adapted += int(keep.sum().item())

        with open(diag_path, "a", newline="") as f:
            w = csv.writer(f)
            for ds, s in per_ds.items():
                if s["steps"] == 0:
                    continue
                w.writerow([args.mode, rnd, slots_adapted, ds, s["steps"], s["seen"], s["used"],
                            s["used"] / s["seen"],
                            s["label_bit_err"] / s["label_bits"] if s["label_bits"] else float("nan"),
                            s["label_blk_err"] / s["used"] if s["used"] else float("nan"),
                            s["decode_blk_err"] / s["used"] if s["used"] else float("nan"),
                            s["loss"] / s["steps"]])
        acc = "  ".join(f"{ds_label(ds)}={s['used'] / s['seen']:.3f}" for ds, s in per_ds.items() if s["steps"])
        bad = "  ".join(f"{ds_label(ds)}={s['label_blk_err'] / s['used']:.4f}"
                        for ds, s in per_ds.items() if s["used"])
        print(f"          accepted {acc} | wrong labels among those used {bad}")

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        ckpt["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
        ckpt["adapted"] = {"mode": args.mode, "slots": slots_adapted, "ebno_db": args.ebno,
                           "delay_spread_ns": ds_list, "lr": args.lr}
        path = os.path.join(args.save, f"adapted_{args.mode}.pt")
        torch.save(ckpt, path)
        print("wrote", path)

    print("wrote", args.out)
    print("wrote", diag_path)


if __name__ == "__main__":
    main()
