"""Generate matched training and evaluation configs for a DMRS-overhead sweep.

The pilot-overhead study needs one trained receiver and one evaluation per DMRS
density, under channel conditions and an Eb/N0 grid that are *identical* across
densities. The existing 1-DMRS and 2-DMRS configs in configs/ are not matched
(different impairments, different Eb/N0 grids, different training budgets), so
this script regenerates all of them from one template.

    python scripts/make_dmrs_configs.py --base-config ../configs/base.json --outdir ../configs

Writes, for each DMRS symbol count N in {1,2,3,4}:
    configs/dmrs<N>_train.json       training config (the only difference is DMRS density)
    configs/dmrs<N>_eval.json        evaluation, residual CFO present
    configs/dmrs<N>_eval_nocfo.json  evaluation, no CFO

With single-symbol DMRS (dmrs_length = 1) and config type 1, the number of DMRS
symbols in the slot is dmrs_additional_position + 1, and because
num_cdm_groups_without_data = 2 a DMRS symbol carries no data at all. So the
pilot overhead is exactly N/14 of the slot.

Two evaluation settings, not one
--------------------------------
The classical CFO estimator in nrx/classical.py measures the phase advance
between the first and the last DMRS symbol. With a single DMRS symbol there is
no phase advance to measure and estimate_cfo() returns zero by construction, so
the whole classical CFO compensation stage silently disappears. One DMRS symbol
therefore costs more than a worse channel estimate: it removes the ability to
track frequency offset from pilots at all.

That is a result rather than a nuisance, but it cannot be left tangled up with
the pilot-density trade-off, so each density is evaluated twice:

    _eval_nocfo   no frequency offset. Isolates the pilot-density question:
                  how much channel-estimation quality does a density buy?
    _eval         residual CFO up to 2 % of the subcarrier spacing. The
                  realistic setting, where the classical pipeline at 1 DMRS has
                  no defence and the learned receiver, which sees the raw grid,
                  may still have one.

Training uses the mixture from the base config in both cases (frequency offset
present with probability 0.5), so a single checkpoint per density serves both.
"""
from __future__ import annotations

import argparse
import copy
import json
import os

# Receiver IQ imbalance is present in both settings; only the CFO differs.
IMPAIRMENTS_CFO = {
    "p_cfo": 1.0,
    "cfo_max": 0.02,
    "p_iq": 1.0,
    "iq_gain_db_max": 1.0,
    "iq_phase_deg_max": 5.0,
}
IMPAIRMENTS_NO_CFO = {
    "p_iq": 1.0,
    "iq_gain_db_max": 1.0,
    "iq_phase_deg_max": 5.0,
}

# Four operating points, chosen to span the regimes where the pilot/throughput
# trade-off should behave differently:
#   low      benign: extra pilots should be pure waste
#   mid      moderate delay spread and mobility, inside the training range
#   fast     high Doppler: extra pilots should start to pay for themselves
#   long     delay spread beyond the training range: frequency-selective stress
SCENARIOS = [
    {"name": "low_100ns_3mps", "tdl_models": ["C"], "delay_spread_ns": [100, 100], "speed_mps": [3, 3]},
    {"name": "mid_300ns_10mps", "tdl_models": ["A"], "delay_spread_ns": [300, 300], "speed_mps": [10, 10]},
    {"name": "fast_100ns_30mps", "tdl_models": ["C"], "delay_spread_ns": [100, 100], "speed_mps": [30, 30]},
    {"name": "long_600ns_3mps", "tdl_models": ["C"], "delay_spread_ns": [600, 600], "speed_mps": [3, 3]},
]

DMRS_SYMBOLS = [1, 2, 3, 4]

EVAL_RECEIVERS = ["ls_lin_cfo", "lmmse_empirical_cfo", "lmmse_practical_cfo", "neural", "hybrid"]


def scenarios(impairments):
    out = []
    for s in SCENARIOS:
        s = copy.deepcopy(s)
        s["kind"] = "tdl"
        s["impairments"] = copy.deepcopy(impairments)
        out.append(s)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-config", default="../configs/base.json",
                   help="template; its system block, training scenario and training settings are reused")
    p.add_argument("--outdir", default="../configs")
    p.add_argument("--steps", type=int, default=100000, help="training steps, the same for every DMRS density")
    p.add_argument("--ebno-min", type=float, default=0.0)
    p.add_argument("--ebno-max", type=float, default=14.0)
    p.add_argument("--ebno-step", type=float, default=1.0)
    p.add_argument("--min-block-errors", type=int, default=200,
                   help="higher than the usual 100: throughput differences between DMRS densities are small")
    p.add_argument("--max-blocks", type=int, default=20000)
    args = p.parse_args()

    with open(args.base_config) as f:
        base = json.load(f)

    n = int(round((args.ebno_max - args.ebno_min) / args.ebno_step)) + 1
    ebno = [round(args.ebno_min + i * args.ebno_step, 3) for i in range(n)]

    os.makedirs(args.outdir, exist_ok=True)
    written = []
    for num_dmrs in DMRS_SYMBOLS:
        system = copy.deepcopy(base["system"])
        system["dmrs_length"] = 1
        system["dmrs_additional_position"] = num_dmrs - 1

        train_cfg = {
            "system": system,
            "train_scenario": copy.deepcopy(base["train_scenario"]),
            "eval_scenarios": [],
            "model": copy.deepcopy(base["model"]),
            "train": {**copy.deepcopy(base["train"]), "steps": args.steps},
            "eval": copy.deepcopy(base["eval"]),
        }
        def eval_config(impairments):
            return {
                "system": copy.deepcopy(system),
                "train_scenario": copy.deepcopy(base["train_scenario"]),
                "eval_scenarios": scenarios(impairments),
                "model": copy.deepcopy(base["model"]),
                "train": copy.deepcopy(train_cfg["train"]),
                "eval": {
                    "ebno_db": ebno,
                    "batch_size": 128,
                    "min_block_errors": args.min_block_errors,
                    "max_blocks": args.max_blocks,
                    "receivers": list(EVAL_RECEIVERS),
                },
            }

        variants = (("train", train_cfg),
                    ("eval", eval_config(IMPAIRMENTS_CFO)),
                    ("eval_nocfo", eval_config(IMPAIRMENTS_NO_CFO)))
        for tag, cfg in variants:
            path = os.path.join(args.outdir, f"dmrs{num_dmrs}_{tag}.json")
            with open(path, "w") as f:
                json.dump(cfg, f, indent=2)
            written.append(path)

    print(f"Eb/N0 grid: {ebno[0]} .. {ebno[-1]} dB in {args.ebno_step} dB steps ({len(ebno)} points)")
    print(f"scenarios:  {', '.join(s['name'] for s in SCENARIOS)}")
    print(f"DMRS symbols per slot: {DMRS_SYMBOLS}  (pilot overhead "
          f"{', '.join(f'{100.0 * k / 14:.1f}%' for k in DMRS_SYMBOLS)})")
    print()
    for path in written:
        print("wrote", path)


if __name__ == "__main__":
    main()
