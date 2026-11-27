"""Write the coverage-study evaluation conditions.

Three groups, defined relative to the training ranges of the wide-trained models
(TDL-A/B/C, delay spread 30-1000 ns, speed 0-15 m/s, moderate impairments):

  incov_*  inside training coverage
  edge_*   just outside it in one parameter
  out_*    clearly outside: unseen channel model, long delay spread, high speed,
           or impairments stronger than anything seen in training

The group is encoded in the scenario name so every downstream script can read it
without a second file.

    python make_coverage_config.py --out ../configs/eval_coverage.json
"""
from __future__ import annotations

import argparse
import json
import os

MILD = {"p_cfo": 1.0, "cfo_max": 0.02, "p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}
STRONG = {"p_cfo": 1.0, "cfo_max": 0.05, "p_iq": 1.0, "iq_gain_db_max": 2.5, "iq_phase_deg_max": 12.0,
          "p_clip": 1.0, "clip_ratio_db_range": [3.0, 4.0]}


def scenario(name, models, ds, speed, imp):
    return {"name": name, "kind": "tdl", "tdl_models": models,
            "delay_spread_ns": [ds, ds], "speed_mps": [speed, speed], "impairments": imp}


# Conditions for the NARROW-trained models (runs/neural, runs/hybrid_100k: delay spread
# 30-300 ns). This is where the WCL paper measured a real failure, so it is where a
# fallback has something to recover.
SCENARIOS_NARROW = [
    scenario("incov_tdlC_100ns_3mps", ["C"], 100, 3, MILD),
    scenario("incov_tdlA_200ns_10mps", ["A"], 200, 10, MILD),
    scenario("incov_tdlB_300ns_15mps", ["B"], 300, 15, MILD),

    scenario("edge_tdlC_450ns_10mps", ["C"], 450, 10, MILD),
    scenario("edge_tdlC_600ns_5mps", ["C"], 600, 5, MILD),
    scenario("edge_tdlC_100ns_22mps", ["C"], 100, 22, MILD),

    scenario("out_tdlC_1000ns_5mps", ["C"], 1000, 5, MILD),
    scenario("out_tdlC_1500ns_5mps", ["C"], 1500, 5, MILD),
    scenario("out_tdlC_2000ns_5mps", ["C"], 2000, 5, MILD),
    scenario("out_tdlC_100ns_45mps", ["C"], 100, 45, MILD),
    scenario("out_tdlD_300ns_30mps", ["D"], 300, 30, MILD),
    scenario("out_tdlC_1500ns_30mps", ["C"], 1500, 30, MILD),
    scenario("out_tdlC_100ns_3mps_strong_imp", ["C"], 100, 3, STRONG),
]

SCENARIOS = [
    # --- inside coverage: channel models, delay spreads and speeds all seen in training
    scenario("incov_tdlC_100ns_3mps", ["C"], 100, 3, MILD),
    scenario("incov_tdlA_300ns_10mps", ["A"], 300, 10, MILD),
    scenario("incov_tdlB_600ns_15mps", ["B"], 600, 15, MILD),
    scenario("incov_tdlC_1000ns_5mps", ["C"], 1000, 5, MILD),

    # --- edge: one parameter just past the training range
    scenario("edge_tdlC_1300ns_10mps", ["C"], 1300, 10, MILD),
    scenario("edge_tdlC_100ns_22mps", ["C"], 100, 22, MILD),
    scenario("edge_tdlA_1200ns_20mps", ["A"], 1200, 20, MILD),

    # --- clearly outside coverage
    scenario("out_tdlC_2000ns_5mps", ["C"], 2000, 5, MILD),
    scenario("out_tdlC_100ns_45mps", ["C"], 100, 45, MILD),
    scenario("out_tdlD_300ns_30mps", ["D"], 300, 30, MILD),      # unseen model, line of sight
    scenario("out_tdlE_300ns_30mps", ["E"], 300, 30, MILD),      # unseen model, line of sight
    scenario("out_tdlC_100ns_3mps_strong_imp", ["C"], 100, 3, STRONG),
    scenario("out_tdlD_2000ns_45mps", ["D"], 2000, 45, MILD),    # everything at once
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-config", default="../configs/base_wide_ds.json")
    p.add_argument("--out", default="../configs/eval_coverage.json")
    p.add_argument("--ebno", type=float, nargs="+", default=[2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    p.add_argument("--preset", choices=["wide", "narrow"], default="wide",
                   help="which models the conditions are defined relative to")
    args = p.parse_args()

    cfg = json.load(open(args.base_config))
    chosen = SCENARIOS if args.preset == "wide" else SCENARIOS_NARROW
    cfg["eval_scenarios"] = chosen
    cfg["eval"] = {"ebno_db": args.ebno, "batch_size": 128, "min_block_errors": 100,
                   "max_blocks": 10000,
                   "receivers": ["ls_lin_cfo", "lmmse_practical_cfo", "lmmse_empirical_cfo",
                                 "neural", "hybrid"]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(cfg, open(args.out, "w"), indent=2)

    groups = {}
    for s in chosen:
        groups.setdefault(s["name"].split("_")[0], []).append(s["name"])
    print(f"wrote {args.out}")
    for g, names in groups.items():
        print(f"  {g:6s} {len(names)} scenarios: {', '.join(n.split('_', 1)[1] for n in names)}")
    print(f"  Eb/N0 points: {args.ebno}")


if __name__ == "__main__":
    main()
