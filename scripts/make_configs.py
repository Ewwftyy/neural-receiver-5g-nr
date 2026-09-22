"""Create the experiment configs used after the first full evaluation.

    python make_configs.py

Writes into ../configs:
  eval_sweep.json   speed sweep (10-60 m/s) and delay-spread sweep (100-1000 ns), TDL-C, impaired
  base_1dmrs.json   training config with ONE DMRS symbol per slot (sparse pilots)
  eval_1dmrs.json   evaluation for the one-DMRS receivers (speed sweep + unseen channel types)

Why the one-DMRS configs have no CFO: the classical CFO estimator needs two DMRS
symbols. With one DMRS symbol, CFO would silently break every receiver that relies
on it, which would make the comparison about CFO rather than about sparse pilots.
IQ imbalance and clipping are kept. State this in any paper.
"""
from __future__ import annotations

import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = os.path.join(HERE, "..", "configs")

IMPAIRED = {"p_cfo": 1.0, "cfo_max": 0.02, "p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}
IMPAIRED_NO_CFO = {"p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}
KEY_RECEIVERS = ["ls_lin_cfo", "lmmse_empirical_cfo", "lmmse_practical_cfo", "neural", "hybrid"]


def tdl(name, model, delay_ns, speed, impairments):
    return {"name": name, "tdl_models": [model], "delay_spread_ns": [delay_ns, delay_ns],
            "speed_mps": [speed, speed], "impairments": impairments}


def main():
    base = json.load(open(os.path.join(CONFIGS, "base.json")))

    # 1) Speed and delay-spread sweep for the existing (two-DMRS) receivers
    sweep = copy.deepcopy(base)
    sweep["eval_scenarios"] = (
        [tdl(f"speed_tdlC_{v}mps", "C", 100, v, IMPAIRED) for v in (10, 20, 30, 45, 60)]
        + [tdl(f"delay_tdlC_{d}ns", "C", d, 3, IMPAIRED) for d in (100, 300, 600, 1000)])
    sweep["eval"] = {"ebno_db": [x * 0.5 for x in range(2, 17)], "batch_size": 128, "min_block_errors": 100,
                     "max_blocks": 10000, "receivers": KEY_RECEIVERS}
    json.dump(sweep, open(os.path.join(CONFIGS, "eval_sweep.json"), "w"), indent=2)

    # 2) Sparse pilots: one DMRS symbol per slot
    one = copy.deepcopy(base)
    one["system"]["dmrs_additional_position"] = 0
    one["train_scenario"]["impairments"] = {"p_iq": 0.5, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0,
                                            "p_clip": 0.5, "clip_ratio_db_range": [5.0, 10.0]}
    one["eval_scenarios"] = []  # evaluate with eval_1dmrs.json
    json.dump(one, open(os.path.join(CONFIGS, "base_1dmrs.json"), "w"), indent=2)

    one_eval = copy.deepcopy(one)
    one_eval["eval_scenarios"] = (
        [tdl(f"speed_tdlC_{v}mps", "C", 100, v, IMPAIRED_NO_CFO) for v in (3, 10, 20, 30, 45)]
        + [tdl("unseen_tdlD_30mps", "D", 300, 30, IMPAIRED_NO_CFO),
           tdl("unseen_tdlE_10mps", "E", 100, 10, IMPAIRED_NO_CFO)])
    one_eval["eval"] = {"ebno_db": [x * 0.5 for x in range(0, 21)], "batch_size": 128, "min_block_errors": 100,
                        "max_blocks": 10000, "receivers": KEY_RECEIVERS}
    json.dump(one_eval, open(os.path.join(CONFIGS, "eval_1dmrs.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
