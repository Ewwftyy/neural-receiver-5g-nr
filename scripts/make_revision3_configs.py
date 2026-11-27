"""Write the configs for the check run (results/revision3/PLAN.md).

    python make_revision3_configs.py
"""
import copy
import json
import os

C = os.path.join(os.path.dirname(__file__), "..", "configs")
EB = [x / 2 for x in range(0, 41)]
IMP = {"p_cfo": 1.0, "cfo_max": 0.02, "p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}
IMP_1DMRS = {"p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}
ORACLE_RX = ["ls_lin", "perfect_csi", "lmmse_empirical", "dd_genie", "dd_oracle_genie"]


def scen(name, model, ds, speed, imp):
    return {"name": name, "tdl_models": [model], "delay_spread_ns": [ds, ds], "speed_mps": [speed, speed],
            "impairments": copy.deepcopy(imp)}


def write(name, base, scenarios, receivers):
    c = copy.deepcopy(base)
    c["eval_scenarios"] = scenarios
    c["eval"] = {"ebno_db": EB, "batch_size": 128, "min_block_errors": 100, "max_blocks": 10000,
                 "receivers": receivers}
    with open(os.path.join(C, name), "w") as f:
        json.dump(c, f, indent=2)
    print("wrote", name, [s["name"] for s in scenarios])


def main():
    base = json.load(open(os.path.join(C, "eval_revision.json")))
    base_1d = json.load(open(os.path.join(C, "eval_1dmrs.json")))
    # A. known-answer test of the decision-directed code (no impairments, no CFO stage)
    write("eval_rev3_oracle.json", base,
          [scen("oracle_tdlC_100ns", "C", 100, 3, {}), scen("oracle_tdlC_1500ns", "C", 1500, 3, {}),
           scen("oracle_tdlC_2000ns", "C", 2000, 3, {}), scen("oracle_tdlC_60mps", "C", 100, 60, {})], ORACLE_RX)
    write("eval_rev3_oracle_1dmrs.json", base_1d,
          [scen("oracle_onedmrs_3mps", "C", 100, 3, {}), scen("oracle_onedmrs_30mps", "C", 100, 30, {})],
          ORACLE_RX + ["lmmse_practical_cfo", "dd_practical_cfo"])
    # C. 60 m/s with two DMRS symbols: with and without the CFO stage, clean and impaired
    write("eval_rev3_speed60.json", base,
          [scen("speed60_clean", "C", 100, 60, {}), scen("speed60_impaired", "C", 100, 60, IMP)],
          ["ls_lin", "ls_lin_cfo", "lmmse_empirical", "lmmse_empirical_cfo", "dd_genie", "dd_genie_cfo"])
    # D1. main delay sweep with the corrected (exact joint) LMMSE, plus Sionna's separable LMMSE for reference
    write("eval_rev3_tdlc.json", base,
          [scen(f"delay_tdlC_{d}ns", "C", d, 3, IMP) for d in (100, 300, 1000, 1500, 2000)],
          ["ls_lin_cfo", "lmmse_practical_cfo", "lmmse_empirical_cfo", "dd_practical_cfo", "dd_genie_cfo",
           "lmmse_sep_practical_cfo", "lmmse_sep_empirical_cfo"])
    # B. one DMRS, 30 m/s, as in run 2 (IQ imbalance), all four DD/LMMSE variants
    write("eval_rev3_1dmrs30.json", base_1d, [scen("onedmrs_tdlC_30mps", "C", 100, 30, IMP_1DMRS)],
          ["lmmse_practical_cfo", "lmmse_empirical_cfo", "dd_practical_cfo", "dd_genie_cfo"])


if __name__ == "__main__":
    main()
