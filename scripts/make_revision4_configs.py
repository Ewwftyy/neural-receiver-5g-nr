"""Write the configs for revision run 4 (results/revision4/PLAN.md).

    python make_revision4_configs.py

Eb/N0 points are not in the configs: run_revision4.ps1 passes each scenario's window with --ebno,
and every point runs a fixed number of blocks (--fixed-blocks).
"""
import copy
import json
import os

C = os.path.join(os.path.dirname(__file__), "..", "configs")
IMP = {"p_cfo": 1.0, "cfo_max": 0.02, "p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}


def scen(name, model, ds, speed, imp):
    return {"name": name, "tdl_models": [model], "delay_spread_ns": [ds, ds], "speed_mps": [speed, speed],
            "impairments": copy.deepcopy(imp)}


def write(name, base, scenarios, receivers):
    c = copy.deepcopy(base)
    c["eval_scenarios"] = scenarios
    c["eval"] = {"ebno_db": [0.0], "batch_size": 128, "min_block_errors": 100, "max_blocks": 10000,
                 "receivers": receivers}
    with open(os.path.join(C, name), "w") as f:
        json.dump(c, f, indent=2)
    print("wrote", name, [s["name"] for s in scenarios])


def main():
    base = json.load(open(os.path.join(C, "eval_revision.json")))
    # step 1: precision block, same scenarios and impairments as run 3 (tdlc and profiles blocks)
    write("eval_rev4_precision.json", base,
          [scen("delay_tdlC_100ns", "C", 100, 3, IMP), scen("delay_tdlC_300ns", "C", 300, 3, IMP),
           scen("delay_tdlC_1500ns", "C", 1500, 3, IMP), scen("delay_tdlC_2000ns", "C", 2000, 3, IMP),
           scen("profile_tdlA_1000ns", "A", 1000, 3, IMP), scen("profile_tdlB_1000ns", "B", 1000, 3, IMP)],
          ["ls_lin_cfo", "lmmse_empirical_cfo", "dd_genie_cfo"])
    # step 4: perfect-CSI test, same scenarios as run 3's oracle block (no impairments, no CFO stage)
    write("eval_rev4_isi.json", base,
          [scen("oracle_tdlC_100ns", "C", 100, 3, {}), scen("oracle_tdlC_1500ns", "C", 1500, 3, {}),
           scen("oracle_tdlC_2000ns", "C", 2000, 3, {})],
          ["perfect_csi", "perfect_csi_own", "perfect_csi_isi", "dd_oracle_genie", "lmmse_empirical"])


if __name__ == "__main__":
    main()
