"""Write the evaluation configs for the second revision run (results/revision2/PLAN.md).

    python make_revision2_configs.py

All TDL scenarios are run with --domain time by run_revision2.ps1. Impairments at evaluation:
CFO up to 2% and IQ imbalance (1 dB, 5 deg) on every slot, as in the first revision run; the
one-DMRS configs have no CFO, as in training (CFO cannot be estimated from one DMRS symbol).
"""
import copy
import json
import os

C = os.path.join(os.path.dirname(__file__), "..", "configs")
EB = [x / 2 for x in range(0, 41)]                       # 0-20 dB in 0.5 dB steps
CLASSICAL = ["ls_lin_cfo", "lmmse_practical_cfo", "lmmse_empirical_cfo", "dd_practical_cfo", "dd_genie_cfo"]
IMP = {"p_cfo": 1.0, "cfo_max": 0.02, "p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}
IMP_1DMRS = {"p_iq": 1.0, "iq_gain_db_max": 1.0, "iq_phase_deg_max": 5.0}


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
    base = json.load(open(os.path.join(C, "eval_revision.json")))       # 2 DMRS, narrow training mix
    base_1d = json.load(open(os.path.join(C, "eval_1dmrs.json")))       # 1 DMRS, its training mix

    # B1 training length: 50k-step neural receivers, seeds 1-3, TDL-C delay sweep
    write("eval_rev2_length.json", base,
          [scen(f"delay_tdlC_{d}ns", "C", d, 3, IMP) for d in (100, 300, 1000, 1500, 2000)], ["ls_lin_cfo"])
    # B2 channel profiles
    write("eval_rev2_profiles.json", base,
          [scen(f"profile_tdl{m}_{d}ns", m, d, 3, IMP) for m in ("A", "B", "D") for d in (300, 1000, 2000)],
          CLASSICAL)
    # B3 mobility (training covered 0-15 m/s)
    write("eval_rev2_mobility.json", base,
          [scen(f"speed_tdlC_{v}mps", "C", 100, v, IMP) for v in (30, 45, 60)], CLASSICAL)
    # B4 measured channels (DICHASUS, frequency responses; the time-domain option does not apply)
    meas = [{"name": "measured_clean", "kind": "npz", "npz_path": "../data/dichasus_ad25_inrange.npz",
             "impairments": {}},
            {"name": "measured_impaired", "kind": "npz", "npz_path": "../data/dichasus_ad25_inrange.npz",
             "impairments": copy.deepcopy(IMP)}]
    write("eval_rev2_measured.json", base, meas, CLASSICAL)
    # B5 sparse pilots: one DMRS symbol, mobility sweep and an unseen line-of-sight profile
    write("eval_rev2_1dmrs.json", base_1d,
          [scen(f"onedmrs_tdlC_{v}mps", "C", 100, v, IMP_1DMRS) for v in (3, 10, 20, 30, 45)]
          + [scen("onedmrs_tdlD_30mps", "D", 300, 30, IMP_1DMRS)], CLASSICAL)
    # B6 baseline pitfall: DMRS-based CFO compensation removes the line-of-sight Doppler shift
    write("eval_rev2_los.json", base,
          [scen("los_tdlD_30mps_clean", "D", 300, 30, {})],
          ["ls_lin_cfo", "lmmse_nominal", "lmmse_nominal_cfo", "lmmse_empirical_cfo"])


if __name__ == "__main__":
    main()
