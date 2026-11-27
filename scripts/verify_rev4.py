"""Known-answer tests for the code added in revision run 4 (results/revision4/PLAN.md).

    python verify_rev4.py [--quick]        (exit code 1 if any test fails)

1. Fixed-block mode: every receiver runs exactly the requested blocks, the saved per-block flags
   add up to the CSV counts, and receivers really see the same blocks (paired).
2. perfect_csi_own reproduces Sionna's perfect-CSI receiver block by block.
3. residual_power recovers a known added interference power, and equals N0 without it.
4. Paired-test and multiple-testing helpers against hand-computed answers.
5. The whole analysis pipeline on synthetic block-error data with a known answer
   (known thresholds, one planted outlier seed, and a planted-free control).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch

from _common import set_seed

import analyze_rev4 as A
from evaluate import perfect_csi_receiver, residual_power
from nrx.config import ImpairmentConfig, ScenarioConfig, load_config
from nrx.system import PUSCHSystem

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def test_fixed_blocks(tmp, model_spec):
    cfg = json.load(open(os.path.join(HERE, "..", "configs", "eval_rev4_isi.json")))
    cfg["eval_scenarios"] = cfg["eval_scenarios"][1:2]            # TDL-C 1500 ns, no impairments
    cfg["eval"]["batch_size"] = 32
    cfg["eval"]["receivers"] = ["perfect_csi", "perfect_csi_own", "perfect_csi_isi", "lmmse_empirical"]
    p = os.path.join(tmp, "c.json")
    json.dump(cfg, open(p, "w"))
    out, npz = os.path.join(tmp, "o.csv"), os.path.join(tmp, "o.npz")
    cmd = [sys.executable, os.path.join(HERE, "evaluate.py"), "--config", p, "--domain", "time", "--seed", "3",
           "--ebno", "3", "5", "--fixed-blocks", "96", "--save-blocks", npz, "--out", out, "--device", "cpu"]
    if model_spec:
        cmd += ["--models", model_spec]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if r.returncode != 0:
        check("Fixed-block evaluation runs", False, r.stderr[-800:])
        return
    import csv
    rows = list(csv.DictReader(open(out)))
    flags = A.load(npz)
    n_ok = all(int(x["blocks"]) == 96 for x in rows) and all(len(v) == 96 for v in flags.values())
    sums = all(int(x["block_errors"]) == int(flags[(x["receiver"], float(x["ebno_db"]))].sum()) for x in rows)
    check("Fixed-block mode: exactly 96 blocks for every receiver and point, flags match the CSV",
          n_ok and sums, f"{len(rows)} rows, {len(flags)} flag arrays")
    a, b = flags[("perfect_csi", 3.0)], flags[("perfect_csi_own", 3.0)]
    agree = float(np.mean(a == b))
    check("Receivers see the same blocks: Sionna perfect CSI vs our chain, block by block",
          agree >= 0.97 and a.sum() > 5, f"agreement {agree:.3f}, errors {a.sum()} vs {b.sum()}")


def test_residual_power():
    cfg = load_config(os.path.join(HERE, "..", "configs", "eval_revision.json"))
    system = PUSCHSystem(cfg.system, "cpu")
    sc = ScenarioConfig(name="t", kind="tdl", tdl_models=["C"], delay_spread_ns=(100, 100), speed_mps=(3, 3),
                        impairments=ImpairmentConfig(), domain="freq")
    set_seed(4)
    batch = system.generate(256, torch.full((256,), 6.0), sc)
    p0 = residual_power(batch)
    ratio0 = float(p0.mean() / batch.no.mean())
    q = 0.05
    extra = torch.zeros_like(batch.y)
    extra[..., 5, :] = torch.complex(torch.randn_like(extra.real[..., 5, :]),
                                     torch.randn_like(extra.real[..., 5, :])) * math.sqrt(q / 2)
    batch.y = batch.y + extra
    p1 = residual_power(batch)
    est = float((p1[:, 5] - batch.no).mean())
    other = float((p1[:, 4] / batch.no).mean())
    check("Residual power = N0 on a channel without ISI, and recovers a known added interference",
          abs(ratio0 - 1) < 0.02 and abs(est / q - 1) < 0.05 and abs(other - 1) < 0.03,
          f"no ISI: {ratio0:.3f} x N0; added {q}, measured {est:.4f}; untouched symbol {other:.3f} x N0")
    # the interference-aware receiver equals the plain one when nothing was added
    set_seed(4)
    batch = system.generate(256, torch.full((256,), 3.0), sc)
    e_plain = (batch.b != perfect_csi_receiver(system, batch, False)).any(-1).float().mean().item()
    e_isi = (batch.b != perfect_csi_receiver(system, batch, True)).any(-1).float().mean().item()
    check("Interference-aware perfect CSI = plain perfect CSI without ISI (frequency domain, 3 dB)",
          abs(e_plain - e_isi) <= 0.02, f"BLER {e_plain:.3f} vs {e_isi:.3f}")


def test_stats_helpers():
    a = np.array([1] * 10 + [0] * 2 + [1] * 5 + [0] * 83, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 5 + [0] * 83, bool)
    n10, n01, p = A.mcnemar(a, b)
    exact = 2 * (1 + 12 + 66) / 4096
    adj = A.holm(np.array([0.01, 0.04, 0.03]))
    rho, pp = A.spearman_perm(np.arange(10), np.arange(10) ** 2, n_perm=2000)
    check("McNemar exact test (10 vs 2 discordant -> p = 0.0386), Holm, Spearman permutation",
          (n10, n01) == (10, 2) and abs(p - exact) < 1e-9 and np.allclose(adj, [0.03, 0.06, 0.06])
          and abs(rho - 1) < 1e-12 and pp < 0.002,
          f"p {p:.5f} (exact {exact:.5f}); Holm {np.round(adj, 3).tolist()}; rho {rho:.2f}, p {pp:.4f}")


def synth(dirn, plant):
    """Synthetic run-4 data: BLER(e) = min(1, 0.1 * 10^(-(e - t)/1.5)); thresholds t known."""
    rng = np.random.default_rng(0)
    win = {"delay_tdlC_100ns": np.arange(1.5, 4.01, 0.5), "delay_tdlC_300ns": np.arange(2.0, 4.51, 0.5),
           "delay_tdlC_1500ns": np.arange(3.5, 9.01, 0.5), "delay_tdlC_2000ns": np.arange(3.5, 12.51, 0.5),
           "profile_tdlA_1000ns": np.arange(2.5, 11.01, 0.5), "profile_tdlB_1000ns": np.arange(2.5, 9.01, 0.5)}
    truth = {}
    for sc, eb in win.items():
        oor = sc in A.OUT_RANGE
        for i, s in enumerate(A.NARROW):
            truth[(sc, f"nn100_narrow_s{s}")] = (6.5 if oor else 2.5) + 0.01 * i + (1.0 if (plant and oor and s == 3) else 0)
        for i, s in enumerate(A.WIDE):
            truth[(sc, f"nn100_wide_s{s}")] = (4.8 if oor else 2.5) + 0.01 * i
        for r, t in (("ls_lin_cfo", 3.2), ("lmmse_empirical_cfo", 2.4), ("dd_genie_cfo", 2.3)):
            truth[(sc, r)] = t + (1.5 if oor else 0.0)
        os.makedirs(os.path.join(dirn, "precision"), exist_ok=True)
        for es in A.EVAL_SEEDS:
            u = rng.random((len(eb), 10240))          # shared uniforms = paired blocks
            z = {}
            for (s2, r), t in truth.items():
                if s2 != sc:
                    continue
                for i, e in enumerate(eb):
                    pr = min(1.0, 0.1 * 10 ** (-(e - t) / 1.5))
                    z[f"{sc}|{r}|{e:g}"] = u[i] < pr
            np.savez_compressed(os.path.join(dirn, "precision", f"{sc}_e{es}.npz"), **z)
    with open(os.path.join(dirn, "val_bmd.csv"), "w") as f:
        f.write("receiver,bmd_rate,train_log_best_val,batches\n")
        for s in A.NARROW:
            f.write(f"nn100_narrow_s{s},{0.772 + 0.0001 * ((s * 7) % 10):.6f},0.772,256\n")
    return truth


def test_pipeline(tmp):
    for plant in (True, False):
        d = os.path.join(tmp, f"syn{int(plant)}")
        truth = synth(d, plant)
        r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_rev4.py"), "--dir", d],
                           capture_output=True, text=True, cwd=HERE)
        if r.returncode != 0:
            check("Analysis pipeline runs on synthetic data", False, r.stderr[-800:])
            return
        import csv
        th = {(x["scenario"], x["receiver"]): float(x["thr_pooled_db"]) for x in csv.DictReader(open(os.path.join(d, "thresholds.csv")))}
        err = max(abs(th[k] - v) for k, v in truth.items())
        md = open(os.path.join(d, "RESULTS_auto.md")).read()
        if plant:
            ok = err < 0.06 and "Outliers overall: **1 of 10** (nn100_narrow_s3)" in md and "REPLICATED" in md \
                 and "NOT REPLICATED" not in md
            check("Analysis on synthetic data recovers thresholds and the planted outlier (seed 3, +1 dB)",
                  ok, f"max threshold error {err:.3f} dB; outlier line found: {'1 of 10' in md}")
        else:
            ok = err < 0.06 and "Outliers overall: **0 of 10**" in md and "NOT REPLICATED" in md
            check("Analysis on synthetic data without an outlier reports none (no false alarm)",
                  ok, f"max threshold error {err:.3f} dB")


def main():
    tmp = tempfile.mkdtemp()
    model = os.path.join(HERE, "..", "runs", "neural100k_seed42", "best.pt")
    if not os.path.exists(model):
        model = os.path.join(HERE, "..", "runs", "neural", "best.pt")
    try:
        test_stats_helpers()
        test_residual_power()
        test_fixed_blocks(tmp, f"nn=" + model if os.path.exists(model) else None)
        test_pipeline(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    fails = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} run-4 tests passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
