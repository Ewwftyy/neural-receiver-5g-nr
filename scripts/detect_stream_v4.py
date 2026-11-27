"""Detector study v4 (plan: results/detect_v4/PLAN.md).

    python detect_stream_v4.py --suite after3s --outdir ../results/detect_v4 --reps 20
    (suites: after3s, hybrid, impair, dichasus)

Per slot it logs the monitored receiver's outcome, LS (PUSCHReceiver, the shadow fallback), the
classical LLR receiver R1 used by Elnashar's rollback (LS + LMMSE equaliser, decoded), Elnashar's
R5 hard-bit disagreement and R5c confidence vote, and the mean |LLR|.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import warnings
from dataclasses import replace

warnings.filterwarnings("ignore")

import torch

from _common import load_checkpoint, pick_device, set_seed
from corr_channel import CorrelatedTDL, SequentialNPZ

from nrx.classical import classical_features, decode, grid_llr_to_coded
from nrx.config import load_config
from nrx.system import PUSCHSystem

FIELDS = ["stream", "model", "rep", "slot", "after_change", "ebno_db", "neural_ok", "neural_crc",
          "ls_ok", "r1_ok", "r5_disagree", "r5c_vote", "mean_abs_llr"]
CKPT = {"narrow": "../runs/neural/best.pt", "wide": "../runs/neural_wide_ds/best.pt",
        "hnarrow": "../runs/hybrid_100k/best.pt", "hwide": "../runs/hybrid_wide_ds/best.pt"}
DICHASUS = "../data/dichasus_ad25.npz"


def scen(base, ds, speed, imp=None):
    s = copy.deepcopy(base)
    s = replace(s, delay_spread_ns=(float(ds), float(ds)), speed_mps=(float(speed), float(speed)))
    if imp:
        s = replace(s, impairments=replace(s.impairments, **imp))
    return s


@torch.no_grad()
def run_batch(system, model, batch):
    n = batch.y.shape[0]
    feats = classical_features(system, batch.y, batch.no, True)
    mfeats = feats if model.cfo_compensation else classical_features(system, batch.y, batch.no, False)
    llr_n = grid_llr_to_coded(system, model(batch.y, batch.no, mfeats).float())
    llr_c = grid_llr_to_coded(system, feats["llr"].float())
    b_n, crc = decode(system, llr_n)
    b_r1, _ = decode(system, llr_c)
    b_ls = system.rx_ls(feats["y"], batch.no)
    b = batch.b
    ok = lambda bh: ~(b != bh).reshape(n, -1).any(-1)
    ln, lc = llr_n.reshape(n, -1), llr_c.reshape(n, -1)
    dis = (ln > 0) != (lc > 0)
    # R5c: median-normalised confidence on the disagreeing bits
    an = ln.abs() / ln.abs().median(dim=-1, keepdim=True).values.clamp_min(1e-9)
    ac = lc.abs() / lc.abs().median(dim=-1, keepdim=True).values.clamp_min(1e-9)
    nd = dis.sum(-1)
    vote = ((an > ac) & dis).sum(-1).float() / nd.clamp_min(1).float()
    vote = torch.where(nd > 0, vote, torch.full_like(vote, float("nan")))
    return [t.cpu().numpy() for t in (ok(b_n), (crc.reshape(n, -1) > 0.5).all(-1), ok(b_ls), ok(b_r1),
                                       dis.float().mean(-1), vote, ln.abs().mean(-1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../configs/eval_seeds.json")
    ap.add_argument("--suite", required=True, choices=["after3s", "hybrid", "impair", "dichasus", "screen", "confirm"])
    ap.add_argument("--screen-file", default="../results/detect_v5/screen_summary.csv")
    ap.add_argument("--outdir", default="../results/detect_v4")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--before", type=int, default=2000)
    ap.add_argument("--after", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=4001)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    system = PUSCHSystem(cfg.system, device)
    models = {}

    def model(name):
        if name not in models:
            models[name] = load_checkpoint(CKPT[name], system, device)
        return models[name]

    base = next(s for s in cfg.eval_scenarios if s.name == "delay_tdlC_100ns")
    op = 3.0
    # phase = (model, delay spread ns, speed m/s, Eb/N0, impairment overrides, SIR dB, channel)
    P = lambda m, ds, e, imp=None, sir=None, ch="tdl", v=3, pil=True: (m, ds, v, e, imp, sir, ch, pil)
    V5_CAUSES = {
        "pn2deg": dict(imp=dict(p_phase_noise=1.0, phase_noise_std_deg=2.0)),
        "pn3deg": dict(imp=dict(p_phase_noise=1.0, phase_noise_std_deg=3.0)),
        "iq5dB25deg": dict(imp=dict(p_iq=1.0, iq_gain_db_max=5.0, iq_phase_deg_max=25.0)),
        "clip0to1dB": dict(imp=dict(p_clip=1.0, clip_ratio_db_range=(0.0, 1.0))),
        "cfo5pct": dict(imp=dict(p_cfo=1.0, cfo_max=0.05)),
        "cfo8pct": dict(imp=dict(p_cfo=1.0, cfo_max=0.08)),
        "interfdata_sir10": dict(sir=10.0, pil=False),
        "interfdata_sir5": dict(sir=5.0, pil=False),
        "interfpilot_sir15": dict(sir=15.0),
    }
    S = {}
    if args.suite == "after3s":
        for e in (11.0, 12.0, 13.0):
            S[f"narrow_2000ns_{e:g}dB"] = [P("narrow", 100, e), P("narrow", 2000, e)]
        S["narrow_1500ns_8dB"] = [P("narrow", 100, 8.0), P("narrow", 1500, 8.0)]
        S["narrow_2000ns_plus_drop"] = [P("narrow", 100, 13.0), P("narrow", 2000, 11.0)]
        S["nochange_narrow"] = [P("narrow", 100, op), P("narrow", 100, op)]
        S["wide_2000ns_5dB"] = [P("wide", 100, 5.0), P("wide", 2000, 5.0)]
    elif args.suite == "hybrid":
        for m in ("hnarrow", "hwide"):
            S[f"nochange_{m}"] = [P(m, 100, op), P(m, 100, op)]
            S[f"snrdrop_{m}"] = [P(m, 100, op + 2), P(m, 100, op - 1)]
        S["hnarrow_2000ns_11dB"] = [P("hnarrow", 100, 11.0), P("hnarrow", 2000, 11.0)]
        S["hnarrow_1500ns_8dB"] = [P("hnarrow", 100, 8.0), P("hnarrow", 1500, 8.0)]
        S["hwide_2000ns_5dB"] = [P("hwide", 100, 5.0), P("hwide", 2000, 5.0)]
    elif args.suite == "impair":
        causes = {
            "pn0.3deg": dict(imp=dict(p_phase_noise=1.0, phase_noise_std_deg=0.3)),
            "pn1deg": dict(imp=dict(p_phase_noise=1.0, phase_noise_std_deg=1.0)),
            "iq3dB15deg": dict(imp=dict(p_iq=1.0, iq_gain_db_max=3.0, iq_phase_deg_max=15.0)),
            "clip1to2dB": dict(imp=dict(p_clip=1.0, clip_ratio_db_range=(1.0, 2.0))),
            "interf_sir10": dict(sir=10.0),
            "interf_sir5": dict(sir=5.0),
        }
        for m in ("narrow", "wide", "hnarrow"):
            for cname, kw in causes.items():
                S[f"{m}_{cname}"] = [P(m, 100, 8.0), P(m, 100, 8.0, **kw)]
    elif args.suite == "screen":
        # one phase only: the cause from the first slot; written to screen_raw.csv, not streams_*
        for m in ("narrow", "wide", "hnarrow"):
            for e in (4.0, 6.0):
                for cname, kw in V5_CAUSES.items():
                    S[f"{m}_{cname}_{e:g}dB"] = [P(m, 100, e, **kw)]
    elif args.suite == "confirm":
        import csv as _csv
        rows = list(_csv.DictReader(open(args.screen_file)))
        lost = sorted([r for r in rows if r["lost"] == "yes"], key=lambda r: -float(r["ls_minus_neural"]))[:12]
        if not lost:
            print("screen found no lost condition; nothing to confirm", flush=True)
            return
        for r in lost:
            m, cname, e = r["model"], r["cause"], float(r["ebno_db"])
            S[r["condition"]] = [P(m, 100, e), P(m, 100, e, **V5_CAUSES[cname])]
    else:  # dichasus
        for m in ("narrow", "wide", "hnarrow"):
            S[f"dichasus_nochange_{m}"] = [P(m, 0, op, ch="npz"), P(m, 0, op, ch="npz")]
            S[f"dichasus_snrdrop_{m}"] = [P(m, 0, op + 2, ch="npz"), P(m, 0, op - 1, ch="npz")]

    out = os.path.join(args.outdir, "screen_raw.csv" if args.suite == "screen" else f"streams_{args.suite}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for rep in range(args.reps):
            for name, phases in S.items():
                slot = 0
                for phase, (mname, ds, speed, ebno, imp, sir, ch, pil) in enumerate(phases):
                    m = model(mname)
                    n_slots = args.before if phase == 0 else args.after
                    if ch == "npz":
                        gen = SequentialNPZ(system, scen(base, 100, speed), DICHASUS)
                    else:
                        gen = CorrelatedTDL(system, scen(base, ds, speed, imp))
                        gen.sir_db = sir
                        gen.interf_data_only = not pil
                    gen.draw(n_slots)
                    done = 0
                    while done < n_slots:
                        n = min(args.batch, n_slots - done)
                        c = run_batch(system, m, gen.next_batch(n, ebno))
                        for i in range(n):
                            w.writerow([name, phases[0][0], rep, slot, phase, ebno, int(c[0][i]), int(c[1][i]),
                                        int(c[2][i]), int(c[3][i]), f"{c[4][i]:.5f}",
                                        "" if c[5][i] != c[5][i] else f"{c[5][i]:.4f}", f"{c[6][i]:.3f}"])
                            slot += 1
                        done += n
            f.flush()
            print(f"{args.suite}: rep {rep + 1}/{args.reps} done", flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
