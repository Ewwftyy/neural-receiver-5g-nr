"""Monte Carlo BLER/BER evaluation of all receivers on all evaluation scenarios.

    python scripts/evaluate.py --config configs/base.json \
        --neural runs/neural/best.pt --hybrid runs/hybrid/best.pt --out results/eval.csv

Any number of extra trained receivers can be evaluated on the same slots with
    --models neural_s1=runs/x/best.pt hybrid_s1=runs/y/best.pt
Classical receivers in the config's receiver list (all LMMSE estimation is the exact joint
LMMSE of nrx/lmmse2d.py; lmmse_sep_* are Sionna's separable estimator, for comparison only):
    ls_lin, ls_lin_cfo, perfect_csi, lmmse_nominal(_cfo), lmmse_practical_cfo,
    lmmse_empirical_cfo (genie statistics), dd_practical_cfo, dd_genie_cfo
    (decision-directed re-estimation with practical / genie statistics, nrx/dd.py)
Diagnostics without the CFO stage: lmmse_empirical, dd_genie, and dd_oracle_genie
    (known-answer test: re-estimation from the true transmitted grid).
Perfect-CSI diagnostics (results/revision4/PLAN.md): perfect_csi_own is our own detection chain
with the true channel (must match Sionna's perfect_csi); perfect_csi_isi is the same with the
interference that echoes beyond the cyclic prefix cause added to the noise variance (measured
per slot and OFDM symbol from the true channel and transmitted grid, so it is a genie diagnostic).

All receivers see the same simulated batches (paired comparison), and each keeps
simulating an Eb/N0 point until it collects `min_block_errors` or `max_blocks`.
With --fixed-blocks N every receiver instead runs exactly the same N blocks at every point
(no early stop), and --save-blocks writes each block's error flag for paired tests.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch

from _common import load_checkpoint, pick_device, set_seed

from nrx.classical import (classical_features, decode, demap_grid, empirical_channel_covariances,
                           grid_llr_to_coded, lmmse_simo_grid)
from nrx.config import load_config
from nrx.dd import DecisionDirectedRx
from nrx.lmmse2d import JointLMMSEReceiver
from nrx.metrics import count_errors
from nrx.system import PUSCHSystem
from sionna.phy.nr import PUSCHLMMSEChannelEstimator, PUSCHReceiver
from sionna.phy.ofdm import tdl_freq_cov_mat, tdl_time_cov_mat


def wilson_interval(errors: int, trials: int, z: float = 1.96):
    """95 % Wilson confidence interval for an error rate."""
    if trials == 0:
        return float("nan"), float("nan")
    p = errors / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def lmmse_receiver_from_covariances(system, cov_t, cov_f):
    """Exact joint LMMSE estimation from the DMRS (nrx/lmmse2d.py)."""
    return JointLMMSEReceiver(system, cov_t, cov_f)


def sionna_lmmse_receiver(system, cov_t, cov_f):
    """Sionna's PUSCHLMMSEChannelEstimator (separate frequency and time steps). Kept only to
    document the difference: it reaches an error floor at long delay spreads."""
    est = PUSCHLMMSEChannelEstimator(system.rg, system.tx._dmrs_length, system.tx._dmrs_additional_position,
                                     system.tx._num_cdm_groups_without_data, cov_t, cov_f, device=system.device)
    return PUSCHReceiver(system.tx, channel_estimator=est, device=system.device)


def build_lmmse_receiver(system, scenario):
    """LMMSE channel estimation using the scenario's nominal TDL statistics
    (first TDL model, geometric-mean delay spread, mean speed), taken from
    Sionna's analytical models. These describe the channel BEFORE any CFO
    compensation, so they are mismatched after compensation on channels with a
    dominant Doppler shift (line of sight at high speed)."""
    if scenario.kind != "tdl":
        return None
    model = scenario.tdl_models[0]
    ds = math.sqrt(scenario.delay_spread_ns[0] * scenario.delay_spread_ns[1]) * 1e-9
    speed = max(0.5 * (scenario.speed_mps[0] + scenario.speed_mps[1]), 1e-3)
    cov_f = tdl_freq_cov_mat(model, system.cfg.subcarrier_spacing * 1e3, system.fft_size, ds, device=system.device)
    cov_t = tdl_time_cov_mat(model, speed, system.cfg.carrier_frequency, float(system.rg.ofdm_symbol_duration),
                             system.num_ofdm_symbols, device=system.device)
    return lmmse_receiver_from_covariances(system, cov_t, cov_f)


@torch.no_grad()
def residual_power(batch):
    """Mean power of y - h x per slot and OFDM symbol (over antennas and subcarriers), with the true
    channel h and transmitted grid x: noise plus interference from echoes beyond the CP. [B, T]"""
    y, x = batch.y[:, 0], batch.x[:, 0, 0]                           # [B, R, T, F], [B, T, F]
    r = y - batch.h[:, 0, :, 0, 0] * x[:, None]
    return r.abs().square().mean(dim=(1, 3)).float()


@torch.no_grad()
def perfect_csi_receiver(system, batch, with_interference: bool):
    """Detection with the true channel. With `with_interference`, the power of y - h x (true h and
    transmitted grid), averaged per slot and OFDM symbol over antennas and subcarriers, is used as
    the noise variance instead of N0; it contains the noise plus the interference from echoes
    beyond the cyclic prefix. Without it the noise variance is N0, as in Sionna's perfect CSI."""
    h = batch.h
    ev = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
    if with_interference:
        # N0 + ev equals the measured power (> 0); not clamped, so pure noise gives no bias
        extra = residual_power(batch) - batch.no.view(-1, 1)
        ev = ev + extra.view(-1, 1, 1, 1, 1, extra.shape[1], 1)
    x_hat, no_eff = lmmse_simo_grid(batch.y, batch.no, h, ev)
    llr = demap_grid(system, x_hat, no_eff)
    return decode(system, grid_llr_to_coded(system, llr))[0]


@torch.no_grad()
def run_receiver(name, system, batch, feats_cache, models, lmmse):
    """feats_cache(flag) returns the classical features with/without CFO compensation.
    `lmmse` maps receiver names to prebuilt LMMSE receivers."""
    if name == "ls_lin":
        return system.rx_ls(batch.y, batch.no)
    if name == "ls_lin_cfo":
        return system.rx_ls(feats_cache(True)["y"], batch.no)
    if name == "perfect_csi":
        return system.rx_perfect(batch.y, batch.no, batch.h)
    if name == "perfect_csi_own":
        return perfect_csi_receiver(system, batch, False)
    if name == "perfect_csi_isi":
        return perfect_csi_receiver(system, batch, True)
    if name == "lmmse_nominal":
        return lmmse["nominal"](batch.y, batch.no)
    if name == "lmmse_nominal_cfo":
        return lmmse["nominal"](feats_cache(True)["y"], batch.no)
    if name == "lmmse_empirical_cfo":
        return lmmse["empirical_cfo"](feats_cache(True)["y"], batch.no)
    if name == "lmmse_practical_cfo":
        return lmmse["practical_cfo"](feats_cache(True)["y"], batch.no)
    if name == "lmmse_sep_practical_cfo":
        return lmmse["sep_practical_cfo"](feats_cache(True)["y"], batch.no)
    if name == "lmmse_sep_empirical_cfo":
        return lmmse["sep_empirical_cfo"](feats_cache(True)["y"], batch.no)
    if name == "dd_practical_cfo":
        return lmmse["dd_practical"](feats_cache(True)["y"], batch.no)
    if name == "dd_genie_cfo":
        return lmmse["dd_genie"](feats_cache(True)["y"], batch.no)
    # diagnostics without the DMRS-based CFO stage (statistics measured without it too)
    if name == "lmmse_empirical":
        return lmmse["empirical"](batch.y, batch.no)
    if name == "dd_genie":
        return lmmse["dd_genie_nocfo"](batch.y, batch.no)
    if name == "dd_oracle_genie":
        # known-answer test: channel re-estimated from the true transmitted grid
        return lmmse["dd_genie_nocfo"].oracle(batch.y, batch.no, batch.x)
    if name in models:
        model = models[name]
        llr = model(batch.y, batch.no, feats_cache(model.cfo_compensation)).float()
        return decode(system, grid_llr_to_coded(system, llr))[0]
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--neural", default=None, help="checkpoint of the full neural receiver")
    parser.add_argument("--hybrid", default=None, help="checkpoint of the hybrid receiver")
    parser.add_argument("--models", nargs="*", default=[],
                        help="extra trained receivers as name=checkpoint, evaluated on the same slots")
    parser.add_argument("--domain", choices=["freq", "time", "both"], default=None,
                        help="override the channel domain of every scenario; 'both' runs each twice "
                             "(names get a _fd / _td suffix)")
    parser.add_argument("--scenario", default=None, help="evaluate only the scenario with this name")
    parser.add_argument("--out", default="results/eval.csv")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=12345,
                        help="change for an independent set of channels on a repeat measurement")
    parser.add_argument("--ebno", type=float, nargs="*", default=None,
                        help="override the config's Eb/N0 points (dB)")
    parser.add_argument("--fixed-blocks", type=int, default=None,
                        help="run exactly this many blocks (rounded up to whole batches) for every "
                             "receiver at every point, with no early stop")
    parser.add_argument("--save-blocks", default=None,
                        help=".npz file for the error flag of every block (paired tests)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(args.seed)
    system = PUSCHSystem(cfg.system, device)

    models = {}
    if args.neural:
        models["neural"] = load_checkpoint(args.neural, system, device)
    if args.hybrid:
        models["hybrid"] = load_checkpoint(args.hybrid, system, device)
    if args.scenario:
        cfg.eval_scenarios = [s for s in cfg.eval_scenarios if s.name == args.scenario]
        if not cfg.eval_scenarios:
            raise SystemExit(f"no scenario named {args.scenario}")
    for spec in args.models:
        name, path = spec.split("=", 1)
        models[name] = load_checkpoint(path, system, device)

    if args.domain:
        import copy
        # the practical receivers' statistics come from the training mix seen through the same channel model
        cfg.train_scenario.domain = "time" if args.domain == "time" else "freq"
        scen = []
        for s in cfg.eval_scenarios:
            for d in (("freq", "time") if args.domain == "both" else (args.domain,)):
                t = copy.deepcopy(s)
                t.domain = d
                if args.domain == "both":
                    t.name = f"{s.name}_{'fd' if d == 'freq' else 'td'}"
                scen.append(t)
        cfg.eval_scenarios = scen

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerow(["scenario", "receiver", "ebno_db", "bler", "ber", "block_errors", "blocks",
                                "bler_ci_low", "bler_ci_high"])

    E = cfg.eval
    if args.ebno:
        E.ebno_db = list(args.ebno)
    fixed_batches = None if args.fixed_blocks is None else math.ceil(args.fixed_blocks / E.batch_size)
    saved = {}
    practical_rx = None
    if "lmmse_practical_cfo" in E.receivers:
        # One fixed set of statistics from the TRAINING channel mix, used in every
        # scenario, as a base station designed for typical conditions would do.
        cov_t, cov_f = empirical_channel_covariances(system, cfg.train_scenario, cfo_compensation=True)
        practical_rx = lmmse_receiver_from_covariances(system, cov_t, cov_f)
    sep_practical_rx = None
    if "lmmse_sep_practical_cfo" in E.receivers:
        pc = empirical_channel_covariances(system, cfg.train_scenario, cfo_compensation=True)
        sep_practical_rx = sionna_lmmse_receiver(system, *pc)
    practical_cov = None
    if "dd_practical_cfo" in E.receivers:
        # same training-mix statistics as lmmse_practical_cfo
        practical_cov = (cov_t, cov_f) if practical_rx is not None else \
            empirical_channel_covariances(system, cfg.train_scenario, cfo_compensation=True)

    for scenario in cfg.eval_scenarios:
        lmmse = {"practical_cfo": practical_rx, "nominal": build_lmmse_receiver(system, scenario),
                 "sep_practical_cfo": sep_practical_rx}
        if any(r in E.receivers for r in ("lmmse_empirical_cfo", "dd_genie_cfo", "lmmse_sep_empirical_cfo")):
            # Genie statistics of this scenario's channel as seen after CFO compensation
            # (the strongest classical receiver; not available in practice). Estimated from
            # the true channel h, so hardware impairments do not enter them (impairments act
            # on the signal, not on the channel); see empirical_channel_covariances.
            cov_t, cov_f = empirical_channel_covariances(system, scenario, cfo_compensation=True)
            lmmse["empirical_cfo"] = lmmse_receiver_from_covariances(system, cov_t, cov_f)
            lmmse["sep_empirical_cfo"] = sionna_lmmse_receiver(system, cov_t, cov_f)
            if "dd_genie_cfo" in E.receivers:
                lmmse["dd_genie"] = DecisionDirectedRx(system, cov_t, cov_f)
        if practical_cov is not None:
            lmmse["dd_practical"] = DecisionDirectedRx(system, *practical_cov)
        if any(r in E.receivers for r in ("lmmse_empirical", "dd_genie", "dd_oracle_genie")):
            cov_t0, cov_f0 = empirical_channel_covariances(system, scenario, cfo_compensation=False)
            lmmse["empirical"] = lmmse_receiver_from_covariances(system, cov_t0, cov_f0)
            lmmse["dd_genie_nocfo"] = DecisionDirectedRx(system, cov_t0, cov_f0)
        receivers = [r for r in E.receivers
                     if (r not in ("neural", "hybrid") or r in models)
                     and not (r in ("lmmse_nominal", "lmmse_nominal_cfo") and lmmse["nominal"] is None)]
        receivers += [m for m in models if m not in receivers]
        finished = set()  # receivers that reached zero errors; skip higher Eb/N0
        for ebno in E.ebno_db:
            stats = {r: [0, 0, 0, 0] for r in receivers if fixed_batches is not None or r not in finished}
            flags = {r: [] for r in stats}
            n_batches = 0
            while True:
                if fixed_batches is not None:
                    active = list(stats) if n_batches < fixed_batches else []
                else:
                    active = [r for r, s in stats.items() if s[2] < E.min_block_errors and s[3] < E.max_blocks]
                if not active:
                    break
                n_batches += 1
                batch = system.generate(E.batch_size, torch.full((E.batch_size,), float(ebno)), scenario)
                cache = {}

                def feats_cache(flag, batch=batch, cache=cache):
                    if flag not in cache:
                        cache[flag] = classical_features(system, batch.y, batch.no, flag)
                    return cache[flag]

                for r in active:
                    b_hat = run_receiver(r, system, batch, feats_cache, models, lmmse)
                    for i, v in enumerate(count_errors(batch.b, b_hat)):
                        stats[r][i] += v
                    if args.save_blocks:
                        flags[r].append((batch.b != b_hat).any(dim=-1).flatten().cpu().numpy())
            with open(args.out, "a", newline="") as f:
                w = csv.writer(f)
                for r, (be, bits, ble, blocks) in stats.items():
                    lo_ci, hi_ci = wilson_interval(ble, blocks)
                    w.writerow([scenario.name, r, ebno, ble / blocks, be / bits, ble, blocks, lo_ci, hi_ci])
                    if ble == 0:
                        finished.add(r)
            if args.save_blocks:
                for r, fl in flags.items():
                    saved[f"{scenario.name}|{r}|{ebno:g}"] = np.concatenate(fl).astype(np.bool_)
                np.savez_compressed(args.save_blocks, **saved)
            summary = "  ".join(f"{r}={s[2] / s[3]:.3f}" for r, s in stats.items())
            print(f"{scenario.name:>24s} | Eb/N0 {ebno:5.1f} dB | BLER {summary}")


if __name__ == "__main__":
    main()
