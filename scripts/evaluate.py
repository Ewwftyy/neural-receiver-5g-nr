"""Monte Carlo BLER/BER evaluation of all receivers on all evaluation scenarios.

    python scripts/evaluate.py --config configs/base.json \
        --neural runs/neural/best.pt --hybrid runs/hybrid/best.pt --out results/eval.csv

All receivers see the same simulated batches (paired comparison), and each keeps
simulating an Eb/N0 point until it collects `min_block_errors` or `max_blocks`.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import warnings

warnings.filterwarnings("ignore")

import torch

from _common import load_checkpoint, pick_device, set_seed

from nrx.classical import (classical_features, decode, empirical_channel_covariances,
                           grid_llr_to_coded)
from nrx.config import load_config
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
def run_receiver(name, system, batch, feats_cache, models, lmmse):
    """feats_cache(flag) returns the classical features with/without CFO compensation.
    `lmmse` maps receiver names to prebuilt LMMSE receivers."""
    if name == "ls_lin":
        return system.rx_ls(batch.y, batch.no)
    if name == "ls_lin_cfo":
        return system.rx_ls(feats_cache(True)["y"], batch.no)
    if name == "perfect_csi":
        return system.rx_perfect(batch.y, batch.no, batch.h)
    if name == "lmmse_nominal":
        return lmmse["nominal"](batch.y, batch.no)
    if name == "lmmse_nominal_cfo":
        return lmmse["nominal"](feats_cache(True)["y"], batch.no)
    if name == "lmmse_empirical_cfo":
        return lmmse["empirical_cfo"](feats_cache(True)["y"], batch.no)
    if name == "lmmse_practical_cfo":
        return lmmse["practical_cfo"](feats_cache(True)["y"], batch.no)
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
    parser.add_argument("--out", default="results/eval.csv")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    set_seed(12345)
    system = PUSCHSystem(cfg.system, device)

    models = {}
    if args.neural:
        models["neural"] = load_checkpoint(args.neural, system, device)
    if args.hybrid:
        models["hybrid"] = load_checkpoint(args.hybrid, system, device)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerow(["scenario", "receiver", "ebno_db", "bler", "ber", "block_errors", "blocks",
                                "bler_ci_low", "bler_ci_high"])

    E = cfg.eval
    practical_rx = None
    if "lmmse_practical_cfo" in E.receivers:
        # One fixed set of statistics from the TRAINING channel mix, used in every
        # scenario, as a base station designed for typical conditions would do.
        cov_t, cov_f = empirical_channel_covariances(system, cfg.train_scenario, cfo_compensation=True)
        practical_rx = lmmse_receiver_from_covariances(system, cov_t, cov_f)

    for scenario in cfg.eval_scenarios:
        lmmse = {"practical_cfo": practical_rx, "nominal": build_lmmse_receiver(system, scenario)}
        if "lmmse_empirical_cfo" in E.receivers:
            # Genie statistics of this scenario's channel as seen after CFO compensation
            # (the strongest classical receiver; not available in practice).
            cov_t, cov_f = empirical_channel_covariances(system, scenario, cfo_compensation=True)
            lmmse["empirical_cfo"] = lmmse_receiver_from_covariances(system, cov_t, cov_f)
        receivers = [r for r in E.receivers
                     if (r not in ("neural", "hybrid") or r in models)
                     and not (r in ("lmmse_nominal", "lmmse_nominal_cfo") and lmmse["nominal"] is None)]
        finished = set()  # receivers that reached zero errors; skip higher Eb/N0
        for ebno in E.ebno_db:
            stats = {r: [0, 0, 0, 0] for r in receivers if r not in finished}
            while True:
                active = [r for r, s in stats.items() if s[2] < E.min_block_errors and s[3] < E.max_blocks]
                if not active:
                    break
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
            with open(args.out, "a", newline="") as f:
                w = csv.writer(f)
                for r, (be, bits, ble, blocks) in stats.items():
                    lo_ci, hi_ci = wilson_interval(ble, blocks)
                    w.writerow([scenario.name, r, ebno, ble / blocks, be / bits, ble, blocks, lo_ci, hi_ci])
                    if ble == 0:
                        finished.add(r)
            summary = "  ".join(f"{r}={s[2] / s[3]:.3f}" for r, s in stats.items())
            print(f"{scenario.name:>24s} | Eb/N0 {ebno:5.1f} dB | BLER {summary}")


if __name__ == "__main__":
    main()
