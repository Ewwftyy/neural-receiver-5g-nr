"""Run before any experiment. Every check must print PASS.

    python scripts/sanity_checks.py
"""
from __future__ import annotations

import math
import os
import tempfile
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch

from _common import pick_device, set_seed

from nrx.classical import (classical_features, decode, empirical_channel_covariances, estimate_and_remove_cfo,
                           grid_llr_to_coded)
from nrx.config import ImpairmentConfig, ScenarioConfig, SystemConfig
from nrx.impairments import apply_cfo, grid_to_time, receiver_impairments, time_to_grid
from nrx.metrics import count_errors
from nrx.models import HybridRx, NeuralRx
from nrx.system import PUSCHSystem
from sionna.phy.mapping import Demapper, Mapper
from sionna.phy.ofdm import tdl_freq_cov_mat, tdl_time_cov_mat
from sionna.phy.utils import compute_bler

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main():
    device = pick_device()
    set_seed(1)
    system = PUSCHSystem(SystemConfig(), device)
    clean = ScenarioConfig(name="clean", tdl_models=["C"], delay_spread_ns=(100.0, 100.0), speed_mps=(3.0, 3.0))

    # 1. Our transmit path equals Sionna's PUSCHTransmitter
    b = system.binary_source([8, 1, system.tb_size])
    c = system.tx._tb_encoder(b)
    x_ours = system.tx._resource_grid_mapper(system.tx._layer_mapper(system.tx._mapper(c)))
    x_sionna = system.tx(b)
    report("transmit path matches PUSCHTransmitter", torch.allclose(x_ours, x_sionna))

    # 2. 16QAM over AWGN matches the textbook BER approximation
    mapper, demapper = Mapper("qam", 4, device=device), Demapper("maxlog", "qam", 4, device=device)
    ok = True
    details = []
    for esno_db in (14.0, 18.0):
        no = 10 ** (-esno_db / 10)
        errors, total = 0, 0
        for _ in range(10):  # chunks keep memory small
            bits = torch.randint(0, 2, (10000, 400), device=device).float()
            s = mapper(bits)
            n = torch.complex(torch.randn_like(s.real), torch.randn_like(s.real)) * math.sqrt(no / 2)
            llr = demapper(s + n, torch.tensor(no, device=device))
            errors += ((llr > 0).float() != bits).sum().item()
            total += bits.numel()
        ber = errors / total
        theory = 0.375 * math.erfc(math.sqrt(1 / (10 * no)))
        ok &= abs(ber - theory) / theory < 0.1
        details.append(f"Es/N0={esno_db:.0f} dB: sim {ber:.2e} vs theory {theory:.2e}")
    report("16QAM AWGN BER matches theory", ok, "; ".join(details))

    # 3. FFT round trip is lossless
    g = torch.complex(torch.randn(4, 1, 2, 14, 48, device=device), torch.randn(4, 1, 2, 14, 48, device=device))
    report("grid <-> time round trip", torch.allclose(time_to_grid(grid_to_time(g)), g, atol=1e-5))

    # 4. IQ imbalance creates a mirror image at the mirrored subcarrier
    N = 48
    tone = torch.complex(torch.zeros(1, 1, 1, 1, N, device=device), torch.zeros(1, 1, 1, 1, N, device=device))
    k = 30
    tone[..., k] = 1.0
    imp = ImpairmentConfig(p_iq=1.0, iq_gain_db_max=3.0, iq_phase_deg_max=0.0)
    torch.manual_seed(3)
    out = receiver_impairments(tone, imp, cp_length=0)
    power = out.abs().squeeze() ** 2
    mirror = (N - k) % N
    top2 = torch.topk(power, 2).indices.tolist()
    report("IQ imbalance mirror position", set(top2) == {k, mirror}, f"energy at {sorted(top2)}, expected {sorted([k, mirror])}")

    # 4b. CFO rotates each OFDM symbol by 2*pi*eps*(N+CP)/N relative to the previous one
    eps, cp = 0.01, system.cp_length
    grid = torch.complex(torch.zeros(1, 1, 1, 14, N, device=device), torch.zeros(1, 1, 1, 14, N, device=device))
    grid[..., k] = 1.0
    cfo_cfg = ImpairmentConfig(p_cfo=1.0, cfo_max=eps)
    torch.manual_seed(0)
    rot = receiver_impairments(grid, cfo_cfg, cp_length=cp)
    # the drawn eps is uniform in [-eps, eps]; recover it from the phase step and check consistency
    ph = torch.angle(rot[0, 0, 0, :, k])
    step = torch.remainder(ph[1:] - ph[:-1] + math.pi, 2 * math.pi) - math.pi
    eps_est = step.mean().item() * N / (2 * math.pi * (N + cp))
    consistent = step.std().item() < 1e-4 and abs(eps_est) <= eps + 1e-6
    report("CFO phase progression across OFDM symbols", consistent, f"estimated normalized CFO {eps_est:+.4f}")

    # 4c. Classical CFO compensation removes a known CFO
    ref = system.generate(8, torch.full((8,), 25.0), clean)
    eps_true = torch.linspace(-0.03, 0.03, 8, device=device)
    y_off = apply_cfo(ref.y, eps_true, system.cp_length)
    y_fix = estimate_and_remove_cfo(system, y_off, ref.no)
    before = ((y_off - ref.y).abs() ** 2).mean().item()
    after = ((y_fix - ref.y).abs() ** 2).mean().item()
    report("classical CFO estimation and removal", after < 0.01 * before, f"error power {before:.3f} -> {after:.5f}")

    # 5. Our classical grid detector matches Sionna's PUSCHReceiver
    batch = system.generate(64, torch.full((64,), 6.0), clean)
    rx = system.rx_ls
    h_hat, err_var = rx._channel_estimator(batch.y, batch.no)
    llr_sionna = rx._layer_demapper(rx._mimo_detector(batch.y, h_hat, err_var, batch.no))
    feats = classical_features(system, batch.y, batch.no)
    llr_ours = grid_llr_to_coded(system, feats["llr"])
    corr = torch.corrcoef(torch.stack([llr_sionna.flatten(), llr_ours.flatten()]))[0, 1].item()
    sign_agree = ((llr_sionna > 0) == (llr_ours > 0)).float().mean().item()
    report("classical grid LLRs match Sionna receiver", corr > 0.99 and sign_agree > 0.99,
           f"correlation {corr:.4f}, sign agreement {sign_agree:.4f}")

    # 6. LLR sign convention: at high SNR hard decisions equal coded bits
    hi = system.generate(16, torch.full((16,), 25.0), clean)
    f_hi = classical_features(system, hi.y, hi.no)
    coded = grid_llr_to_coded(system, f_hi["llr"])
    ber = ((coded > 0).float() != hi.c).float().mean().item()
    report("LLR sign convention (positive = bit 1)", ber < 1e-3, f"hard-decision BER {ber:.2e}")

    # 7. Hybrid receiver equals the classical receiver before training
    hybrid = HybridRx(system).to(device)
    llr_h = hybrid(batch.y, batch.no, feats)
    same = torch.allclose(llr_h, feats["llr"].clamp(-50, 50).float(), atol=1e-5)
    report("hybrid receiver starts identical to classical", same)

    # 8. Gradients flow through data extraction into the network
    neural = NeuralRx(system).to(device)
    llr_n = grid_llr_to_coded(system, neural(batch.y, batch.no, feats))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(llr_n, batch.c)
    loss.backward()
    gnorm = sum(p.grad.abs().sum().item() for p in neural.parameters() if p.grad is not None)
    report("gradients reach the network", gnorm > 0, f"gradient L1 norm {gnorm:.3e}")

    # 9. Decoding chain works and BLER is sensible at high SNR
    b_hat, _ = decode(system, coded)
    _, _, blk_err, blocks = count_errors(hi.b, b_hat)
    report("LDPC decoding chain", blk_err == 0, f"{blk_err}/{blocks} block errors at 25 dB")

    # 10. External channel adapter
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "demo.npz")
        h = (np.random.randn(10, 2, 48) + 1j * np.random.randn(10, 2, 48)).astype(np.complex64)
        np.savez(path, h=h)
        ext = ScenarioConfig(name="npz", kind="npz", npz_path=path)
        eb = system.generate(8, torch.full((8,), 10.0), ext)
        report("external .npz channel adapter", eb.y.shape == (8, 1, 2, 14, 48), f"y shape {tuple(eb.y.shape)}")

    # 11. Empirical channel statistics agree with Sionna's analytical TDL correlations
    los_fast = ScenarioConfig(name="los", tdl_models=["D"], delay_spread_ns=(300.0, 300.0), speed_mps=(30.0, 30.0))
    cov_t, cov_f = empirical_channel_covariances(system, los_fast, cfo_compensation=False, num_batches=10, batch_size=64)
    ref_t = tdl_time_cov_mat("D", 30.0, system.cfg.carrier_frequency, float(system.rg.ofdm_symbol_duration),
                             system.num_ofdm_symbols, device=device)
    ref_f = tdl_freq_cov_mat("D", system.cfg.subcarrier_spacing * 1e3, system.fft_size, 300e-9, device=device)
    dt, df = (cov_t - ref_t).abs().max().item(), (cov_f - ref_f).abs().max().item()
    report("empirical channel correlations match Sionna's TDL model", dt < 0.1 and df < 0.1,
           f"max deviation time {dt:.3f}, frequency {df:.3f}")

    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
